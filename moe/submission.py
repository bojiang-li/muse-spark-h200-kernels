# okc: problem=muse_moe_w4a16
"""Routed experts on SGLang's Marlin W4A16 GEMMs, with the glue around them fused.

SGLang's path spends about as long in small kernels (expert-id mapping, moe_align_block_size,
casts, the post-expert norm) as the GEMMs need at decode sizes. Here one Triton program
builds Marlin's block layout (pairs sorted by local expert, each expert padded to the block
size, the block's expert id, the padded total) straight from the global expert ids, and one
Triton launch does the post-expert RMSNorm and the router-weighted sum per token. The two
Marlin GEMMs and the SiLU-and-mul between them are SGLang's own kernels, unchanged.
"""

import types
from typing import TypedDict

import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


TOP_K = 8
POST_NORM_EPS = 1e-8


@triton.jit
def _align(ids_ptr, sorted_ptr, bexp_ptr, npad_ptr, local_ptr, R, local_start, MAXPAD, NBLK,
           E: tl.constexpr, EB: tl.constexpr, BSM: tl.constexpr, RB: tl.constexpr, NBE: tl.constexpr,
           PB: tl.constexpr, NB: tl.constexpr):
    """Marlin's MoE block layout from global expert ids, one program per local expert plus one:
    sorted pair ids (each local expert's pairs in order, padded to BSM with R), each block's local
    expert (-1 past the end), the padded total, and each pair's local expert id (-1 if not local).
    Every program histograms all ids to find its expert's start; program e then writes only its
    own region, and program E the tail and the non-local pairs, so no two programs write the same
    place."""
    e = tl.program_id(0)
    p = tl.arange(0, RB)
    valid = p < R
    le = tl.load(ids_ptr + p, mask=valid, other=-1) - local_start
    loc = valid & (le >= 0) & (le < E)
    eo = tl.arange(0, EB)
    cnt = tl.histogram(tl.where(loc, le, E), EB)
    cnt = tl.where(eo < E, cnt, 0)
    padded = tl.cdiv(cnt, BSM) * BSM
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    total = tl.sum(padded, axis=0)
    if e < E:
        mine = loc & (le == e)
        rank = tl.cumsum(mine.to(tl.int32), axis=0) - 1
        st = tl.sum(tl.where(eo == e, starts, 0), axis=0)
        ce = tl.sum(tl.where(eo == e, cnt, 0), axis=0)
        pe = tl.sum(tl.where(eo == e, padded, 0), axis=0)
        tl.store(sorted_ptr + st + rank, p, mask=mine)
        tl.store(local_ptr + p, tl.zeros([RB], dtype=tl.int32) + e, mask=mine)
        pq = tl.arange(0, BSM)
        tl.store(sorted_ptr + st + ce + pq, tl.zeros([BSM], dtype=tl.int32) + R, mask=pq < pe - ce)
        bq = tl.arange(0, NBE)
        tl.store(bexp_ptr + st // BSM + bq, tl.zeros([NBE], dtype=tl.int32) + e, mask=bq < pe // BSM)
    else:
        tl.store(local_ptr + p, tl.zeros([RB], dtype=tl.int32) - 1, mask=valid & (loc == 0))
        tl.store(npad_ptr, total)
        for c in tl.static_range(PB):
            tq = c * 1024 + tl.arange(0, 1024)
            tl.store(sorted_ptr + tq, tl.zeros([1024], dtype=tl.int32) + R, mask=(tq >= total) & (tq < MAXPAD))
        b = tl.arange(0, NB)
        tl.store(bexp_ptr + b, tl.zeros([NB], dtype=tl.int32) - 1, mask=(b * BSM >= total) & (b < NBLK))


@triton.jit
def _norm_sum(y_ptr, local_ptr, tw_ptr, nw_ptr, out_ptr, eps, H: tl.constexpr, BH: tl.constexpr):
    """Columns [h, h + BH) of token program_id(0)'s output: each local slot's row of y scaled
    by (1 + w) and rounded to BF16, RMS-normalized over the whole row, weighted and summed."""
    t = tl.program_id(0)
    hb = tl.program_id(1) * BH
    cols = tl.arange(0, BH)
    acc = tl.zeros([BH], dtype=tl.float32)
    for s in tl.static_range(8):
        pair = t * 8 + s
        if tl.load(local_ptr + pair) >= 0:
            row = y_ptr + pair.to(tl.int64) * H
            ss = tl.zeros([BH], dtype=tl.float32)
            mine = tl.zeros([BH], dtype=tl.float32)
            for c in tl.static_range(0, H, BH):
                v = tl.load(row + c + cols).to(tl.float32)
                v = (v * tl.load(nw_ptr + c + cols)).to(tl.bfloat16).to(tl.float32)
                ss += v * v
                if c == hb:
                    mine = v
            g = tl.load(tw_ptr + pair)
            acc += mine * (g * tl.rsqrt(tl.sum(ss, axis=0) / H + eps))
    tl.store(out_ptr + t.to(tl.int64) * H + hb + cols, acc.to(tl.bfloat16))


def _opts(m):
    """Marlin's block size and split-K mode by tokens per step, from timing each on the H200:
    16-token blocks beat SGLang's rule at verify sizes, and atomic split-K helps a lone token."""
    return {"bsm": 8 if m <= 16 else 16, "atomic": m == 1, "fp32": True}


def prepare(weights: Weights):
    device = weights["w13"].device
    start, count = 0, 32
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    torch.cuda.synchronize()
    return {
        "start": start, "count": count, "size_n": layer.intermediate_size_per_partition,
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": (1.0 + weights["post_norm_w"].float()).contiguous(),
    }


def moe_align(ids, m, state, bsm):
    """Marlin's block layout for m tokens' top-k ids: (sorted pair ids, block experts, padded count,
    each pair's local expert or -1), in one launch."""
    e_cnt = state["count"]
    r = m * TOP_K
    dev = ids.device
    maxpad = r + e_cnt * (bsm - 1)
    nblk = triton.cdiv(maxpad, bsm)
    sorted_ids = torch.empty((maxpad,), dtype=torch.int32, device=dev)
    bexp = torch.empty((nblk,), dtype=torch.int32, device=dev)
    npad = torch.empty((1,), dtype=torch.int32, device=dev)
    local = torch.empty((r,), dtype=torch.int32, device=dev)
    _align[(e_cnt + 1,)](ids, sorted_ids, bexp, npad, local, r, state["start"], maxpad, nblk,
                         E=e_cnt, EB=triton.next_power_of_2(e_cnt + 1), BSM=bsm, RB=triton.next_power_of_2(r),
                         NBE=triton.next_power_of_2(triton.cdiv(r, bsm) + 1), PB=triton.cdiv(maxpad, 1024),
                         NB=triton.next_power_of_2(nblk), num_warps=4)
    return sorted_ids, bexp, npad, local


def kernel_fn(data: Inputs, state, opts=None, aligned=None) -> torch.Tensor:
    """aligned: moe_align's result for these ids and opts["bsm"], when the caller built it ahead."""
    cfg = data["config"]
    assert (cfg["local_start"], cfg["local_count"]) == (state["start"], state["count"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    m, k = x.shape
    n = state["size_n"]
    r = m * TOP_K
    dev = x.device
    opts = opts or _opts(m)
    bsm = opts["bsm"]
    sorted_ids, bexp, npad, local = aligned if aligned is not None else moe_align(ids, m, state, bsm)

    c13 = torch.empty((r * max(2 * n, k),), device=dev, dtype=x.dtype)
    c1 = c13[: r * 2 * n].view(-1, 2 * n)
    c3 = c13[: r * k].view(-1, k)
    c2 = torch.empty((r, n), device=dev, dtype=x.dtype)
    common = dict(moe_block_size=bsm, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=opts["atomic"], use_fp32_reduce=opts["fp32"],
                  is_zp_float=False)
    ws = state["workspace"]
    c1 = moe_wna16_marlin_gemm(
        x, c1, state["w13"], None, state["w13_s"], state["w13_gs"], None, None, None, ws,
        sorted_ids, bexp, npad, tw, top_k=TOP_K, size_m=m, size_n=2 * n, size_k=k, **common)
    silu_and_mul(c1.view(-1, 2 * n), c2, expert_ids=local, expert_step=1)
    y = moe_wna16_marlin_gemm(
        c2, c3, state["w2"], None, state["w2_s"], state["w2_gs"], None, None, None, ws,
        sorted_ids, bexp, npad, tw, top_k=1, size_m=r, size_n=k, size_k=n, **common)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    _norm_sum[(m, k // 1024)](y, local, tw, state["norm_w"], out, POST_NORM_EPS, H=k, BH=1024, num_warps=4)
    return out
