"""Write layer/submission.py: one decoder layer from the three component submissions plus fused glue.

Each component file is copied with its imports, TypedDicts and module docstring dropped and its
prepare / kernel_fn renamed (proj_*, attn_*, moe_*), so all three live in one file without
clashing; the glue kernels and the layer's prepare / kernel_fn follow.
"""
import os
import sys
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOURCES = (("proj", "proj/submission.py"), ("attn", "attn/submission.py"), ("moe", "moe/submission.py"))


def strip(src, prefix):
    src = src.split("\n", 1)[1]                                   # the "# okc: problem=..." line
    src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)  # module docstring
    src = re.sub(r"^(import|from) [^\n]*\n", "", src, flags=re.M)
    src = re.sub(r"^class \w+\(TypedDict\):\n(?:    [^\n]*\n|\n)*", "", src, flags=re.M)
    src = re.sub(r"^def prepare\(", f"def {prefix}_prepare(", src, flags=re.M)
    src = re.sub(r"^def kernel_fn\(", f"def {prefix}_fn(", src, flags=re.M)
    src = re.sub(r"\bkernel_fn\(", f"{prefix}_fn(", src)
    return src.strip() + "\n"


def drop_merged(src):
    """The attention file's merged-head kernel lost on the H200; leave it out."""
    start = src.index("@triton.jit\ndef _attn_merged(")
    end = src.index("@triton.jit", start + 10)
    src = src[:start] + src[end:]
    src = src.replace('MERGED_LAYERS = "none"  # "none", "full" or "all": which layers use _attn_merged\n', "")
    src = re.sub(r"MERGED_FP8_MIN_BATCH = [^\n]*\n", "", src)
    src = re.sub(r"\n    if merged is None:\n        merged = .*?\n        return out\n", "\n", src, count=1, flags=re.S)
    src = src.replace(", merged=None", "")
    assert "_attn_merged" not in src and "MERGED" not in src, "merged-head code left behind"
    return src


HEADER = '''# okc: problem=muse_decode_layer
"""One decoder layer of Muse Spark Open from the three component kernels, fused glue, and a CUDA
kernel for full-layer decode attention.

Projections (proj_*): cuBLAS, or a split-K Triton launch where it beat cuBLAS on the H200 (the
router as a BF16 hi + lo pair with FP32 accumulation, the unpooler's slice, o and pooler at decode
sizes). Attention (attn_*): a split-KV Triton kernel that also normalizes, ropes and stores the
block's keys and values, merged with the gated RMSNorm in a second launch; verify blocks on full
layers with five or more requests on FA3; full-layer decode steps of 16 requests or more on
FULL_DECODE_CU (whole 128-byte rows of the scattered FP8 cache gathered with cp.async into swizzled
shared memory, scored on mma.sync; the step's own key on a Triton launch beside it).
Routed experts (moe_*): SGLang's Marlin W4A16 GEMMs with the block layout built in one Triton launch
(on the routing stream, beside the pooler) and the post-expert norm and weighted sum fused.

Glue: the attention residual (gated, norm-preserving) with the pre-FFN norm (as a cluster of eight
CTAs per token up to 32 tokens); sigmoid routing with the bias and top 8 in one program per token;
the pre-expert norm; the FFN residual with the next layer's input norm. Communication is the
identity, as in the reference.
"""

from __future__ import annotations

import math
import types
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
'''

LAYER = r'''

# ---------------------------------------------------------------------------------------------
# The layer: types, glue kernels, prepare and kernel_fn.

class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T]
    cache_loc: torch.Tensor   # int64 [T]
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1]
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor     # float32 []
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B]
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
UNPOOL_SLICE = 1024
SLICED_MAX_TOKENS = 8
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_EPS = 1e-15
RESIDUAL_TEMPERATURE = 0.3
RESIDUAL_GATE_EPS = 1e-3


@triton.jit
def _residual_norm(x_ptr, xg_ptr, s_ptr, al_ptr, be_ptr, g_ptr, s_out, h_out, NX, eps_x, eps_s,
                   N: tl.constexpr):
    """One token: s' = alpha * s + beta * rms(x * xg, eps_x) over all N columns (x is NX wide,
    zero beyond), then h = rms(s', eps_s) * g in BF16. Returns s' (FP32) and h."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, N)
    x = tl.load(x_ptr + t * NX + c, mask=c < NX, other=0.0).to(tl.float32) * tl.load(xg_ptr + c)
    rx = x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps_x)
    s = tl.load(al_ptr + c) * tl.load(s_ptr + t * N + c) + tl.load(be_ptr + c) * rx
    tl.store(s_out + t * N + c, s)
    h = s * tl.rsqrt(tl.sum(s * s, axis=0) / N + eps_s) * tl.load(g_ptr + c)
    tl.store(h_out + t * N + c, h.to(tl.bfloat16))


# The same residual norm with each token's row split over a cluster of 8 CTAs (1,024 columns each):
# a lone CTA streams a whole row at a few tens of GB/s, so at decode sizes the row is shared out and
# the two sums of squares are exchanged through distributed shared memory.
GLUE_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
namespace cg = cooperative_groups;

constexpr int RN_N = 8192, RN_C = 8, RN_T = 256, RN_V = RN_N / RN_C / RN_T;  // 4 columns per thread

__device__ __forceinline__ float rn_block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < RN_T / 32; ++w) s += red[w];
  return s;
}

__global__ void __cluster_dims__(RN_C, 1, 1) __launch_bounds__(RN_T) resid_norm_cluster(
    const __nv_bfloat16* __restrict__ x, int nx, const float* __restrict__ xg, const float* __restrict__ s_in,
    const float* __restrict__ al, const float* __restrict__ be, const float* __restrict__ g,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float eps_x, float eps_s) {
  cg::cluster_group cluster = cg::this_cluster();
  __shared__ float red[2][RN_T / 32];
  __shared__ float part[2];
  const int rank = cluster.block_rank();
  const size_t t = blockIdx.y;
  const int c = rank * (RN_N / RN_C) + threadIdx.x * RN_V;
  float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c < nx) {
    uint2 raw = *reinterpret_cast<const uint2*>(x + t * nx + c);
    float2 lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
    float2 hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
    xv = make_float4(lo.x, lo.y, hi.x, hi.y);
  }
  const float4 xgv = *reinterpret_cast<const float4*>(xg + c);
  const float4 sv = *reinterpret_cast<const float4*>(s_in + t * RN_N + c);
  const float4 av = *reinterpret_cast<const float4*>(al + c);
  const float4 bv = *reinterpret_cast<const float4*>(be + c);
  const float4 gv = *reinterpret_cast<const float4*>(g + c);
  float xs[4] = {xv.x * xgv.x, xv.y * xgv.y, xv.z * xgv.z, xv.w * xgv.w};
  float q = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
  q = rn_block_sum(q, red[0]);
  if (threadIdx.x == 0) part[0] = q;
  cluster.sync();
  float tot = 0.f;
#pragma unroll
  for (int r = 0; r < RN_C; ++r) tot += *cluster.map_shared_rank(&part[0], r);
  const float rx = rsqrtf(tot / RN_N + eps_x);
  float s[4] = {av.x * sv.x + bv.x * (xs[0] * rx), av.y * sv.y + bv.y * (xs[1] * rx),
                av.z * sv.z + bv.z * (xs[2] * rx), av.w * sv.w + bv.w * (xs[3] * rx)};
  *reinterpret_cast<float4*>(s_out + t * RN_N + c) = make_float4(s[0], s[1], s[2], s[3]);
  q = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3];
  q = rn_block_sum(q, red[1]);
  if (threadIdx.x == 0) part[1] = q;
  cluster.sync();
  tot = 0.f;
#pragma unroll
  for (int r = 0; r < RN_C; ++r) tot += *cluster.map_shared_rank(&part[1], r);
  const float rs = rsqrtf(tot / RN_N + eps_s);
  __nv_bfloat162 h0 = __floats2bfloat162_rn(s[0] * rs * gv.x, s[1] * rs * gv.y);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(s[2] * rs * gv.z, s[3] * rs * gv.w);
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&h0);
  out.y = *reinterpret_cast<uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(h_out + t * RN_N + c) = out;
  cluster.sync();  // keep this CTA's partials alive until every rank has read them
}

void resid_norm(at::Tensor x, int64_t nx, at::Tensor xg, at::Tensor s_in, at::Tensor al, at::Tensor be,
                at::Tensor g, at::Tensor s_out, at::Tensor h_out, double eps_x, double eps_s) {
  const int tokens = s_in.size(0);
  dim3 grid(RN_C, tokens);
  resid_norm_cluster<<<grid, RN_T, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)nx, xg.data_ptr<float>(), s_in.data_ptr<float>(),
      al.data_ptr<float>(), be.data_ptr<float>(), g.data_ptr<float>(), s_out.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), (float)eps_x, (float)eps_s);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
GLUE_DECL = ("void resid_norm(at::Tensor x, int64_t nx, at::Tensor xg, at::Tensor s_in, at::Tensor al, "
             "at::Tensor be, at::Tensor g, at::Tensor s_out, at::Tensor h_out, double eps_x, double eps_s);\n"
             "void full_decode(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq_lens, "
             "at::Tensor ks, at::Tensor vs, double score_scale, double qk_factor, double eps, int64_t ns, "
             "at::Tensor acc, at::Tensor ml, int64_t stages);")
_GLUE_MOD = []


def _glue_mod():
    if not _GLUE_MOD:
        _GLUE_MOD.append(load_inline(name="muse_layer_glue_v3", cpp_sources=GLUE_DECL,
                                     cuda_sources=[GLUE_CU, FULL_DECODE_CU], functions=["resid_norm", "full_decode"],
                                     extra_cuda_cflags=["-O3"], verbose=False))
    return _GLUE_MOD[0]


# Full-layer decode attention over the scattered FP8 cache as a CUDA kernel (attn_fn's FULL_DECODE hook):
# whole 128-byte cache rows gathered with cp.async into a multi-stage ring, scored on mma.sync.
FULL_DECODE_CU = r"""@@FULL_DECODE_CU@@"""
USE_FULL_DECODE = True


# Up to how many tokens the residual norm runs as the cluster kernel (on the H200 it saves about
# 1 us up to 32 tokens and loses from 64, where one program per token already fills the GPU).
CLUSTER_NORM_MAX = 32
# Build the experts' block layout on the routing stream, beside the pooler, instead of after it.
ALIGN_ON_SIDE = True


def _residual(x, xg, s, al, be, g, s_out, h_out, nx, tokens):
    if tokens <= CLUSTER_NORM_MAX:
        _glue_mod().resid_norm(x, nx, xg, s, al, be, g, s_out, h_out, POST_NORM_EPS, RMS_EPS)
    else:
        _residual_norm[(tokens,)](x, xg, s, al, be, g, s_out, h_out, nx, POST_NORM_EPS, RMS_EPS, N=HIDDEN,
                                  num_warps=_resid_warps(tokens))


@triton.jit
def _row_norm(x_ptr, g_ptr, out_ptr, eps, N: tl.constexpr):
    """One token: rms(x, eps) * g in BF16."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, N)
    x = tl.load(x_ptr + t * N + c).to(tl.float32)
    tl.store(out_ptr + t * N + c, (x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps) * tl.load(g_ptr + c)).to(tl.bfloat16))


@triton.jit
def _route_top8(logit_ptr, bias_ptr, ls_ptr, ids_ptr, local_ptr, w_ptr, mult, eps,
                E: tl.constexpr, K: tl.constexpr):
    """One token: sigmoid scores, the bias added only to choose the top K, the chosen scores
    renormalized; global ids, this GPU's ids as (id - local_start) mod E, and the weights."""
    t = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E)
    s = tl.sigmoid(tl.load(logit_ptr + t * E + e) * mult)
    pick = s + tl.load(bias_ptr + e)
    ls = tl.load(ls_ptr)
    total = 0.0
    for k in tl.static_range(K):
        i = tl.argmax(pick, axis=0)
        w = tl.sum(tl.where(e == i, s, 0.0), axis=0)
        tl.store(ids_ptr + t * K + k, i.to(tl.int32))
        tl.store(local_ptr + t * K + k, ((i - ls + E) % E).to(tl.int32))
        tl.store(w_ptr + t * K + k, w)
        total += w
        pick = tl.where(e == i, float("-inf"), pick)
    k8 = tl.arange(0, K)
    tl.store(w_ptr + t * K + k8, tl.load(w_ptr + t * K + k8) / (total + eps))


# Warps per glue program (one program per token), from timing on the H200.
GLUE_WARPS = {"resid_small": 8, "resid_large": 8, "route": 4, "row": 8}
_SIDE = {}


def _resid_warps(tokens):
    return GLUE_WARPS["resid_small"] if tokens <= 32 else GLUE_WARPS["resid_large"]


def _side_stream(device):
    key = str(device)
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


def _residual_coefficients(gate):
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha.contiguous(), beta.contiguous()


def prepare(weights: Weights):
    proj = proj_prepare({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    moe = moe_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                       "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                       "post_norm_w": weights["post_expert_norm"]})
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    gain = lambda w: (1.0 + w.float()).contiguous()  # noqa: E731
    dev = weights["o"].device
    _side_stream(dev)
    global FULL_DECODE
    if CLUSTER_NORM_MAX or USE_FULL_DECODE:
        _glue_mod()
    FULL_DECODE = _glue_mod().full_decode if USE_FULL_DECODE else None
    # The router runs beside the pooler, so its split-K counters must be its own.
    proj_side = {**proj, "counters": torch.zeros_like(proj["counters"])}
    return {
        "proj": proj, "proj_side": proj_side, "moe": moe, "a1": a1, "b1": b1, "a2": a2, "b2": b2,
        "g_pre_ffn": gain(weights["pre_ffn_norm"]), "g_pre_expert": gain(weights["pre_expert_norm"]),
        "g_post_ffn": gain(weights["post_ffn_norm"]), "g_next": gain(weights["next_pre_attn_norm"]),
        "ones": torch.ones(HIDDEN, dtype=torch.float32, device=dev),
        "router_bias": weights["router_bias"].float().contiguous(),
    }


def _proj(state, x, layer, n, which="proj"):
    m, k = x.shape
    return proj_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, state[which])


def kernel_fn(data: Inputs, state):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    tokens = batch * length
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dev = data["stream"].device

    # Attention, between the QKV and output projections.
    qkv = _proj(state, data["attn_input"], "qkv_gate", (2 * hq + 2 * hkv) * d)
    att = attn_fn({
        "qkv": qkv.view(batch, length, -1), "positions": data["positions"], "cache_loc": data["cache_loc"],
        "cache_seqlens": data["cache_seqlens"], "cu_seqlens_q": data["cu_seqlens_q"],
        "scheduler_metadata": data["scheduler_metadata"], "k_cache": data["k_cache"], "v_cache": data["v_cache"],
        "k_scale": data["k_scale"], "v_scale": data["v_scale"], "page_table": data["page_table"],
        "seq_lens": data["seq_lens"],
        "config": {"batch": batch, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": d,
                   "page_size": cfg["page_size"], "window": cfg["window"], "rope_theta": cfg["rope_theta"],
                   "qk_scale_factor": cfg["qk_scale_factor"], "sm_scale": cfg["sm_scale"],
                   "kv_scale": cfg["kv_scale"]}})
    a = _proj(state, att.view(tokens, hq * d), "o", HIDDEN)

    # Attention residual and the pre-FFN norm.
    stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    _residual(a, state["ones"], data["stream"], state["a1"], state["b1"], state["g_pre_ffn"], stream1, h, HIDDEN, tokens)

    # Routing (sigmoid scores, top 8 with the bias, this GPU's ids, the experts' block layout) on a
    # side stream, overlapped with the pooler and the pre-expert norm on this one: both only read h.
    ids = torch.empty((tokens, cfg["top_k"]), dtype=torch.int32, device=dev)
    local = torch.empty_like(ids)
    topw = torch.empty((tokens, cfg["top_k"]), dtype=torch.float32, device=dev)
    main = torch.cuda.current_stream()
    side = _side_stream(dev)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        logits = _proj(state, h, "router", cfg["n_experts"], "proj_side")
        _route_top8[(tokens,)](logits, state["router_bias"], data["local_start"], ids, local, topw,
                               ROUTER_MULTIPLIER, ROUTE_EPS, E=cfg["n_experts"], K=cfg["top_k"],
                               num_warps=GLUE_WARPS["route"])
        aligned = moe_align(local, tokens, state["moe"], _opts(tokens)["bsm"]) if ALIGN_ON_SIDE else None
    pooled = _proj(state, h, "pooler", D_EXPERT)
    width = UNPOOL_SLICE if tokens <= SLICED_MAX_TOKENS else HIDDEN
    p = torch.empty_like(pooled)
    _row_norm[(tokens,)](pooled, state["g_pre_expert"], p, RMS_EPS, N=D_EXPERT, num_warps=GLUE_WARPS["row"])
    main.wait_stream(side)
    logits.record_stream(main)
    for t in aligned or ():
        t.record_stream(main)

    # Experts on the pooled, normalized hidden state.
    y = moe_fn({"hidden_states": p, "topk_ids": local, "topk_weights": topw,
                "config": {"bs": tokens, "d_hidden": D_EXPERT, "d_expert": D_EXPERT, "n_experts": cfg["n_experts"],
                           "local_start": 0, "local_count": cfg["local_experts"], "top_k": cfg["top_k"],
                           "sharding": "ep8"}}, state["moe"], aligned=aligned)

    # Unpool (this GPU's slice up to 8 tokens, the all-gather the identity), FFN residual, next norm.
    f = _proj(state, y, "unpooler", width)
    stream2 = torch.empty_like(stream1)
    hidden = torch.empty_like(h)
    _residual(f, state["g_post_ffn"], stream1, state["a2"], state["b2"], state["g_next"], stream2, hidden, width, tokens)
    return hidden, stream2, ids
'''


def main():
    parts = [HEADER]
    for prefix, rel in SOURCES:
        src = strip(open(os.path.join(ROOT, rel)).read(), prefix)
        if prefix == "attn":
            src = drop_merged(src)
        parts.append(f"\n\n# {'-' * 93}\n# {prefix}: from {rel}\n\n" + src)
    cu = open(os.path.join(ROOT, "attn", "full_decode.cu")).read()
    assert '"""' not in cu
    parts.append(LAYER.replace("@@FULL_DECODE_CU@@", cu))
    out = "".join(parts)
    dest = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "submission.py")
    open(dest, "w").write(out)
    print("wrote", dest, len(out.splitlines()), "lines")


if __name__ == "__main__":
    main()
