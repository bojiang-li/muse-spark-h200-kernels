# okc: problem=muse_decode_layer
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


# ---------------------------------------------------------------------------------------------
# proj: from proj/submission.py

N_COUNTERS = 4096


@triton.jit
def _skinny(x_ptr, w_ptr, w2_ptr, out_ptr, part_ptr, cnt_ptr, M, N, K,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
            HILO: tl.constexpr, OUT_F32: tl.constexpr):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    pm = tl.program_id(2)
    n = pn * BN + tl.arange(0, BN)
    nm = n < N
    m = pm * BM + tl.arange(0, BM)
    mm = m < M
    ks = K // SPLIT
    kk = tl.arange(0, BK)
    acc = tl.zeros([BN, BM], dtype=tl.float32)
    w_rows = w_ptr + n[:, None].to(tl.int64) * K
    w2_rows = w2_ptr + n[:, None].to(tl.int64) * K
    x_rows = x_ptr + m[None, :].to(tl.int64) * K
    for k0 in range(pk * ks, (pk + 1) * ks, BK):
        w = tl.load(w_rows + (k0 + kk)[None, :], mask=nm[:, None], other=0.0)
        xt = tl.load(x_rows + (k0 + kk)[:, None], mask=mm[None, :], other=0.0)
        acc = tl.dot(w, xt, acc)
        if HILO:
            w2 = tl.load(w2_rows + (k0 + kk)[None, :], mask=nm[:, None], other=0.0)
            acc = tl.dot(w2, xt, acc)
    out_off = m[None, :].to(tl.int64) * N + n[:, None]
    omask = nm[:, None] & mm[None, :]
    if SPLIT == 1:
        if OUT_F32:
            tl.store(out_ptr + out_off, acc, mask=omask)
        else:
            tl.store(out_ptr + out_off, acc.to(tl.bfloat16), mask=omask)
    else:
        mt = tl.num_programs(2)
        tile = pm * tl.num_programs(0) + pn
        plane = M * N
        tl.store(part_ptr + pk * plane + out_off, acc, mask=omask)
        done = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if done == SPLIT - 1:
            tot = tl.zeros([BN, BM], dtype=tl.float32)
            for s in range(SPLIT):
                tot += tl.load(part_ptr + s * plane + out_off, mask=omask, other=0.0, cache_modifier=".cg")
            if OUT_F32:
                tl.store(out_ptr + out_off, tot, mask=omask)
            else:
                tl.store(out_ptr + out_off, tot.to(tl.bfloat16), mask=omask)
            tl.store(cnt_ptr + tile, 0)


def proj_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["counters"] = torch.zeros(N_COUNTERS, dtype=torch.int32, device=router.device)
    return state


# (BN, BK, SPLIT, num_warps, num_stages) per layer and largest m, from timing every plan
# against cuBLAS on the H200; layers and sizes not listed run on cuBLAS, as SGLang does.
PLANS = {
    "router": ((16, (32, 128, 32, 4, 4)), (32, (32, 128, 8, 4, 4))),
    "unpooler": ((8, (64, 128, 8, 8, 3)),),
    "o": ((32, (64, 128, 1, 4, 4)),),
    "pooler": ((32, (64, 128, 2, 4, 4)),),
}


def _plan(layer, m):
    for most, plan in PLANS.get(layer, ()):
        if m <= most:
            return plan
    return None


def proj_fn(data, state, plan=None):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    m, k = x.shape
    n = cfg["n"]
    router = layer == "router"
    plan = plan or _plan(layer, m)
    if plan is None:
        if not router:
            return torch.mm(x, state[layer][:n].t())
        if m <= 8:
            return F.linear(x.float(), state["router"])
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    w = state["router_hi"] if router else state[layer]
    w2 = state["router_lo"] if router else w
    bn, bk, split, nw, ns = plan
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
    part = torch.empty((split, m, n), dtype=torch.float32, device=x.device) if split > 1 else out
    grid = (triton.cdiv(n, bn), split, triton.cdiv(m, bm))
    _skinny[grid](x, w, w2, out, part, state["counters"], m, n, k, BM=bm, BN=bn, BK=bk, SPLIT=split,
                  HILO=router, OUT_F32=router, num_warps=nw, num_stages=ns)
    return out


# ---------------------------------------------------------------------------------------------
# attn: from attn/submission.py

RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
NEG = tl.constexpr(-1.0e30)
_INV_FREQ = {}


@triton.jit
def _rms_rope(x, pos, inv_freq_ptr, eps, ROWS: tl.constexpr, ROPE: tl.constexpr, W: tl.constexpr = 64):
    """x float32 [ROWS, W], W = 64 * heads, each row nonzero in one 64-wide head (or W = 64):
    RMS-normalized over its head, interleaved RoPE at pos [ROWS] if ROPE."""
    x = x * tl.rsqrt(tl.sum(x * x, axis=1) / 64 + eps)[:, None]
    if ROPE:
        ev, od = tl.split(tl.reshape(x, (ROWS, W // 2, 2)))
        f = tl.load(inv_freq_ptr + tl.arange(0, W // 2) % 32)
        ang = pos.to(tl.float32)[:, None] * f[None, :]
        c = tl.cos(ang)
        s = tl.sin(ang)
        x = tl.reshape(tl.join(ev * c - od * s, ev * s + od * c), (ROWS, W))
    return x


@triton.jit
def _attn_split(qkv_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, pt_ptr, seq_ptr, loc_ptr, inv_freq_ptr,
                acc_ptr, ml_ptr, max_pages, qk_factor, score_scale, eps,
                L: tl.constexpr, G: tl.constexpr, QR: tl.constexpr, LP: tl.constexpr,
                HQ: tl.constexpr, HKV: tl.constexpr, PS: tl.constexpr, WINDOW: tl.constexpr,
                ROPE: tl.constexpr, NS: tl.constexpr, BLOCK_N: tl.constexpr, FP8: tl.constexpr = False,
                SELF_ONLY: tl.constexpr = False):
    """SELF_ONLY: only the block's own keys, as split NS - 1 (the cached keys' splits come from elsewhere)."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2) + (NS - 1 if SELF_ONLY else 0)
    D: tl.constexpr = 64
    W_ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    seq = tl.load(seq_ptr + b)
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    d = tl.arange(0, D)

    # Query rows r = g * L + j: head h * G + g, block token j at position seq + j.
    r = tl.arange(0, QR)
    rg = r // L
    rj = r % L
    rvalid = r < G * L
    q_off = (b * L + rj).to(tl.int64) * W_ROW + (h * G + rg) * D
    q = tl.load(qkv_ptr + q_off[:, None] + d[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    qpos = seq + rj
    if FP8:
        # As FA3: the normalized query rounded to E4M3, qk_factor folded into the softmax scale, and
        # the cache's E4M3 keys and values used as they are (P is stored in E4M3 at scale 2^8).
        q = _rms_rope(q, qpos, inv_freq_ptr, eps, QR, ROPE).to(tl.float8e4nv)
        sc = score_scale * k_scale * qk_factor
    else:
        q = (_rms_rope(q, qpos, inv_freq_ptr, eps, QR, ROPE) * qk_factor).to(tl.bfloat16)
        sc = score_scale * k_scale  # sm_scale * log2(e) * k_scale

    # This split's slice of the cached keys [lo, seq).
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, NS), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    if SELF_ONLY:
        end = start

    m = tl.full([QR], NEG, dtype=tl.float32)
    l_sum = tl.zeros([QR], dtype=tl.float32)
    acc = tl.zeros([QR, D], dtype=tl.float32)
    n_off = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * max_pages
    for t0 in range(start, end, BLOCK_N):
        t = t0 + n_off
        tv = t < end
        if PS == 1:
            row = tl.load(pt_row + t, mask=tv, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PS, mask=tv, other=0).to(tl.int64) * PS + t % PS
        kv_off = (row * HKV + h) * D
        k = tl.load(kc_ptr + kv_off[:, None] + d[None, :], mask=tv[:, None], other=0.0)
        v = tl.load(vc_ptr + kv_off[:, None] + d[None, :], mask=tv[:, None], other=0.0)
        if not FP8:
            k = k.to(tl.bfloat16)
            v = v.to(tl.bfloat16)
        sco = tl.dot(q, tl.trans(k)) * sc
        ok = tv[None, :]
        if WINDOW > 0:
            ok = ok & (t[None, :] >= (qpos - WINDOW + 1)[:, None])
        sco = tl.where(ok, sco, float("-inf"))
        m_new = tl.maximum(m, tl.max(sco, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sco - m_new[:, None])
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        if FP8:
            acc = acc * alpha[:, None] + tl.dot((p * 256.0).to(tl.float8e4nv), v) * (1.0 / 256.0)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = m_new

    if s == NS - 1:
        # The block's own keys and values: normalize, RoPE, quantize, store, and attend.
        i = tl.arange(0, LP)
        iv = i < L
        tok = (b * L + i).to(tl.int64)
        kn = tl.load(qkv_ptr + tok[:, None] * W_ROW + (HQ + h) * D + d[None, :], mask=iv[:, None],
                     other=0.0).to(tl.float32)
        kn = _rms_rope(kn, seq + i, inv_freq_ptr, eps, LP, ROPE)
        k8 = (kn / k_scale).to(tl.float8e4nv)
        vn = tl.load(qkv_ptr + tok[:, None] * W_ROW + (HQ + HKV + h) * D + d[None, :], mask=iv[:, None],
                     other=0.0).to(tl.float32)
        v8 = (vn / v_scale).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + b * L + i, mask=iv, other=0)
        dst = (loc * HKV + h) * D
        tl.store(kc_ptr + dst[:, None] + d[None, :], k8, mask=iv[:, None])
        tl.store(vc_ptr + dst[:, None] + d[None, :], v8, mask=iv[:, None])
        # The block's own keys are a K = 16 tile, under FP8 MMA's minimum: BF16 (exact for E4M3).
        sco = tl.dot(q.to(tl.bfloat16), tl.trans(k8.to(tl.bfloat16))) * sc
        ok = iv[None, :] & (i[None, :] <= rj[:, None])
        if WINDOW > 0:
            ok = ok & ((seq + i)[None, :] >= (qpos - WINDOW + 1)[:, None])
        sco = tl.where(ok, sco, float("-inf"))
        m_new = tl.maximum(m, tl.max(sco, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sco - m_new[:, None])
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v8.to(tl.bfloat16))
        m = m_new

    base = ((b * HKV + h) * NS + s).to(tl.int64) * QR
    tl.store(acc_ptr + (base + r)[:, None] * D + d[None, :], acc * v_scale)
    tl.store(ml_ptr + (base + r) * 2, m)
    tl.store(ml_ptr + (base + r) * 2 + 1, l_sum)


@triton.jit
def _combine_gate(acc_ptr, ml_ptr, qkv_ptr, out_ptr, eps,
                  L: tl.constexpr, G: tl.constexpr, QR: tl.constexpr, HQ: tl.constexpr,
                  HKV: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr):
    """One query row (request, KV head, row r = g * L + j): merges its NS split partials at once,
    then the per-head RMSNorm times sigmoid(gate), into BF16."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.program_id(2)
    D: tl.constexpr = 64
    W_ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    sp = tl.arange(0, NSP)
    d = tl.arange(0, D)
    sv = sp < NS
    base = ((b * HKV + h) * NS + sp).to(tl.int64) * QR + r
    ms = tl.load(ml_ptr + base * 2, mask=sv, other=NEG)
    ls = tl.load(ml_ptr + base * 2 + 1, mask=sv, other=0.0)
    a = tl.load(acc_ptr + base[:, None] * D + d[None, :], mask=sv[:, None], other=0.0)
    w = tl.exp2(ms - tl.max(ms, axis=0))
    o = tl.sum(a * w[:, None], axis=0) / tl.sum(ls * w, axis=0)
    o = o * tl.rsqrt(tl.sum(o * o, axis=0) / 64 + eps)
    tok = (b * L + r % L).to(tl.int64)
    col = (h * G + r // L) * D
    gate = tl.load(qkv_ptr + tok * W_ROW + (HQ + 2 * HKV) * D + col + d).to(tl.float32)
    tl.store(out_ptr + tok * (HQ * D) + col + d, (o * tl.sigmoid(gate)).to(tl.bfloat16))


@triton.jit
def _prologue(qkv_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, loc_ptr, q8_ptr, eps,
              HQ: tl.constexpr, HKV: tl.constexpr):
    """For FA3 on full layers: one token's per-head RMSNorm of q (to E4M3) and of k, and the
    token's keys and values quantized into its cache row."""
    t = tl.program_id(0).to(tl.int64)
    D: tl.constexpr = 64
    W_ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    d = tl.arange(0, D)
    hq = tl.arange(0, HQ)
    q = tl.load(qkv_ptr + t * W_ROW + hq[:, None] * D + d[None, :]).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1) / 64 + eps)[:, None]
    tl.store(q8_ptr + t * HQ * D + hq[:, None] * D + d[None, :], q.to(tl.float8e4nv))
    hk = tl.arange(0, HKV)
    k = tl.load(qkv_ptr + t * W_ROW + (HQ + hk)[:, None] * D + d[None, :]).to(tl.float32)
    k = k * tl.rsqrt(tl.sum(k * k, axis=1) / 64 + eps)[:, None]
    v = tl.load(qkv_ptr + t * W_ROW + (HQ + HKV + hk)[:, None] * D + d[None, :]).to(tl.float32)
    loc = tl.load(loc_ptr + t)
    dst = (loc * HKV + hk)[:, None] * D + d[None, :]
    tl.store(kc_ptr + dst, (k / tl.load(ks_ptr)).to(tl.float8e4nv))
    tl.store(vc_ptr + dst, (v / tl.load(vs_ptr)).to(tl.float8e4nv))


@triton.jit
def _norm_gate(o_ptr, qkv_ptr, out_ptr, eps, HQ: tl.constexpr, HKV: tl.constexpr):
    """One token: per-head RMSNorm of the attention output times sigmoid(gate), into BF16."""
    t = tl.program_id(0).to(tl.int64)
    D: tl.constexpr = 64
    W_ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    hq = tl.arange(0, HQ)
    d = tl.arange(0, D)
    off = hq[:, None] * D + d[None, :]
    o = tl.load(o_ptr + t * HQ * D + off).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)[:, None]
    gate = tl.load(qkv_ptr + t * W_ROW + (HQ + 2 * HKV) * D + off).to(tl.float32)
    tl.store(out_ptr + t * HQ * D + off, (o * tl.sigmoid(gate)).to(tl.bfloat16))


def _inv_freq(theta, device):
    key = (float(theta), str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _INV_FREQ[key]


def _splits(batch, hkv, keys):
    """Splits of the past keys per (request, KV head): enough programs to fill the GPU."""
    want = max(1, (2 * 132) // (batch * hkv))
    return max(1, min(want, 64, triton.cdiv(keys, 256)))


def _fa3(data, cfg):
    """Full layers with a batch: FA3 itself (bandwidth-bound on the scattered rows, as any
    kernel here is), with one Triton launch before it and one after instead of SGLang's four."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"]
    q8 = torch.empty((tokens, hq, d), dtype=torch.float8_e4m3fn, device=qkv.device)
    _prologue[(tokens,)](qkv, data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                         data["cache_loc"], q8, RMS_EPS, HQ=hq, HKV=hkv, num_warps=4)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    o = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True, window_size=(-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(o, tuple):
        o = o[0]
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _norm_gate[(tokens,)](o, qkv, out, RMS_EPS, HQ=hq, HKV=hkv, num_warps=4)
    return out


# Full-layer decode steps (page size 1) of FULL_MIN_BATCH requests or more run on FULL_DECODE (a CUDA
# kernel the decode layer builds in its prepare; None here), the cached keys of each request in
# FULL_SPLITS[0] splits up to FULL_SPLITS_BATCH requests and FULL_SPLITS[1] above, from timing on the H200.
FULL_DECODE = None
FULL_MIN_BATCH = 16
FULL_SPLITS = (32, 64)
FULL_SPLITS_BATCH = 16
FULL_STAGES = 2
FA3_MIN_BATCH = 5  # verify blocks on full layers with this many requests run on FA3
FP8_MIN_KEYS = 32768  # page-table capacity from which full-layer decode steps run in FP8


_SELF_STREAM = {}


def _self_stream(device):
    key = str(device)
    if key not in _SELF_STREAM:
        _SELF_STREAM[key] = torch.cuda.Stream(device=device)
    return _SELF_STREAM[key]


def _full_cuda(data, cfg):
    """Full-layer decode steps on FULL_DECODE (the cached keys) plus the step's own key as one more split
    (_attn_split, SELF_ONLY) on a side stream alongside, merged by _combine_gate."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    dev = qkv.device
    g = hq // hkv
    qr = max(16, triton.next_power_of_2(g * length))
    lp = max(16, triton.next_power_of_2(length))
    ns = FULL_SPLITS[0] if batch <= FULL_SPLITS_BATCH else FULL_SPLITS[1]
    acc = torch.empty((batch, hkv, ns + 1, qr, d), dtype=torch.float32, device=dev)
    ml = torch.empty((batch, hkv, ns + 1, qr, 2), dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    main = torch.cuda.current_stream()
    side = _self_stream(dev)
    side.wait_stream(main)
    FULL_DECODE(qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
                data["v_scale"], cfg["sm_scale"] * LOG2E, cfg["qk_scale_factor"], RMS_EPS, ns, acc, ml,
                FULL_STAGES)
    with torch.cuda.stream(side):
        _attn_split[(batch, hkv, 1)](
            qkv, data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
            data["seq_lens"], data["cache_loc"], _inv_freq(1.0, dev), acc, ml, data["page_table"].shape[1],
            cfg["qk_scale_factor"], cfg["sm_scale"] * LOG2E, RMS_EPS,
            L=length, G=g, QR=qr, LP=lp, HQ=hq, HKV=hkv, PS=1, WINDOW=0, ROPE=False,
            NS=ns + 1, BLOCK_N=64, FP8=False, SELF_ONLY=True, num_warps=4, num_stages=1)
    main.wait_stream(side)
    _combine_gate[(batch, hkv, g * length)](acc, ml, qkv, out, RMS_EPS, L=length, G=g, QR=qr, HQ=hq, HKV=hkv,
                                            NS=ns + 1, NSP=triton.next_power_of_2(ns + 1), num_warps=2)
    return out


def attn_fn(data: Inputs, splits=None, block_n=64, fa3=None, warps=4, stages=3, fp8=None) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    if (FULL_DECODE is not None and not window and splits is None and fa3 is None and length == 1
            and hkv == 2 and hq == 16 and cfg["page_size"] == 1 and not cfg["rope_theta"]
            and batch >= FULL_MIN_BATCH):
        return _full_cuda(data, cfg)
    if fa3 is None:
        fa3 = not window and batch >= FA3_MIN_BATCH and length > 1
    if fa3:
        return _fa3(data, cfg)
    qkv = data["qkv"]
    dev = qkv.device
    g = hq // hkv
    qr = max(16, triton.next_power_of_2(g * length))
    lp = max(16, triton.next_power_of_2(length))
    # Keys per request, from the page table's capacity (a shape, not a value).
    max_pages = data["page_table"].shape[1]
    cap = max_pages * cfg["page_size"]
    ns = splits or _splits(batch, hkv, min(cap, window) if window else cap)
    if window and splits is None:
        # Sliding layers, from timing each on the H200: more splits than the GPU-filling rule, and
        # longer key blocks with more warps when there are only a few requests.
        ns = 32 if batch <= 2 else (16 if batch * hkv <= 32 else 8)
        if batch <= 4:
            block_n, warps = 128, 8
        if length == 1:
            # Decode steps over long contexts in FP8 (as full layers), with more splits for one request.
            fp8 = cap >= FP8_MIN_KEYS if fp8 is None else fp8
            if fp8 and batch <= 2:
                ns = 64
    elif splits is None:
        # Full layers (FA3 takes verify blocks with five or more requests), from timing on the H200:
        # decode steps in FP8 as FA3 does, many splits for a few requests and 64 for a batch;
        # verify blocks in BF16.
        if length == 1:
            # FP8 only over long contexts, where its error averages out across many keys.
            fp8 = cap >= FP8_MIN_KEYS if fp8 is None else fp8
            ns = 64 if batch >= FA3_MIN_BATCH else (256 if batch == 1 else 128)
        else:
            ns = 128
            block_n = 128
    rope = bool(cfg["rope_theta"])
    inv_freq = _inv_freq(cfg["rope_theta"] or 1.0, dev)

    acc = torch.empty((batch, hkv, ns, qr, d), dtype=torch.float32, device=dev)
    ml = torch.empty((batch, hkv, ns, qr, 2), dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    _attn_split[(batch, hkv, ns)](
        qkv, data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
        data["seq_lens"], data["cache_loc"], inv_freq, acc, ml, max_pages,
        cfg["qk_scale_factor"], cfg["sm_scale"] * LOG2E, RMS_EPS,
        L=length, G=g, QR=qr, LP=lp, HQ=hq, HKV=hkv, PS=cfg["page_size"], WINDOW=window, ROPE=rope,
        NS=ns, BLOCK_N=block_n, FP8=bool(fp8), num_warps=warps, num_stages=stages)
    _combine_gate[(batch, hkv, g * length)](acc, ml, qkv, out, RMS_EPS, L=length, G=g, QR=qr, HQ=hq, HKV=hkv,
                                            NS=ns, NSP=triton.next_power_of_2(ns), num_warps=2)
    return out


# ---------------------------------------------------------------------------------------------
# moe: from moe/submission.py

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


def moe_prepare(weights: Weights):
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


def moe_fn(data: Inputs, state, opts=None, aligned=None) -> torch.Tensor:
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
FULL_DECODE_CU = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Full-layer decode attention over a scattered FP8 paged cache (page size 1; two KV heads of 64, eight
// query heads each; one query token per request), as split-KV partials in _attn_split's layout for
// _combine_gate: acc [B, 2, NS_total, 16, 64] (times v_scale) and ml [B, 2, NS_total, 16, 2], rows 0-7.
//
// One CTA per (split, request) serves both KV heads. cp.async gathers each key's whole 128-byte K row and
// V row (random 128-byte reads run ~1.6x the rate of 64-byte ones on the H200) into an S-stage ring of
// 64-key blocks, the page-table entries loading a stage ahead. Each of the four warps scores 16 keys of
// a block on mma.sync m16n8k16 (FP16 from the E4M3 cache, exact; the RMS-normalized query in FP16) and
// keeps its own online softmax; the warps merge through shared memory at the end. Rows are swizzled in
// shared memory (16-byte chunks XOR the key's low bits) against bank conflicts.

namespace fd {
constexpr int D = 64, HKV = 2, G = 8, ROW = HKV * D;  // a key's row in each cache: 128 bytes
constexpr int BN = 64;                                // keys per block
constexpr int WARPS = 4, THREADS = WARPS * 32;
constexpr int QR = 16;                                // partial rows per (request, head)
constexpr int BLOCK_BYTES = BN * 2 * ROW;             // K and V rows of a block
constexpr float NEG = -1.0e30f;

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  const int n = valid ? 16 : 0;  // zero-fill keys past the split's end
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ uint32_t f16x2_e4m3x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// Shared-memory column of byte `col` in key k's 128-byte row: its 16-byte chunk XOR (k mod 8), so the
// lanes reading one column of eight keys hit eight different banks.
__device__ __forceinline__ int swz(int k, int col) { return col ^ ((k & 7) << 4); }

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  // A rows 8-15 are zero (only eight query heads per KV head): a1 = a3 = 0.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
}  // namespace fd

template <int S>
__global__ void __launch_bounds__(fd::THREADS, 4) full_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv, int w_row, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, int max_pages, const int* __restrict__ seq_lens, const float* __restrict__ ks,
    const float* __restrict__ vs, float score_scale, float qk_factor, float eps, int ns, int ns_total,
    float* __restrict__ acc_out, float* __restrict__ ml_out) {
  using namespace fd;
  extern __shared__ __align__(16) uint8_t smem[];  // [S][BN][K row | V row]
  const int split = blockIdx.x, b = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, c = lane & 3;
  const int seq = seq_lens[b];
  const int chunk = ((seq + ns - 1) / ns + BN - 1) / BN * BN;
  const int start = split * chunk;
  const int end = min(start + chunk, seq);
  const int nblk = end > start ? (end - start + BN - 1) / BN : 0;
  const float sc = score_scale * ks[0] * qk_factor;  // scores in log2 units

  // Query A fragments per head and k-step: row g is query head h * 8 + g, columns 16 kk + {2c, 2c+1}
  // (a0) and 16 kk + {2c+8, 2c+9} (a2); the four lanes of a row hold all 64 dims for the RMS norm.
  uint32_t qa[HKV][4][2];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    const __nv_bfloat16* qrow = qkv + (size_t)b * w_row + (h * G + g) * D;
    float v[4][4];
    float ss = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[kk][j] = __bfloat162float(qrow[16 * kk + 2 * c + (j & 1) + (j >> 1) * 8]);
        ss += v[kk][j] * v[kk][j];
      }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float r = rsqrtf(ss / 64.f + eps);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      qa[h][kk][0] = f16x2(v[kk][0] * r, v[kk][1] * r);
      qa[h][kk][1] = f16x2(v[kk][2] * r, v[kk][3] * r);
    }
  }

  // Eight consecutive threads copy one 128-byte row (16 bytes each), so each warp-wide copy covers
  // four whole rows: thread t copies keys t / 8 + 16 j (j = 0..3), K row then V row.
  constexpr int KPT = BN / (THREADS / 8);  // keys per thread: 4
  const int key_lo = threadIdx.x >> 3, part = (threadIdx.x & 7) * 16;
  const int* pt_row = pt + (size_t)b * max_pages;
  auto pages_of = [&](int blk, int (&pg)[KPT]) {
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
      const int key = start + blk * BN + key_lo + 16 * j;
      pg[j] = (blk < nblk && key < end) ? pt_row[key] : -1;
    }
  };
  auto issue = [&](int blk, const int (&pg)[KPT]) {
    uint8_t* base = smem + (blk % S) * BLOCK_BYTES + part;  // swz() moves it within the row
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
      const size_t off = (size_t)(pg[j] < 0 ? 0 : pg[j]) * ROW + part;
      const int key = key_lo + 16 * j;
      uint8_t* dst = base + key * 2 * ROW + (swz(key, part) - part);
      cp16(dst, kc + off, pg[j] >= 0);
      cp16(dst + ROW, vc + off, pg[j] >= 0);
    }
  };
  int pg[KPT];
#pragma unroll
  for (int blk = 0; blk < S - 1; ++blk) {
    pages_of(blk, pg);
    if (blk < nblk) issue(blk, pg);
    cp_commit();
  }
  int page_next[KPT];
  pages_of(S - 1, page_next);

  float m[HKV], l[HKV], acc[HKV][8][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    m[h] = NEG;
    l[h] = 0.f;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) acc[h][nd][0] = acc[h][nd][1] = acc[h][nd][2] = acc[h][nd][3] = 0.f;
  }

  for (int i = 0; i < nblk; ++i) {
    if (i + S - 1 < nblk) issue(i + S - 1, page_next);
    cp_commit();
    pages_of(i + S, page_next);
    cp_wait<S - 1>();
    __syncthreads();
    const uint8_t* blk = smem + (i % S) * BLOCK_BYTES + warp * 16 * 2 * ROW;  // this warp's 16 keys
    const int key0 = start + i * BN + warp * 16;
#pragma unroll
    for (int h = 0; h < HKV; ++h) {
      float s[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        const int kkey = warp * 16 + 8 * nt + g;  // the block's key this lane reads
        const uint8_t* kr = blk + (8 * nt + g) * 2 * ROW;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int col = h * D + 16 * kk + 2 * c;
          const uint32_t b0 = f16x2_e4m3x2(*reinterpret_cast<const uint16_t*>(kr + swz(kkey, col)));
          const uint32_t b1 = f16x2_e4m3x2(*reinterpret_cast<const uint16_t*>(kr + swz(kkey, col + 8)));
          mma(s[nt], qa[h][kk][0], qa[h][kk][1], b0, b1);
        }
      }
      // s[nt][0..1]: row g, keys key0 + 8 nt + 2c (+1).
      float x[4];
      float mx = NEG;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = key0 + 8 * (j >> 1) + 2 * c + (j & 1);
        x[j] = key < end ? s[j >> 1][j & 1] * sc : -INFINITY;
        mx = fmaxf(mx, x[j]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float m_new = fmaxf(m[h], mx);
      const float alpha = exp2f(m[h] - m_new);
      float p[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) p[j] = exp2f(x[j] - m_new);
      l[h] = l[h] * alpha + (p[0] + p[1] + p[2] + p[3]);
      m[h] = m_new;
      // P as the A fragment of P @ V: keys 2c, 2c+1 (a0) and 8 + 2c, 9 + 2c (a2) of the 16.
      const uint32_t pa0 = f16x2(p[0], p[1]);
      const uint32_t pa2 = f16x2(p[2], p[3]);
      const uint8_t* vr = blk + ROW;
      const int vkey = warp * 16 + 2 * c;  // the block's keys this lane reads: vkey, +1, +8, +9
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        acc[h][nd][0] *= alpha;
        acc[h][nd][1] *= alpha;
        const int col = h * D + 8 * nd + g;
        const uint16_t v01 = vr[(2 * c) * 2 * ROW + swz(vkey, col)] |
                             (uint16_t)(vr[(2 * c + 1) * 2 * ROW + swz(vkey + 1, col)] << 8);
        const uint16_t v89 = vr[(2 * c + 8) * 2 * ROW + swz(vkey + 8, col)] |
                             (uint16_t)(vr[(2 * c + 9) * 2 * ROW + swz(vkey + 9, col)] << 8);
        mma(acc[h][nd], pa0, pa2, f16x2_e4m3x2(v01), f16x2_e4m3x2(v89));
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  __syncthreads();

  // Merge the warps: each lane holds row g's partial sums over dims 8 nd + 2c (+1).
  float* red = reinterpret_cast<float*>(smem);  // [WARPS][HKV][G][2 + D]
  constexpr int RS = 2 + D;
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    float lt = l[h];
    lt += __shfl_xor_sync(0xffffffffu, lt, 1);
    lt += __shfl_xor_sync(0xffffffffu, lt, 2);
    float* rr = red + ((warp * HKV + h) * G + g) * RS;
    if (c == 0) {
      rr[0] = m[h];
      rr[1] = lt;
    }
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      rr[2 + 8 * nd + 2 * c] = acc[h][nd][0];
      rr[2 + 8 * nd + 2 * c + 1] = acc[h][nd][1];
    }
  }
  __syncthreads();
  const float v_scale = vs[0];
  for (int idx = threadIdx.x; idx < HKV * G * D; idx += THREADS) {
    const int h = idx / (G * D), row = (idx / D) % G, dim = idx % D;
    float mm = NEG;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) mm = fmaxf(mm, red[((w * HKV + h) * G + row) * RS]);
    float ll = 0.f, aa = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      const float* rr = red + ((w * HKV + h) * G + row) * RS;
      const float sw = exp2f(rr[0] - mm);
      ll += rr[1] * sw;
      aa += rr[2 + dim] * sw;
    }
    const size_t base = ((size_t)(b * HKV + h) * ns_total + split) * QR + row;
    acc_out[base * D + dim] = aa * v_scale;
    if (dim == 0) {
      ml_out[base * 2] = mm;
      ml_out[base * 2 + 1] = ll;
    }
  }
}

void full_decode(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq_lens, at::Tensor ks,
                 at::Tensor vs, double score_scale, double qk_factor, double eps, int64_t ns, at::Tensor acc,
                 at::Tensor ml, int64_t stages) {
  const int batch = seq_lens.size(0);
  const int ns_total = acc.size(2);
  const int w_row = qkv.size(-1);
  TORCH_CHECK(qkv.dim() == 2 || qkv.size(1) == 1, "full_decode: one query token per request");
  dim3 grid(ns, batch);
#define FD(S_)                                                                                               \
  if (stages == S_) {                                                                                        \
    const int smem = S_ * fd::BLOCK_BYTES;                                                                   \
    auto kern = full_decode_kernel<S_>;                                                                      \
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, \
                "full_decode: shared memory");                                                               \
    kern<<<grid, fd::THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(                                     \
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), w_row,                                       \
        reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),    \
        pt.data_ptr<int>(), (int)pt.size(1), seq_lens.data_ptr<int>(), ks.data_ptr<float>(),                 \
        vs.data_ptr<float>(), (float)score_scale, (float)qk_factor, (float)eps, (int)ns, ns_total,           \
        acc.data_ptr<float>(), ml.data_ptr<float>());                                                        \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                          \
    return;                                                                                                  \
  }
  FD(2) FD(3) FD(4) FD(6)
#undef FD
  TORCH_CHECK(false, "full_decode: unsupported stages");
}
"""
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
