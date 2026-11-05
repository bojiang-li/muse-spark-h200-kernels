# okc: problem=muse_attention_decode
"""Gated attention decode in two Triton launches.

1. _attn_split, one program per (request, KV head, split of the past keys): RMS-normalizes
   the group's queries (RoPE on sliding layers), runs an online softmax over its slice of the
   paged FP8 cache, and writes the partial (acc, max, sum). The last split of each (request,
   KV head) also normalizes, ropes and quantizes the block's new keys and values, stores them
   at the step's cache rows, and attends them from registers (causal inside the block), so no
   program reads a row another one writes.
2. _combine_gate, one program per query row: merges its splits, then the per-head RMSNorm
   times sigmoid(gate), into BF16.

Speculative verify blocks on full-attention layers with five or more requests go to FA3 instead
(see _fa3).

Verify blocks and short contexts keep queries in BF16 (the reference's own precision); decode
steps over long contexts run FA3's FP8 recipe (E4M3 queries, keys, values and P). Cache scales are
per tensor, so k_scale goes into the softmax scale and v_scale into the merged output.
"""

import math
from typing import TypedDict

import torch
import triton
import triton.language as tl


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64]: q, keys, values, gate logits
    positions: torch.Tensor    # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1]
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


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
def _attn_merged(qkv_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, pt_ptr, seq_ptr, loc_ptr, inv_freq_ptr,
                 acc_ptr, ml_ptr, max_pages, qk_factor, score_scale, eps,
                 L: tl.constexpr, G: tl.constexpr, QH: tl.constexpr, QR: tl.constexpr, LP: tl.constexpr,
                 HQ: tl.constexpr, HKV: tl.constexpr, PS: tl.constexpr, WINDOW: tl.constexpr,
                 ROPE: tl.constexpr, NS: tl.constexpr, BLOCK_N: tl.constexpr):
    """As _attn_split, but one program serves all HKV heads of a request (HKV * 64 <= 128), so each
    scattered cache row is read whole (128 bytes) instead of as two 64-byte halves. Query rows
    r = head * QH + g * L + j are zero outside their head's 64 columns, so one MMA against the
    full rows gives every head's scores, and P @ V's columns of the row's own head are its output."""
    b = tl.program_id(0)
    s = tl.program_id(2)
    D: tl.constexpr = 64
    W: tl.constexpr = HKV * D
    W_ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    seq = tl.load(seq_ptr + b)
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    dd = tl.arange(0, W)
    r = tl.arange(0, QR)
    hh = r // QH
    rr = r % QH
    rg = rr // L
    rj = rr % L
    rvalid = (rr < G * L) & (hh < HKV)
    own = rvalid[:, None] & ((dd // D)[None, :] == hh[:, None])
    q_off = (b * L + rj).to(tl.int64) * W_ROW + (hh * G + rg) * D
    q = tl.load(qkv_ptr + q_off[:, None] + (dd % D)[None, :], mask=own, other=0.0).to(tl.float32)
    qpos = seq + rj
    q = (_rms_rope(q, qpos, inv_freq_ptr, eps, QR, ROPE, W) * qk_factor).to(tl.bfloat16)
    sc = score_scale * k_scale

    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, NS), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)

    m = tl.full([QR], NEG, dtype=tl.float32)
    l_sum = tl.zeros([QR], dtype=tl.float32)
    acc = tl.zeros([QR, W], dtype=tl.float32)
    n_off = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * max_pages
    for t0 in range(start, end, BLOCK_N):
        t = t0 + n_off
        tv = t < end
        if PS == 1:
            row = tl.load(pt_row + t, mask=tv, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PS, mask=tv, other=0).to(tl.int64) * PS + t % PS
        kv_off = row * W
        k = tl.load(kc_ptr + kv_off[:, None] + dd[None, :], mask=tv[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(vc_ptr + kv_off[:, None] + dd[None, :], mask=tv[:, None], other=0.0).to(tl.bfloat16)
        sco = tl.dot(q, tl.trans(k)) * sc
        ok = tv[None, :]
        if WINDOW > 0:
            ok = ok & (t[None, :] >= (qpos - WINDOW + 1)[:, None])
        sco = tl.where(ok, sco, float("-inf"))
        m_new = tl.maximum(m, tl.max(sco, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sco - m_new[:, None])
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = m_new

    if s == NS - 1:
        i = tl.arange(0, LP)
        iv = i < L
        tok = (b * L + i).to(tl.int64)
        kn = tl.load(qkv_ptr + tok[:, None] * W_ROW + HQ * D + dd[None, :], mask=iv[:, None], other=0.0).to(tl.float32)
        kn = tl.reshape(kn, (LP, HKV, D))
        kn = kn * tl.rsqrt(tl.sum(kn * kn, axis=2) / 64 + eps)[:, :, None]
        kn = tl.reshape(kn, (LP, W))
        if ROPE:
            ev, od = tl.split(tl.reshape(kn, (LP, W // 2, 2)))
            f = tl.load(inv_freq_ptr + tl.arange(0, W // 2) % 32)
            ang = (seq + i).to(tl.float32)[:, None] * f[None, :]
            c = tl.cos(ang)
            sn = tl.sin(ang)
            kn = tl.reshape(tl.join(ev * c - od * sn, ev * sn + od * c), (LP, W))
        k8 = (kn / k_scale).to(tl.float8e4nv)
        vn = tl.load(qkv_ptr + tok[:, None] * W_ROW + (HQ + HKV) * D + dd[None, :], mask=iv[:, None],
                     other=0.0).to(tl.float32)
        v8 = (vn / v_scale).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + b * L + i, mask=iv, other=0)
        dst = loc * W
        tl.store(kc_ptr + dst[:, None] + dd[None, :], k8, mask=iv[:, None])
        tl.store(vc_ptr + dst[:, None] + dd[None, :], v8, mask=iv[:, None])
        sco = tl.dot(q, tl.trans(k8.to(tl.bfloat16))) * sc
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

    # Each row keeps its own head's 64 columns, stored per (request, head) as _attn_split does.
    mine = tl.sum(tl.reshape(acc, (QR, HKV, D)) * (tl.arange(0, HKV)[None, :] == hh[:, None]).to(tl.float32)[:, :, None],
                  axis=1)
    base = ((b * HKV + hh) * NS + s).to(tl.int64) * QH + rr
    d = tl.arange(0, D)
    tl.store(acc_ptr + base[:, None] * D + d[None, :], mine * v_scale, mask=rvalid[:, None])
    tl.store(ml_ptr + base * 2, m, mask=rvalid)
    tl.store(ml_ptr + base * 2 + 1, l_sum, mask=rvalid)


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
MERGED_LAYERS = "none"  # "none", "full" or "all": which layers use _attn_merged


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


def kernel_fn(data: Inputs, splits=None, block_n=64, fa3=None, merged=None, warps=4, stages=3, fp8=None) -> torch.Tensor:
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
    if merged is None:
        merged = MERGED_LAYERS == "all" or (MERGED_LAYERS == "full" and not window)
    if merged and hkv * d <= 128:
        _attn_merged[(batch, 1, ns)](
            qkv, data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
            data["seq_lens"], data["cache_loc"], inv_freq, acc, ml, max_pages,
            cfg["qk_scale_factor"], cfg["sm_scale"] * LOG2E, RMS_EPS,
            L=length, G=g, QH=qr, QR=triton.next_power_of_2(hkv) * qr, LP=lp, HQ=hq, HKV=hkv, PS=cfg["page_size"],
            WINDOW=window, ROPE=rope, NS=ns, BLOCK_N=block_n, num_warps=8 if hkv * qr > 32 else 4, num_stages=3)
        _combine_gate[(batch, hkv, g * length)](acc, ml, qkv, out, RMS_EPS, L=length, G=g, QR=qr, HQ=hq, HKV=hkv,
                                                NS=ns, NSP=triton.next_power_of_2(ns), num_warps=2)
        return out
    _attn_split[(batch, hkv, ns)](
        qkv, data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
        data["seq_lens"], data["cache_loc"], inv_freq, acc, ml, max_pages,
        cfg["qk_scale_factor"], cfg["sm_scale"] * LOG2E, RMS_EPS,
        L=length, G=g, QR=qr, LP=lp, HQ=hq, HKV=hkv, PS=cfg["page_size"], WINDOW=window, ROPE=rope,
        NS=ns, BLOCK_N=block_n, FP8=bool(fp8), num_warps=warps, num_stages=stages)
    _combine_gate[(batch, hkv, g * length)](acc, ml, qkv, out, RMS_EPS, L=length, G=g, QR=qr, HQ=hq, HKV=hkv,
                                            NS=ns, NSP=triton.next_power_of_2(ns), num_warps=2)
    return out
