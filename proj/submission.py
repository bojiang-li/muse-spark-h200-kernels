# okc: problem=muse_bf16_proj
"""Dense projections: a Triton launch per GEMM where it beats cuBLAS on the H200 (the router,
the unpooler's slice, o and pooler at decode sizes), cuBLAS everywhere else.

At these sizes a projection only streams its weight, so _skinny splits K across programs to
fill the GPU (the weight rows are the MMA's M dimension, the few tokens its N). Each program
stores its FP32 partial and bumps its column tile's counter; the last to arrive sums the
partials, writes the output and resets the counter, so there is no second launch. The router
runs its FP32 weight as a BF16 hi + lo pair with FP32 accumulation, as SGLang does above 8
tokens, in the same launch.
"""

from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]; up to 8 tokens, only rows 0-1023 (this GPU's slice)
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [M, K]
    config: Config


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


def prepare(weights):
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


def kernel_fn(data, state, plan=None):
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
