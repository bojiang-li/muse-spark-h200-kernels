# okc: problem=muse_moe_w4a16
"""Routed experts: a TMA-fed tensor-core W4A16 kernel for 9 to 32 tokens, SGLang's Marlin GEMMs
otherwise, with the glue around both fused.

TMA path: one Triton program lists each local expert's (token, slot) pairs; per GEMM, a producer
warp streams each K stage (the CTA's row blocks of repacked NVFP4 weights, their block scales and
the tokens' activation slices) into shared memory with 1D bulk copies, and consumer warps decode
E2M1 codes in registers (shifts and one multiply by the block scale, exact in BF16) straight into
mma.sync m16n8k16 A fragments. SGLang's SiLU-and-mul sits between the two GEMMs.

Marlin path:

SGLang's path spends about as long in small kernels (expert-id mapping, moe_align_block_size,
casts, the post-expert norm) as the GEMMs need at decode sizes. Here one Triton launch (a
program per local expert) builds Marlin's block layout (pairs sorted by local expert, each expert padded to the block
size, the block's expert id, the padded total) straight from the global expert ids, and one
Triton launch does the post-expert RMSNorm and the router-weighted sum per token. The two
Marlin GEMMs and the SiLU-and-mul between them are SGLang's own kernels, unchanged.
"""

import types
from typing import TypedDict

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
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
def _route(ids_ptr, lists_ptr, counts_ptr, active_ptr, nact_ptr, local_ptr, R, local_start, CAP,
           E: tl.constexpr, EB: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr):
    eo = tl.arange(0, EB)
    carry = tl.zeros([EB], dtype=tl.int32)
    for c in tl.static_range(NCH):
        p = c * CH + tl.arange(0, CH)
        valid = p < R
        e = tl.load(ids_ptr + p, mask=valid, other=-1) - local_start
        loc = valid & (e >= 0) & (e < E)
        onehot = ((e[:, None] == eo[None, :]) & loc[:, None]).to(tl.int32)
        rank = tl.cumsum(onehot, axis=0) - 1 + carry[None, :]
        pos = tl.sum(onehot * rank, axis=1)
        tl.store(lists_ptr + e * CAP + pos, p, mask=loc)
        carry += tl.sum(onehot, axis=0)
        tl.store(local_ptr + p, tl.where(loc, e, -1), mask=valid)
    tl.store(counts_ptr + eo, carry, mask=eo < E)
    act = (carry > 0) & (eo < E)
    arank = tl.cumsum(act.to(tl.int32), axis=0) - 1
    tl.store(active_ptr + arank, eo, mask=act)
    tl.store(nact_ptr, tl.sum(act.to(tl.int32), axis=0))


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


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// NVFP4 weights x BF16 tokens on mma.sync m16n8k16, one warp per 16 weight rows.
//
// prepare() repacks each expert so that lane (g = lane / 4, c = lane % 4) of the warp that owns
// rows [16 rb, 16 rb + 16) reads, for 64-wide K chunk kc, one 16-byte word: four 32-bit words,
// one per MMA k-step s, each holding the eight E2M1 codes of that lane's A fragment. The K
// order inside a chunk is permuted (physical k = 16 c + 4 s + j) so the lane's B fragment for
// all four steps is 16 contiguous BF16 of the token's row, and its two block scales (rows g
// and g + 8, block 4 kc + c) are the same for all four steps.

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// Eight codes -> A fragment {a0a1, a2a3, a4a5, a6a7}, times the rows' scales (BF16 pairs worth
// sf * 2^112). Each shifted copy has codes at bits 15:12 and 31:28; moving bits 14:12 down by 6
// gives the BF16 pattern of e2m1 * 2^-126 (0.5 lands on a subnormal the multiply keeps).
__device__ __forceinline__ void dequant(uint32_t q, uint32_t s_lo, uint32_t s_hi, uint32_t (&a)[4]) {
  uint32_t t0, t1, t2, t3;
  asm("{\n"
      ".reg .b32 q1, q2, q3, u;\n"
      "shl.b32 q1, %4, 4;\n"
      "shl.b32 q2, %4, 8;\n"
      "shl.b32 q3, %4, 12;\n"
      "and.b32 u, %4, 0x70007000;\n shr.b32 u, u, 6;\n lop3.b32 %0, %4, u, 0x80008000, 0xEC;\n"
      "and.b32 u, q1, 0x70007000;\n shr.b32 u, u, 6;\n lop3.b32 %1, q1, u, 0x80008000, 0xEC;\n"
      "and.b32 u, q2, 0x70007000;\n shr.b32 u, u, 6;\n lop3.b32 %2, q2, u, 0x80008000, 0xEC;\n"
      "and.b32 u, q3, 0x70007000;\n shr.b32 u, u, 6;\n lop3.b32 %3, q3, u, 0x80008000, 0xEC;\n"
      "}\n"
      : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
      : "r"(q));
  a[0] = bmul2(t0, s_lo);
  a[1] = bmul2(t1, s_hi);
  a[2] = bmul2(t2, s_lo);
  a[3] = bmul2(t3, s_hi);
}

// Two E4M3 scales (low byte row g, high byte row g + 8) -> BF16 pairs (s, s) worth sf * 2^112.
__device__ __forceinline__ void scales(uint16_t sf2, uint32_t& s_lo, uint32_t& s_hi) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(sf2));
  __half2 h = *reinterpret_cast<__half2*>(&h2);
  float lo = __low2float(h) * 0x1p112f;
  float hi = __high2float(h) * 0x1p112f;
  __nv_bfloat162 blo = __floats2bfloat162_rn(lo, lo);
  __nv_bfloat162 bhi = __floats2bfloat162_rn(hi, hi);
  s_lo = *reinterpret_cast<uint32_t*>(&blo);
  s_hi = *reinterpret_cast<uint32_t*>(&bhi);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}


// TMA variant: one producer warp streams each stage (G chunks of K for the CTA's R row blocks,
// their block scales, and the tokens' B slices) into shared memory with 1D bulk copies and an
// mbarrier per stage; R consumer warps (one per 16-row block) decode and run the MMAs from shared
// memory and release the stage through a second mbarrier. Weights are repacked so that each
// stage of a row group is one contiguous range:
//   wt [expert][rgroup][kc / G][R][G][32 lanes][16 B], st [expert][rgroup][kc / G][R][G][32 lanes][2 B].
// The output is BF16 at out[pair, row] (no activation: the gate | up GEMM writes both halves and
// a separate SiLU-and-mul feeds the down GEMM). B rows are tokens (pair / 8) or pairs (by_pair).

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}

template <int R, int G, int S, int NT>
__global__ void __launch_bounds__((R + 1) * 32) moe_tma_kernel(
    const __nv_bfloat16* __restrict__ xin, int by_pair, const uint4* __restrict__ wt, const uint16_t* __restrict__ st,
    const float* __restrict__ gs, const int* __restrict__ lists, const int* __restrict__ counts,
    const int* __restrict__ active, const int* __restrict__ nact, int local_start, int cap, int rgroups,
    int out_cols, __nv_bfloat16* __restrict__ out) {
  constexpr int K = 4096;
  constexpr int CHUNKS = K / 64;
  constexpr int STAGES_K = CHUNKS / G;           // K stages per pass
  constexpr int TOK = 8 * NT;                    // tokens per pass
  constexpr int WBYTES = R * G * 32 * 16;        // weights per stage
  constexpr int SBYTES = R * G * 32 * 2;         // scales per stage
  constexpr int XS = G * 64 * 2;                 // one token's B slice per stage
  constexpr int XPAD = XS + 16;                  // staged row stride, padded off the token rows' banks
  constexpr int XBYTES = TOK * XPAD;             // B slices per stage
  constexpr int STAGE = WBYTES + SBYTES + XBYTES;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) uint64_t full[S], empty[S];
  __shared__ int rows[TOK];

  const int slot = blockIdx.x;
  if (slot >= nact[0]) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int el = active[slot];
  const int cnt = counts[el];
  const int rg = blockIdx.y;
  const int* list = lists + (size_t)el * cap;
  const size_t grp = (size_t)el * rgroups + rg;
  const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(wt) + grp * STAGES_K * WBYTES;
  const unsigned char* ssrc = reinterpret_cast<const unsigned char*>(st) + grp * STAGES_K * SBYTES;

  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], R);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  int it = 0;  // stage counter across token passes, for barrier parity
  for (int t0 = 0; t0 < cnt; t0 += TOK) {
    const int nt_rows = min(TOK, cnt - t0);
    for (int r = threadIdx.x; r < TOK; r += (R + 1) * 32) {
      int i = t0 + r;
      int pair = i < cnt ? list[i] : list[t0];
      rows[r] = by_pair ? pair : (pair >> 3);
    }
    __syncthreads();

    if (warp == R) {
      // Producer: one lane issues every copy of a stage once its slot is free.
      if (lane == 0) {
        for (int k = 0; k < STAGES_K; ++k) {
          const int n = it + k, s = n % S;
          if (n >= S) mbar_wait(&empty[s], ((n / S) - 1) & 1);
          unsigned char* dst = smem + s * STAGE;
          mbar_expect(&full[s], WBYTES + SBYTES + nt_rows * XS);
          bulk_copy(dst, wsrc + (size_t)k * WBYTES, WBYTES, &full[s]);
          bulk_copy(dst + WBYTES, ssrc + (size_t)k * SBYTES, SBYTES, &full[s]);
          for (int r = 0; r < nt_rows; ++r)
            bulk_copy(dst + WBYTES + SBYTES + r * XPAD, xin + (size_t)rows[r] * K + k * G * 64, XS, &full[s]);
        }
      }
    } else {
      const int g = lane >> 2, c = lane & 3;
      const int tiles = (nt_rows + 7) / 8;  // n-tiles with any token; the rest are skipped
      float acc[NT][4];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;
      for (int k = 0; k < STAGES_K; ++k) {
        const int n = it + k, s = n % S;
        mbar_wait(&full[s], (n / S) & 1);
        const unsigned char* base = smem + s * STAGE;
        const uint4* wv = reinterpret_cast<const uint4*>(base) + (warp * G) * 32 + lane;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(base + WBYTES) + (warp * G) * 32 + lane;
        const unsigned char* xbase = base + WBYTES + SBYTES;
#pragma unroll
        for (int j = 0; j < G; ++j) {
          const uint4 q = wv[j * 32];
          uint32_t sl, sh;
          scales(sv[j * 32], sl, sh);
          uint32_t a[4][4];
#pragma unroll
          for (int s4 = 0; s4 < 4; ++s4) dequant(word(q, s4), sl, sh, a[s4]);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (nt < tiles) {
              // Token rows past the pass's count read row 0: their columns are never stored.
              const int xr = nt * 8 + g < nt_rows ? nt * 8 + g : 0;
              const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(xbase + xr * XPAD) + j * 64 + c * 16;
              const uint4 xa = *reinterpret_cast<const uint4*>(xv);
              const uint4 xb = *reinterpret_cast<const uint4*>(xv + 8);
#pragma unroll
              for (int s4 = 0; s4 < 4; ++s4) {
                const uint4& xw = s4 < 2 ? xa : xb;
                mma(acc[nt], a[s4], word(xw, (s4 & 1) * 2), word(xw, (s4 & 1) * 2 + 1));
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
      }
      const float gsc = gs[el + local_start] * 16384.f;
      const int rb = rg * R + warp;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt >= tiles) break;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int i = t0 + nt * 8 + 2 * c + (j & 1);
          if (i >= cnt) continue;
          int pair = list[i];
          out[(size_t)pair * out_cols + rb * 16 + g + (j >> 1) * 8] = __float2bfloat16_rn(acc[nt][j] * gsc);
        }
      }
    }
    it += STAGES_K;
    __syncthreads();
  }
}

template <int R, int G, int S, int NT>
void launch_tma(const at::Tensor& xin, int by_pair, const at::Tensor& wt, const at::Tensor& st, const at::Tensor& gs,
                const at::Tensor& lists, const at::Tensor& counts, const at::Tensor& active, const at::Tensor& nact,
                int local_start, int cap, int rgroups, int out_cols, at::Tensor& out, int slots) {
  constexpr int STAGE = R * G * 32 * 16 + R * G * 32 * 2 + 8 * NT * (G * 128 + 16);
  const int smem = S * STAGE;
  auto kern = moe_tma_kernel<R, G, S, NT>;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "moe_tma: ", smem, " bytes of shared memory is more than this GPU allows");
  dim3 grid(slots, rgroups);
  kern<<<grid, (R + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), by_pair, reinterpret_cast<const uint4*>(wt.data_ptr()),
      reinterpret_cast<const uint16_t*>(st.data_ptr()), gs.data_ptr<float>(), lists.data_ptr<int>(),
      counts.data_ptr<int>(), active.data_ptr<int>(), nact.data_ptr<int>(), local_start, cap, rgroups, out_cols,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_tma(at::Tensor xin, int64_t by_pair, at::Tensor wt, at::Tensor st, at::Tensor gs, at::Tensor lists,
             at::Tensor counts, at::Tensor active, at::Tensor nact, int64_t local_start, int64_t cap, int64_t rgroups,
             int64_t out_cols, at::Tensor out, int64_t slots, int64_t r, int64_t g, int64_t s, int64_t nt) {
#define TC(RR, GG, SS, NN)                                                                                \
  if (r == RR && g == GG && s == SS && nt == NN) {                                                       \
    launch_tma<RR, GG, SS, NN>(xin, by_pair, wt, st, gs, lists, counts, active, nact, local_start, cap,   \
                               rgroups, out_cols, out, slots);                                            \
    return;                                                                                              \
  }
  TC(8, 4, 4, 1) TC(4, 4, 4, 1) TC(8, 4, 3, 1) TC(4, 4, 3, 1) TC(8, 4, 6, 1) TC(4, 4, 6, 1)
  TC(8, 4, 3, 2) TC(4, 4, 3, 2) TC(8, 4, 3, 4) TC(4, 4, 3, 4) TC(8, 4, 2, 8) TC(4, 4, 3, 8)
  TC(8, 4, 4, 2) TC(4, 4, 4, 2) TC(8, 4, 2, 4) TC(4, 4, 2, 8)
#undef TC
  TORCH_CHECK(false, "moe_tma: unsupported r/g/s/nt");
}
"""
_CPP_SRC = ("void moe_tma(at::Tensor xin, int64_t by_pair, at::Tensor wt, at::Tensor st, at::Tensor gs, "
            "at::Tensor lists, at::Tensor counts, at::Tensor active, at::Tensor nact, int64_t local_start, "
            "int64_t cap, int64_t rgroups, int64_t out_cols, at::Tensor out, int64_t slots, int64_t r, int64_t g, "
            "int64_t s, int64_t nt);")
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline("okc_moe_tma_v2", cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC, functions=["moe_tma"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _EXT


# Nibble j = 0..3 of physical k = 16 c + 4 s + j, rows g (h = 0) and g + 8 (h = 1), sit at these
# positions of the lane's 32-bit word for step s: dequant()'s shifts then yield the A fragment
# {a0a1, a2a3, a4a5, a6a7} = rows (g, g+8) x k (2c, 2c+1, 2c+8, 2c+9) in MMA order.
_NIBBLE_ORDER = (6, 2, 4, 0, 7, 3, 5, 1)  # position p takes (h, j) = divmod(order[p], 4)


def _repack(w, sf, r, g):
    """One expert's NVFP4 weight uint8 [rows, 2048] and e4m3 scales [rows, 256] -> the TMA stage
    layout: words [rows / 16R, 64 / g, R, g, 32 lanes, 4] int32 and scales [.., 32 lanes, 2] uint8."""
    rows = w.shape[0]
    rb = rows // 16
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(rows, 4096)
    nib = nib.view(rb, 2, 8, 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).reshape(rb, 64, 8, 4, 4, 8)
    nib = nib[..., list(_NIBBLE_ORDER)].to(torch.int32)
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    words = (nib << shifts).sum(-1, dtype=torch.int32).reshape(rb, 64, 32, 4)
    words = words.view(rb // r, r, 64 // g, g, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
    s = sf.view(torch.uint8).view(rb, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(rb, 64, 32, 2)  # rb, kc, lane, h
    s = s.view(rb // r, r, 64 // g, g, 32, 2).permute(0, 2, 1, 3, 4, 5).contiguous()
    return words, s


TMA_CFG = {"r13": 8, "r2": 4, "g": 4, "s": 4}
# Token counts that take the TMA path, from timing both paths on the H200 (Marlin elsewhere).
TMA_MIN_M = 9
TMA_MAX_M = 32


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
    tw = {}
    for name, rkey in (("w13", "r13"), ("w2", "r2")):
        ws, ss = [], []
        for e in range(start, start + count):
            q, s = _repack(weights[name][e], weights[name + "_sf"][e], TMA_CFG[rkey], TMA_CFG["g"])
            ws.append(q); ss.append(s)
        tw[name] = torch.stack(ws)
        tw[name + "_s"] = torch.stack(ss)
    tw["w13_gs"] = weights["w13_gs"].float().contiguous()
    tw["w2_gs"] = weights["w2_gs"].float().contiguous()
    _ext()
    torch.cuda.synchronize()
    return {
        "tma": tw,
        "start": start, "count": count, "size_n": layer.intermediate_size_per_partition,
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": (1.0 + weights["post_norm_w"].float()).contiguous(),
    }


def _tma_path(x, ids, tw, state, cfg):
    m, h = x.shape
    i = state["size_n"]
    e_cnt, start = state["count"], state["start"]
    r = m * TOP_K
    dev = x.device
    t = state["tma"]
    lists = torch.empty((e_cnt, r), dtype=torch.int32, device=dev)
    counts = torch.empty((e_cnt,), dtype=torch.int32, device=dev)
    active = torch.empty((e_cnt,), dtype=torch.int32, device=dev)
    nact = torch.empty((1,), dtype=torch.int32, device=dev)
    local = torch.empty((r,), dtype=torch.int32, device=dev)
    ch = min(256, triton.next_power_of_2(r))
    _route[(1,)](ids, lists, counts, active, nact, local, r, start, r,
                 E=e_cnt, EB=triton.next_power_of_2(e_cnt), CH=ch, NCH=triton.cdiv(r, ch), num_warps=4)
    slots = min(e_cnt, r)
    ext = _ext()
    hbuf = torch.empty((r, 2 * i), dtype=torch.bfloat16, device=dev)
    act = torch.empty((r, i), dtype=torch.bfloat16, device=dev)
    y = torch.empty((r, h), dtype=torch.bfloat16, device=dev)
    r13, r2, g, s = cfg["r13"], cfg["r2"], cfg["g"], cfg["s"]
    nt = cfg.get("nt", 1)
    ext.moe_tma(x, 0, t["w13"], t["w13_s"], t["w13_gs"], lists, counts, active, nact, start, r,
                2 * i // 16 // r13, 2 * i, hbuf, slots, r13, g, s, nt)
    silu_and_mul(hbuf, act, expert_ids=local, expert_step=1)
    ext.moe_tma(act, 1, t["w2"], t["w2_s"], t["w2_gs"], lists, counts, active, nact, start, r,
                h // 16 // r2, h, y, slots, r2, g, cfg.get("s2", s), nt)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    _norm_sum[(m, h // 1024)](y, local, tw, state["norm_w"], out, POST_NORM_EPS, H=h, BH=1024, num_warps=4)
    return out


def kernel_fn(data: Inputs, state, opts=None) -> torch.Tensor:
    cfg = data["config"]
    assert (cfg["local_start"], cfg["local_count"]) == (state["start"], state["count"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    m, k = x.shape
    n = state["size_n"]
    e_cnt = state["count"]
    r = m * TOP_K
    dev = x.device
    if (opts or {}).get("tma") or (opts is None and TMA_MIN_M <= m <= TMA_MAX_M):
        # Up to 16 tokens one 8-token tile per pass; above, 16-token tiles with three stages.
        auto = {} if m <= 16 else {"nt": 2, "s": 3}
        return _tma_path(x, ids, tw, state, {**TMA_CFG, **auto, **(opts or {}).get("tma_cfg", {})})
    opts = opts or _opts(m)
    bsm = opts["bsm"]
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

    c13 = torch.empty((r * max(2 * n, k),), device=dev, dtype=x.dtype)
    c1 = c13[: r * 2 * n].view(-1, 2 * n)
    c3 = c13[: r * k].view(-1, k)
    c2 = torch.empty((r, n), device=dev, dtype=x.dtype)
    common = dict(moe_block_size=bsm, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=opts["atomic"], use_fp32_reduce=opts["fp32"],
                  is_zp_float=False, **opts.get("mk", {}))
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
