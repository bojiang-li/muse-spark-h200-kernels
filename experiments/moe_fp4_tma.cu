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
