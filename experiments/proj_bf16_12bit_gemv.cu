#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

// y [M, N] = x [M, K] W^T for M <= 32 tokens on mma.sync m16n8k16 (W rows as A, tokens as B), with
// W losslessly compressed to 12 bits a weight (or plain BF16, CW = false, as a control).
//
// prepare() repacks W so that lane (g = lane / 4, c = lane % 4) of the warp owning rows
// [16 rb, 16 rb + 16) reads, for 64-wide K chunk kc, three 16-byte words (CW) or four (plain):
// MMA step s (0..3) covers columns k = 64 kc + 16 c + 4 s + j, j = 0..3, which is also where the
// lane reads its token rows, so the lane's B fragments for a chunk are 16 contiguous BF16.
// Compressed, per step: sign | mantissa bytes P = [g j0, g+8 j0, g j1, g+8 j1], Q = the same for
// j2, j3, and one word of exponent codes whose bytes are [g j0 | g j2 << 4, g+8 j0 | g+8 j2 << 4,
// g j1 | g j3 << 4, g+8 j1 | g+8 j3 << 4]. Code c is exponent etop - c; code 15 marks a weight
// outside the window, decoded as a tiny placeholder and corrected exactly by its row's exception
// list (column, w - placeholder) when the split-K partials are reduced.
// Plain: the lane's four BF16 pairs per step in A-fragment order.

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t lop_or_and(uint32_t a, uint32_t mask, uint32_t c) {  // (a & mask) | c
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(mask), "r"(c));
  return d;
}

// One step's A fragment {g j0j1, g+8 j0j1, g j2j3, g+8 j2j3} from P, Q and the code word.
__device__ __forceinline__ void decode12(uint32_t P, uint32_t Q, uint32_t C, uint32_t etop2, uint32_t (&a)[4]) {
  const uint32_t M7 = 0x007F007Fu, MS = 0x80008000u, M4 = 0x000F000Fu;
  // Exponent fields (etop - code) << 7 in each half; no borrow crosses halves as code <= 15 <= etop.
  const uint32_t e0 = etop2 - ((C & M4) << 7);          // g j0, j1
  const uint32_t e1 = etop2 - (((C >> 8) & M4) << 7);   // g+8 j0, j1
  const uint32_t e2 = etop2 - (((C >> 4) & M4) << 7);   // g j2, j3
  const uint32_t e3 = etop2 - (((C >> 12) & M4) << 7);  // g+8 j2, j3
  // Sign | mantissa bytes sit at bytes 0, 2 (g rows) or 1, 3 (g+8 rows): mantissas to bits 6:0 and
  // 22:16, signs to bits 15 and 31.
  a[0] = lop_or_and(P << 8, MS, lop_or_and(P, M7, e0));
  a[1] = lop_or_and(P, MS, lop_or_and(P >> 8, M7, e1));
  a[2] = lop_or_and(Q << 8, MS, lop_or_and(Q, M7, e2));
  a[3] = lop_or_and(Q, MS, lop_or_and(Q >> 8, M7, e3));
}

template <int NT, int WARPS, int P, bool CW>
__global__ void __launch_bounds__(WARPS * 32) cgemv_kernel(
    const __nv_bfloat16* __restrict__ x, int M, int K, int N, const uint4* __restrict__ wq, uint32_t etop2,
    const int* __restrict__ exc_col, const float* __restrict__ exc_val, int exw, int ck,
    float* __restrict__ ws, int* __restrict__ cnt, __nv_bfloat16* __restrict__ y) {
  constexpr int WORDS = CW ? 3 : 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, c = lane & 3;
  const int rb = blockIdx.x * WARPS + warp;
  const int rbs = N / 16;
  if (rb >= rbs) return;
  const int ks = blockIdx.y, nks = gridDim.y;
  const int chunks = K / 64;
  const int kc0 = ks * ck;
  const int nck = min(ck, chunks - kc0);
  const uint4* wp = wq + ((size_t)rb * chunks + kc0) * WORDS * 32 + lane;

  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  // Token rows this lane reads (B column g of each 8-token tile); rows past M read row 0.
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    int tok = t * 8 + g;
    xr[t] = x + (size_t)(tok < M ? tok : 0) * K + 16 * c;
  }

  uint4 ring[P][WORDS];
#pragma unroll
  for (int j = 0; j < P; ++j)
    if (j < nck) {
#pragma unroll
      for (int w = 0; w < WORDS; ++w) ring[j][w] = __ldcs(wp + ((size_t)j * WORDS + w) * 32);
    }
  for (int i0 = 0; i0 < nck; i0 += P) {
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int i = i0 + j;
      if (i < nck) {
        uint4 cur[WORDS];
#pragma unroll
        for (int w = 0; w < WORDS; ++w) cur[w] = ring[j][w];
        if (i + P < nck) {
#pragma unroll
          for (int w = 0; w < WORDS; ++w) ring[j][w] = __ldcs(wp + ((size_t)(i + P) * WORDS + w) * 32);
        }
        const int k = (kc0 + i) * 64;
        uint4 xb[NT][2];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          xb[t][0] = __ldg(reinterpret_cast<const uint4*>(xr[t] + k));
          xb[t][1] = __ldg(reinterpret_cast<const uint4*>(xr[t] + k + 8));
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a[4];
          if (CW) {
            const uint32_t* pq = reinterpret_cast<const uint32_t*>(&cur[0]);
            const uint32_t* cc = reinterpret_cast<const uint32_t*>(&cur[2]);
            decode12(pq[2 * s], pq[2 * s + 1], cc[s], etop2, a);
          } else {
            const uint32_t* pa = reinterpret_cast<const uint32_t*>(&cur[0]);
            a[0] = pa[4 * s]; a[1] = pa[4 * s + 1]; a[2] = pa[4 * s + 2]; a[3] = pa[4 * s + 3];
          }
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xb[t][s >> 1]);
            mma16816(acc[t], a, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
          }
        }
      }
    }
  }

  // C fragment: acc[t][0..1] row g, tokens 8t + 2c (+1); acc[t][2..3] row g + 8, the same tokens.
  const int r0 = rb * 16 + g;
  bool last = nks == 1;
  if (!last) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int tok = t * 8 + 2 * c + (q & 1);
        if (tok < M) atomicAdd(ws + (size_t)tok * N + r0 + (q >> 1) * 8, acc[t][q]);
      }
    __threadfence();
    int done = 0;
    if (lane == 0) done = atomicAdd(cnt + rb, 1);
    done = __shfl_sync(0xffffffffu, done, 0);
    last = done == nks - 1;
    if (!last) return;
    __threadfence();
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int tok = t * 8 + 2 * c + (q & 1);
        if (tok < M) {
          float* p = ws + (size_t)tok * N + r0 + (q >> 1) * 8;
          acc[t][q] = __ldcg(p);
          *p = 0.f;
        }
      }
    if (lane == 0) cnt[rb] = 0;
  }
  // Exceptions, exactly, then BF16 out.
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int tok = t * 8 + 2 * c + (q & 1);
      if (tok >= M) continue;
      const int row = r0 + (q >> 1) * 8;
      float v = acc[t][q];
      if (CW) {
        for (int e = 0; e < exw; ++e) {
          const float d = exc_val[(size_t)row * exw + e];
          if (d != 0.f) v += d * __bfloat162float(x[(size_t)tok * K + exc_col[(size_t)row * exw + e]]);
        }
      }
      y[(size_t)tok * N + row] = __float2bfloat16_rn(v);
    }
}

template <int NT, int WARPS, int P, bool CW>
void launch(const at::Tensor& x, const at::Tensor& wq, int64_t n, int64_t etop2, const at::Tensor& exc_col,
            const at::Tensor& exc_val, int64_t ksplit, const at::Tensor& ws, const at::Tensor& cnt, at::Tensor& y) {
  const int M = x.size(0), K = x.size(1), N = (int)n;
  const int chunks = K / 64;
  const int ck = (chunks + ksplit - 1) / ksplit;
  const int nks = (chunks + ck - 1) / ck;
  dim3 grid((N / 16 + WARPS - 1) / WARPS, nks);
  cgemv_kernel<NT, WARPS, P, CW><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M, K, N, reinterpret_cast<const uint4*>(wq.data_ptr()),
      (uint32_t)etop2, exc_col.data_ptr<int>(), exc_val.data_ptr<float>(), (int)exc_col.size(1), ck,
      ws.data_ptr<float>(), cnt.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cgemv(at::Tensor x, at::Tensor wq, int64_t n, int64_t etop2, at::Tensor exc_col, at::Tensor exc_val,
           int64_t ksplit, at::Tensor ws, at::Tensor cnt, at::Tensor y, int64_t warps, int64_t ring, bool cw) {
  TORCH_CHECK(x.size(0) <= 32 && x.size(1) % 64 == 0 && n % 16 == 0, "cgemv: shape");
  const int nt = x.size(0) <= 8 ? 1 : (x.size(0) <= 16 ? 2 : 4);  // 8-token tiles, rounded up to 1, 2 or 4
#define CG(NT_, W_, P_, CW_)                                                                        \
  if (nt == NT_ && warps == W_ && ring == P_ && cw == CW_) {                                        \
    launch<NT_, W_, P_, CW_>(x, wq, n, etop2, exc_col, exc_val, ksplit, ws, cnt, y);                \
    return;                                                                                        \
  }
#define CGP(NT_, W_, P_) CG(NT_, W_, P_, true) CG(NT_, W_, P_, false)
  CGP(1, 4, 4) CGP(1, 8, 4) CGP(1, 4, 8) CGP(1, 8, 8)
  CGP(2, 4, 4) CGP(2, 8, 4) CGP(4, 4, 4) CGP(4, 8, 4)
#undef CGP
#undef CG
  TORCH_CHECK(false, "cgemv: unsupported nt/warps/ring");
}
