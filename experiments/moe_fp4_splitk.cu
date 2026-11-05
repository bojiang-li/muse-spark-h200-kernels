#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Routed experts on NVFP4 weights for a few tokens per expert, split over K across CTAs so that
// even a handful of active experts fill the GPU: grid (row blocks / WARPS, K splits, expert slots).
// Each warp owns one 16-row block (GATED: the gate block and its up block) over its K range, streams
// the repacked weights through a register ring, dequantizes in registers into mma.sync m16n8k16
// fragments and multiplies by up to 8 * NT token rows read straight from global memory. Partials go
// to an FP32 workspace with atomics; the last split of a block finishes it: the global scale,
// GATED SiLU(gate) * up (each rounded to BF16 first, as SGLang's BF16 buffer does), BF16 out, and
// clears the workspace for the next call.
//
// Weight layout (per expert, from _repack): wq [rb][64 chunks][32 lanes] 16-byte words, one 32-bit
// word per MMA step; wsc [rb][8][32 lanes] 16-byte words, the lane's two E4M3 scales (rows g, g + 8)
// for each of 8 chunks. K inside a 64-chunk is permuted (physical k = 16 c + 4 s + j) so a lane's B
// fragments for the four steps are 16 contiguous BF16 of the token row.

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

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

template <int NT, int WARPS, int P, bool GATED>
__global__ void __launch_bounds__(WARPS * 32) fp4sk_kernel(
    const __nv_bfloat16* __restrict__ x, int by_pair, const uint4* __restrict__ wq, const uint4* __restrict__ wsc,
    const float* __restrict__ gs, const int* __restrict__ lists, const int* __restrict__ counts,
    const int* __restrict__ active, const int* __restrict__ nact, int local_start, int cap, int rb_total,
    int rb_count, int up_off, int ck, float* __restrict__ ws, int ws_cols, int* __restrict__ cnt,
    __nv_bfloat16* __restrict__ out, int out_cols) {
  constexpr int K = 4096, CHUNKS = K / 64;
  const int slot = blockIdx.z;
  if (slot >= nact[0]) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x * WARPS + warp;
  if (rb >= rb_count) return;
  const int g = lane >> 2, c = lane & 3;
  const int el = active[slot];
  const int n_tok = counts[el];
  const int* list = lists + (size_t)el * cap;
  const int ks = blockIdx.y, nks = gridDim.y;
  const int kc0 = ks * ck;
  const int nck = min(ck, CHUNKS - kc0);

  const uint4* wg = wq + ((size_t)el * rb_total + rb) * CHUNKS * 32 + (size_t)kc0 * 32 + lane;
  const uint4* sg = wsc + ((size_t)el * rb_total + rb) * (CHUNKS / 8) * 32 + lane;
  const uint4* wu = wg + (size_t)up_off * CHUNKS * 32;
  const uint4* su = sg + (size_t)up_off * (CHUNKS / 8) * 32;

  // Token rows this lane reads (B column g of each 8-token tile); slots past n_tok read the first.
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int i = t * 8 + g;
    const int pair = list[i < n_tok ? i : 0];
    xr[t] = x + (size_t)(by_pair ? pair : (pair >> 3)) * K + 16 * c;
  }

  float accg[NT][4], accu[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 4; ++j) accg[t][j] = accu[t][j] = 0.f;

  uint4 rg[P], ru[P];
#pragma unroll
  for (int j = 0; j < P; ++j)
    if (j < nck) {
      rg[j] = __ldcs(wg + j * 32);
      if (GATED) ru[j] = __ldcs(wu + j * 32);
    }
  uint4 scg = __ldg(sg + (kc0 >> 3) * 32), scu;
  if (GATED) scu = __ldg(su + (kc0 >> 3) * 32);

#pragma unroll 1
  for (int i0 = 0; i0 < nck; i0 += P) {
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int i = i0 + j;
      if (i < nck) {
        const int kc = kc0 + i;
        const int kk = kc & 7;
        if (kk == 0 && i > 0) {
          scg = __ldg(sg + (kc >> 3) * 32);
          if (GATED) scu = __ldg(su + (kc >> 3) * 32);
        }
        const uint4 qg = rg[j];
        uint4 qu;
        if (GATED) qu = ru[j];
        if (i + P < nck) {
          rg[j] = __ldcs(wg + (i + P) * 32);
          if (GATED) ru[j] = __ldcs(wu + (i + P) * 32);
        }
        uint4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          xa[t] = __ldg(reinterpret_cast<const uint4*>(xr[t] + kc * 64));
          xb[t] = __ldg(reinterpret_cast<const uint4*>(xr[t] + kc * 64 + 8));
        }
        uint32_t sgl, sgh, sul, suh;
        scales((uint16_t)(word(scg, kk >> 1) >> ((kk & 1) * 16)), sgl, sgh);
        if (GATED) scales((uint16_t)(word(scu, kk >> 1) >> ((kk & 1) * 16)), sul, suh);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a[4];
          dequant(word(qg, s), sgl, sgh, a);
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint4& xv = s < 2 ? xa[t] : xb[t];
            mma(accg[t], a, word(xv, (s & 1) * 2), word(xv, (s & 1) * 2 + 1));
          }
          if (GATED) {
            dequant(word(qu, s), sul, suh, a);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              const uint4& xv = s < 2 ? xa[t] : xb[t];
              mma(accu[t], a, word(xv, (s & 1) * 2), word(xv, (s & 1) * 2 + 1));
            }
          }
        }
      }
    }
  }

  // C fragment: rows g (j < 2) and g + 8 of the block, tokens 2c and 2c + 1 of each tile.
  const int r0 = rb * 16 + g;
  if (nks > 1) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = t * 8 + 2 * c + (j & 1);
        if (i >= n_tok) continue;
        float* p = ws + (size_t)list[i] * ws_cols + r0 + (j >> 1) * 8;
        atomicAdd(p, accg[t][j]);
        if (GATED) atomicAdd(p + ws_cols / 2, accu[t][j]);
      }
    __threadfence();
    int done = 0;
    if (lane == 0) done = atomicAdd(cnt + (size_t)el * rb_count + rb, 1);
    done = __shfl_sync(0xffffffffu, done, 0);
    if (done != nks - 1) return;
    __threadfence();
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = t * 8 + 2 * c + (j & 1);
        if (i >= n_tok) continue;
        float* p = ws + (size_t)list[i] * ws_cols + r0 + (j >> 1) * 8;
        accg[t][j] = __ldcg(p);
        *p = 0.f;
        if (GATED) {
          accu[t][j] = __ldcg(p + ws_cols / 2);
          p[ws_cols / 2] = 0.f;
        }
      }
    if (lane == 0) cnt[(size_t)el * rb_count + rb] = 0;
  }
  const float gsc = gs[el + local_start] * 16384.f;
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = t * 8 + 2 * c + (j & 1);
      if (i >= n_tok) continue;
      float v = __bfloat162float(__float2bfloat16_rn(accg[t][j] * gsc));
      if (GATED) {
        const float u = __bfloat162float(__float2bfloat16_rn(accu[t][j] * gsc));
        v = v / (1.f + __expf(-v)) * u;
      }
      out[(size_t)list[i] * out_cols + r0 + (j >> 1) * 8] = __float2bfloat16_rn(v);
    }
}

template <int NT, int WARPS, int P, bool GATED>
void launch_sk(const at::Tensor& x, int64_t by_pair, const at::Tensor& wq, const at::Tensor& wsc, const at::Tensor& gs,
               const at::Tensor& lists, const at::Tensor& counts, const at::Tensor& active, const at::Tensor& nact,
               int64_t local_start, int64_t cap, int64_t rb_total, int64_t rb_count, int64_t up_off, int64_t ksplit,
               int64_t slots, at::Tensor& ws, at::Tensor& cnt, at::Tensor& out) {
  const int ck = (64 + ksplit - 1) / ksplit;
  const int nks = (64 + ck - 1) / ck;
  dim3 grid((rb_count + WARPS - 1) / WARPS, nks, slots);
  fp4sk_kernel<NT, WARPS, P, GATED><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)by_pair, reinterpret_cast<const uint4*>(wq.data_ptr()),
      reinterpret_cast<const uint4*>(wsc.data_ptr()), gs.data_ptr<float>(), lists.data_ptr<int>(),
      counts.data_ptr<int>(), active.data_ptr<int>(), nact.data_ptr<int>(), (int)local_start, (int)cap,
      (int)rb_total, (int)rb_count, (int)up_off, ck, ws.data_ptr<float>(), (int)ws.size(1), cnt.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)out.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp4sk(at::Tensor x, int64_t by_pair, at::Tensor wq, at::Tensor wsc, at::Tensor gs, at::Tensor lists,
           at::Tensor counts, at::Tensor active, at::Tensor nact, int64_t local_start, int64_t cap, int64_t rb_total,
           int64_t rb_count, int64_t up_off, int64_t ksplit, int64_t slots, at::Tensor ws, at::Tensor cnt,
           at::Tensor out, int64_t nt, int64_t warps, int64_t ring, bool gated) {
#define SK(NT_, W_, P_, G_)                                                                                  \
  if (nt == NT_ && warps == W_ && ring == P_ && gated == G_) {                                               \
    launch_sk<NT_, W_, P_, G_>(x, by_pair, wq, wsc, gs, lists, counts, active, nact, local_start, cap,       \
                               rb_total, rb_count, up_off, ksplit, slots, ws, cnt, out);                    \
    return;                                                                                                 \
  }
#define SKG(NT_, W_, P_) SK(NT_, W_, P_, true) SK(NT_, W_, P_, false)
  SKG(1, 4, 4) SKG(1, 4, 8) SKG(1, 8, 4) SKG(1, 8, 8)
  SKG(2, 4, 4) SKG(2, 4, 8) SKG(2, 8, 4) SKG(4, 4, 4) SKG(4, 4, 8) SKG(4, 8, 4)
#undef SKG
#undef SK
  TORCH_CHECK(false, "fp4sk: unsupported nt/warps/ring");
}
