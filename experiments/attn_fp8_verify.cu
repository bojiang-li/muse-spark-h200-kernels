#include <torch/extension.h>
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
// FP8 MMA (m16n8k32, E4M3 x E4M3 -> FP32) and packing four floats into an E4M3x4 register (lowest k first).
__device__ __forceinline__ void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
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

// Verify blocks (8 query tokens per request) on a full layer, as FA3's FP8 recipe: 64 query rows per KV
// head (row r = 8 g + j: query head 8 h + g, token j), the RMS-normalized query and P (at 2^8) in E4M3,
// scores and P @ V on mma.sync m16n8k32. Warp w serves head w / 2, rows 32 (w % 2) .. + 31 over all 64
// keys of a block (no warp merge). P's columns come straight from the score fragments, so the keys of a
// 32-key MMA step are permuted (logical 16 hb + 4c + e is key 16 hb + 2c + (e & 1) + 8 (e >> 1)); V is
// transposed per block into that order (E4M3, [head][dim][key]) so its fragments are 32-bit loads.
constexpr int VT_ROW = 68;  // bytes per transposed V row (64 keys, padded off the banks)

__device__ __forceinline__ int vt_logical(int p) {  // physical key p (0..63) -> its logical column
  const int hb = (p >> 4) & 1, q = p & 15;
  return (p & 32) + 16 * hb + 4 * ((q & 7) >> 1) + (q & 1) + 2 * (q >> 3);
}

template <int S>
__global__ void __launch_bounds__(fd::THREADS, 2) full_verify_kernel(
    const __nv_bfloat16* __restrict__ qkv, int w_row, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, int max_pages, const int* __restrict__ seq_lens, const float* __restrict__ ks,
    const float* __restrict__ vs, float score_scale, float qk_factor, float eps, int ns, int ns_total,
    float* __restrict__ acc_out, float* __restrict__ ml_out) {
  using namespace fd;
  constexpr int L = 8, VQR = G * L;
  extern __shared__ __align__(16) uint8_t smem[];  // [S][BN][K row | V row], then Vt [2][64][VT_ROW]
  uint8_t* vt = smem + S * BLOCK_BYTES;
  const int split = blockIdx.x, b = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, c = lane & 3;
  const int h = warp >> 1, row0 = (warp & 1) * 32;
  const int seq = seq_lens[b];
  const int chunk = ((seq + ns - 1) / ns + BN - 1) / BN * BN;
  const int start = split * chunk;
  const int end = min(start + chunk, seq);
  const int nblk = end > start ? (end - start + BN - 1) / BN : 0;
  const float sc = score_scale * ks[0] * qk_factor;

  // Query A fragments (E4M3) per tile mt and 32-dim step kk: a0 = row g dims 32 kk + 4c .. + 3,
  // a1 = row g + 8, a2 = row g dims 32 kk + 16 + 4c .. + 3, a3 = row g + 8.
  uint32_t qa[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int r = row0 + 16 * mt + g + 8 * hi;
      const __nv_bfloat16* qrow = qkv + ((size_t)b * L + (r % L)) * w_row + (h * G + r / L) * D;
      float v[2][2][4];
      float ss = 0.f;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int up = 0; up < 2; ++up)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            v[kk][up][e] = __bfloat162float(qrow[32 * kk + 16 * up + 4 * c + e]);
            ss += v[kk][up][e] * v[kk][up][e];
          }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss / 64.f + eps);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int up = 0; up < 2; ++up)
          qa[mt][kk][2 * up + hi] =
              e4m3x4(v[kk][up][0] * rn, v[kk][up][1] * rn, v[kk][up][2] * rn, v[kk][up][3] * rn);
    }

  constexpr int KPT = BN / (THREADS / 8);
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
    uint8_t* base = smem + (blk % S) * BLOCK_BYTES + part;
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

  float m[2][2], l[2][2], acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    m[mt][0] = m[mt][1] = NEG;
    l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) acc[mt][nd][0] = acc[mt][nd][1] = acc[mt][nd][2] = acc[mt][nd][3] = 0.f;
  }

  for (int i = 0; i < nblk; ++i) {
    if (i + S - 1 < nblk) issue(i + S - 1, page_next);
    cp_commit();
    pages_of(i + S, page_next);
    cp_wait<S - 1>();
    __syncthreads();
    const uint8_t* blk = smem + (i % S) * BLOCK_BYTES;
    // Transpose this block's V into Vt (logical key order): thread t takes key t / 2, head t % 2.
    {
      const int p = threadIdx.x >> 1, hh = threadIdx.x & 1;
      const uint8_t* vrow = blk + p * 2 * ROW + ROW;
      uint8_t* col = vt + hh * 64 * VT_ROW + vt_logical(p);
#pragma unroll
      for (int q16 = 0; q16 < 4; ++q16) {
        const int cb = hh * D + 16 * q16;  // byte offset of this 16-dim piece in the V row (unswizzled)
        const uint4 w = *reinterpret_cast<const uint4*>(vrow + swz(p, cb));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w);
#pragma unroll
        for (int e = 0; e < 16; ++e) col[(16 * q16 + e) * VT_ROW] = wb[e];
      }
    }
    // Scores: 8 key tiles x 2 row tiles, two 32-dim steps each.
    const int key0 = start + i * BN;
    float s[2][8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) s[mt][nt][0] = s[mt][nt][1] = s[mt][nt][2] = s[mt][nt][3] = 0.f;
      const int kkey = 8 * nt + g;
      const uint8_t* kr = blk + kkey * 2 * ROW;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int col = h * D + 32 * kk + 4 * c;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + swz(kkey, col));
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + swz(kkey, col + 16));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) mma8(s[mt][nt], qa[mt][kk], b0, b1);
      }
    }
    // Online softmax per row; P (x 2^8) packed as E4M3 A fragments of the two 32-key steps.
    uint32_t pa[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        float mx = NEG;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = key0 + 8 * nt + 2 * c + e;
            float& x = s[mt][nt][2 * hi + e];
            x = key < end ? x * sc : -INFINITY;
            mx = fmaxf(mx, x);
          }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m[mt][hi], mx);
        const float alpha = exp2f(m[mt][hi] - m_new);
        m[mt][hi] = m_new;
        float p[8][2];
        float sum = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            p[nt][e] = exp2f(s[mt][nt][2 * hi + e] - m_new);
            sum += p[nt][e];
          }
        l[mt][hi] = l[mt][hi] * alpha + sum;
#pragma unroll
        for (int ks2 = 0; ks2 < 2; ++ks2) {
          // a(hi) = keys 4c.. of the step: tiles 4 ks2 (e = 0, 1) and 4 ks2 + 1; a(2 + hi): tiles + 2, + 3.
          const int t0 = 4 * ks2;
          pa[mt][ks2][hi] = e4m3x4(p[t0][0] * 256.f, p[t0][1] * 256.f, p[t0 + 1][0] * 256.f, p[t0 + 1][1] * 256.f);
          pa[mt][ks2][2 + hi] =
              e4m3x4(p[t0 + 2][0] * 256.f, p[t0 + 2][1] * 256.f, p[t0 + 3][0] * 256.f, p[t0 + 3][1] * 256.f);
        }
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          acc[mt][nd][2 * hi] *= alpha;
          acc[mt][nd][2 * hi + 1] *= alpha;
        }
      }
    __syncthreads();  // Vt complete
    // P @ V: two 32-key steps x 8 dim tiles; B = Vt rows (dims 8 nd + g), logical keys 32 ks2 + 4c (+ 16).
    const uint8_t* vth = vt + h * 64 * VT_ROW;
#pragma unroll
    for (int ks2 = 0; ks2 < 2; ++ks2)
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const uint8_t* vr = vth + (8 * nd + g) * VT_ROW + 32 * ks2 + 4 * c;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 16);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) mma8(acc[mt][nd], pa[mt][ks2], b0, b1);
      }
    __syncthreads();
  }
  cp_wait<0>();

  const float v_scale = vs[0] * (1.f / 256.f);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      float lt = l[mt][hi];
      lt += __shfl_xor_sync(0xffffffffu, lt, 1);
      lt += __shfl_xor_sync(0xffffffffu, lt, 2);
      const int r = row0 + 16 * mt + g + 8 * hi;
      const size_t base = ((size_t)(b * HKV + h) * ns_total + split) * VQR + r;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        acc_out[base * D + 8 * nd + 2 * c] = acc[mt][nd][2 * hi] * v_scale;
        acc_out[base * D + 8 * nd + 2 * c + 1] = acc[mt][nd][2 * hi + 1] * v_scale;
      }
      if (c == 0) {
        ml_out[base * 2] = m[mt][hi];
        ml_out[base * 2 + 1] = lt;
      }
    }
}

void full_decode(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq_lens, at::Tensor ks,
                 at::Tensor vs, double score_scale, double qk_factor, double eps, int64_t ns, at::Tensor acc,
                 at::Tensor ml, int64_t stages) {
  const int batch = seq_lens.size(0);
  const int ns_total = acc.size(2);
  const int w_row = qkv.size(-1);
  const bool verify = qkv.dim() == 3 && qkv.size(1) == 8;  // 8 query tokens per request
  TORCH_CHECK(verify || qkv.dim() == 2 || qkv.size(1) == 1, "full_decode: 1 or 8 query tokens per request");
  dim3 grid(ns, batch);
#define FD(S_)                                                                                               \
  if (stages == S_) {                                                                                        \
    const int smem = S_ * fd::BLOCK_BYTES + (verify ? 2 * 64 * VT_ROW : 0);                                  \
    auto kern = verify ? full_verify_kernel<S_> : full_decode_kernel<S_>;                                    \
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
