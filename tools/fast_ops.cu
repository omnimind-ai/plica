// Lossless Blackwell (sm_121a) fused CUDA kernels for MAGI-2:
// 1. unpack_nvfp4_cs: 128-bit coalesced load + cvt.rn.f16x2.e2m1x2 + cache-streaming (.cs) stores
// 2. rms6144_bf16: Single-pass register RMSNorm for 6144-dim BF16 (1 or 3 modalities)
// 3. mhc_proj_normed: Fused (BF16 * inv) @ W_proj^T [rows, 24576] -> [rows, 24] without 1.51 GiB FP32 buffer
// 4. mhc_sinkhorn_mix4: Fused bias + Sinkhorn(20) + pre/post sigmoid + 4-stream mix4
// 5. route_top8: Fused sigmoid + expert_bias + top-8 + L1-normalize * route_scale (1 warp/row in registers)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <atomic>
#include <mutex>
#include <vector>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t cvt_byte_to_bf16x2(uint8_t byte, float scale) {
    uint32_t pair;
    uint16_t b16 = static_cast<uint16_t>(byte);
    asm volatile(
        "{ .reg .b8 l, h;\n"
        "  mov.b16 {l, h}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, l;\n"
        "}\n"
        : "=r"(pair)
        : "h"(b16));
    __half2 h2 = *reinterpret_cast<const __half2*>(&pair);
    float2 f2 = __half22float2(h2);
    return f32x2_to_bf16x2(f2.y * scale, f2.x * scale);
}

__device__ __forceinline__ void store_cs_16B(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// ---------------- 1. NVFP4 Unpack with Cache-Streaming Stores ----------------
__global__ void __launch_bounds__(256, 4) unpack_nvfp4_cs_kernel(
    const uint8_t* __restrict__ P,
    const uint8_t* __restrict__ S,
    const float* __restrict__ G,
    uint8_t* __restrict__ Y,
    uint64_t total_vec16,
    uint32_t N,
    uint32_t K2,
    uint32_t g_is_per_batch) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_vec16) return;

    uint64_t byte_off = tid << 4;
    uint64_t r = byte_off / K2;
    uint32_t rem = static_cast<uint32_t>(byte_off % K2);
    uint32_t c = rem >> 3;
    uint32_t cols = K2 >> 3;

    uint64_t s_idx = (r >> 7) * (static_cast<uint64_t>(128) * cols)
                   + (c >> 2) * 512
                   + (r & 31) * 16
                   + ((r >> 5) & 3) * 4
                   + (c & 3);

    uint16_t s_pair;
    const uint8_t* sp = S + s_idx;
    if ((reinterpret_cast<uintptr_t>(sp) & 1) == 0) {
        s_pair = *reinterpret_cast<const uint16_t*>(sp);
    } else {
        s_pair = static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
    }
    uint8_t s0_raw = static_cast<uint8_t>(s_pair & 0xFF);
    uint8_t s1_raw = static_cast<uint8_t>(s_pair >> 8);
    float f_s0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s0_raw));
    float f_s1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s1_raw));

    float g = g_is_per_batch ? G[r / N] : G[0];
    float sc0 = f_s0 * g;
    float sc1 = f_s1 * g;

    // Safetensors header (8 + json_len) in MappedPacked is 8B-aligned (not always 16B-aligned)!
    uint4 packed16;
    const uint8_t* pp = P + byte_off;
    if ((reinterpret_cast<uintptr_t>(pp) & 15) == 0) {
        packed16 = *reinterpret_cast<const uint4*>(pp);
    } else if ((reinterpret_cast<uintptr_t>(pp) & 7) == 0) {
        uint2 lo = *reinterpret_cast<const uint2*>(pp);
        uint2 hi = *reinterpret_cast<const uint2*>(pp + 8);
        packed16 = make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(&packed16);
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst_b[k] = pp[k];
    }
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&packed16);

    uint4 out0, out1, out2, out3;
    out0.x = cvt_byte_to_bf16x2(b[0],  sc0);
    out0.y = cvt_byte_to_bf16x2(b[1],  sc0);
    out0.z = cvt_byte_to_bf16x2(b[2],  sc0);
    out0.w = cvt_byte_to_bf16x2(b[3],  sc0);

    out1.x = cvt_byte_to_bf16x2(b[4],  sc0);
    out1.y = cvt_byte_to_bf16x2(b[5],  sc0);
    out1.z = cvt_byte_to_bf16x2(b[6],  sc0);
    out1.w = cvt_byte_to_bf16x2(b[7],  sc0);

    out2.x = cvt_byte_to_bf16x2(b[8],  sc1);
    out2.y = cvt_byte_to_bf16x2(b[9],  sc1);
    out2.z = cvt_byte_to_bf16x2(b[10], sc1);
    out2.w = cvt_byte_to_bf16x2(b[11], sc1);

    out3.x = cvt_byte_to_bf16x2(b[12], sc1);
    out3.y = cvt_byte_to_bf16x2(b[13], sc1);
    out3.z = cvt_byte_to_bf16x2(b[14], sc1);
    out3.w = cvt_byte_to_bf16x2(b[15], sc1);

    uint4* dst = reinterpret_cast<uint4*>(Y + (tid << 6));
    store_cs_16B(dst + 0, out0);
    store_cs_16B(dst + 1, out1);
    store_cs_16B(dst + 2, out2);
    store_cs_16B(dst + 3, out3);
}

// ---------------- 2. Single-Pass 6144-dim BF16 RMSNorm ----------------
// 256 threads/row, 6 x uint2 (24 BF16 values) per thread in registers.
__global__ void __launch_bounds__(256, 4) rms6144_bf16_kernel(
    const uint2* __restrict__ X,
    const float* __restrict__ W,
    uint2* __restrict__ Y,
    int s0, int s1, int multi, float eps) {
    constexpr int COLS = 6144;
    constexpr int THREADS = 256;
    constexpr int ITERS = COLS / (THREADS * 4); // 6
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = row * (COLS / 4) + tid;

    uint2 vals[ITERS];
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        uint2 v = vals[i] = X[pos + i * THREADS];
        float a = bf16_to_f32(v.x & 0xFFFF), b = bf16_to_f32(v.x >> 16);
        float c = bf16_to_f32(v.y & 0xFFFF), d = bf16_to_f32(v.y >> 16);
        acc.x += a * a;
        acc.y += b * b;
        acc.z += c * c;
        acc.w += d * d;
    }

    __shared__ float smem[THREADS / 32];
    float sum = ((acc.x + acc.y) + acc.z) + acc.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();

    if (tid < 32) {
        float total = (tid < (THREADS / 32)) ? smem[tid] : 0.f;
        #pragma unroll
        for (int off = (THREADS / 64); off > 0; off >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, off);
        if (tid == 0) {
            smem[0] = rsqrtf(total * (1.f / COLS) + eps);
        }
    }
    __syncthreads();
    float z = smem[0];

    int group = multi ? (int(row >= s0) + int(row >= s0 + s1)) : 0;
    const float* W_mod = W + group * COLS;

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        uint2 v = vals[i];
        int c4 = (tid + i * THREADS) * 4;
        float wx = W_mod[c4 + 0], wy = W_mod[c4 + 1], wz = W_mod[c4 + 2], ww = W_mod[c4 + 3];
        float a = (bf16_to_f32(v.x & 0xFFFF) * z) * wx;
        float b = (bf16_to_f32(v.x >> 16)    * z) * wy;
        float c = (bf16_to_f32(v.y & 0xFFFF) * z) * wz;
        float d = (bf16_to_f32(v.y >> 16)    * z) * ww;
        uint2 out;
        out.x = f32x2_to_bf16x2(a, b);
        out.y = f32x2_to_bf16x2(c, d);
        Y[pos + i * THREADS] = out;
    }
}

// ---------------- 3. Fused mHC Proj on BF16 + inv (Zero 1.51 GiB FP32 Buffer) ----------------
// Computes H[rows, 24] = (float(S[rows, 24576]) * inv[rows, 1]) @ W_mod[24, 24576]^T
// Tile: BM = 32 rows, BK = 128 cols, 256 threads (32 rows x 8 col-groups of 3 outputs = 24 outputs)
// Note: all 32 rows in a CTA must share the same modality; if a CTA straddles a modality boundary,
// each row picks its own modality weight! In practice at most 2 CTAs out of 481 straddle a boundary.
__global__ void __launch_bounds__(256, 3) mhc_proj_normed_kernel(
    const __nv_bfloat16* __restrict__ S,
    const float* __restrict__ INV,
    const float* __restrict__ W,
    float* __restrict__ H,
    int rows, int s0, int s1, int multi) {
    constexpr int BM = 32;
    constexpr int BK = 128;
    constexpr int K_DIM = 24576;

    const int tid = threadIdx.x;
    const int bm_base = blockIdx.x * BM;
    const int m_loc = tid & 31;        // 0..31 (row within tile)
    const int n_grp = tid >> 5;        // 0..7  (each group computes 3 of the 24 outputs)
    const int row = bm_base + m_loc;

    const int g_first = multi ? (int(bm_base >= s0) + int(bm_base >= s0 + s1)) : 0;
    int r_last = bm_base + BM - 1 < rows ? bm_base + BM - 1 : rows - 1;
    const int g_last = multi ? (int(r_last >= s0) + int(r_last >= s0 + s1)) : 0;
    const bool uniform_mod = (g_first == g_last);

    const float inv_r = (row < rows) ? INV[row] : 0.f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;

    __shared__ float smem_X[BM][BK + 4];
    __shared__ float smem_W[24][BK + 4];

    if (uniform_mod) {
        const float* W_mod = W + static_cast<size_t>(g_first) * 24 * K_DIM;
        for (int k_off = 0; k_off < K_DIM; k_off += BK) {
            // Load X: 32 x 128 = 4096 bf16 -> 256 threads load 16 bf16 (2 x uint4) each
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 256; // 0..511, each is 8 bf16
                int r = idx >> 4;        // 0..31
                int c8 = (idx & 15) << 3;
                int gr = bm_base + r;
                float z = (gr < rows) ? INV[gr] : 0.f;
                if (gr < rows) {
                    const uint2* p2 = reinterpret_cast<const uint2*>(&S[static_cast<size_t>(gr) * K_DIM + k_off + c8]);
                    uint2 v0 = p2[0], v1 = p2[1];
                    uint4 v = make_uint4(v0.x, v0.y, v1.x, v1.y);
                    const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        smem_X[r][c8 + j] = bf16_to_f32(u[j]) * z;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        smem_X[r][c8 + j] = 0.f;
                }
            }
            // Load W: 24 x 128 = 3072 floats -> 256 threads load 12 floats (3 x float4) each
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int idx4 = tid + i * 256; // 0..767, each is 4 floats
                int wn = idx4 >> 5;       // 0..23
                int wc = (idx4 & 31) << 2;
                const float* wp = &W_mod[static_cast<size_t>(wn) * K_DIM + k_off + wc];
                smem_W[wn][wc + 0] = wp[0];
                smem_W[wn][wc + 1] = wp[1];
                smem_W[wn][wc + 2] = wp[2];
                smem_W[wn][wc + 3] = wp[3];
            }
            __syncthreads();

            int n0 = n_grp * 3;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float x = smem_X[m_loc][k];
                acc0 += x * smem_W[n0 + 0][k];
                acc1 += x * smem_W[n0 + 1][k];
                acc2 += x * smem_W[n0 + 2][k];
            }
            __syncthreads();
        }
    } else {
        // Straddling CTA fallback (at most 2 CTAs)
        if (row < rows) {
            int grp = int(row >= s0) + int(row >= s0 + s1);
            const float* W_mod = W + static_cast<size_t>(grp) * 24 * K_DIM;
            int n0 = n_grp * 3;
            const __nv_bfloat16* s_row = S + static_cast<size_t>(row) * K_DIM;
            for (int k = 0; k < K_DIM; ++k) {
                float x = __bfloat162float(s_row[k]) * inv_r;
                acc0 += x * W_mod[(n0 + 0) * K_DIM + k];
                acc1 += x * W_mod[(n0 + 1) * K_DIM + k];
                acc2 += x * W_mod[(n0 + 2) * K_DIM + k];
            }
        }
    }

    if (row < rows) {
        int n0 = n_grp * 3;
        H[row * 24 + n0 + 0] = acc0;
        H[row * 24 + n0 + 1] = acc1;
        H[row * 24 + n0 + 2] = acc2;
    }
}

// ---------------- 3b. Single-Pass Factored mHC Norm + Proj (Reads S ONCE!) ----------------
// Uses algebraic identity: sum_c((s_c * inv) * W_jc) == inv * sum_c(s_c * W_jc)
// Computes BOTH sum_c(s_c^2) -> inv AND raw_dot = sum_c(s_c * W_jc) in a single pass over BF16 S!
// Wait: sum_c(s_c^2) across K_DIM=24576 requires summing across K tiles; since each CTA owns BM=32 rows
// across ALL K=0..24575, each row's sum_sq is accumulated in registers across the K-loop!!
__global__ void __launch_bounds__(256, 3) mhc_norm_proj_1pass_kernel(
    const __nv_bfloat16* __restrict__ S,
    const float* __restrict__ W,
    float* __restrict__ H,
    int rows, int s0, int s1, int multi) {
    constexpr int BM = 32;
    constexpr int BK = 128;
    constexpr int K_DIM = 24576;

    const int tid = threadIdx.x;
    const int bm_base = blockIdx.x * BM;
    const int m_loc = tid & 31;
    const int n_grp = tid >> 5; // 0..7
    const int row = bm_base + m_loc;

    const int g_first = multi ? (int(bm_base >= s0) + int(bm_base >= s0 + s1)) : 0;
    int r_last = bm_base + BM - 1 < rows ? bm_base + BM - 1 : rows - 1;
    const int g_last = multi ? (int(r_last >= s0) + int(r_last >= s0 + s1)) : 0;
    const bool uniform_mod = (g_first == g_last);

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    float load_sq_part = 0.f;
    const int r_load = tid >> 3;         // 0..31: 8 consecutive threads coalesced per row!
    const int c_chunk = tid & 7;         // 0..7: 16 bf16 (32 contiguous bytes) per thread = 256B/warp!
    const int c16_load = c_chunk << 4;

    __shared__ float smem_X[BM][BK + 4];
    __shared__ float smem_W[24][BK + 4];
    __shared__ float smem_sq[8][BM];

    if (uniform_mod) {
        const float* W_mod = W + static_cast<size_t>(g_first) * 24 * K_DIM;
        const int gr_load = bm_base + r_load;
        for (int k_off = 0; k_off < K_DIM; k_off += BK) {
            if (gr_load < rows) {
                const uint4* ptr4 = reinterpret_cast<const uint4*>(&S[static_cast<size_t>(gr_load) * K_DIM + k_off + c16_load]);
                uint4 v0 = ptr4[0], v1 = ptr4[1];
                const uint16_t* u0 = reinterpret_cast<const uint16_t*>(&v0);
                const uint16_t* u1 = reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float f0 = bf16_to_f32(u0[j]);
                    float f1 = bf16_to_f32(u1[j]);
                    smem_X[r_load][c16_load + j]     = f0;
                    smem_X[r_load][c16_load + 8 + j] = f1;
                    load_sq_part += f0 * f0 + f1 * f1;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) smem_X[r_load][c16_load + j] = 0.f;
            }

            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int idx4 = tid + i * 256;
                int wn = idx4 >> 5;
                int wc = (idx4 & 31) << 2;
                const float* wp = &W_mod[static_cast<size_t>(wn) * K_DIM + k_off + wc];
                smem_W[wn][wc + 0] = wp[0];
                smem_W[wn][wc + 1] = wp[1];
                smem_W[wn][wc + 2] = wp[2];
                smem_W[wn][wc + 3] = wp[3];
            }
            __syncthreads();

            int n0 = n_grp * 3;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float x = smem_X[m_loc][k];
                acc0 += x * smem_W[n0 + 0][k];
                acc1 += x * smem_W[n0 + 1][k];
                acc2 += x * smem_W[n0 + 2][k];
            }
            __syncthreads();
        }
        smem_sq[c_chunk][r_load] = load_sq_part;
        __syncthreads();
        float total_sq = (smem_sq[0][m_loc] + smem_sq[1][m_loc]) + (smem_sq[2][m_loc] + smem_sq[3][m_loc])
                       + (smem_sq[4][m_loc] + smem_sq[5][m_loc]) + (smem_sq[6][m_loc] + smem_sq[7][m_loc]);
        float z = rsqrtf(total_sq * (1.f / K_DIM) + 1e-6f);
        if (row < rows) {
            int n0 = n_grp * 3;
            H[row * 24 + n0 + 0] = acc0 * z;
            H[row * 24 + n0 + 1] = acc1 * z;
            H[row * 24 + n0 + 2] = acc2 * z;
        }
    } else {
        if (row < rows) {
            int grp = int(row >= s0) + int(row >= s0 + s1);
            const float* W_mod = W + static_cast<size_t>(grp) * 24 * K_DIM;
            int n0 = n_grp * 3;
            const __nv_bfloat16* s_row = S + static_cast<size_t>(row) * K_DIM;
            float sq = 0.f;
            for (int k = 0; k < K_DIM; ++k) {
                float x = __bfloat162float(s_row[k]);
                sq += x * x;
                acc0 += x * W_mod[(n0 + 0) * K_DIM + k];
                acc1 += x * W_mod[(n0 + 1) * K_DIM + k];
                acc2 += x * W_mod[(n0 + 2) * K_DIM + k];
            }
            float z = rsqrtf(sq * (1.f / K_DIM) + 1e-6f);
            H[row * 24 + n0 + 0] = acc0 * z;
            H[row * 24 + n0 + 1] = acc1 * z;
            H[row * 24 + n0 + 2] = acc2 * z;
        }
    }
}

// ---------------- 4. Fused Sinkhorn(20, eps=1e-12) + pre/post + mix4 ----------------
// Step A: Sinkhorn kernel (1 warp = 32 threads handles 2 rows, or 1 thread per row since 4x4=16 floats!)
__global__ void __launch_bounds__(128) mhc_sinkhorn_kernel(
    const float* __restrict__ H,
    const float* __restrict__ BIAS,
    __nv_bfloat16* __restrict__ PRE_OUT,
    __nv_bfloat16* __restrict__ POST_OUT,
    __nv_bfloat16* __restrict__ RES_OUT,
    int rows, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const float* hr = H + r * 24;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float pv = 1.f / (1.f + expf(-(hr[j] + BIAS[j])));
        PRE_OUT[r * 4 + j] = __float2bfloat16_rn(pv);
        float qv = 2.f / (1.f + expf(-(hr[4 + j] + BIAS[4 + j])));
        POST_OUT[r * 4 + j] = __float2bfloat16_rn(qv);
    }

    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float mx = -1e38f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = hr[8 + i * 4 + j] + BIAS[8 + i * 4 + j];
            m[i][j] = v;
            mx = fmaxf(mx, v);
        }
        float sm = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = expf(m[i][j] - mx);
            sm += m[i][j];
        }
        float inv_s = 1.f / sm;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = m[i][j] * inv_s + eps;
        }
    }

    #pragma unroll
    for (int it = 0; it < 20; ++it) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float cs = (m[0][j] + m[1][j]) + (m[2][j] + m[3][j]) + eps;
            float inv_c = 1.f / cs;
            m[0][j] *= inv_c; m[1][j] *= inv_c; m[2][j] *= inv_c; m[3][j] *= inv_c;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rs = (m[i][0] + m[i][1]) + (m[i][2] + m[i][3]) + eps;
            float inv_r = 1.f / rs;
            m[i][0] *= inv_r; m[i][1] *= inv_r; m[i][2] *= inv_r; m[i][3] *= inv_r;
        }
    }

    __nv_bfloat16* dst = RES_OUT + r * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dst[i * 4 + j] = __float2bfloat16_rn(m[i][j]);
}

// ---------------- 5. Fused Router Top-8 + Gather + L1 Normalize ----------------
// Input: raw_logits [H, S, 256] float32, expert_bias [H, 256] float32
// Output: probs [H, S, 8] float32, ids [H, S, 8] int64
// 1 warp (32 lanes) per (h, s) row; each lane holds 8 experts!
__global__ void __launch_bounds__(256, 4) route_top8_kernel(
    const float* __restrict__ LOGITS,
    const float* __restrict__ BIAS,
    float* __restrict__ PROBS,
    int64_t* __restrict__ IDS,
    int H, int S, float route_scale) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_rows = H * S;
    if (warp_global >= total_rows) return;
    const int lane = threadIdx.x & 31;

    const int h = warp_global / S;
    const float* row_logits = LOGITS + static_cast<size_t>(warp_global) * 256;
    const float* h_bias = BIAS + h * 256;

    float sc[8];
    float bi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 32;
        float s_val = 1.f / (1.f + expf(-row_logits[e]));
        sc[i] = s_val;
        bi[i] = s_val + h_bias[e];
    }

    float sel_score[8];
    int sel_id[8];
    float sum_p = 0.f;

    // Pick top-8 iteratively across the 32 lanes (tie-break: smaller expert index wins, matching PyTorch topk)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1e38f;
        int best_i = 256;
        float best_s = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 32;
            if (bi[i] > best_v || (bi[i] == best_v && e < best_i)) {
                best_v = bi[i];
                best_i = e;
                best_s = sc[i];
            }
        }
        // Warp-wide argmax with deterministic index tie-break
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_s = os;
            }
        }
        sel_id[k] = best_i;
        sel_score[k] = best_s;
        sum_p += best_s;
        // Mask out winning element
        if ((best_i & 31) == lane) {
            bi[best_i >> 5] = -1e38f;
        }
    }

    if (lane < 8) {
        float norm = route_scale / fmaxf(sum_p, 1e-12f);
        PROBS[static_cast<size_t>(warp_global) * 8 + lane] = sel_score[lane] * norm;
        IDS[static_cast<size_t>(warp_global) * 8 + lane] = static_cast<int64_t>(sel_id[lane]);
    }
}

// ---------------- 6. Fused In-Register 8-Element Sort + Weighted Combine ----------------
// Eliminates 288 PyTorch radix sorts (inverse.view(rows, 8).sort(dim=1)) per step!
// Exact same k=0..7 FP32 accumulation order -> diff_bits == 0!
__global__ void __launch_bounds__(128, 8) combine_nosort_kernel(
    const uint2* __restrict__ V,       // [rows * 8, 512/4] bf16x4
    const float* __restrict__ P,       // [rows * 8] float32 probs
    const int64_t* __restrict__ INV,   // [rows * 8] int64 inverse indices
    uint2* __restrict__ Y,             // [rows, H, 512/4] bf16x4
    int head, int H) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (each handles 4 bf16 = 512 cols)

    __shared__ int s_pos[8];
    __shared__ float s_prob[8];

    if (tid == 0) {
        int p[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) p[k] = static_cast<int>(INV[row * 8 + k]);
        // Optimal 19-comparator sorting network for 8 ints
        #define SWAP(a, b) do { int lo = p[a] < p[b] ? p[a] : p[b]; int hi = p[a] < p[b] ? p[b] : p[a]; p[a] = lo; p[b] = hi; } while(0)
        SWAP(0, 2); SWAP(1, 3); SWAP(4, 6); SWAP(5, 7);
        SWAP(0, 4); SWAP(1, 5); SWAP(2, 6); SWAP(3, 7);
        SWAP(0, 1); SWAP(2, 3); SWAP(4, 5); SWAP(6, 7);
        SWAP(2, 4); SWAP(3, 5);
        SWAP(1, 4); SWAP(3, 6);
        SWAP(1, 2); SWAP(3, 4); SWAP(5, 6);
        #undef SWAP
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_pos[k] = p[k];
            s_prob[k] = P[p[k]];
        }
    }
    __syncthreads();

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int pos = s_pos[k];
        float w = s_prob[k];
        uint2 v = V[static_cast<size_t>(pos) * 128 + tid];
        a0 += bf16_to_f32(v.x & 0xFFFF) * w;
        a1 += bf16_to_f32(v.x >> 16)    * w;
        a2 += bf16_to_f32(v.y & 0xFFFF) * w;
        a3 += bf16_to_f32(v.y >> 16)    * w;
    }

    uint2 out;
    out.x = f32x2_to_bf16x2(a0, a1);
    out.y = f32x2_to_bf16x2(a2, a3);
    Y[(static_cast<size_t>(row) * H + head) * 128 + tid] = out;
}

// ---------------- 7. Single-Pass Permute [S, H, D] BF16 -> [H, S, D] FP32 (D=512, H=8) ----------------
// Eliminates intermediate [H, S, D] BF16 allocation + 2nd memory pass in router (0-bit diff)!
__global__ void __launch_bounds__(256, 4) permute_shd_bf16_to_hsd_f32_kernel(
    const uint2* __restrict__ X,   // [S, H, 512/4] bf16x4
    float4* __restrict__ Y,        // [H, S, 512/4] float4
    int S, int H) {
    // 128 threads per 512-dim row; 256 threads = 2 (s, h) rows per block
    const int row_pair = blockIdx.x * 2 + (threadIdx.x >> 7);
    if (row_pair >= S * H) return;
    const int lane = threadIdx.x & 127;
    const int s = row_pair / H;
    const int h = row_pair - s * H;

    uint2 v = X[static_cast<size_t>(row_pair) * 128 + lane];
    float4 out;
    out.x = bf16_to_f32(v.x & 0xFFFF);
    out.y = bf16_to_f32(v.x >> 16);
    out.z = bf16_to_f32(v.y & 0xFFFF);
    out.w = bf16_to_f32(v.y >> 16);
    Y[(static_cast<size_t>(h) * S + s) * 128 + lane] = out;
}

} // namespace

extern "C" {

void launch_unpack_cs(
    const void* P, const void* S, const void* G, void* Y,
    uint64_t num_packed_bytes, uint32_t N, uint32_t K2, uint32_t g_numel,
    cudaStream_t stream) {
    uint64_t total_vec16 = num_packed_bytes >> 4;
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((total_vec16 + threads - 1) / threads);
    unpack_nvfp4_cs_kernel<<<blocks, threads, 0, stream>>>(
        (const uint8_t*)P, (const uint8_t*)S, (const float*)G, (uint8_t*)Y,
        total_vec16, N, K2, g_numel > 1 ? 1u : 0u);
}

void launch_rms6144_bf16(
    const void* X, const void* W, void* Y,
    int rows, int s0, int s1, int multi, float eps, cudaStream_t stream) {
    rms6144_bf16_kernel<<<rows, 256, 0, stream>>>(
        (const uint2*)X, (const float*)W, (uint2*)Y, s0, s1, multi, eps);
}

void launch_mhc_proj_sinkhorn(
    const void* S, const void* INV, const void* W, const void* BIAS,
    void* H_BUF, void* PRE_OUT, void* POST_OUT, void* RES_OUT,
    int rows, int s0, int s1, int multi, float eps, cudaStream_t stream) {
    int blocks_proj = (rows + 31) / 32;
    mhc_proj_normed_kernel<<<blocks_proj, 256, 0, stream>>>(
        (const __nv_bfloat16*)S, (const float*)INV, (const float*)W, (float*)H_BUF,
        rows, s0, s1, multi);
    int blocks_sh = (rows + 127) / 128;
    mhc_sinkhorn_kernel<<<blocks_sh, 128, 0, stream>>>(
        (const float*)H_BUF, (const float*)BIAS,
        (__nv_bfloat16*)PRE_OUT, (__nv_bfloat16*)POST_OUT, (__nv_bfloat16*)RES_OUT,
        rows, eps);
}

void launch_mhc_1pass_sinkhorn(
    const void* S, const void* W, const void* BIAS,
    void* H_BUF, void* PRE_OUT, void* POST_OUT, void* RES_OUT,
    int rows, int s0, int s1, int multi, float eps, cudaStream_t stream) {
    int blocks_proj = (rows + 31) / 32;
    mhc_norm_proj_1pass_kernel<<<blocks_proj, 256, 0, stream>>>(
        (const __nv_bfloat16*)S, (const float*)W, (float*)H_BUF,
        rows, s0, s1, multi);
    int blocks_sh = (rows + 127) / 128;
    mhc_sinkhorn_kernel<<<blocks_sh, 128, 0, stream>>>(
        (const float*)H_BUF, (const float*)BIAS,
        (__nv_bfloat16*)PRE_OUT, (__nv_bfloat16*)POST_OUT, (__nv_bfloat16*)RES_OUT,
        rows, eps);
}

void launch_route_top8(
    const void* LOGITS, const void* BIAS, void* PROBS, void* IDS,
    int H, int S, float route_scale, cudaStream_t stream) {
    int total_rows = H * S;
    int warps_per_block = 8; // 256 threads
    int blocks = (total_rows + warps_per_block - 1) / warps_per_block;
    route_top8_kernel<<<blocks, 256, 0, stream>>>(
        (const float*)LOGITS, (const float*)BIAS, (float*)PROBS, (int64_t*)IDS,
        H, S, route_scale);
}

void launch_combine_nosort(
    const void* V, const void* P, const void* INV, void* Y,
    int rows, int head, int H, cudaStream_t stream) {
    combine_nosort_kernel<<<rows, 128, 0, stream>>>(
        (const uint2*)V, (const float*)P, (const int64_t*)INV, (uint2*)Y, head, H);
}

void launch_permute_bf16_to_f32(
    const void* X, void* Y, int S, int H, cudaStream_t stream) {
    int blocks = (S * H + 1) / 2;
    permute_shd_bf16_to_hsd_f32_kernel<<<blocks, 256, 0, stream>>>(
        (const uint2*)X, (float4*)Y, S, H);
}

struct ODirectPiece {
    size_t file_off;
    size_t buf_off;
    size_t valid_len;
    size_t aligned_len;
};

struct ODirectCtx {
    int fd;
    uint8_t* buf;
    const ODirectPiece* pieces;
    size_t n_pieces;
    std::atomic<size_t> next_idx;
    std::atomic<int> err;
};

struct ODirectPool {
    // cv_done releases mtx while a caller waits. Serialize dispatch separately
    // so a second reader cannot replace cur_ctx or active during that wait.
    std::mutex dispatch;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv_start = PTHREAD_COND_INITIALIZER;
    pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
    std::vector<pthread_t> workers;
    int n_workers = 0;
    uint64_t gen = 0;
    int active = 0;
    ODirectCtx* cur_ctx = nullptr;

    static void* loop(void* arg) {
        ODirectPool* pool = reinterpret_cast<ODirectPool*>(arg);
        uint64_t seen_gen = 0;
        while (true) {
            ODirectCtx* ctx = nullptr;
            pthread_mutex_lock(&pool->mtx);
            while (pool->gen == seen_gen) {
                pthread_cond_wait(&pool->cv_start, &pool->mtx);
            }
            seen_gen = pool->gen;
            ctx = pool->cur_ctx;
            pthread_mutex_unlock(&pool->mtx);

            if (ctx != nullptr) {
                while (true) {
                    size_t i = ctx->next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= ctx->n_pieces) break;
                    const ODirectPiece& p = ctx->pieces[i];
                    ssize_t n = pread(ctx->fd, ctx->buf + p.buf_off, p.aligned_len, static_cast<off_t>(p.file_off));
                    if (n != static_cast<ssize_t>(p.valid_len)) {
                        ctx->err.store(1, std::memory_order_relaxed);
                        break;
                    }
                }
            }

            pthread_mutex_lock(&pool->mtx);
            if (--pool->active == 0) {
                pthread_cond_signal(&pool->cv_done);
            }
            pthread_mutex_unlock(&pool->mtx);
        }
        return nullptr;
    }

    void run(ODirectCtx* ctx, int nthreads) {
        std::lock_guard<std::mutex> owner(dispatch);
        pthread_mutex_lock(&mtx);
        if (n_workers < nthreads) {
            workers.resize(nthreads);
            for (int i = n_workers; i < nthreads; ++i) {
                if (pthread_create(&workers[i], nullptr, loop, this) != 0) break;
                ++n_workers;
            }
            if (n_workers == 0) {
                ctx->err.store(-3);
                pthread_mutex_unlock(&mtx);
                return;
            }
        }
        cur_ctx = ctx;
        active = n_workers;
        ++gen;
        pthread_cond_broadcast(&cv_start);
        while (active > 0) {
            pthread_cond_wait(&cv_done, &mtx);
        }
        cur_ctx = nullptr;
        pthread_mutex_unlock(&mtx);
    }
};

static ODirectPool g_odirect_pool;

int fast_odirect_read_compact(
    const char* path, void* buf,
    const uint64_t* starts, const uint64_t* ends, const uint64_t* dst_offs,
    int n_spans, uint64_t chunk_bytes, int nthreads) {
    if (n_spans <= 0 || chunk_bytes == 0 || nthreads <= 0) return -1;
    std::vector<ODirectPiece> pieces;
    pieces.reserve(4096);
    for (int s = 0; s < n_spans; ++s) {
        size_t a = static_cast<size_t>(starts[s]);
        size_t b = static_cast<size_t>(ends[s]);
        size_t d0 = dst_offs ? static_cast<size_t>(dst_offs[s]) : a;
        for (size_t p = a; p < b; p += static_cast<size_t>(chunk_bytes)) {
            size_t end = (p + chunk_bytes < b) ? (p + static_cast<size_t>(chunk_bytes)) : b;
            size_t vlen = end - p;
            size_t alen = (vlen + 4095u) & ~size_t(4095u);
            pieces.push_back(ODirectPiece{p, d0 + (p - a), vlen, alen});
        }
    }
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -2;
    ODirectCtx ctx;
    ctx.fd = fd;
    ctx.buf = reinterpret_cast<uint8_t*>(buf);
    ctx.pieces = pieces.data();
    ctx.n_pieces = pieces.size();
    ctx.next_idx.store(0);
    ctx.err.store(0);
    g_odirect_pool.run(&ctx, nthreads);
    close(fd);
    return ctx.err.load();
}

int fast_odirect_read_spans(
    const char* path, void* buf,
    const uint64_t* starts, const uint64_t* ends,
    int n_spans, uint64_t chunk_bytes, int nthreads) {
    return fast_odirect_read_compact(path, buf, starts, ends, nullptr, n_spans, chunk_bytes, nthreads);
}

} // extern "C"
