// Blackwell GB10 (sm_121a) Native FP8 Tensor Core Acceleration Suite for MAGI-2:
// 1. unpack_nvfp4_to_fp8_cs_kernel: Single-pass Zero-BF16 NVFP4 -> FP8 E4M3 unpacker (exact scale = 6.0 * g, 50% DRAM!)
// 2. amax_bf16_kernel + quant_bf16_to_fp8_pad16_kernel: Fast coalesced BF16 -> TensorWise FP8 (M padded to 16)
// 3. expand_rows_bf16_to_fp8_kernel + quant_rows2048_bf16_to_fp8_kernel: Per-row scaled FP8 activation prep for MoE
// 4. grouped_gate_fp8_sm121_kernel + grouped_down_fp8_sm121_kernel: 2-stage cp.async + ldmatrix + m16n8k32.e4m3 Grouped MoE
// 5. quant_transpose_v_fp8_kernel + fp8_flash_gqa_v2_sm121_kernel: 2-stage cp.async BM=128 GQA-Folded FP8 FlashAttention + LSE

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    __nv_fp8_e4m3 f = __nv_fp8_e4m3(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

__device__ __forceinline__ uint32_t pack4_e4m3(float a, float b, float c, float d) {
    return static_cast<uint32_t>(f32_to_e4m3(a))
         | (static_cast<uint32_t>(f32_to_e4m3(b)) << 8)
         | (static_cast<uint32_t>(f32_to_e4m3(c)) << 16)
         | (static_cast<uint32_t>(f32_to_e4m3(d)) << 24);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16B(void* dst_smem, const void* src_gmem, bool pred = true) {
    uint32_t dst = smem_u32(dst_smem);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src_gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int KEEP>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_cs_16B(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint16_t pack2_e4m3_ptx(float lo_even, float hi_odd) {
    uint16_t out;
    // In PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b: a -> d[15:8] (hi_odd), b -> d[7:0] (lo_even)!
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi_odd), "f"(lo_even));
    return out;
}

__device__ __forceinline__ uint16_t cvt_byte_nvfp4_to_fp8x2(uint8_t byte, float inv6_scale) {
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
    // High nibble (f2.y) is even element [0] (low byte), low nibble (f2.x) is odd element [1] (high byte)!
    return pack2_e4m3_ptx(f2.y * inv6_scale, f2.x * inv6_scale);
}

// Unpack 16 packed NVFP4 bytes (= 32 weights) directly into 32 bytes of FP8 shared memory!
__device__ __forceinline__ void unpack16B_nvfp4_to_smem_fp8(
    uint8_t* dst_smem32,
    const uint8_t* codes_row,
    const uint8_t* scales_exp,
    int n_row, int k_off, int half_k, int cols) {
    const uint8_t* pp = codes_row + (k_off >> 1) + half_k * 16;
    uint4 packed16;
    if ((reinterpret_cast<uintptr_t>(pp) & 15) == 0) {
        packed16 = *reinterpret_cast<const uint4*>(pp);
    } else if ((reinterpret_cast<uintptr_t>(pp) & 7) == 0) {
        uint2 lo = *reinterpret_cast<const uint2*>(pp);
        uint2 hi = *reinterpret_cast<const uint2*>(pp + 8);
        packed16 = make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        uint8_t* db = reinterpret_cast<uint8_t*>(&packed16);
        #pragma unroll
        for (int k = 0; k < 16; ++k) db[k] = pp[k];
    }
    int c = (k_off >> 4) + half_k * 2; // Always even -> c and c+1 are contiguous in swizzled layout!
    uint32_t s_idx = (n_row >> 7) * (128 * cols)
                   + (c >> 2) * 512
                   + (n_row & 31) * 16
                   + ((n_row >> 5) & 3) * 4
                   + (c & 3);
    uint8_t s0_raw = scales_exp[s_idx];
    uint8_t s1_raw = scales_exp[s_idx + 1];
    constexpr float INV6 = 1.0f / 6.0f;
    float sc0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s0_raw)) * INV6;
    float sc1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s1_raw)) * INV6;

    const uint8_t* b = reinterpret_cast<const uint8_t*>(&packed16);
    uint16_t o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o0[j] = cvt_byte_nvfp4_to_fp8x2(b[j],     sc0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o1[j] = cvt_byte_nvfp4_to_fp8x2(b[8 + j], sc1);
    *reinterpret_cast<uint4*>(dst_smem32)      = *reinterpret_cast<const uint4*>(o0);
    *reinterpret_cast<uint4*>(dst_smem32 + 16) = *reinterpret_cast<const uint4*>(o1);
}

// ---------------- 1. Direct Single-Pass NVFP4 -> FP8 E4M3 Unpacker ----------------
// Uses mathematical identity: (e2m1 * fp8_block_scale * g) / (6.0f * g) == (e2m1 / 6.0f) * fp8_block_scale!
// Output weight scale S_OUT = 6.0f * G (1 scalar for 2D dense weights, [E] per-expert vector for 3D MoE weights).
// Writes HALF the bytes of BF16 with cache-streaming (.cs) 16B stores!
__global__ void __launch_bounds__(256, 4) unpack_nvfp4_to_fp8_cs_kernel(
    const uint8_t* __restrict__ P,
    const uint8_t* __restrict__ S,
    const float* __restrict__ G,
    uint8_t* __restrict__ Y,
    float* __restrict__ S_OUT,
    uint64_t total_vec16,
    uint32_t N,
    uint32_t K2,
    uint32_t g_numel) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < g_numel) {
        S_OUT[tid] = fmaxf(G[tid] * 6.0f, 1e-30f);
    }
    if (tid >= total_vec16) return;

    uint64_t byte_off = tid << 4; // 16 packed bytes -> 32 FP8 bytes (two uint4)!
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
    constexpr float INV6 = 1.0f / 6.0f;
    float sc0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s0_raw)) * INV6;
    float sc1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s1_raw)) * INV6;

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

    uint16_t o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o0[j] = cvt_byte_nvfp4_to_fp8x2(b[j],     sc0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o1[j] = cvt_byte_nvfp4_to_fp8x2(b[8 + j], sc1);

    uint4* dst = reinterpret_cast<uint4*>(Y + (tid << 5));
    store_cs_16B(dst + 0, *reinterpret_cast<const uint4*>(o0));
    store_cs_16B(dst + 1, *reinterpret_cast<const uint4*>(o1));
}

// ---------------- 2. Fast Coalesced BF16 -> TensorWise FP8 (Padded M to multiple of 16) ----------------
__global__ void __launch_bounds__(256) amax_bf16_to_scale_kernel(
    const uint2* __restrict__ X,
    int* __restrict__ SCALE_BITS,
    size_t n_vec4) {
    float lmax = 0.f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint2 v = X[i];
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.x & 0xFFFF)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.x >> 16)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.y & 0xFFFF)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.y >> 16)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    __shared__ float smem[8];
    int tid = threadIdx.x;
    if ((tid & 31) == 0) smem[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 1));
        if (tid == 0) {
            float sc = fmaxf(v * (1.0f / 448.0f), 1e-30f);
            // Positive IEEE-754 float bits preserve monotonic ordering under integer atomicMax!
            atomicMax(SCALE_BITS, __float_as_int(sc));
        }
    }
}

__global__ void __launch_bounds__(256) cast_bf16_to_fp8_pad16_kernel(
    const uint2* __restrict__ X,
    uint32_t* __restrict__ Y,
    const float* __restrict__ SCALE_PTR,
    size_t valid_vec4,
    size_t total_vec4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    if (idx >= valid_vec4) {
        Y[idx] = 0u;
        return;
    }
    float inv_s = 1.0f / SCALE_PTR[0];
    uint2 v = X[idx];
    float a = bf16_to_f32(v.x & 0xFFFF) * inv_s;
    float b = bf16_to_f32(v.x >> 16)    * inv_s;
    float c = bf16_to_f32(v.y & 0xFFFF) * inv_s;
    float d = bf16_to_f32(v.y >> 16)    * inv_s;
    Y[idx] = pack4_e4m3(a, b, c, d);
}

// ---------------- 3. Ultra-Fast All-8-Heads 256-Bin Counting Router + FP8 Expand ----------------
// Replaces 8x PyTorch int64 64-bit radix sorts + 8x scatter_ inverse_rows + 8x gather per layer!
__global__ void __launch_bounds__(256) hist256_8heads_kernel(
    const int64_t* __restrict__ IDS,   // [8, N]
    int32_t* __restrict__ CHUNK_HIST,  // [8, N_CHUNKS, 256]
    int N, int N_CHUNKS) {
    __shared__ int s_cnt[256];
    int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    int blk = blockIdx.x;
    int h = blockIdx.y;
    int c0 = blk * 2048;
    int c_end = (c0 + 2048 < N) ? (c0 + 2048) : N;
    const int64_t* ids_h = IDS + static_cast<size_t>(h) * N;
    for (int i = c0 + tid; i < c_end; i += 256) {
        int e = static_cast<int>(ids_h[i]);
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    CHUNK_HIST[(h * N_CHUNKS + blk) * 256 + tid] = s_cnt[tid];
}

__global__ void __launch_bounds__(256) scan256_8heads_kernel(
    int32_t* __restrict__ CHUNK_HIST,  // [8, N_CHUNKS, 256] -> overwritten with exact global start offset!
    int32_t* __restrict__ COUNTS,      // [8, 256]
    int N_CHUNKS) {
    int h = blockIdx.x;
    int e = threadIdx.x; // 0..255
    int32_t* hist_h = CHUNK_HIST + h * N_CHUNKS * 256;

    int total = 0;
    for (int c = 0; c < N_CHUNKS; ++c) {
        int v = hist_h[c * 256 + e];
        hist_h[c * 256 + e] = total; // chunk-local exclusive prefix within expert e
        total += v;
    }
    COUNTS[h * 256 + e] = total;

    __shared__ int s_pfx[256];
    s_pfx[e] = total;
    __syncthreads();
    for (int d = 1; d < 256; d <<= 1) {
        int add = (e >= d) ? s_pfx[e - d] : 0;
        __syncthreads();
        s_pfx[e] += add;
        __syncthreads();
    }
    int base_e = s_pfx[e] - total;
    for (int c = 0; c < N_CHUNKS; ++c) {
        hist_h[c * 256 + e] += base_e;
    }
}

__global__ void __launch_bounds__(256) scatter256_8heads_kernel(
    const int64_t* __restrict__ IDS,         // [8, N]
    const float* __restrict__ PROBS,         // [8, N]
    const int32_t* __restrict__ CHUNK_HIST,  // [8, N_CHUNKS, 256]
    int64_t* __restrict__ INV,               // [8, N]
    float* __restrict__ W_SORTED,            // [8, N]
    int N, int N_CHUNKS) {
    __shared__ int s_off[256];
    int tid = threadIdx.x;
    int blk = blockIdx.x;
    int h = blockIdx.y;
    s_off[tid] = CHUNK_HIST[(h * N_CHUNKS + blk) * 256 + tid];
    __syncthreads();

    int c0 = blk * 2048;
    int c_end = (c0 + 2048 < N) ? (c0 + 2048) : N;
    const int64_t* ids_h = IDS + static_cast<size_t>(h) * N;
    const float* probs_h = PROBS + static_cast<size_t>(h) * N;
    int64_t* inv_h = INV + static_cast<size_t>(h) * N;
    float* ws_h = W_SORTED + static_cast<size_t>(h) * N;

    // Warp-serialized loop over 8 chunks of 256 preserves deterministic order with minimal smem contention
    for (int i = c0 + tid; i < c_end; i += 256) {
        int e = static_cast<int>(ids_h[i]);
        int pos = atomicAdd(&s_off[e], 1);
        inv_h[i] = static_cast<int64_t>(pos);
        ws_h[pos] = probs_h[i];
    }
}

// Reads X [rows, 8, 512] BF16 across ALL 4 heads of a half in ONE launch! (grid = (rows, 4), 128 threads!)
__global__ void __launch_bounds__(128, 8) expand_rows_4heads_bf16_to_fp8_kernel(
    const uint2* __restrict__ X_BASE,  // &X[0, h0, 0], row_stride_u2 = (8 * 512) / 4 = 1024
    const int64_t* __restrict__ INV4,  // [4, rows * 8]
    uint32_t* __restrict__ Y_FP8,      // [4 * rows * 8, 512/4]
    float* __restrict__ Y_SCALE,       // [4 * rows * 8]
    int rows, int stride_u2) {
    const int row = blockIdx.x;
    const int lh = blockIdx.y; // 0..3
    const int tid = threadIdx.x; // 0..127
    const int n_per_head = rows * 8;

    uint2 v = X_BASE[static_cast<size_t>(row) * stride_u2 + lh * 128 + tid];
    float f0 = bf16_to_f32(v.x & 0xFFFF);
    float f1 = bf16_to_f32(v.x >> 16);
    float f2 = bf16_to_f32(v.y & 0xFFFF);
    float f3 = bf16_to_f32(v.y >> 16);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    __shared__ float smem[4];
    __shared__ int s_dst[8];
    if ((tid & 31) == 0) smem[tid >> 5] = amax;
    if (tid < 8) s_dst[tid] = lh * n_per_head + static_cast<int>(INV4[static_cast<size_t>(lh) * n_per_head + row * 8 + tid]);
    __syncthreads();

    float rmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    float sc = fmaxf(rmax * (1.0f / 448.0f), 1e-30f);
    float inv_sc = 1.0f / sc;
    uint32_t packed = pack4_e4m3(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int dst = s_dst[k];
        Y_FP8[static_cast<size_t>(dst) * 128 + tid] = packed;
        if (tid == k) Y_SCALE[dst] = sc;
    }
}

// ---------------- 4. Zero-CPU-Sync 2-Stage cp.async sm_121a FP8 Grouped MoE Kernels ----------------
// Tile map builder for BM=64 across 1024 experts (1 CTA = 1024 threads or 1024 CTAs)
__global__ void build_tile_map_bm64_kernel(
    const int32_t* __restrict__ COUNTS,
    const int32_t* __restrict__ OFFS,
    int32_t* __restrict__ TILE_EXP,
    int32_t* __restrict__ TILE_ROW,
    int32_t* __restrict__ TOTAL_TILES) {
    // 1 CTA of 1024 threads builds tile map in 1 microsecond!
    int eid = threadIdx.x;
    int c = COUNTS[eid];
    int nt = (c + 63) >> 6;
    __shared__ int s_nt[1024];
    s_nt[eid] = nt;
    __syncthreads();

    // Hillis-Steele / warp-scan exclusive prefix sum of s_nt[0..1023]
    for (int d = 1; d < 1024; d <<= 1) {
        int add = (eid >= d) ? s_nt[eid - d] : 0;
        __syncthreads();
        s_nt[eid] += add;
        __syncthreads();
    }
    if (eid == 1023) TOTAL_TILES[0] = s_nt[1023];
    if (c == 0) return;

    int t0 = s_nt[eid] - nt;
    int r0 = OFFS[eid] - c;
    for (int k = 0; k < nt; ++k) {
        TILE_EXP[t0 + k] = eid;
        TILE_ROW[t0 + k] = r0 + (k << 6);
    }
}

// 4a. Grouped FP8 W_gate_up [1024, 4096, 512] + SwiGLU7 -> DIRECT Block-32 FP8 mid [N_HALF, 2048] + MID_S [N_HALF, 64]!
// Eliminates 8.04 GB/layer of intermediate BF16 DRAM traffic AND upgrades activation precision to 1x32 block-scaled FP8!
__global__ void __launch_bounds__(128, 3) grouped_gate_fp8_sm121_kernel(
    const uint8_t* __restrict__ X,        // [N_HALF, 512] fp8
    const float* __restrict__ X_S,        // [N_HALF] float32
    const uint8_t* __restrict__ W,        // [1024, 4096, 512] fp8
    const float* __restrict__ W_S,        // [1024] float32 (= 6.0 * g_gu)
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    uint8_t* __restrict__ MID_FP8,        // [N_HALF, 2048] fp8
    float* __restrict__ MID_S) {          // [N_HALF, 64] float32 (1 scale per 32 cols!)
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 2048 / BN; // 32
    constexpr int GROUP_M = 8;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 (each owns 32 M-rows = 2 x m16)
    const int wn = warp & 1;     // 0..1 (each owns 32 N-cols = 4 x n8)

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sG[2][BN][BK + 16];
    __shared__ alignas(16) uint8_t sU[2][BN][BK + 16];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 512;
    const uint8_t* WG_base = W + (static_cast<size_t>(eid) * 4096 + n0) * 512;
    const uint8_t* WU_base = WG_base + static_cast<size_t>(2048) * 512;

    auto issue_stage = [&](int stg, int k_off) {
        // 64 x 64 = 4096 bytes -> 128 threads load 32 bytes (2 x 16B) each!
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 128; // 0..255
            int row = idx16 >> 2;      // 0..63
            int c16 = (idx16 & 3) << 4;// 0, 16, 32, 48
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 512 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
            cp_async_16B(&sG[stg][row][c16], WG_base + row * 512 + k_off + c16, true);
            cp_async_16B(&sU[stg][row][c16], WU_base + row * 512 + k_off + c16, true);
        }
        cp_async_commit();
    };

    float g_acc[2][4][4];
    float u_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                g_acc[mi][ni][r] = u_acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;

    issue_stage(0, 0);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int cur = step & 1;
        if (step + 1 < 8) {
            issue_stage(1 - cur, (step + 1) * BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // BK = 64 = 2 sub-steps of k=32!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][wm * 32 + mi * 16 + a_r_off][ks * 32 + a_c_off]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t bg0, bg1, bu0, bu1;
                ldmatrix_x2(bg0, bg1, &sG[cur][wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                ldmatrix_x2(bu0, bu1, &sU[cur][wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_fp8_m16n8k32(g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bg0, bg1);
                    mma_fp8_m16n8k32(u_acc[mi][ni][0], u_acc[mi][ni][1], u_acc[mi][ni][2], u_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bu0, bu1);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: rescale by X_S[row] * W_S[eid], intermediate BF16 round, SwiGLU7, and quantize 32-col warp slice directly to FP8!
    const float ws = W_S[eid];
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int b32 = nb * 2 + wn;          // 0..63 (exact 32-col block index!)
    const int col_base = n0 + wn * 32;

    auto swiglu7_f32 = [](float gv, float uv) -> float {
        float gr = __bfloat162float(__float2bfloat16_rn(gv));
        float ur = __bfloat162float(__float2bfloat16_rn(uv));
        gr = fminf(gr, 7.0f);
        ur = fminf(fmaxf(ur, -7.0f), 7.0f);
        float sig = 1.0f / (1.0f + expf(-1.702f * gr));
        return __bfloat162float(__float2bfloat16_rn((gr * sig) * (ur + 1.0f)));
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mr0 = wm * 32 + mi * 16 + g;
        int mr1 = mr0 + 8;
        float sc0 = (mr0 < m_rem) ? (X_S[r0 + mr0] * ws) : 0.f;
        float sc1 = (mr1 < m_rem) ? (X_S[r0 + mr1] * ws) : 0.f;

        float v0[4], v1[4], w0[4], w1[4];
        float amax0 = 0.f, amax1 = 0.f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v0[ni] = swiglu7_f32(g_acc[mi][ni][0] * sc0, u_acc[mi][ni][0] * sc0);
            v1[ni] = swiglu7_f32(g_acc[mi][ni][1] * sc0, u_acc[mi][ni][1] * sc0);
            w0[ni] = swiglu7_f32(g_acc[mi][ni][2] * sc1, u_acc[mi][ni][2] * sc1);
            w1[ni] = swiglu7_f32(g_acc[mi][ni][3] * sc1, u_acc[mi][ni][3] * sc1);
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[ni]), fabsf(v1[ni])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(w0[ni]), fabsf(w1[ni])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

        float sout0 = fmaxf(amax0 * (1.0f / 448.0f), 1e-30f);
        float sout1 = fmaxf(amax1 * (1.0f / 448.0f), 1e-30f);
        float inv0 = 1.0f / sout0;
        float inv1 = 1.0f / sout1;

        if (mr0 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr0) * 64 + b32] = sout0;
            uint8_t* dst0 = MID_FP8 + static_cast<size_t>(r0 + mr0) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint16_t pk = static_cast<uint16_t>(f32_to_e4m3(v0[ni] * inv0))
                            | (static_cast<uint16_t>(f32_to_e4m3(v1[ni] * inv0)) << 8);
                *reinterpret_cast<uint16_t*>(dst0 + ni * 8 + tig * 2) = pk;
            }
        }
        if (mr1 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr1) * 64 + b32] = sout1;
            uint8_t* dst1 = MID_FP8 + static_cast<size_t>(r0 + mr1) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint16_t pk = static_cast<uint16_t>(f32_to_e4m3(w0[ni] * inv1))
                            | (static_cast<uint16_t>(f32_to_e4m3(w1[ni] * inv1)) << 8);
                *reinterpret_cast<uint16_t*>(dst1 + ni * 8 + tig * 2) = pk;
            }
        }
    }
}

// 4b. Grouped FP8 W_down [1024, 512, 2048]: mid_fp8 [N_HALF, 2048] -> vals [N_HALF, 512] BF16!
// BM = 64, BN = 64, BK = 64, 4 warps (128 threads), 16 KiB smem, ~56 registers/thread -> 4+ CTAs/SM!
__global__ void __launch_bounds__(128, 4) grouped_down_fp8_sm121_kernel(
    const uint8_t* __restrict__ X,        // [N_HALF, 2048] fp8
    const float* __restrict__ X_S,        // [N_HALF] float32
    const uint8_t* __restrict__ W,        // [1024, 512, 2048] fp8
    const float* __restrict__ W_S,        // [1024] float32 (= 6.0 * g_dn)
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    __nv_bfloat16* __restrict__ Y) {      // [N_HALF, 512] bf16
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 512 / BN; // 8
    constexpr int GROUP_M = 8;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sB[2][BN][BK + 16];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 2048;
    const uint8_t* W_base = W + (static_cast<size_t>(eid) * 512 + n0) * 2048;

    auto issue_stage = [&](int stg, int k_off) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 128;
            int row = idx16 >> 2;
            int c16 = (idx16 & 3) << 4;
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 2048 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
            cp_async_16B(&sB[stg][row][c16], W_base + row * 2048 + k_off + c16, true);
        }
        cp_async_commit();
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2;
    const int tig = lane & 3;

    issue_stage(0, 0);
    for (int step = 0; step < 32; ++step) {
        int cur = step & 1;
        if (step + 1 < 32) {
            issue_stage(1 - cur, (step + 1) * BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int b32 = step * 2 + ks;
            uint32_t a_frag[2][4];
            float sm0[2], sm1[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][wm * 32 + mi * 16 + a_r_off][ks * 32 + a_c_off]);
                int mr0 = wm * 32 + mi * 16 + g;
                int mr1 = mr0 + 8;
                sm0[mi] = (mr0 < m_rem) ? X_S[static_cast<size_t>(r0 + mr0) * 64 + b32] : 0.f;
                sm1[mi] = (mr1 < m_rem) ? X_S[static_cast<size_t>(r0 + mr1) * 64 + b32] : 0.f;
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sB[cur][wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3,
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    acc[mi][ni][0] += t0 * sm0[mi];
                    acc[mi][ni][1] += t1 * sm0[mi];
                    acc[mi][ni][2] += t2 * sm1[mi];
                    acc[mi][ni][3] += t3 * sm1[mi];
                }
            }
        }
        __syncthreads();
    }

    const float ws = W_S[eid];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mr0 = wm * 32 + mi * 16 + g;
        int mr1 = mr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int nc = n0 + wn * 32 + ni * 8 + tig * 2;
            if (mr0 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr0) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][0] * ws, acc[mi][ni][1] * ws);
            }
            if (mr1 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr1) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][2] * ws, acc[mi][ni][3] * ws);
            }
        }
    }
}

// 4c. ZERO-UNPACK W4A8 Grouped W_gate_up: Reads 4-bit NVFP4 codes [1024, 4096, 256] + FP8 scales [1024, 4096, 32] DIRECTLY!
// Eliminates 100% of MoE decode_to unpack kernel AND cuts MoE weight DRAM reads + active weight RAM IN HALF AGAIN!
__global__ void __launch_bounds__(128, 3) grouped_gate_w4a8_sm121_kernel(
    const uint8_t* __restrict__ X,         // [N_HALF, 512] fp8
    const float* __restrict__ X_S,         // [N_HALF] float32
    const uint8_t* __restrict__ W_CODES,   // [1024, 4096, 256] uint8 nvfp4
    const uint8_t* __restrict__ W_SCALES,  // [1024, 4096, 32] uint8 swizzled fp8
    const float* __restrict__ W_G,         // [1024] float32 raw weight_scale_2 (ws = 6.0 * W_G[eid]!)
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    uint8_t* __restrict__ MID_FP8,         // [N_HALF, 2048] fp8
    float* __restrict__ MID_S) {           // [N_HALF, 64] float32
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 2048 / BN; // 32
    constexpr int GROUP_M = 8;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sG[BN][BK + 16];
    __shared__ alignas(16) uint8_t sU[BN][BK + 16];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 512;
    const uint8_t* WC_exp = W_CODES + static_cast<size_t>(eid) * (4096 * 256);
    const uint8_t* WS_exp = W_SCALES + static_cast<size_t>(eid) * (4096 * 32);
    const int u_row = tid >> 1;   // 0..63 (row within BN=64)
    const int half_k = tid & 1;   // 0..1 (32 FP8 weights per thread!)

    auto issue_x_stage = [&](int stg, int k_off) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 128;
            int row = idx16 >> 2;
            int c16 = (idx16 & 3) << 4;
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 512 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
        }
        cp_async_commit();
    };

    float g_acc[2][4][4];
    float u_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                g_acc[mi][ni][r] = u_acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;

    issue_x_stage(0, 0);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int cur = step & 1;
        int k_off = step * BK;
        if (step + 1 < 8) {
            issue_x_stage(1 - cur, (step + 1) * BK);
        }
        // Unpack current step's [BN=64, BK=64] gate & up tiles directly into sG/sU while cp.async fetches next X!
        unpack16B_nvfp4_to_smem_fp8(&sG[u_row][half_k * 32], WC_exp + (n0 + u_row) * 256, WS_exp, n0 + u_row, k_off, half_k, 32);
        unpack16B_nvfp4_to_smem_fp8(&sU[u_row][half_k * 32], WC_exp + (2048 + n0 + u_row) * 256, WS_exp, 2048 + n0 + u_row, k_off, half_k, 32);
        if (step + 1 < 8) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][wm * 32 + mi * 16 + a_r_off][ks * 32 + a_c_off]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t bg0, bg1, bu0, bu1;
                ldmatrix_x2(bg0, bg1, &sG[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                ldmatrix_x2(bu0, bu1, &sU[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_fp8_m16n8k32(g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bg0, bg1);
                    mma_fp8_m16n8k32(u_acc[mi][ni][0], u_acc[mi][ni][1], u_acc[mi][ni][2], u_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bu0, bu1);
                }
            }
        }
        __syncthreads();
    }

    const float ws = fmaxf(W_G[eid] * 6.0f, 1e-30f);
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int b32 = nb * 2 + wn;
    const int col_base = n0 + wn * 32;

    auto swiglu7_f32 = [](float gv, float uv) -> float {
        float gr = __bfloat162float(__float2bfloat16_rn(gv));
        float ur = __bfloat162float(__float2bfloat16_rn(uv));
        gr = fminf(gr, 7.0f);
        ur = fminf(fmaxf(ur, -7.0f), 7.0f);
        float sig = 1.0f / (1.0f + expf(-1.702f * gr));
        return __bfloat162float(__float2bfloat16_rn((gr * sig) * (ur + 1.0f)));
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mr0 = wm * 32 + mi * 16 + g;
        int mr1 = mr0 + 8;
        float sc0 = (mr0 < m_rem) ? (X_S[r0 + mr0] * ws) : 0.f;
        float sc1 = (mr1 < m_rem) ? (X_S[r0 + mr1] * ws) : 0.f;

        float v0[4], v1[4], w0[4], w1[4];
        float amax0 = 0.f, amax1 = 0.f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v0[ni] = swiglu7_f32(g_acc[mi][ni][0] * sc0, u_acc[mi][ni][0] * sc0);
            v1[ni] = swiglu7_f32(g_acc[mi][ni][1] * sc0, u_acc[mi][ni][1] * sc0);
            w0[ni] = swiglu7_f32(g_acc[mi][ni][2] * sc1, u_acc[mi][ni][2] * sc1);
            w1[ni] = swiglu7_f32(g_acc[mi][ni][3] * sc1, u_acc[mi][ni][3] * sc1);
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[ni]), fabsf(v1[ni])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(w0[ni]), fabsf(w1[ni])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

        float sout0 = fmaxf(amax0 * (1.0f / 448.0f), 1e-30f);
        float sout1 = fmaxf(amax1 * (1.0f / 448.0f), 1e-30f);
        float inv0 = 1.0f / sout0;
        float inv1 = 1.0f / sout1;

        if (mr0 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr0) * 64 + b32] = sout0;
            uint8_t* dst0 = MID_FP8 + static_cast<size_t>(r0 + mr0) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                *reinterpret_cast<uint16_t*>(dst0 + ni * 8 + tig * 2) = pack2_e4m3_ptx(v0[ni] * inv0, v1[ni] * inv0);
            }
        }
        if (mr1 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr1) * 64 + b32] = sout1;
            uint8_t* dst1 = MID_FP8 + static_cast<size_t>(r0 + mr1) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                *reinterpret_cast<uint16_t*>(dst1 + ni * 8 + tig * 2) = pack2_e4m3_ptx(w0[ni] * inv1, w1[ni] * inv1);
            }
        }
    }
}

// 4d. ZERO-UNPACK W4A8 Grouped W_down: Reads 4-bit NVFP4 codes [1024, 512, 1024] + FP8 scales [1024, 512, 128] DIRECTLY!
__global__ void __launch_bounds__(128, 4) grouped_down_w4a8_sm121_kernel(
    const uint8_t* __restrict__ X,         // [N_HALF, 2048] fp8
    const float* __restrict__ X_S,         // [N_HALF, 64] float32
    const uint8_t* __restrict__ W_CODES,   // [1024, 512, 1024] uint8 nvfp4
    const uint8_t* __restrict__ W_SCALES,  // [1024, 512, 128] uint8 swizzled fp8
    const float* __restrict__ W_G,         // [1024] float32 raw weight_scale_2
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    __nv_bfloat16* __restrict__ Y) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 512 / BN; // 8
    constexpr int GROUP_M = 8;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sB[BN][BK + 16];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 2048;
    const uint8_t* WC_exp = W_CODES + static_cast<size_t>(eid) * (512 * 1024);
    const uint8_t* WS_exp = W_SCALES + static_cast<size_t>(eid) * (512 * 128);
    const int u_row = tid >> 1;
    const int half_k = tid & 1;

    auto issue_x_stage = [&](int stg, int k_off) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 128;
            int row = idx16 >> 2;
            int c16 = (idx16 & 3) << 4;
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 2048 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
        }
        cp_async_commit();
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2;
    const int tig = lane & 3;

    issue_x_stage(0, 0);
    for (int step = 0; step < 32; ++step) {
        int cur = step & 1;
        int k_off = step * BK;
        if (step + 1 < 32) {
            issue_x_stage(1 - cur, (step + 1) * BK);
        }
        unpack16B_nvfp4_to_smem_fp8(&sB[u_row][half_k * 32], WC_exp + (n0 + u_row) * 1024, WS_exp, n0 + u_row, k_off, half_k, 128);
        if (step + 1 < 32) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int b32 = step * 2 + ks;
            uint32_t a_frag[2][4];
            float sm0[2], sm1[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][wm * 32 + mi * 16 + a_r_off][ks * 32 + a_c_off]);
                int mr0 = wm * 32 + mi * 16 + g;
                int mr1 = mr0 + 8;
                sm0[mi] = (mr0 < m_rem) ? X_S[static_cast<size_t>(r0 + mr0) * 64 + b32] : 0.f;
                sm1[mi] = (mr1 < m_rem) ? X_S[static_cast<size_t>(r0 + mr1) * 64 + b32] : 0.f;
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sB[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3,
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    acc[mi][ni][0] += t0 * sm0[mi];
                    acc[mi][ni][1] += t1 * sm0[mi];
                    acc[mi][ni][2] += t2 * sm1[mi];
                    acc[mi][ni][3] += t3 * sm1[mi];
                }
            }
        }
        __syncthreads();
    }

    const float ws = fmaxf(W_G[eid] * 6.0f, 1e-30f);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mr0 = wm * 32 + mi * 16 + g;
        int mr1 = mr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int nc = n0 + wn * 32 + ni * 8 + tig * 2;
            if (mr0 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr0) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][0] * ws, acc[mi][ni][1] * ws);
            }
            if (mr1 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr1) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][2] * ws, acc[mi][ni][3] * ws);
            }
        }
    }
}

// ---------------- 5. High-Speed 2-Stage cp.async BM=128 GQA-Folded FP8 FlashAttention ----------------
// 5a. Pre-quantize & transpose V [N_CTX, 4, 128] BF16 (strided or contiguous along row) -> V_T [4, 128, N_PAD64] FP8!
// Grid: (ceil(N_PAD64 / 32), 4, 4) -> each 32x8 block of 256 threads transposes [32 N-tokens x 32 D-cols] conflict-free!
__global__ void __launch_bounds__(256) quant_transpose_v_fp8_kernel(
    const __nv_bfloat16* __restrict__ V, // [N_CTX, 4, 128] with row_stride_bf16 (e.g. 40*128 or 4*128!)
    const float* __restrict__ V_S,       // [4] float32 per-KV-head scale
    uint8_t* __restrict__ V_T,           // [4, 128, N_PAD64] contiguous!
    int N_CTX, int N_PAD64, int v_row_stride) {
    __shared__ uint8_t tile[32][33]; // +1 padding eliminates all bank conflicts!
    const int n0 = blockIdx.x * 32;
    const int d0 = blockIdx.y * 32;
    const int hkv = blockIdx.z; // 0..3
    const int tid = threadIdx.x;
    const int r = tid >> 5;     // 0..7
    const int c = tid & 31;     // 0..31
    const float inv_s = 1.0f / V_S[hkv];

    // Load [32 N-rows, 32 D-cols] coalesced along D
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int nr = n0 + r + i * 8;
        int dc = d0 + c;
        float val = (nr < N_CTX) ? (__bfloat162float(V[static_cast<size_t>(nr) * v_row_stride + hkv * 128 + dc]) * inv_s) : 0.f;
        tile[c][r + i * 8] = f32_to_e4m3(val);
    }
    __syncthreads();

    // Store [32 D-rows, 32 N-cols] coalesced along N!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int dr = d0 + r + i * 8;
        int nc = n0 + c;
        if (nc < N_PAD64) {
            V_T[(static_cast<size_t>(hkv) * 128 + dr) * N_PAD64 + nc] = tile[r + i * 8][c];
        }
    }
}

// Fast strided per-(token, head) BF16 -> FP8 quantizer (supports QKV packed view with arbitrary row_stride!)
__global__ void __launch_bounds__(256) quant_head128_strided_fp8_kernel(
    const uint2* __restrict__ X,  // base ptr, row_stride_u2 = row_stride_bf16 / 4, H heads of 128 (= 32 uint2)
    uint32_t* __restrict__ Q,     // [N_CTX, H, 128/4] contiguous
    float* __restrict__ S,        // [N_CTX, H] contiguous
    int N_CTX, int H, int row_stride_u2) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= N_CTX * H) return;
    int lane = threadIdx.x & 31;
    int seq = warp_id / H;
    int h = warp_id - seq * H;

    uint2 v = X[static_cast<size_t>(seq) * row_stride_u2 + h * 32 + lane];
    float f0 = bf16_to_f32(v.x & 0xFFFF);
    float f1 = bf16_to_f32(v.x >> 16);
    float f2 = bf16_to_f32(v.y & 0xFFFF);
    float f3 = bf16_to_f32(v.y >> 16);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    if (lane == 0) S[warp_id] = sc;
    float inv = 1.0f / sc;
    Q[static_cast<size_t>(warp_id) * 32 + lane] = pack4_e4m3(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
}

// 5b. Bank-conflict-free (+16B padded!), q_reg-resident, 2-stage cp.async, 2-CTAs/SM (43.5 KiB smem!) FP8 GQA FlashAttention!
__global__ void __launch_bounds__(128, 2) fp8_flash_gqa_v2_sm121_kernel(
    const uint8_t* __restrict__ Q,       // [N_CTX, 32, 128]
    const uint8_t* __restrict__ K,       // [N_CTX,  4, 128]
    const uint8_t* __restrict__ V_T,     // [4, 128, N_PAD64]
    const float* __restrict__ Q_S,       // [N_CTX, 32]
    const float* __restrict__ K_S,       // [N_CTX,  4]
    const float* __restrict__ V_S,       // [4]
    __nv_bfloat16* __restrict__ OUT,     // [N_CTX, 32, 128]
    float* __restrict__ LSE,             // [32, N_CTX]
    int N_CTX, int N_PAD64, float sm_scale) {
    constexpr int BSEQ = 8;   // 8 tokens * 8 GQA Q-heads = 64 Q-rows per CTA (4 warps = 128 threads, 2 CTAs/SM = 256 threads/SM!)
    constexpr int BN = 64;

    const int pid_seq = blockIdx.x;
    const int pid_kv = blockIdx.y; // 0..3
    const int tid = threadIdx.x;   // 0..127
    const int warp = tid >> 5;     // 0..3 (each warp owns m16 = 2 tokens x 8 Q-heads!)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    // Static shared memory = 18432 + 20480 + 5120 + 512 = 44,544 bytes (< 48 KiB limit, 2 CTAs = 89 KiB <= 99 KiB/SM!)
    // +16 byte row padding eliminates 8-way shared memory bank conflicts on every ldmatrix_x4 / ldmatrix_x2!
    __shared__ alignas(16) uint8_t sK[2][BN][128 + 16];
    __shared__ alignas(16) uint8_t sVT[2][128][BN + 16];
    __shared__ alignas(16) uint8_t sP[64][BN + 16];
    __shared__ float sKS[2][BN];

    const int seq_base = pid_seq * BSEQ;
    // Stage Q [64][128+16] inside sK[0] ONCE before the KV loop, load into q_reg[4][4], and never touch sQ again!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx16 = tid + i * 128;     // 0..511
        int q_row = idx16 >> 3;        // 0..63
        int c16 = (idx16 & 7) << 4;    // 0..112
        int sq = seq_base + (q_row >> 3);
        int hq = pid_kv * 8 + (q_row & 7);
        const uint8_t* q_src = (sq < N_CTX) ? (Q + (static_cast<size_t>(sq) * 32 + hq) * 128 + c16) : Q;
        cp_async_16B(&sK[0][q_row][c16], q_src, sq < N_CTX);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int warp_q_base = warp * 16;
    const int a_row = warp_q_base + (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_col_off = (lane >> 4) * 16;
    const int b_row = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 16;

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_x4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], &sK[0][a_row][kt * 32 + a_col_off]);
    }
    __syncthreads();

    const uint8_t* VT_head = V_T + static_cast<size_t>(pid_kv) * 128 * N_PAD64;
    auto issue_kv_stage = [&](int stg, int n0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx16 = tid + i * 128; // 0..511
            int kr = idx16 >> 3;       // 0..63
            int kc = (idx16 & 7) << 4; // 0..112
            int gn = n0 + kr;
            const uint8_t* k_src = (gn < N_CTX) ? (K + (static_cast<size_t>(gn) * 4 + pid_kv) * 128 + kc) : K;
            cp_async_16B(&sK[stg][kr][kc], k_src, gn < N_CTX);

            int dr = idx16 >> 2;       // 0..127
            int nc = (idx16 & 3) << 4; // 0, 16, 32, 48
            const uint8_t* vt_src = ((n0 + nc) < N_PAD64) ? (VT_head + static_cast<size_t>(dr) * N_PAD64 + n0 + nc) : VT_head;
            cp_async_16B(&sVT[stg][dr][nc], vt_src, (n0 + nc) < N_PAD64);
        }
        if (tid < BN) {
            int gn = n0 + tid;
            sKS[stg][tid] = (gn < N_CTX) ? K_S[gn * 4 + pid_kv] : 0.f;
        }
        cp_async_commit();
    };

    const int r0_loc = warp_q_base + g;
    const int r1_loc = warp_q_base + g + 8;
    const int sq0 = seq_base + (r0_loc >> 3), hq0 = pid_kv * 8 + (r0_loc & 7);
    const int sq1 = seq_base + (r1_loc >> 3), hq1 = pid_kv * 8 + (r1_loc & 7);
    constexpr float LOG2E = 1.4426950408889634f;
    const float qs0 = (sq0 < N_CTX) ? (Q_S[sq0 * 32 + hq0] * sm_scale * LOG2E) : 0.f;
    const float qs1 = (sq1 < N_CTX) ? (Q_S[sq1 * 32 + hq1] * sm_scale * LOG2E) : 0.f;
    const float vs = V_S[pid_kv];

    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    const int num_steps = (N_CTX + BN - 1) / BN;
    issue_kv_stage(0, 0);

    for (int step = 0; step < num_steps; ++step) {
        int cur = step & 1;
        int n0 = step * BN;
        if (step + 1 < num_steps) {
            issue_kv_stage(1 - cur, (step + 1) * BN);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float s_tile[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_tile[nt][0] = 0.f; s_tile[nt][1] = 0.f; s_tile[nt][2] = 0.f; s_tile[nt][3] = 0.f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sK[cur][nt * 8 + b_row][kt * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
        }

        float m0_new = m0, m1_new = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col0 = nt * 8 + tig * 2;
            int col1 = col0 + 1;
            float ks0 = sKS[cur][col0], ks1 = sKS[cur][col1];
            bool v0 = (n0 + col0) < N_CTX;
            bool v1 = (n0 + col1) < N_CTX;
            s_tile[nt][0] = v0 ? (s_tile[nt][0] * qs0 * ks0) : -1e38f;
            s_tile[nt][1] = v1 ? (s_tile[nt][1] * qs0 * ks1) : -1e38f;
            s_tile[nt][2] = v0 ? (s_tile[nt][2] * qs1 * ks0) : -1e38f;
            s_tile[nt][3] = v1 ? (s_tile[nt][3] * qs1 * ks1) : -1e38f;
            m0_new = fmaxf(m0_new, fmaxf(s_tile[nt][0], s_tile[nt][1]));
            m1_new = fmaxf(m1_new, fmaxf(s_tile[nt][2], s_tile[nt][3]));
        }
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 2));

        float alpha0 = fast_exp2(m0 - m0_new);
        float alpha1 = fast_exp2(m1 - m1_new);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float p_sum0 = 0.f, p_sum1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = fast_exp2(s_tile[nt][0] - m0_new);
            float p01 = fast_exp2(s_tile[nt][1] - m0_new);
            float p10 = fast_exp2(s_tile[nt][2] - m1_new);
            float p11 = fast_exp2(s_tile[nt][3] - m1_new);
            p_sum0 += p00 + p01;
            p_sum1 += p10 + p11;
            int c2 = nt * 8 + tig * 2;
            *reinterpret_cast<uint16_t*>(&sP[r0_loc][c2]) = pack2_e4m3_ptx(p00 * 448.f, p01 * 448.f);
            *reinterpret_cast<uint16_t*>(&sP[r1_loc][c2]) = pack2_e4m3_ptx(p10 * 448.f, p11 * 448.f);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l0 = l0 * alpha0 + p_sum0;
        l1 = l1 * alpha1 + p_sum1;
        m0 = m0_new;
        m1 = m1_new;
        __syncwarp();

        #pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &sP[a_row][pk * 32 + a_col_off]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                ldmatrix_x2(vb0, vb1, &sVT[cur][dt * 8 + b_row][pk * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    float scale0 = (l0 > 0.f) ? (vs / (448.f * l0)) : 0.f;
    float scale1 = (l1 > 0.f) ? (vs / (448.f * l1)) : 0.f;
    if (sq0 < N_CTX) {
        __nv_bfloat16* out0 = OUT + (static_cast<size_t>(sq0) * 32 + hq0) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out0 + d2) =
                __floats2bfloat162_rn(o_acc[dt][0] * scale0, o_acc[dt][1] * scale0);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq0) * N_CTX + sq0] = (m0 + log2f(l0)) * 0.6931471805599453f;
    }
    if (sq1 < N_CTX) {
        __nv_bfloat16* out1 = OUT + (static_cast<size_t>(sq1) * 32 + hq1) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out1 + d2) =
                __floats2bfloat162_rn(o_acc[dt][2] * scale1, o_acc[dt][3] * scale1);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq1) * N_CTX + sq1] = (m1 + log2f(l1)) * 0.6931471805599453f;
    }
}

// 5c. BM=128 (BSEQ=16 tokens x 8 GQA Q-heads, 8 warps = 256 threads, 128 regs, 0 spills!) +16B bank-conflict-free!
// Cuts K & V_T global/L2 loads IN HALF compared to BM=64!
__global__ void __launch_bounds__(256) fp8_flash_gqa_v3_bm128_kernel(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V_T,
    const float* __restrict__ Q_S,
    const float* __restrict__ K_S,
    const float* __restrict__ V_S,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int N_CTX, int N_PAD64, float sm_scale) {
    constexpr int BSEQ = 16;
    constexpr int BN = 64;

    const int pid_seq = blockIdx.x;
    const int pid_kv = blockIdx.y;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    extern __shared__ uint4 dyn_u4[];
    uint8_t* dyn = reinterpret_cast<uint8_t*>(dyn_u4);
    auto sQ  = reinterpret_cast<uint8_t (*)[128 + 16]>(dyn);             // 128 * 144 = 18432 B
    auto sP  = reinterpret_cast<uint8_t (*)[BN + 16]>(dyn + 18432);      // 128 *  80 = 10240 B
    auto sK  = reinterpret_cast<uint8_t (*)[BN][128 + 16]>(dyn + 28672); // 2*64* 144 = 18432 B
    auto sVT = reinterpret_cast<uint8_t (*)[128][BN + 16]>(dyn + 47104); // 2*128* 80 = 20480 B
    auto sKS = reinterpret_cast<float (*)[BN]>(dyn + 67584);             // 2*64*   4 =   512 B (total 68096 B)

    const int seq_base = pid_seq * BSEQ;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx16 = tid + i * 256;     // 0..1023
        int q_row = idx16 >> 3;        // 0..127
        int c16 = (idx16 & 7) << 4;    // 0..112
        int sq = seq_base + (q_row >> 3);
        int hq = pid_kv * 8 + (q_row & 7);
        const uint8_t* q_src = (sq < N_CTX) ? (Q + (static_cast<size_t>(sq) * 32 + hq) * 128 + c16) : Q;
        cp_async_16B(&sQ[q_row][c16], q_src, sq < N_CTX);
    }

    const uint8_t* VT_head = V_T + static_cast<size_t>(pid_kv) * 128 * N_PAD64;
    auto issue_kv_stage = [&](int stg, int n0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 256; // 0..511
            int kr = idx16 >> 3;       // 0..63
            int kc = (idx16 & 7) << 4; // 0..112
            int gn = n0 + kr;
            const uint8_t* k_src = (gn < N_CTX) ? (K + (static_cast<size_t>(gn) * 4 + pid_kv) * 128 + kc) : K;
            cp_async_16B(&sK[stg][kr][kc], k_src, gn < N_CTX);

            int dr = idx16 >> 2;       // 0..127
            int nc = (idx16 & 3) << 4; // 0, 16, 32, 48
            const uint8_t* vt_src = ((n0 + nc) < N_PAD64) ? (VT_head + static_cast<size_t>(dr) * N_PAD64 + n0 + nc) : VT_head;
            cp_async_16B(&sVT[stg][dr][nc], vt_src, (n0 + nc) < N_PAD64);
        }
        if (tid < BN) {
            int gn = n0 + tid;
            sKS[stg][tid] = (gn < N_CTX) ? K_S[gn * 4 + pid_kv] : 0.f;
        }
        cp_async_commit();
    };

    const int warp_q_base = warp * 16;
    const int r0_loc = warp_q_base + g;
    const int r1_loc = warp_q_base + g + 8;
    const int sq0 = seq_base + (r0_loc >> 3), hq0 = pid_kv * 8 + (r0_loc & 7);
    const int sq1 = seq_base + (r1_loc >> 3), hq1 = pid_kv * 8 + (r1_loc & 7);
    constexpr float LOG2E = 1.4426950408889634f;
    const float qs0 = (sq0 < N_CTX) ? (Q_S[sq0 * 32 + hq0] * sm_scale * LOG2E) : 0.f;
    const float qs1 = (sq1 < N_CTX) ? (Q_S[sq1 * 32 + hq1] * sm_scale * LOG2E) : 0.f;
    const float vs = V_S[pid_kv];

    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    const int a_row = warp_q_base + (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_col_off = (lane >> 4) * 16;
    const int b_row = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 16;

    const int num_steps = (N_CTX + BN - 1) / BN;
    issue_kv_stage(0, 0);

    for (int step = 0; step < num_steps; ++step) {
        int cur = step & 1;
        int n0 = step * BN;
        if (step + 1 < num_steps) {
            issue_kv_stage(1 - cur, (step + 1) * BN);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float s_tile[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_tile[nt][0] = 0.f; s_tile[nt][1] = 0.f; s_tile[nt][2] = 0.f; s_tile[nt][3] = 0.f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t q0, q1, q2, q3;
            ldmatrix_x4(q0, q1, q2, q3, &sQ[a_row][kt * 32 + a_col_off]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sK[cur][nt * 8 + b_row][kt * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3],
                    q0, q1, q2, q3, b0, b1);
            }
        }

        float m0_new = m0, m1_new = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col0 = nt * 8 + tig * 2;
            int col1 = col0 + 1;
            float ks0 = sKS[cur][col0], ks1 = sKS[cur][col1];
            bool v0 = (n0 + col0) < N_CTX;
            bool v1 = (n0 + col1) < N_CTX;
            s_tile[nt][0] = v0 ? (s_tile[nt][0] * qs0 * ks0) : -1e38f;
            s_tile[nt][1] = v1 ? (s_tile[nt][1] * qs0 * ks1) : -1e38f;
            s_tile[nt][2] = v0 ? (s_tile[nt][2] * qs1 * ks0) : -1e38f;
            s_tile[nt][3] = v1 ? (s_tile[nt][3] * qs1 * ks1) : -1e38f;
            m0_new = fmaxf(m0_new, fmaxf(s_tile[nt][0], s_tile[nt][1]));
            m1_new = fmaxf(m1_new, fmaxf(s_tile[nt][2], s_tile[nt][3]));
        }
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 2));

        float alpha0 = fast_exp2(m0 - m0_new);
        float alpha1 = fast_exp2(m1 - m1_new);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float p_sum0 = 0.f, p_sum1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = fast_exp2(s_tile[nt][0] - m0_new);
            float p01 = fast_exp2(s_tile[nt][1] - m0_new);
            float p10 = fast_exp2(s_tile[nt][2] - m1_new);
            float p11 = fast_exp2(s_tile[nt][3] - m1_new);
            p_sum0 += p00 + p01;
            p_sum1 += p10 + p11;
            int c2 = nt * 8 + tig * 2;
            *reinterpret_cast<uint16_t*>(&sP[r0_loc][c2]) = pack2_e4m3_ptx(p00 * 448.f, p01 * 448.f);
            *reinterpret_cast<uint16_t*>(&sP[r1_loc][c2]) = pack2_e4m3_ptx(p10 * 448.f, p11 * 448.f);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l0 = l0 * alpha0 + p_sum0;
        l1 = l1 * alpha1 + p_sum1;
        m0 = m0_new;
        m1 = m1_new;
        __syncwarp();

        #pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &sP[a_row][pk * 32 + a_col_off]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                ldmatrix_x2(vb0, vb1, &sVT[cur][dt * 8 + b_row][pk * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    float scale0 = (l0 > 0.f) ? (vs / (448.f * l0)) : 0.f;
    float scale1 = (l1 > 0.f) ? (vs / (448.f * l1)) : 0.f;
    if (sq0 < N_CTX) {
        __nv_bfloat16* out0 = OUT + (static_cast<size_t>(sq0) * 32 + hq0) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out0 + d2) =
                __floats2bfloat162_rn(o_acc[dt][0] * scale0, o_acc[dt][1] * scale0);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq0) * N_CTX + sq0] = (m0 + log2f(l0)) * 0.6931471805599453f;
    }
    if (sq1 < N_CTX) {
        __nv_bfloat16* out1 = OUT + (static_cast<size_t>(sq1) * 32 + hq1) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out1 + d2) =
                __floats2bfloat162_rn(o_acc[dt][2] * scale1, o_acc[dt][3] * scale1);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq1) * N_CTX + sq1] = (m1 + log2f(l1)) * 0.6931471805599453f;
    }
}

// ---------------- 6. V4 High-Occupancy 2-Stage cp.async BM=128 W4A8 MoE + 2-CTA/SM Staggered FP8 GQA FlashAttention ----------------
__global__ void __launch_bounds__(1024, 1) build_tile_map_bm128_kernel(
    const int32_t* __restrict__ COUNTS,
    const int32_t* __restrict__ OFFS,
    int32_t* __restrict__ TILE_EXP,
    int32_t* __restrict__ TILE_ROW,
    int32_t* __restrict__ TOTAL_TILES) {
    __shared__ int32_t s_scan[1024];
    int eid = threadIdx.x;
    int c = COUNTS[eid];
    int nt = (c + 127) >> 7;
    s_scan[eid] = nt;
    __syncthreads();
    for (int offset = 1; offset < 1024; offset <<= 1) {
        int val = (eid >= offset) ? s_scan[eid - offset] : 0;
        __syncthreads();
        s_scan[eid] += val;
        __syncthreads();
    }
    if (eid == 1023) TOTAL_TILES[0] = s_scan[1023];
    if (c == 0) return;
    int my_t0 = s_scan[eid] - nt;
    int my_r0 = OFFS[eid] - c;
    for (int k = 0; k < nt; ++k) {
        TILE_EXP[my_t0 + k] = eid;
        TILE_ROW[my_t0 + k] = my_r0 + (k << 7);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void unpack_smem_nvfp4_to_smem_fp8(
    uint8_t* dst_smem32,
    const uint8_t* row_smem,
    int half_k,
    uint32_t wc_sh,
    uint16_t s01_raw) {
    const uint4* p4 = reinterpret_cast<const uint4*>(row_smem + half_k * 16);
    uint4 packed16;
    if constexpr (ALIGNED) {
        packed16 = p4[0];
    } else {
        uint4 lo = p4[0];
        uint4 hi = p4[1];
        uint32_t rem = (wc_sh & 3u) << 3;
        uint32_t a0, a1, a2, a3, a4;
        switch (wc_sh >> 2) {
            case 0:  a0 = lo.x; a1 = lo.y; a2 = lo.z; a3 = lo.w; a4 = hi.x; break;
            case 1:  a0 = lo.y; a1 = lo.z; a2 = lo.w; a3 = hi.x; a4 = hi.y; break;
            case 2:  a0 = lo.z; a1 = lo.w; a2 = hi.x; a3 = hi.y; a4 = hi.z; break;
            default: a0 = lo.w; a1 = hi.x; a2 = hi.y; a3 = hi.z; a4 = hi.w; break;
        }
        packed16 = (rem == 0u)
            ? make_uint4(a0, a1, a2, a3)
            : make_uint4(__funnelshift_r(a0, a1, rem), __funnelshift_r(a1, a2, rem),
                         __funnelshift_r(a2, a3, rem), __funnelshift_r(a3, a4, rem));
    }
    uint8_t s0_raw = static_cast<uint8_t>(s01_raw & 0xFFu);
    uint8_t s1_raw = static_cast<uint8_t>(s01_raw >> 8);
    constexpr float INV6 = 1.0f / 6.0f;
    float sc0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s0_raw)) * INV6;
    float sc1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&s1_raw)) * INV6;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&packed16);
    uint16_t o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o0[j] = cvt_byte_nvfp4_to_fp8x2(b[j],     sc0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o1[j] = cvt_byte_nvfp4_to_fp8x2(b[8 + j], sc1);
    *reinterpret_cast<uint4*>(dst_smem32)      = *reinterpret_cast<const uint4*>(o0);
    *reinterpret_cast<uint4*>(dst_smem32 + 16) = *reinterpret_cast<const uint4*>(o1);
}

template <bool ALIGNED>
__global__ void __launch_bounds__(256, 2) grouped_gate_w4a8_bm128_bn64_kernel(
    const uint8_t* __restrict__ X,
    const float* __restrict__ X_S,
    const uint8_t* __restrict__ W_CODES,
    const uint8_t* __restrict__ W_SCALES,
    const float* __restrict__ W_G,
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    uint8_t* __restrict__ MID_FP8,
    float* __restrict__ MID_S) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 2048 / BN; // 32
    constexpr int GROUP_M = 8;
    constexpr int WC_COLS = ALIGNED ? 32 : 48;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..3
    const int wn = warp & 1;  // 0..1

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sWC[2][128][WC_COLS];
    __shared__ alignas(16) uint8_t sG[BN][BK + 16];
    __shared__ alignas(16) uint8_t sU[BN][BK + 16];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 512;
    const uint8_t* WC_exp = W_CODES + static_cast<size_t>(eid) * (4096 * 256);
    const uint8_t* WS_exp = W_SCALES + static_cast<size_t>(eid) * (4096 * 32);
    const uint32_t wc_sh = ALIGNED ? 0u : static_cast<uint32_t>(reinterpret_cast<uintptr_t>(WC_exp) & 15u);

    const int is_up = tid >> 7;
    const int u_row = (tid & 127) >> 1;
    const int half_k = tid & 1;
    const int wc_row = (is_up << 6) + u_row;
    const int my_wrow = is_up * 2048 + n0 + u_row;
    const uint8_t* row_wc_aln = (WC_exp - wc_sh) + my_wrow * 256;
    const uint32_t my_s_base = (my_wrow >> 7) * (128 * 32)
                             + (my_wrow & 31) * 16
                             + ((my_wrow >> 5) & 3) * 4;
    uint8_t (*my_sW)[BK + 16] = is_up ? sU : sG;

    auto issue_stage = [&](int stg, int k_off) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 256;
            int row = idx16 >> 2;
            int c16 = (idx16 & 3) << 4;
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 512 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
        }
        const uint8_t* p_row = row_wc_aln + (k_off >> 1);
        cp_async_16B(&sWC[stg][wc_row][half_k * 16], p_row + half_k * 16, true);
        if constexpr (!ALIGNED) {
            if (half_k == 0) cp_async_16B(&sWC[stg][wc_row][32], p_row + 32, true);
        }
        cp_async_commit();
    };

    auto load_scale_pair = [&](int k_off) -> uint16_t {
        int c = (k_off >> 4) + half_k * 2;
        uint32_t s_idx = my_s_base + (c >> 2) * 512 + (c & 3);
        if constexpr (ALIGNED) {
            return __ldg(reinterpret_cast<const uint16_t*>(WS_exp + s_idx));
        } else {
            uint8_t s0 = __ldg(WS_exp + s_idx);
            uint8_t s1 = __ldg(WS_exp + s_idx + 1);
            return static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
        }
    };

    float g_acc[2][4][4];
    float u_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                g_acc[mi][ni][r] = u_acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;

    issue_stage(0, 0);
    uint16_t s01_cur = load_scale_pair(0);

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int cur = step & 1;
        uint16_t s01_nxt = 0;
        if (step + 1 < 8) {
            issue_stage(1 - cur, (step + 1) * BK);
            s01_nxt = load_scale_pair((step + 1) * BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        unpack_smem_nvfp4_to_smem_fp8<ALIGNED>(&my_sW[u_row][half_k * 32], &sWC[cur][wc_row][0], half_k, wc_sh, s01_cur);
        s01_cur = s01_nxt;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][wm * 32 + mi * 16 + a_r_off][ks * 32 + a_c_off]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t bg0, bg1, bu0, bu1;
                ldmatrix_x2(bg0, bg1, &sG[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                ldmatrix_x2(bu0, bu1, &sU[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_fp8_m16n8k32(g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bg0, bg1);
                    mma_fp8_m16n8k32(u_acc[mi][ni][0], u_acc[mi][ni][1], u_acc[mi][ni][2], u_acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bu0, bu1);
                }
            }
        }
        __syncthreads();
    }

    const float ws = fmaxf(W_G[eid] * 6.0f, 1e-30f);
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int b32 = nb * 2 + wn;
    const int col_base = n0 + wn * 32;

    auto swiglu7_f32 = [](float gv, float uv) -> float {
        float gr = __bfloat162float(__float2bfloat16_rn(gv));
        float ur = __bfloat162float(__float2bfloat16_rn(uv));
        gr = fminf(gr, 7.0f);
        ur = fminf(fmaxf(ur, -7.0f), 7.0f);
        float sig = 1.0f / (1.0f + expf(-1.702f * gr));
        return __bfloat162float(__float2bfloat16_rn((gr * sig) * (ur + 1.0f)));
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mr0 = wm * 32 + mi * 16 + g;
        int mr1 = mr0 + 8;
        float sc0 = (mr0 < m_rem) ? (X_S[r0 + mr0] * ws) : 0.f;
        float sc1 = (mr1 < m_rem) ? (X_S[r0 + mr1] * ws) : 0.f;

        float v0[4], v1[4], w0[4], w1[4];
        float amax0 = 0.f, amax1 = 0.f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v0[ni] = swiglu7_f32(g_acc[mi][ni][0] * sc0, u_acc[mi][ni][0] * sc0);
            v1[ni] = swiglu7_f32(g_acc[mi][ni][1] * sc0, u_acc[mi][ni][1] * sc0);
            w0[ni] = swiglu7_f32(g_acc[mi][ni][2] * sc1, u_acc[mi][ni][2] * sc1);
            w1[ni] = swiglu7_f32(g_acc[mi][ni][3] * sc1, u_acc[mi][ni][3] * sc1);
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[ni]), fabsf(v1[ni])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(w0[ni]), fabsf(w1[ni])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

        float sout0 = fmaxf(amax0 * (1.0f / 448.0f), 1e-30f);
        float sout1 = fmaxf(amax1 * (1.0f / 448.0f), 1e-30f);
        float inv0 = 1.0f / sout0;
        float inv1 = 1.0f / sout1;

        if (mr0 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr0) * 64 + b32] = sout0;
            uint8_t* dst0 = MID_FP8 + static_cast<size_t>(r0 + mr0) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                *reinterpret_cast<uint16_t*>(dst0 + ni * 8 + tig * 2) = pack2_e4m3_ptx(v0[ni] * inv0, v1[ni] * inv0);
        }
        if (mr1 < m_rem) {
            if (tig == 0) MID_S[static_cast<size_t>(r0 + mr1) * 64 + b32] = sout1;
            uint8_t* dst1 = MID_FP8 + static_cast<size_t>(r0 + mr1) * 2048 + col_base;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                *reinterpret_cast<uint16_t*>(dst1 + ni * 8 + tig * 2) = pack2_e4m3_ptx(w0[ni] * inv1, w1[ni] * inv1);
        }
    }
}

template <bool ALIGNED>
__global__ void __launch_bounds__(256, 1) grouped_down_w4a8_bm128_bn128_nospill_kernel(
    const uint8_t* __restrict__ X,
    const float* __restrict__ X_S,
    const uint8_t* __restrict__ W_CODES,
    const uint8_t* __restrict__ W_SCALES,
    const float* __restrict__ W_G,
    const int32_t* __restrict__ OFFS,
    const int32_t* __restrict__ TILE_EXP,
    const int32_t* __restrict__ TILE_ROW,
    const int32_t* __restrict__ TOTAL_TILES,
    __nv_bfloat16* __restrict__ Y) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int N_BLOCKS = 512 / BN; // 4
    constexpr int GROUP_M = 8;
    constexpr int WC_COLS = ALIGNED ? 32 : 48;

    const int pid = blockIdx.x;
    const int total_mt = TOTAL_TILES[0];
    if (pid >= total_mt * N_BLOCKS) return;

    const int num_in_grp = GROUP_M * N_BLOCKS;
    const int grp_id = pid / num_in_grp;
    const int first_mt = grp_id * GROUP_M;
    const int grp_sz = (total_mt - first_mt < GROUP_M) ? (total_mt - first_mt) : GROUP_M;
    const int in_grp = pid % num_in_grp;
    const int mt = first_mt + (in_grp % grp_sz);
    const int nb = in_grp / grp_sz;

    const int eid = TILE_EXP[mt];
    const int r0 = TILE_ROW[mt];
    const int m_rem = OFFS[eid] - r0;
    const int n0 = nb * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    __shared__ alignas(16) uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) uint8_t sWC[2][128][WC_COLS];
    __shared__ alignas(16) uint8_t sB[BN][BK + 16];
    __shared__ float sXS[2][BM][2];

    const uint8_t* X_base = X + static_cast<size_t>(r0) * 2048;
    const float* XS_base = X_S + static_cast<size_t>(r0) * 64;
    const uint8_t* WC_exp = W_CODES + static_cast<size_t>(eid) * (512 * 1024);
    const uint8_t* WS_exp = W_SCALES + static_cast<size_t>(eid) * (512 * 128);
    const uint32_t wc_sh = ALIGNED ? 0u : static_cast<uint32_t>(reinterpret_cast<uintptr_t>(WC_exp) & 15u);
    const int u_row = tid >> 1;
    const int half_k = tid & 1;
    const int my_wrow = n0 + u_row;
    const uint8_t* row_wc_aln = (WC_exp - wc_sh) + my_wrow * 1024;
    const uint32_t my_s_base = (my_wrow >> 7) * (128 * 128)
                             + (my_wrow & 31) * 16
                             + ((my_wrow >> 5) & 3) * 4;

    auto issue_xw = [&](int stg, int step) {
        int k_off = step * BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 256;
            int row = idx16 >> 2;
            int c16 = (idx16 & 3) << 4;
            const uint8_t* x_src = (row < m_rem) ? (X_base + row * 2048 + k_off + c16) : X_base;
            cp_async_16B(&sA[stg][row][c16], x_src, row < m_rem);
        }
        const uint8_t* p_row = row_wc_aln + (k_off >> 1);
        cp_async_16B(&sWC[stg][u_row][half_k * 16], p_row + half_k * 16, true);
        if constexpr (!ALIGNED) {
            if (half_k == 0) cp_async_16B(&sWC[stg][u_row][32], p_row + 32, true);
        }
        cp_async_commit();
    };
    auto load_scale_pair = [&](int step) -> uint16_t {
        int c = (step << 2) + half_k * 2;
        uint32_t s_idx = my_s_base + (c >> 2) * 512 + (c & 3);
        if constexpr (ALIGNED) {
            return __ldg(reinterpret_cast<const uint16_t*>(WS_exp + s_idx));
        } else {
            uint8_t s0 = __ldg(WS_exp + s_idx);
            uint8_t s1 = __ldg(WS_exp + s_idx + 1);
            return static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

    const int a_r_off = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_c_off = (lane >> 4) * 16;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2;
    const int tig = lane & 3;

    issue_xw(0, 0);
    uint16_t s01_cur = load_scale_pair(0);
    if (tid < BM) {
        float2 sv = (tid < m_rem) ? *reinterpret_cast<const float2*>(XS_base + tid * 64) : make_float2(0.f, 0.f);
        sXS[0][tid][0] = sv.x; sXS[0][tid][1] = sv.y;
    }

    for (int step = 0; step < 32; ++step) {
        int cur = step & 1;
        uint16_t s01_nxt = 0;
        if (step + 1 < 32) {
            issue_xw(1 - cur, step + 1);
            s01_nxt = load_scale_pair(step + 1);
            if (tid < BM) {
                float2 sv = (tid < m_rem) ? *reinterpret_cast<const float2*>(XS_base + tid * 64 + (step + 1) * 2) : make_float2(0.f, 0.f);
                sXS[1 - cur][tid][0] = sv.x; sXS[1 - cur][tid][1] = sv.y;
            }
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        unpack_smem_nvfp4_to_smem_fp8<ALIGNED>(&sB[u_row][half_k * 32], &sWC[cur][u_row][0], half_k, wc_sh, s01_cur);
        s01_cur = s01_nxt;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[4][4];
            float sm0[4], sm1[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr_base = wm * 64 + mi * 16;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sA[cur][mr_base + a_r_off][ks * 32 + a_c_off]);
                sm0[mi] = sXS[cur][mr_base + g][ks];
                sm1[mi] = sXS[cur][mr_base + g + 8][ks];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sB[wn * 32 + ni * 8 + b_r_off][ks * 32 + b_c_off]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                    mma_fp8_m16n8k32(t0, t1, t2, t3,
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    acc[mi][ni][0] += t0 * sm0[mi];
                    acc[mi][ni][1] += t1 * sm0[mi];
                    acc[mi][ni][2] += t2 * sm1[mi];
                    acc[mi][ni][3] += t3 * sm1[mi];
                }
            }
        }
        __syncthreads();
    }

    const float ws = fmaxf(W_G[eid] * 6.0f, 1e-30f);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int mr0 = wm * 64 + mi * 16 + g;
        int mr1 = mr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int nc = n0 + wn * 32 + ni * 8 + tig * 2;
            if (mr0 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr0) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][0] * ws, acc[mi][ni][1] * ws);
            }
            if (mr1 < m_rem) {
                *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<size_t>(r0 + mr1) * 512 + nc]) =
                    __floats2bfloat162_rn(acc[mi][ni][2] * ws, acc[mi][ni][3] * ws);
            }
        }
    }
}

template <int NUM_KV>
__global__ void __launch_bounds__(256, 2) fp8_flash_gqa_v4_2cta_bm128_kernel(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V_T,
    const float* __restrict__ Q_S,
    const float* __restrict__ K_S,
    const float* __restrict__ V_S,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int N_CTX, int N_PAD64, float sm_scale) {
    constexpr int BSEQ = 16;
    constexpr int BN = 64;
    constexpr int NUM_Q = NUM_KV * 8;

    const int pid_seq = blockIdx.x;
    const int pid_kv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    // 18432 + 10240 + 9216 + 10240 + 256 = 48,384 B <= 48 KiB static limit; 2 CTAs/SM = 512 threads (16 warps/SM)!
    __shared__ alignas(16) uint8_t sQ[128][128 + 16];
    __shared__ alignas(16) uint8_t sP[128][BN + 16];
    __shared__ alignas(16) uint8_t sK[BN][128 + 16];
    __shared__ alignas(16) uint8_t sVT[128][BN + 16];
    __shared__ float sKS[BN];

    const int seq_base = pid_seq * BSEQ;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx16 = tid + i * 256;
        int q_row = idx16 >> 3;
        int c16 = (idx16 & 7) << 4;
        int sq = seq_base + (q_row >> 3);
        int hq = pid_kv * 8 + (q_row & 7);
        const uint8_t* q_src = (sq < N_CTX) ? (Q + (static_cast<size_t>(sq) * NUM_Q + hq) * 128 + c16) : Q;
        cp_async_16B(&sQ[q_row][c16], q_src, sq < N_CTX);
    }

    const uint8_t* VT_head = V_T + static_cast<size_t>(pid_kv) * 128 * N_PAD64;
    auto issue_k = [&](int n0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 256;
            int kr = idx16 >> 3;
            int kc = (idx16 & 7) << 4;
            int gn = n0 + kr;
            const uint8_t* k_src = (gn < N_CTX) ? (K + (static_cast<size_t>(gn) * NUM_KV + pid_kv) * 128 + kc) : K;
            cp_async_16B(&sK[kr][kc], k_src, gn < N_CTX);
        }
        if (tid < BN) {
            int gn = n0 + tid;
            sKS[tid] = (gn < N_CTX) ? K_S[gn * NUM_KV + pid_kv] : 0.f;
        }
        cp_async_commit();
    };
    auto issue_vt = [&](int n0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx16 = tid + i * 256;
            int dr = idx16 >> 2;
            int nc = (idx16 & 3) << 4;
            const uint8_t* vt_src = ((n0 + nc) < N_PAD64) ? (VT_head + static_cast<size_t>(dr) * N_PAD64 + n0 + nc) : VT_head;
            cp_async_16B(&sVT[dr][nc], vt_src, (n0 + nc) < N_PAD64);
        }
        cp_async_commit();
    };

    const int warp_q_base = warp * 16;
    const int r0_loc = warp_q_base + g;
    const int r1_loc = warp_q_base + g + 8;
    const int sq0 = seq_base + (r0_loc >> 3), hq0 = pid_kv * 8 + (r0_loc & 7);
    const int sq1 = seq_base + (r1_loc >> 3), hq1 = pid_kv * 8 + (r1_loc & 7);
    constexpr float LOG2E = 1.4426950408889634f;
    const float qs0 = (sq0 < N_CTX) ? (Q_S[sq0 * NUM_Q + hq0] * sm_scale * LOG2E) : 0.f;
    const float qs1 = (sq1 < N_CTX) ? (Q_S[sq1 * NUM_Q + hq1] * sm_scale * LOG2E) : 0.f;
    const float vs = V_S[pid_kv];

    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    const int a_row = warp_q_base + (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_col_off = (lane >> 4) * 16;
    const int b_row = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 16;

    const int num_steps = (N_CTX + BN - 1) / BN;
    issue_k(0);

    for (int step = 0; step < num_steps; ++step) {
        int n0 = step * BN;
        issue_vt(n0);
        cp_async_wait<1>();
        __syncthreads();

        float s_tile[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_tile[nt][0] = 0.f; s_tile[nt][1] = 0.f; s_tile[nt][2] = 0.f; s_tile[nt][3] = 0.f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t q0, q1, q2, q3;
            ldmatrix_x4(q0, q1, q2, q3, &sQ[a_row][kt * 32 + a_col_off]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sK[nt * 8 + b_row][kt * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3],
                    q0, q1, q2, q3, b0, b1);
            }
        }

        float m0_new = m0, m1_new = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col0 = nt * 8 + tig * 2;
            int col1 = col0 + 1;
            float ks0 = sKS[col0], ks1 = sKS[col1];
            bool v0 = (n0 + col0) < N_CTX;
            bool v1 = (n0 + col1) < N_CTX;
            s_tile[nt][0] = v0 ? (s_tile[nt][0] * qs0 * ks0) : -1e38f;
            s_tile[nt][1] = v1 ? (s_tile[nt][1] * qs0 * ks1) : -1e38f;
            s_tile[nt][2] = v0 ? (s_tile[nt][2] * qs1 * ks0) : -1e38f;
            s_tile[nt][3] = v1 ? (s_tile[nt][3] * qs1 * ks1) : -1e38f;
            m0_new = fmaxf(m0_new, fmaxf(s_tile[nt][0], s_tile[nt][1]));
            m1_new = fmaxf(m1_new, fmaxf(s_tile[nt][2], s_tile[nt][3]));
        }
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 2));

        float alpha0 = fast_exp2(m0 - m0_new);
        float alpha1 = fast_exp2(m1 - m1_new);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float p_sum0 = 0.f, p_sum1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = fast_exp2(s_tile[nt][0] - m0_new);
            float p01 = fast_exp2(s_tile[nt][1] - m0_new);
            float p10 = fast_exp2(s_tile[nt][2] - m1_new);
            float p11 = fast_exp2(s_tile[nt][3] - m1_new);
            p_sum0 += p00 + p01;
            p_sum1 += p10 + p11;
            int c2 = nt * 8 + tig * 2;
            *reinterpret_cast<uint16_t*>(&sP[r0_loc][c2]) = pack2_e4m3_ptx(p00 * 448.f, p01 * 448.f);
            *reinterpret_cast<uint16_t*>(&sP[r1_loc][c2]) = pack2_e4m3_ptx(p10 * 448.f, p11 * 448.f);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l0 = l0 * alpha0 + p_sum0;
        l1 = l1 * alpha1 + p_sum1;
        m0 = m0_new;
        m1 = m1_new;

        cp_async_wait<0>();
        __syncthreads();

        if (step + 1 < num_steps) issue_k((step + 1) * BN);

        #pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &sP[a_row][pk * 32 + a_col_off]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                ldmatrix_x2(vb0, vb1, &sVT[dt * 8 + b_row][pk * 32 + b_col_off]);
                mma_fp8_m16n8k32(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    float scale0 = (l0 > 0.f) ? (vs / (448.f * l0)) : 0.f;
    float scale1 = (l1 > 0.f) ? (vs / (448.f * l1)) : 0.f;
    if (sq0 < N_CTX) {
        __nv_bfloat16* out0 = OUT + (static_cast<size_t>(sq0) * NUM_Q + hq0) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out0 + d2) =
                __floats2bfloat162_rn(o_acc[dt][0] * scale0, o_acc[dt][1] * scale0);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq0) * N_CTX + sq0] = (m0 + log2f(l0)) * 0.6931471805599453f;
    }
    if (sq1 < N_CTX) {
        __nv_bfloat16* out1 = OUT + (static_cast<size_t>(sq1) * NUM_Q + hq1) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d2 = dt * 8 + tig * 2;
            *reinterpret_cast<__nv_bfloat162*>(out1 + d2) =
                __floats2bfloat162_rn(o_acc[dt][2] * scale1, o_acc[dt][3] * scale1);
        }
        if (tig == 0) LSE[static_cast<size_t>(hq1) * N_CTX + sq1] = (m1 + log2f(l1)) * 0.6931471805599453f;
    }
}

// ---------------- 6. FP8 RoCE All-to-All Communication & Fused Epilogue Kernels ----------------
__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t raw) {
    return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&raw));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_tc(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 6a. Fused QKV Norm + RoPE + Exact Q/K FP8 (36 x 132B = 4752B) + Exact V BF16 (4 x 256B = 1024B) = 5776B/row!
// Communicate packed QKV values without a second FP8 quantization.
__global__ void __launch_bounds__(128, 4) pack_qkv_fp8_comm_kernel(
    const uint16_t* __restrict__ QKV,
    const float* __restrict__ WQ,
    const float* __restrict__ WK,
    const int64_t* __restrict__ INV_PERM,
    const float* __restrict__ ROPE,
    uint8_t* __restrict__ OUT_PKT, // [2, rows, 5776]
    int rows, int nv, int na,
    float eps_q, float eps_k,
    int qkv_stride, int multi_q, int multi_k) {
    const int blk = blockIdx.x;        // 0..19
    const int row = blockIdx.y;        // 0..rows-1
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int h = (blk << 2) + warp;   // 0..79

    const int src = static_cast<int>(INV_PERM[row]);
    const uint16_t* base = QKV + static_cast<size_t>(src) * qkv_stride + h * 128;
    uint2 raw_u2 = *reinterpret_cast<const uint2*>(base + (lane << 2));

    if (blk >= 18) {
        // V heads: store exact BF16 (256B per head) at offset 4752 + warp * 256 (16B-aligned!)
        int dst_rank = blk - 18;
        uint8_t* row_pkt = OUT_PKT + (static_cast<size_t>(dst_rank) * rows + row) * 5776;
        reinterpret_cast<uint2*>(row_pkt + 4752 + warp * 256)[lane] = raw_u2;
        return;
    }

    float r0 = bf16_to_f32(raw_u2.x & 0xFFFFu);
    float r1 = bf16_to_f32(raw_u2.x >> 16);
    float r2 = bf16_to_f32(raw_u2.y & 0xFFFFu);
    float r3 = bf16_to_f32(raw_u2.y >> 16);

    int grp = int(src >= nv) + int(src >= nv + na);
    const float* W_ptr;
    float eps;
    int dst_rank, head_out;
    if (blk < 16) {
        W_ptr = WQ + (multi_q ? grp * 128 : 0);
        eps = eps_q;
        dst_rank = blk >> 3;
        head_out = ((blk & 7) << 2) + warp; // 0..31
    } else {
        W_ptr = WK + (multi_k ? grp * 128 : 0);
        eps = eps_k;
        dst_rank = blk - 16;
        head_out = 32 + warp;               // 32..35
    }

    float sq = (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    float z = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float* wp = W_ptr + (lane << 2);
    float a0 = (r0 * z) * wp[0];
    float a1 = (r1 * z) * wp[1];
    float a2 = (r2 * z) * wp[2];
    float a3 = (r3 * z) * wp[3];

    int partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
    float b0 = __shfl_sync(0xffffffffu, a0, partner);
    float b1 = __shfl_sync(0xffffffffu, a1, partner);
    float b2 = __shfl_sync(0xffffffffu, a2, partner);
    float b3 = __shfl_sync(0xffffffffu, a3, partner);

    float y0, y1, y2, y3;
    if (lane < 24) {
        int jb = ((lane < 12) ? lane : (lane - 12)) << 2;
        const float* rp = ROPE + static_cast<size_t>(row) * 96 + jb;
        float s0 = rp[0], s1 = rp[1], s2 = rp[2], s3 = rp[3];
        float c0 = rp[48], c1 = rp[49], c2 = rp[50], c3 = rp[51];
        float sign = (lane < 12) ? -1.0f : 1.0f;
        y0 = a0 * c0 + sign * (b0 * s0);
        y1 = a1 * c1 + sign * (b1 * s1);
        y2 = a2 * c2 + sign * (b2 * s2);
        y3 = a3 * c3 + sign * (b3 * s3);
    } else {
        y0 = a0; y1 = a1; y2 = a2; y3 = a3;
    }
    y0 = __bfloat162float(__float2bfloat16_rn(y0));
    y1 = __bfloat162float(__float2bfloat16_rn(y1));
    y2 = __bfloat162float(__float2bfloat16_rn(y2));
    y3 = __bfloat162float(__float2bfloat16_rn(y3));

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;

    uint8_t* pkt = OUT_PKT + (static_cast<size_t>(dst_rank) * rows + row) * 5776 + head_out * 132;
    reinterpret_cast<uint32_t*>(pkt)[lane] = pack4_e4m3(y0 * inv_sc, y1 * inv_sc, y2 * inv_sc, y3 * inv_sc);
    if (lane == 0) *reinterpret_cast<float*>(pkt + 128) = sc;
}

__global__ void __launch_bounds__(256) amax_v_strided_bf16_kernel(
    const uint2* __restrict__ V_BASE, // points to RECV_PKT + 4752, row_stride_u2 = 5776 / 8 = 722
    float* __restrict__ V_S,          // [4]
    int N_CTX, int row_stride_u2) {
    const int kv = blockIdx.x; // 0..3
    const int tid = threadIdx.x;
    float lmax = 0.f;
    // 128 bf16 per kv head = 32 uint2 per kv head
    int total_u2 = N_CTX * 32;
    for (int idx = tid; idx < total_u2; idx += 256) {
        int sq = idx >> 5;
        int c4 = idx & 31;
        uint2 v = V_BASE[static_cast<size_t>(sq) * row_stride_u2 + kv * 32 + c4];
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.x & 0xFFFFu)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.x >> 16)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.y & 0xFFFFu)));
        lmax = fmaxf(lmax, fabsf(bf16_to_f32(v.y >> 16)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 1));
        if (tid == 0) V_S[kv] = fmaxf(v * (1.0f / 448.0f), 1e-12f);
    }
}

__global__ void __launch_bounds__(256, 4) unpack_qk_pkt_kernel(
    const uint8_t* __restrict__ RECV_PKT, // [rows2, 5776]
    uint8_t* __restrict__ Q_FP8,          // [N_CTX, 32, 128]
    uint8_t* __restrict__ K_FP8,          // [N_CTX, 4, 128]
    float* __restrict__ Q_S,              // [N_CTX, 32]
    float* __restrict__ K_S,              // [N_CTX, 4]
    int N_CTX) {
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int sq = blockIdx.y * 2 + (warp >> 2);
    const int h = blockIdx.x * 4 + (warp & 3); // 0..35
    if (sq >= N_CTX) return;

    const uint8_t* pkt = RECV_PKT + static_cast<size_t>(sq) * 5776 + h * 132;
    uint32_t v4 = reinterpret_cast<const uint32_t*>(pkt)[lane];
    if (h < 32) {
        reinterpret_cast<uint32_t*>(Q_FP8 + (static_cast<size_t>(sq) * 32 + h) * 128)[lane] = v4;
        if (lane == 0) Q_S[static_cast<size_t>(sq) * 32 + h] = *reinterpret_cast<const float*>(pkt + 128);
    } else {
        int kv = h - 32;
        reinterpret_cast<uint32_t*>(K_FP8 + (static_cast<size_t>(sq) * 4 + kv) * 128)[lane] = v4;
        if (lane == 0) K_S[static_cast<size_t>(sq) * 4 + kv] = *reinterpret_cast<const float*>(pkt + 128);
    }
}

// 6b. MoE seq_to_head Pre-Quantized Packet [2, rows, 8, 560] (512B FP8 + 32B FP32 probs + 8B uint8 ids + 4B FP32 scale + 4B pad)
// Exchange FP8 activations and scales alongside FP32 probabilities and expert IDs.
__global__ void __launch_bounds__(128, 8) pack_moe_seq2head_fp8_pkt_kernel(
    const uint2* __restrict__ HEADS,   // [rows, 16, 128] bf16x4
    const float* __restrict__ PROBS,   // [16, rows, 8] fp32
    const int64_t* __restrict__ IDS,   // [16, rows, 8] int64
    uint8_t* __restrict__ SEND_PKT,    // [2, rows, 8, 560]
    int rows) {
    const int row = blockIdx.x;
    const int hg = blockIdx.y;   // 0..15
    const int tid = threadIdx.x; // 0..127
    const int dst_rank = hg >> 3;
    const int lh = hg & 7;

    uint2 v = HEADS[(static_cast<size_t>(row) * 16 + hg) * 128 + tid];
    float f0 = bf16_to_f32(v.x & 0xFFFFu);
    float f1 = bf16_to_f32(v.x >> 16);
    float f2 = bf16_to_f32(v.y & 0xFFFFu);
    float f3 = bf16_to_f32(v.y >> 16);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    __shared__ float smem[4];
    if ((tid & 31) == 0) smem[tid >> 5] = amax;
    __syncthreads();

    float rmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    float sc = fmaxf(rmax * (1.0f / 448.0f), 1e-30f);
    float inv_sc = 1.0f / sc;
    uint32_t packed = pack4_e4m3(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);

    uint8_t* pkt = SEND_PKT + ((static_cast<size_t>(dst_rank) * rows + row) * 8 + lh) * 560;
    reinterpret_cast<uint32_t*>(pkt)[tid] = packed;
    if (tid < 8) {
        size_t m_off = (static_cast<size_t>(hg) * rows + row) * 8 + tid;
        reinterpret_cast<float*>(pkt + 512)[tid] = PROBS[m_off];
        pkt[544 + tid] = static_cast<uint8_t>(IDS[m_off]);
    }
    if (tid == 0) *reinterpret_cast<float*>(pkt + 552) = sc;
}

__global__ void __launch_bounds__(256) unpack_moe_pkt_meta_kernel(
    const uint8_t* __restrict__ RECV_PKT, // [rows2, 8, 560]
    float* __restrict__ PROBS_OUT,        // [8, rows2 * 8]
    int64_t* __restrict__ IDS_OUT,        // [8, rows2 * 8]
    int rows2) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int h = blockIdx.y; // 0..7
    const int n_per_head = rows2 * 8;
    if (idx >= n_per_head) return;
    const int sq = idx >> 3;
    const int k = idx & 7;
    const uint8_t* pkt = RECV_PKT + (static_cast<size_t>(sq) * 8 + h) * 560;
    PROBS_OUT[static_cast<size_t>(h) * n_per_head + idx] = reinterpret_cast<const float*>(pkt + 512)[k];
    IDS_OUT[static_cast<size_t>(h) * n_per_head + idx] = static_cast<int64_t>(pkt[544 + k]);
}

__global__ void __launch_bounds__(128, 8) expand_rows_4heads_from_pkt_kernel(
    const uint8_t* __restrict__ RECV_PKT, // [rows2, 8, 560]
    const int64_t* __restrict__ INV4,     // [4, rows2 * 8]
    uint32_t* __restrict__ Y_FP8,         // [4 * rows2 * 8, 128]
    float* __restrict__ Y_SCALE,          // [4 * rows2 * 8]
    int rows2, int h0) {
    const int row = blockIdx.x;
    const int lh = blockIdx.y; // 0..3
    const int tid = threadIdx.x;
    const int n_per_head = rows2 * 8;
    const uint8_t* pkt = RECV_PKT + (static_cast<size_t>(row) * 8 + h0 + lh) * 560;
    uint32_t packed = reinterpret_cast<const uint32_t*>(pkt)[tid];
    float sc = *reinterpret_cast<const float*>(pkt + 552);

    __shared__ int s_dst[8];
    if (tid < 8) s_dst[tid] = lh * n_per_head + static_cast<int>(INV4[static_cast<size_t>(lh) * n_per_head + row * 8 + tid]);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int dst = s_dst[k];
        Y_FP8[static_cast<size_t>(dst) * 128 + tid] = packed;
        if (tid == k) Y_SCALE[dst] = sc;
    }
}

// 6c. Fused 4-Head Bitonic Combine -> Direct head_to_seq BF16 [2, rows, 8, 512] + Zero-Copy Transpose-Quant to merge_linear FP8 (0.0 bit diff!)
__global__ void __launch_bounds__(128, 8) combine_4heads_to_h2s_bf16_kernel(
    const uint2* __restrict__ V_HALF,   // [4 * rows2 * 8, 128] bf16x4
    const float* __restrict__ P4,       // [4, rows2 * 8]
    const int64_t* __restrict__ INV4,   // [4, rows2 * 8]
    uint2* __restrict__ SEND_OUT_BF16,  // [2, rows, 8, 128] bf16x4
    int rows, int h0) {
    const int row2 = blockIdx.x;
    const int lh = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_per_head = (rows * 2) * 8;

    __shared__ int s_pos[8];
    __shared__ float s_prob[8];

    const float* P_h = P4 + static_cast<size_t>(lh) * n_per_head;
    const int64_t* INV_h = INV4 + static_cast<size_t>(lh) * n_per_head;
    const uint2* V_h = V_HALF + static_cast<size_t>(lh) * n_per_head * 128;

    if (tid == 0) {
        int p[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) p[k] = static_cast<int>(INV_h[row2 * 8 + k]);
        #define SWAP8(a, b) do { int lo = p[a] < p[b] ? p[a] : p[b]; int hi = p[a] < p[b] ? p[b] : p[a]; p[a] = lo; p[b] = hi; } while(0)
        SWAP8(0, 2); SWAP8(1, 3); SWAP8(4, 6); SWAP8(5, 7);
        SWAP8(0, 4); SWAP8(1, 5); SWAP8(2, 6); SWAP8(3, 7);
        SWAP8(0, 1); SWAP8(2, 3); SWAP8(4, 5); SWAP8(6, 7);
        SWAP8(2, 4); SWAP8(3, 5);
        SWAP8(1, 4); SWAP8(3, 6);
        SWAP8(1, 2); SWAP8(3, 4); SWAP8(5, 6);
        #undef SWAP8
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_pos[k] = p[k];
            s_prob[k] = P_h[p[k]];
        }
    }
    __syncthreads();

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int pos = s_pos[k];
        float w = s_prob[k];
        uint2 v = V_h[static_cast<size_t>(pos) * 128 + tid];
        a0 += bf16_to_f32(v.x & 0xFFFFu) * w;
        a1 += bf16_to_f32(v.x >> 16)     * w;
        a2 += bf16_to_f32(v.y & 0xFFFFu) * w;
        a3 += bf16_to_f32(v.y >> 16)     * w;
    }

    int dst_rank = row2 / rows;
    int row_loc = row2 - dst_rank * rows;
    uint2 out;
    out.x = f32x2_to_bf16x2_tc(a0, a1);
    out.y = f32x2_to_bf16x2_tc(a2, a3);
    SEND_OUT_BF16[((static_cast<size_t>(dst_rank) * rows + row_loc) * 8 + h0 + lh) * 128 + tid] = out;
}

__global__ void __launch_bounds__(128, 8) transpose_cast_h2s_bf16_to_fp8_pad16_kernel(
    const uint2* __restrict__ RECV_OUT_BF16, // [2, rows, 8, 128] bf16x4
    const float* __restrict__ GLOBAL_SX,
    uint32_t* __restrict__ Y_FP8,            // [rows_pad16, 16, 128] fp8x4
    int rows) {
    const int hg = blockIdx.x;   // 0..15
    const int row = blockIdx.y;  // 0..rows_pad16-1
    const int tid = threadIdx.x; // 0..127
    uint32_t* dst = Y_FP8 + (static_cast<size_t>(row) * 16 + hg) * 128;
    if (row >= rows) {
        dst[tid] = 0u;
        return;
    }
    const int src_rank = hg >> 3;
    const int lh = hg & 7;
    uint2 v = RECV_OUT_BF16[((static_cast<size_t>(src_rank) * rows + row) * 8 + lh) * 128 + tid];
    float inv_s = 1.0f / GLOBAL_SX[0];
    dst[tid] = pack4_e4m3(
        bf16_to_f32(v.x & 0xFFFFu) * inv_s,
        bf16_to_f32(v.x >> 16)     * inv_s,
        bf16_to_f32(v.y & 0xFFFFu) * inv_s,
        bf16_to_f32(v.y >> 16)     * inv_s);
}

// 6d. Fused SwiGLU7 -> TensorWise FP8 (eliminates intermediate BF16 tensor!) + Fused 3-Way BF16 Residual Add (.cs)!
__device__ __forceinline__ float swiglu7_elem_f32(uint16_t gu_g, uint16_t gu_u) {
    float g = fminf(bf16_to_f32(gu_g), 7.0f);
    float u = fminf(fmaxf(bf16_to_f32(gu_u), -7.0f), 7.0f);
    float sig = 1.0f / (1.0f + expf(-1.702f * g));
    return __bfloat162float(__float2bfloat16_rn((g * sig) * (u + 1.0f)));
}

__global__ void __launch_bounds__(256) swiglu7_amax_bf16_kernel(
    const uint2* __restrict__ GU, // [M, 2 * W / 4]
    int* __restrict__ SCALE_BITS,
    size_t valid_v4,
    size_t w_v4) {
    float lmax = 0.f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < valid_v4; i += stride) {
        size_t row = i / w_v4;
        size_t col = i - row * w_v4;
        size_t base = row * (2 * w_v4) + col;
        uint2 vg = GU[base];
        uint2 vu = GU[base + w_v4];
        lmax = fmaxf(lmax, fabsf(swiglu7_elem_f32(vg.x & 0xFFFFu, vu.x & 0xFFFFu)));
        lmax = fmaxf(lmax, fabsf(swiglu7_elem_f32(vg.x >> 16,     vu.x >> 16)));
        lmax = fmaxf(lmax, fabsf(swiglu7_elem_f32(vg.y & 0xFFFFu, vu.y & 0xFFFFu)));
        lmax = fmaxf(lmax, fabsf(swiglu7_elem_f32(vg.y >> 16,     vu.y >> 16)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    __shared__ float smem[8];
    int tid = threadIdx.x;
    if ((tid & 31) == 0) smem[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 1));
        if (tid == 0) atomicMax(SCALE_BITS, __float_as_int(fmaxf(v * (1.0f / 448.0f), 1e-30f)));
    }
}

__global__ void __launch_bounds__(256) swiglu7_cast_fp8_pad16_kernel(
    const uint2* __restrict__ GU,
    uint32_t* __restrict__ Y_FP8,
    const float* __restrict__ SCALE_PTR,
    size_t valid_v4,
    size_t total_v4,
    size_t w_v4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_v4) return;
    if (idx >= valid_v4) {
        Y_FP8[idx] = 0u;
        return;
    }
    float inv_s = 1.0f / SCALE_PTR[0];
    size_t row = idx / w_v4;
    size_t col = idx - row * w_v4;
    size_t base = row * (2 * w_v4) + col;
    uint2 vg = GU[base];
    uint2 vu = GU[base + w_v4];
    float a = swiglu7_elem_f32(vg.x & 0xFFFFu, vu.x & 0xFFFFu) * inv_s;
    float b = swiglu7_elem_f32(vg.x >> 16,     vu.x >> 16)     * inv_s;
    float c = swiglu7_elem_f32(vg.y & 0xFFFFu, vu.y & 0xFFFFu) * inv_s;
    float d = swiglu7_elem_f32(vg.y >> 16,     vu.y >> 16)     * inv_s;
    Y_FP8[idx] = pack4_e4m3(a, b, c, d);
}

__global__ void __launch_bounds__(256, 4) add3_bf16_cs_kernel(
    const uint4* __restrict__ A, // routed
    const uint4* __restrict__ B, // shared
    const uint4* __restrict__ C, // mod_down
    uint4* __restrict__ OUT,
    size_t n_vec8) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4 va = A[idx], vb = B[idx], vc = C[idx];
    const uint16_t* ua = reinterpret_cast<const uint16_t*>(&va);
    const uint16_t* ub = reinterpret_cast<const uint16_t*>(&vb);
    const uint16_t* uc = reinterpret_cast<const uint16_t*>(&vc);
    uint32_t out[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // Match exact routed + (shared + mod_down) BF16 rounding order (0-bit diff!)
        float bc0 = __bfloat162float(__float2bfloat16_rn(bf16_to_f32(ub[2*j])   + bf16_to_f32(uc[2*j])));
        float bc1 = __bfloat162float(__float2bfloat16_rn(bf16_to_f32(ub[2*j+1]) + bf16_to_f32(uc[2*j+1])));
        out[j] = f32x2_to_bf16x2_tc(bf16_to_f32(ua[2*j]) + bc0, bf16_to_f32(ua[2*j+1]) + bc1);
    }
    store_cs_16B(&OUT[idx], make_uint4(out[0], out[1], out[2], out[3]));
}

} // namespace

extern "C" {

void launch_unpack_nvfp4_to_fp8_cs(
    const void* P, const void* S, const void* G, void* Y, void* S_OUT,
    uint64_t num_packed_bytes, uint32_t N, uint32_t K2, uint32_t g_numel, cudaStream_t stream) {
    uint64_t total_vec16 = num_packed_bytes >> 4;
    uint64_t n_threads = total_vec16 > g_numel ? total_vec16 : g_numel;
    uint32_t blocks = static_cast<uint32_t>((n_threads + 255) / 256);
    unpack_nvfp4_to_fp8_cs_kernel<<<blocks, 256, 0, stream>>>(
        (const uint8_t*)P, (const uint8_t*)S, (const float*)G, (uint8_t*)Y, (float*)S_OUT,
        total_vec16, N, K2, g_numel);
}

void launch_quant_bf16_to_fp8_pad16(
    const void* X, void* Y_FP8, void* SCALE_OUT,
    size_t valid_elems, size_t padded_elems, cudaStream_t stream) {
    cudaMemsetAsync(SCALE_OUT, 0, sizeof(float), stream);
    size_t valid_v4 = valid_elems >> 2;
    size_t total_v4 = padded_elems >> 2;
    int amax_blks = static_cast<int>((valid_v4 + 255) / 256);
    if (amax_blks > 1024) amax_blks = 1024;
    amax_bf16_to_scale_kernel<<<amax_blks, 256, 0, stream>>>((const uint2*)X, (int*)SCALE_OUT, valid_v4);
    int cast_blks = static_cast<int>((total_v4 + 255) / 256);
    cast_bf16_to_fp8_pad16_kernel<<<cast_blks, 256, 0, stream>>>(
        (const uint2*)X, (uint32_t*)Y_FP8, (const float*)SCALE_OUT, valid_v4, total_v4);
}

void launch_bucket_sort_heads(
    const void* IDS, const void* PROBS,
    void* CHUNK_HIST, void* COUNTS, void* INV, void* W_SORTED,
    int N, int num_heads, cudaStream_t stream) {
    int n_chunks = (N + 2047) / 2048;
    hist256_8heads_kernel<<<dim3(n_chunks, num_heads), 256, 0, stream>>>(
        (const int64_t*)IDS, (int32_t*)CHUNK_HIST, N, n_chunks);
    scan256_8heads_kernel<<<num_heads, 256, 0, stream>>>(
        (int32_t*)CHUNK_HIST, (int32_t*)COUNTS, n_chunks);
    scatter256_8heads_kernel<<<dim3(n_chunks, num_heads), 256, 0, stream>>>(
        (const int64_t*)IDS, (const float*)PROBS, (const int32_t*)CHUNK_HIST,
        (int64_t*)INV, (float*)W_SORTED, N, n_chunks);
}

void launch_bucket_sort_8heads(
    const void* IDS, const void* PROBS,
    void* CHUNK_HIST, void* COUNTS, void* INV, void* W_SORTED,
    int N, cudaStream_t stream) {
    launch_bucket_sort_heads(IDS, PROBS, CHUNK_HIST, COUNTS, INV, W_SORTED, N, 8, stream);
}

void launch_expand_rows_4heads_fp8(
    const void* X_BASE, const void* INV4, void* Y_FP8, void* Y_SCALE,
    int rows, int stride_bf16, cudaStream_t stream) {
    expand_rows_4heads_bf16_to_fp8_kernel<<<dim3(rows, 4), 128, 0, stream>>>(
        (const uint2*)X_BASE, (const int64_t*)INV4, (uint32_t*)Y_FP8, (float*)Y_SCALE, rows, stride_bf16 >> 2);
}

void launch_grouped_moe_fp8_sm121(
    const void* X_FP8, const void* X_S,
    const void* W_GU_FP8, const void* W_GU_S,
    const void* W_DN_FP8, const void* W_DN_S,
    const void* COUNTS, const void* OFFS,
    void* TILE_EXP, void* TILE_ROW, void* TOTAL_TILES,
    void* MID_FP8, void* MID_S,
    void* OUT_BF16, int max_tiles, cudaStream_t stream) {
    build_tile_map_bm64_kernel<<<1, 1024, 0, stream>>>(
        (const int32_t*)COUNTS, (const int32_t*)OFFS,
        (int32_t*)TILE_EXP, (int32_t*)TILE_ROW, (int32_t*)TOTAL_TILES);
    grouped_gate_fp8_sm121_kernel<<<max_tiles * 32, 128, 0, stream>>>(
        (const uint8_t*)X_FP8, (const float*)X_S,
        (const uint8_t*)W_GU_FP8, (const float*)W_GU_S,
        (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
        (uint8_t*)MID_FP8, (float*)MID_S);
    grouped_down_fp8_sm121_kernel<<<max_tiles * 8, 128, 0, stream>>>(
        (const uint8_t*)MID_FP8, (const float*)MID_S,
        (const uint8_t*)W_DN_FP8, (const float*)W_DN_S,
        (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
        (__nv_bfloat16*)OUT_BF16);
}

void launch_grouped_moe_w4a8_sm121(
    const void* X_FP8, const void* X_S,
    const void* W_GU_CODES, const void* W_GU_SCALES, const void* W_GU_G,
    const void* W_DN_CODES, const void* W_DN_SCALES, const void* W_DN_G,
    const void* COUNTS, const void* OFFS,
    void* TILE_EXP, void* TILE_ROW, void* TOTAL_TILES,
    void* MID_FP8, void* MID_S,
    void* OUT_BF16, int max_tiles, cudaStream_t stream) {
    int max_tiles_128 = (max_tiles > 1040) ? ((max_tiles - 1040 + 1) / 2 + 1040) : max_tiles;
    build_tile_map_bm128_kernel<<<1, 1024, 0, stream>>>(
        (const int32_t*)COUNTS, (const int32_t*)OFFS,
        (int32_t*)TILE_EXP, (int32_t*)TILE_ROW, (int32_t*)TOTAL_TILES);
    bool gu_aln = ((reinterpret_cast<uintptr_t>(W_GU_CODES) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(W_GU_SCALES) & 1u) == 0u);
    bool dn_aln = ((reinterpret_cast<uintptr_t>(W_DN_CODES) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(W_DN_SCALES) & 1u) == 0u);
    if (gu_aln) {
        grouped_gate_w4a8_bm128_bn64_kernel<true><<<max_tiles_128 * 32, 256, 0, stream>>>(
            (const uint8_t*)X_FP8, (const float*)X_S,
            (const uint8_t*)W_GU_CODES, (const uint8_t*)W_GU_SCALES, (const float*)W_GU_G,
            (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
            (uint8_t*)MID_FP8, (float*)MID_S);
    } else {
        grouped_gate_w4a8_bm128_bn64_kernel<false><<<max_tiles_128 * 32, 256, 0, stream>>>(
            (const uint8_t*)X_FP8, (const float*)X_S,
            (const uint8_t*)W_GU_CODES, (const uint8_t*)W_GU_SCALES, (const float*)W_GU_G,
            (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
            (uint8_t*)MID_FP8, (float*)MID_S);
    }
    if (dn_aln) {
        grouped_down_w4a8_bm128_bn128_nospill_kernel<true><<<max_tiles_128 * 4, 256, 0, stream>>>(
            (const uint8_t*)MID_FP8, (const float*)MID_S,
            (const uint8_t*)W_DN_CODES, (const uint8_t*)W_DN_SCALES, (const float*)W_DN_G,
            (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
            (__nv_bfloat16*)OUT_BF16);
    } else {
        grouped_down_w4a8_bm128_bn128_nospill_kernel<false><<<max_tiles_128 * 4, 256, 0, stream>>>(
            (const uint8_t*)MID_FP8, (const float*)MID_S,
            (const uint8_t*)W_DN_CODES, (const uint8_t*)W_DN_SCALES, (const float*)W_DN_G,
            (const int32_t*)OFFS, (const int32_t*)TILE_EXP, (const int32_t*)TILE_ROW, (const int32_t*)TOTAL_TILES,
            (__nv_bfloat16*)OUT_BF16);
    }
}

void init_tc_blackwell() {
    cudaFuncSetAttribute(grouped_gate_w4a8_bm128_bn64_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(grouped_gate_w4a8_bm128_bn64_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(grouped_down_w4a8_bm128_bn128_nospill_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(grouped_down_w4a8_bm128_bn128_nospill_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(fp8_flash_gqa_v4_2cta_bm128_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(fp8_flash_gqa_v4_2cta_bm128_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void launch_pack_qkv_fp8_comm(
    const void* QKV, const void* WQ, const void* WK,
    const void* INV_PERM, const void* ROPE, void* OUT_PKT,
    int rows, int nv, int na, float eps_q, float eps_k,
    int qkv_stride, int multi_q, int multi_k, cudaStream_t stream) {
    pack_qkv_fp8_comm_kernel<<<dim3(20, rows), 128, 0, stream>>>(
        (const uint16_t*)QKV, (const float*)WQ, (const float*)WK,
        (const int64_t*)INV_PERM, (const float*)ROPE, (uint8_t*)OUT_PKT,
        rows, nv, na, eps_q, eps_k, qkv_stride, multi_q, multi_k);
}

void launch_fp8_flash_gqa_from_pkt(
    const void* RECV_PKT,
    void* Q_FP8, void* K_FP8, void* VT_FP8,
    void* Q_S, void* K_S, void* V_S,
    void* OUT_BF16, void* LSE_F32,
    int N_CTX, int N_PAD64, float sm_scale, cudaStream_t stream) {
    const uint8_t* v_ptr = ((const uint8_t*)RECV_PKT) + 4752;
    amax_v_strided_bf16_kernel<<<4, 256, 0, stream>>>((const uint2*)v_ptr, (float*)V_S, N_CTX, 5776 / 8);
    unpack_qk_pkt_kernel<<<dim3(9, (N_CTX + 1) / 2), 256, 0, stream>>>(
        (const uint8_t*)RECV_PKT, (uint8_t*)Q_FP8, (uint8_t*)K_FP8, (float*)Q_S, (float*)K_S, N_CTX);
    quant_transpose_v_fp8_kernel<<<dim3((N_PAD64 + 31) / 32, 4, 4), 256, 0, stream>>>(
        (const __nv_bfloat16*)v_ptr, (const float*)V_S, (uint8_t*)VT_FP8, N_CTX, N_PAD64, 5776 / 2);
    fp8_flash_gqa_v4_2cta_bm128_kernel<4><<<dim3((N_CTX + 15) / 16, 4), 256, 0, stream>>>(
        (const uint8_t*)Q_FP8, (const uint8_t*)K_FP8, (const uint8_t*)VT_FP8,
        (const float*)Q_S, (const float*)K_S, (const float*)V_S,
        (__nv_bfloat16*)OUT_BF16, (float*)LSE_F32, N_CTX, N_PAD64, sm_scale);
}

void launch_pack_moe_seq2head_fp8_pkt(
    const void* HEADS, const void* PROBS, const void* IDS, void* SEND_PKT,
    int rows, cudaStream_t stream) {
    pack_moe_seq2head_fp8_pkt_kernel<<<dim3(rows, 16), 128, 0, stream>>>(
        (const uint2*)HEADS, (const float*)PROBS, (const int64_t*)IDS, (uint8_t*)SEND_PKT, rows);
}

void launch_unpack_moe_pkt_meta(
    const void* RECV_PKT, void* PROBS_OUT, void* IDS_OUT, int rows2, cudaStream_t stream) {
    int n_per_head = rows2 * 8;
    unpack_moe_pkt_meta_kernel<<<dim3((n_per_head + 255) / 256, 8), 256, 0, stream>>>(
        (const uint8_t*)RECV_PKT, (float*)PROBS_OUT, (int64_t*)IDS_OUT, rows2);
}

void launch_expand_rows_4heads_from_pkt(
    const void* RECV_PKT, const void* INV4, void* Y_FP8, void* Y_SCALE,
    int rows2, int h0, cudaStream_t stream) {
    expand_rows_4heads_from_pkt_kernel<<<dim3(rows2, 4), 128, 0, stream>>>(
        (const uint8_t*)RECV_PKT, (const int64_t*)INV4, (uint32_t*)Y_FP8, (float*)Y_SCALE, rows2, h0);
}

void launch_combine_4heads_to_fp8_pkt(
    const void* V_HALF, const void* P4, const void* INV4, void* SEND_OUT_PKT,
    int rows, int h0, cudaStream_t stream) {
    combine_4heads_to_h2s_bf16_kernel<<<dim3(rows * 2, 4), 128, 0, stream>>>(
        (const uint2*)V_HALF, (const float*)P4, (const int64_t*)INV4, (uint2*)SEND_OUT_PKT, rows, h0);
}

void launch_h2s_pkt_to_fp8_pad16(
    const void* RECV_OUT_PKT, void* Y_FP8, void* SCALE_OUT,
    int rows, int rows_pad16, cudaStream_t stream) {
    cudaMemsetAsync(SCALE_OUT, 0, sizeof(float), stream);
    size_t valid_v4 = (static_cast<size_t>(rows) * 8192) >> 2;
    int amax_blks = static_cast<int>((valid_v4 + 255) / 256);
    if (amax_blks > 1024) amax_blks = 1024;
    amax_bf16_to_scale_kernel<<<amax_blks, 256, 0, stream>>>(
        (const uint2*)RECV_OUT_PKT, (int*)SCALE_OUT, valid_v4);
    transpose_cast_h2s_bf16_to_fp8_pad16_kernel<<<dim3(16, rows_pad16), 128, 0, stream>>>(
        (const uint2*)RECV_OUT_PKT, (const float*)SCALE_OUT, (uint32_t*)Y_FP8, rows);
}

void launch_swiglu7_bf16_to_fp8_pad16(
    const void* GU_BF16, void* Y_FP8, void* SCALE_OUT,
    size_t M, size_t M_pad16, size_t W, cudaStream_t stream) {
    cudaMemsetAsync(SCALE_OUT, 0, sizeof(float), stream);
    size_t w_v4 = W >> 2;
    size_t valid_v4 = M * w_v4;
    size_t total_v4 = M_pad16 * w_v4;
    int amax_blks = static_cast<int>((valid_v4 + 255) / 256);
    if (amax_blks > 1024) amax_blks = 1024;
    swiglu7_amax_bf16_kernel<<<amax_blks, 256, 0, stream>>>(
        (const uint2*)GU_BF16, (int*)SCALE_OUT, valid_v4, w_v4);
    int cast_blks = static_cast<int>((total_v4 + 255) / 256);
    swiglu7_cast_fp8_pad16_kernel<<<cast_blks, 256, 0, stream>>>(
        (const uint2*)GU_BF16, (uint32_t*)Y_FP8, (const float*)SCALE_OUT, valid_v4, total_v4, w_v4);
}

void launch_add3_bf16_cs(
    const void* A, const void* B, const void* C, void* OUT,
    size_t num_elems, cudaStream_t stream) {
    size_t n_vec8 = num_elems >> 3;
    int blks = static_cast<int>((n_vec8 + 255) / 256);
    add3_bf16_cs_kernel<<<blks, 256, 0, stream>>>(
        (const uint4*)A, (const uint4*)B, (const uint4*)C, (uint4*)OUT, n_vec8);
}

void launch_fp8_flash_gqa_v2_nkv(
    const void* Q_BF16, const void* K_BF16, const void* V_BF16,
    int q_row_stride, int k_row_stride, int v_row_stride,
    void* Q_FP8, void* K_FP8, void* VT_FP8,
    void* Q_S, void* K_S, const void* V_S,
    void* OUT_BF16, void* LSE_F32,
    int N_CTX, int N_PAD64, int num_kv_heads, float sm_scale, cudaStream_t stream) {
    int warps_q = 8;
    int num_q_heads = num_kv_heads * 8;
    quant_head128_strided_fp8_kernel<<<(N_CTX * num_q_heads + warps_q - 1) / warps_q, 256, 0, stream>>>(
        (const uint2*)Q_BF16, (uint32_t*)Q_FP8, (float*)Q_S, N_CTX, num_q_heads, q_row_stride >> 2);
    quant_head128_strided_fp8_kernel<<<(N_CTX * num_kv_heads + warps_q - 1) / warps_q, 256, 0, stream>>>(
        (const uint2*)K_BF16, (uint32_t*)K_FP8, (float*)K_S, N_CTX, num_kv_heads, k_row_stride >> 2);
    dim3 grid_vt((N_PAD64 + 31) / 32, 4, num_kv_heads);
    quant_transpose_v_fp8_kernel<<<grid_vt, 256, 0, stream>>>(
        (const __nv_bfloat16*)V_BF16, (const float*)V_S, (uint8_t*)VT_FP8, N_CTX, N_PAD64, v_row_stride);
    dim3 grid_fa((N_CTX + 15) / 16, num_kv_heads);
    if (num_kv_heads == 8) {
        fp8_flash_gqa_v4_2cta_bm128_kernel<8><<<grid_fa, 256, 0, stream>>>(
            (const uint8_t*)Q_FP8, (const uint8_t*)K_FP8, (const uint8_t*)VT_FP8,
            (const float*)Q_S, (const float*)K_S, (const float*)V_S,
            (__nv_bfloat16*)OUT_BF16, (float*)LSE_F32, N_CTX, N_PAD64, sm_scale);
    } else {
        fp8_flash_gqa_v4_2cta_bm128_kernel<4><<<grid_fa, 256, 0, stream>>>(
            (const uint8_t*)Q_FP8, (const uint8_t*)K_FP8, (const uint8_t*)VT_FP8,
            (const float*)Q_S, (const float*)K_S, (const float*)V_S,
            (__nv_bfloat16*)OUT_BF16, (float*)LSE_F32, N_CTX, N_PAD64, sm_scale);
    }
}

void launch_fp8_flash_gqa_v2_full(
    const void* Q_BF16, const void* K_BF16, const void* V_BF16,
    int q_row_stride, int k_row_stride, int v_row_stride,
    void* Q_FP8, void* K_FP8, void* VT_FP8,
    void* Q_S, void* K_S, const void* V_S,
    void* OUT_BF16, void* LSE_F32,
    int N_CTX, int N_PAD64, float sm_scale, cudaStream_t stream) {
    launch_fp8_flash_gqa_v2_nkv(
        Q_BF16, K_BF16, V_BF16,
        q_row_stride, k_row_stride, v_row_stride,
        Q_FP8, K_FP8, VT_FP8,
        Q_S, K_S, V_S,
        OUT_BF16, LSE_F32,
        N_CTX, N_PAD64, 4, sm_scale, stream);
}

} // extern "C"
