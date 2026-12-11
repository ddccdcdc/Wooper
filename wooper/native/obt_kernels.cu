#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// OBT (Ortho-BitTensor) Universal GPU Inference Engine (DLL)
// Supports:
//   - OBT-4: Full-Row FWHT + MMA-Interleaved INT4 (m8n8k32.s4, LDS.128, L2-Swizzled)
//   - OBT-8: Full-Row FWHT + MMA-Interleaved INT8 (m8n8k16.s8, LDS.128, L2-Swizzled)
//   - OBT-4-GEMV: Memory-bandwidth-optimal warp-parallel INT4 GEMV for small M <= 16
//   - Handles arbitrary non-power-of-2 K by zero-padding in registers/SMEM to Kp = next_pow2(K) (min 128)!
// ============================================================================

// Kernel 1: Hybrid Warp-Shuffle + SMEM Full-Row FWHT + MMA-Interleaved INT4 Pack
// Supports arbitrary K <= Kp (Kp = power of 2 >= 128, Kp <= 8192)
__global__ void obt4_fwht_quant_pack_kernel(
    const half* __restrict__ X,   // (M, K)
    uint32_t* __restrict__ Q,     // (M, Kp/8) MMA-interleaved
    float* __restrict__ S,        // (M,)
    int M, int K, int Kp
) {
    extern __shared__ float smem[]; // Kp floats
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int Kp2 = Kp >> 1;

    const half* x_row = X + (size_t)row * K;
    int num_chunks64 = Kp >> 6;
    for (int c = warp_id; c < num_chunks64; c += 8) {
        int idx0 = (c << 6) + lane * 2;
        int idx1 = idx0 + 1;
        float v0 = (idx0 < K) ? __half2float(x_row[idx0]) : 0.0f;
        float v1 = (idx1 < K) ? __half2float(x_row[idx1]) : 0.0f;

        // Stage 0 (local 2-pt)
        float t0 = v0 + v1;
        float t1 = v0 - v1;
        v0 = t0; v1 = t1;
        // Stages 1..5 (warp shuffle 32-pt -> 64-pt total!)
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            float o0 = __shfl_xor_sync(0xffffffff, v0, off);
            float o1 = __shfl_xor_sync(0xffffffff, v1, off);
            bool up = (lane & off) != 0;
            v0 = up ? (o0 - v0) : (v0 + o0);
            v1 = up ? (o1 - v1) : (v1 + o1);
        }
        smem[idx0] = v0;
        smem[idx1] = v1;
    }
    __syncthreads();

    for (int h = 64; h < Kp; h <<= 1) {
        int step = h << 1;
        for (int idx = tid; idx < Kp2; idx += blockDim.x) {
            int blk = idx / h;
            int off = idx - blk * h;
            int i0 = blk * step + off;
            int i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    float inv_sqrtKp = rsqrtf((float)Kp);
    float local_max = 0.0f;
    for (int i = tid; i < Kp; i += blockDim.x) {
        float v = smem[i] * inv_sqrtKp;
        smem[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));

    __shared__ float warp_max[8];
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();

    float amax = (tid < 8) ? warp_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (tid == 0) {
        warp_max[0] = fmaxf(amax, 1e-8f);
        S[row] = warp_max[0] * (1.0f / 7.0f);
    }
    __syncthreads();

    float inv_s = 7.0f / warp_max[0];
    int Kp8 = Kp >> 3;
    uint32_t* q_row = Q + (size_t)row * Kp8;
    for (int w = tid; w < Kp8; w += blockDim.x) {
        int blk128 = w >> 4;
        int in_blk = w & 15;
        int ks = in_blk >> 2;
        int lig = in_blk & 3;
        int dst_w = (blk128 << 4) + (lig << 2) + ks;

        int base = w << 3;
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = __float2int_rn(smem[base + j] * inv_s);
            q = max(-7, min(7, q)) & 0xF;
            packed |= ((uint32_t)q << (j * 4));
        }
        q_row[dst_w] = packed;
    }
}

// Kernel 2: Hybrid Warp-Shuffle + SMEM Full-Row FWHT + MMA-Interleaved INT8 Pack
// Within each 64-element block (16 uint32 = 4 MMA steps x 4 lanes):
//   interleaved pos = lane_in_g * 4 + ks!
__global__ void obt8_fwht_quant_pack_kernel(
    const half* __restrict__ X,   // (M, K)
    uint32_t* __restrict__ Q,     // (M, Kp/4) MMA-interleaved
    float* __restrict__ S,        // (M,)
    int M, int K, int Kp
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int Kp2 = Kp >> 1;

    const half* x_row = X + (size_t)row * K;
    int num_chunks64 = Kp >> 6;
    for (int c = warp_id; c < num_chunks64; c += 8) {
        int idx0 = (c << 6) + lane * 2;
        int idx1 = idx0 + 1;
        float v0 = (idx0 < K) ? __half2float(x_row[idx0]) : 0.0f;
        float v1 = (idx1 < K) ? __half2float(x_row[idx1]) : 0.0f;
        float t0 = v0 + v1;
        float t1 = v0 - v1;
        v0 = t0; v1 = t1;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            float o0 = __shfl_xor_sync(0xffffffff, v0, off);
            float o1 = __shfl_xor_sync(0xffffffff, v1, off);
            bool up = (lane & off) != 0;
            v0 = up ? (o0 - v0) : (v0 + o0);
            v1 = up ? (o1 - v1) : (v1 + o1);
        }
        smem[idx0] = v0;
        smem[idx1] = v1;
    }
    __syncthreads();

    for (int h = 64; h < Kp; h <<= 1) {
        int step = h << 1;
        for (int idx = tid; idx < Kp2; idx += blockDim.x) {
            int blk = idx / h;
            int off = idx - blk * h;
            int i0 = blk * step + off;
            int i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    float inv_sqrtKp = rsqrtf((float)Kp);
    float local_max = 0.0f;
    for (int i = tid; i < Kp; i += blockDim.x) {
        float v = smem[i] * inv_sqrtKp;
        smem[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));

    __shared__ float warp_max[8];
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();

    float amax = (tid < 8) ? warp_max[tid] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (tid == 0) {
        warp_max[0] = fmaxf(amax, 1e-8f);
        S[row] = warp_max[0] * (1.0f / 127.0f);
    }
    __syncthreads();

    float inv_s = 127.0f / warp_max[0];
    int Kp4 = Kp >> 2;
    uint32_t* q_row = Q + (size_t)row * Kp4;
    for (int w = tid; w < Kp4; w += blockDim.x) {
        int blk64 = w >> 4;
        int in_blk = w & 15;
        int ks = in_blk >> 2;
        int lig = in_blk & 3;
        int dst_w = (blk64 << 4) + (lig << 2) + ks;

        int base = w << 2;
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(smem[base + j] * inv_s);
            q = max(-127, min(127, q)) & 0xFF;
            packed |= ((uint32_t)q << (j * 8));
        }
        q_row[dst_w] = packed;
    }
}

// Kernel 3: OBT-4 LDS.128 L2-Swizzled 128x128x128 INT4 Tensor Core GEMM (+ optional bias!)
__global__ void __launch_bounds__(256, 2) obt4_lds128_gemm_kernel(
    const uint4* __restrict__ QA,
    const uint4* __restrict__ QB,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const half* __restrict__ bias,
    half* __restrict__ Y,
    int M, int N, int Kp
) {
    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 127) >> 7;
    const int GROUP_M = 8;
    int pid = blockIdx.y * grid_n + blockIdx.x;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id_blk = pid / num_pid_in_group;
    int first_pid_m = group_id_blk * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int by = first_pid_m + (pid % group_size_m);
    int bx = (pid % num_pid_in_group) / group_size_m;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    const int warp_m = warp_id >> 1, warp_n = warp_id & 1;
    const int group_id = lane >> 2, tid_in_g = lane & 3;

    __shared__ uint4 smem_A[2][128][4];
    __shared__ uint4 smem_B[2][128][4];

    int32_t acc[4][8][2];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[m][n][0] = 0;
            acc[m][n][1] = 0;
        }

    const int K_u4 = Kp >> 5;
    const int K_tiles = Kp >> 7;
    const int m_base = by * 128;
    const int n_base = bx * 128;

    auto load_tile = [&](int kt, int stage) {
        int r0 = tid >> 2;
        int c  = tid & 3;
        int k_off = kt * 4 + c;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int row = r0 + p * 64;
            int swz_c = c ^ (row & 3);
            int gm = m_base + row;
            smem_A[stage][row][swz_c] = (gm < M) ? QA[(size_t)gm * K_u4 + k_off] : make_uint4(0,0,0,0);
            int gn = n_base + row;
            smem_B[stage][row][swz_c] = (gn < N) ? QB[(size_t)gn * K_u4 + k_off] : make_uint4(0,0,0,0);
        }
    };

    load_tile(0, 0);
    __syncthreads();

    for (int kt = 0; kt < K_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < K_tiles) load_tile(kt + 1, nxt);

        uint4 fa[4], fb[8];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int r = warp_m * 32 + m * 8 + group_id;
            fa[m] = smem_A[cur][r][tid_in_g ^ (r & 3)];
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c = warp_n * 64 + n * 8 + group_id;
            fb[n] = smem_B[cur][c][tid_in_g ^ (c & 3)];
        }

        #define ISSUE_S4(COMP) \
            for (int m = 0; m < 4; ++m) { \
                for (int n = 0; n < 8; ++n) { \
                    asm volatile( \
                        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 " \
                        "{%0, %1}, {%2}, {%3}, {%0, %1};\n" \
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1]) \
                        : "r"(fa[m].COMP), "r"(fb[n].COMP) \
                    ); \
                } \
            }
        ISSUE_S4(x); ISSUE_S4(y); ISSUE_S4(z); ISSUE_S4(w);
        #undef ISSUE_S4
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int gm = m_base + warp_m * 32 + m * 8 + group_id;
        if (gm < M) {
            float sa = SA[gm];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int gn = n_base + warp_n * 64 + n * 8 + tid_in_g * 2;
                if (gn + 1 < N) {
                    float b0 = bias ? __half2float(bias[gn]) : 0.0f;
                    float b1 = bias ? __half2float(bias[gn + 1]) : 0.0f;
                    float y0 = fmaf((float)acc[m][n][0], sa * SB[gn], b0);
                    float y1 = fmaf((float)acc[m][n][1], sa * SB[gn + 1], b1);
                    *reinterpret_cast<half2*>(&Y[(size_t)gm * N + gn]) = __floats2half2_rn(y0, y1);
                } else if (gn < N) {
                    float b0 = bias ? __half2float(bias[gn]) : 0.0f;
                    Y[(size_t)gm * N + gn] = __float2half(fmaf((float)acc[m][n][0], sa * SB[gn], b0));
                }
            }
        }
    }
}

// Kernel 4: OBT-8 LDS.128 L2-Swizzled 128x128x64 INT8 Tensor Core GEMM (+ optional bias!)
__global__ void __launch_bounds__(256, 2) obt8_lds128_gemm_kernel(
    const uint4* __restrict__ QA,
    const uint4* __restrict__ QB,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const half* __restrict__ bias,
    half* __restrict__ Y,
    int M, int N, int Kp
) {
    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 127) >> 7;
    const int GROUP_M = 8;
    int pid = blockIdx.y * grid_n + blockIdx.x;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id_blk = pid / num_pid_in_group;
    int first_pid_m = group_id_blk * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int by = first_pid_m + (pid % group_size_m);
    int bx = (pid % num_pid_in_group) / group_size_m;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    const int warp_m = warp_id >> 1, warp_n = warp_id & 1;
    const int group_id = lane >> 2, tid_in_g = lane & 3;

    __shared__ uint4 smem_A[2][128][4];
    __shared__ uint4 smem_B[2][128][4];

    int32_t acc[4][8][2];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[m][n][0] = 0;
            acc[m][n][1] = 0;
        }

    const int K_u4 = Kp >> 4;   // Kp / 16 uint4s per row (4 int8 per uint32, 16 per uint4)
    const int K_tiles = Kp >> 6; // BK = 64 = 4 uint4s
    const int m_base = by * 128;
    const int n_base = bx * 128;

    auto load_tile = [&](int kt, int stage) {
        int r0 = tid >> 2;
        int c  = tid & 3;
        int k_off = kt * 4 + c;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int row = r0 + p * 64;
            int swz_c = c ^ (row & 3);
            int gm = m_base + row;
            smem_A[stage][row][swz_c] = (gm < M) ? QA[(size_t)gm * K_u4 + k_off] : make_uint4(0,0,0,0);
            int gn = n_base + row;
            smem_B[stage][row][swz_c] = (gn < N) ? QB[(size_t)gn * K_u4 + k_off] : make_uint4(0,0,0,0);
        }
    };

    load_tile(0, 0);
    __syncthreads();

    for (int kt = 0; kt < K_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < K_tiles) load_tile(kt + 1, nxt);

        uint4 fa[4], fb[8];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int r = warp_m * 32 + m * 8 + group_id;
            fa[m] = smem_A[cur][r][tid_in_g ^ (r & 3)];
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c = warp_n * 64 + n * 8 + group_id;
            fb[n] = smem_B[cur][c][tid_in_g ^ (c & 3)];
        }

        #define ISSUE_S8(COMP) \
            for (int m = 0; m < 4; ++m) { \
                for (int n = 0; n < 8; ++n) { \
                    asm volatile( \
                        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 " \
                        "{%0, %1}, {%2}, {%3}, {%0, %1};\n" \
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1]) \
                        : "r"(fa[m].COMP), "r"(fb[n].COMP) \
                    ); \
                } \
            }
        ISSUE_S8(x); ISSUE_S8(y); ISSUE_S8(z); ISSUE_S8(w);
        #undef ISSUE_S8
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int gm = m_base + warp_m * 32 + m * 8 + group_id;
        if (gm < M) {
            float sa = SA[gm];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int gn = n_base + warp_n * 64 + n * 8 + tid_in_g * 2;
                if (gn + 1 < N) {
                    float b0 = bias ? __half2float(bias[gn]) : 0.0f;
                    float b1 = bias ? __half2float(bias[gn + 1]) : 0.0f;
                    float y0 = fmaf((float)acc[m][n][0], sa * SB[gn], b0);
                    float y1 = fmaf((float)acc[m][n][1], sa * SB[gn + 1], b1);
                    *reinterpret_cast<half2*>(&Y[(size_t)gm * N + gn]) = __floats2half2_rn(y0, y1);
                } else if (gn < N) {
                    float b0 = bias ? __half2float(bias[gn]) : 0.0f;
                    Y[(size_t)gm * N + gn] = __float2half(fmaf((float)acc[m][n][0], sa * SB[gn], b0));
                }
            }
        }
    }
}

// Kernel 5: Memory-Bandwidth-Optimal Multi-Token OBT-4 GEMV for small M (1..16)
// Each warp computes 1 output row n across ALL m = 0..M-1 simultaneously,
// reading QB[n] ONCE from GDDR6 and using __dp4a for 4x faster INT4 dot products!
__global__ void obt4_gemv_small_m_kernel(
    const uint4* __restrict__ QA, // (M, Kp/32)
    const uint4* __restrict__ QB, // (N, Kp/32)
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const half* __restrict__ bias,
    half* __restrict__ Y,
    int M, int N, int Kp
) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (n >= N) return;

    int K_u4 = Kp >> 5;
    const uint4* qb = QB + (size_t)n * K_u4;

    int32_t acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0;

    // Fast __dp4a-based 8x signed-nibble dot product (only 2 __dp4a instructions!)
    auto dot8_dp4a = [](uint32_t a, uint32_t b) -> int32_t {
        // Extract even nibbles (0,2,4,6) shifted left by 4 -> signed int8 (scaled by 16)
        // Extract odd nibbles (1,3,5,7) -> signed int8 (scaled by 16)
        uint32_t a_even = (a & 0x0F0F0F0Fu) << 4;
        uint32_t b_even = (b & 0x0F0F0F0Fu) << 4;
        uint32_t a_odd  = (a & 0xF0F0F0F0u);
        uint32_t b_odd  = (b & 0xF0F0F0F0u);
        // Each value is multiplied by 16, so product is multiplied by 256 -> shift right by 8!
        int32_t s = __dp4a((int32_t)a_even, (int32_t)b_even, 0);
        s = __dp4a((int32_t)a_odd, (int32_t)b_odd, s);
        return s >> 8;
    };

    for (int i = lane; i < K_u4; i += 32) {
        uint4 vb = qb[i];
        for (int m = 0; m < M; ++m) {
            uint4 va = QA[(size_t)m * K_u4 + i];
            acc[m] += dot8_dp4a(va.x, vb.x);
            acc[m] += dot8_dp4a(va.y, vb.y);
            acc[m] += dot8_dp4a(va.z, vb.z);
            acc[m] += dot8_dp4a(va.w, vb.w);
        }
    }

    float sb = SB[n];
    float b0 = bias ? __half2float(bias[n]) : 0.0f;
    for (int m = 0; m < M; ++m) {
        int32_t v = acc[m];
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) {
            Y[(size_t)m * N + n] = __float2half(fmaf((float)v, SA[m] * sb, b0));
        }
    }
}

extern "C" {

__declspec(dllexport) void obt4_quant_pack(
    const void* X, void* Q, void* S, int M, int K, int Kp, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    obt4_fwht_quant_pack_kernel<<<M, 256, Kp * sizeof(float), st>>>(
        (const half*)X, (uint32_t*)Q, (float*)S, M, K, Kp
    );
}

__declspec(dllexport) void obt8_quant_pack(
    const void* X, void* Q, void* S, int M, int K, int Kp, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    obt8_fwht_quant_pack_kernel<<<M, 256, Kp * sizeof(float), st>>>(
        (const half*)X, (uint32_t*)Q, (float*)S, M, K, Kp
    );
}

__declspec(dllexport) void obt4_gemm(
    const void* QA, const void* QB, const void* SA, const void* SB,
    const void* bias, void* Y, int M, int N, int Kp, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (M <= 16) {
        int blocks = (N * 32 + 255) / 256;
        obt4_gemv_small_m_kernel<<<blocks, 256, 0, st>>>(
            (const uint4*)QA, (const uint4*)QB, (const float*)SA, (const float*)SB,
            (const half*)bias, (half*)Y, M, N, Kp
        );
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        obt4_lds128_gemm_kernel<<<grid, 256, 0, st>>>(
            (const uint4*)QA, (const uint4*)QB, (const float*)SA, (const float*)SB,
            (const half*)bias, (half*)Y, M, N, Kp
        );
    }
}

__declspec(dllexport) void obt8_gemm(
    const void* QA, const void* QB, const void* SA, const void* SB,
    const void* bias, void* Y, int M, int N, int Kp, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    obt8_lds128_gemm_kernel<<<grid, 256, 0, st>>>(
        (const uint4*)QA, (const uint4*)QB, (const float*)SA, (const float*)SB,
        (const half*)bias, (half*)Y, M, N, Kp
    );
}

} // extern "C"
