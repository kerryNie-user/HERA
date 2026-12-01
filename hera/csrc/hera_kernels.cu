#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <vector>

#define TOPK_MAX 100
#define Q_BITS 8

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    char4 va = *reinterpret_cast<char4*>(&a);
    char4 vb = *reinterpret_cast<char4*>(&b);
    return c + va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
#endif
}

__device__ __forceinline__ float h2f(const at::Half& x) {
    return __half2float(*reinterpret_cast<const __half*>(&x));
}

/* Fast 32-bit word-pair popcount inner product using 64-bit __popcll + trailing 32-bit __popc */
__device__ __forceinline__ void popdot_u32_plane(
    const uint32_t* __restrict__ cw_ptr,
    const uint32_t* __restrict__ s_q,
    int W,
    int32_t& out_pop,
    int32_t& out_ones
) {
    int32_t pop = 0;
    int32_t ones = 0;
    int w = 0;
    for (; w + 1 < W; w += 2) {
        uint64_t cw64 = (uint64_t)cw_ptr[w] | (((uint64_t)cw_ptr[w + 1]) << 32);
        ones += __popcll(cw64);
        #pragma unroll
        for (int b = 0; b < Q_BITS; ++b) {
            const uint32_t* sq = s_q + b * W + w;
            uint64_t qw64 = (uint64_t)sq[0] | (((uint64_t)sq[1]) << 32);
            pop += (__popcll(cw64 & qw64) << b);
        }
    }
    if (w < W) {
        uint32_t cw32 = cw_ptr[w];
        ones += __popc(cw32);
        #pragma unroll
        for (int b = 0; b < Q_BITS; ++b) {
            pop += (__popc(cw32 & s_q[b * W + w]) << b);
        }
    }
    out_pop = pop;
    out_ones = ones;
}

/* Two-stage warp-parallel top-k reducer */
template <int THREAD_K>
__device__ __forceinline__ void warp_parallel_topk_write(
    const float (&best_d)[THREAD_K],
    const int32_t (&best_id)[THREAD_K],
    float* __restrict__ smem_scratch,
    int topk,
    int qi,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_dists
) {
    int nwarps = blockDim.x >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kk = (topk < TOPK_MAX) ? topk : TOPK_MAX;

    float* s_pool_d = smem_scratch;
    int32_t* s_pool_i = reinterpret_cast<int32_t*>(s_pool_d + blockDim.x * THREAD_K);

    #pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        int slot = threadIdx.x * THREAD_K + i;
        s_pool_d[slot] = best_d[i];
        s_pool_i[slot] = best_id[i];
    }
    __syncthreads();

    if (lane == 0) {
        float w_heap_d[TOPK_MAX];
        int32_t w_heap_i[TOPK_MAX];
        for (int j = 0; j < kk; ++j) { w_heap_d[j] = 1e30f; w_heap_i[j] = -1; }
        float hmax = 1e30f;
        int hpos = 0;
        int base = wid * 32 * THREAD_K;
        int lim = base + 32 * THREAD_K;
        for (int j = base; j < lim; ++j) {
            float val = s_pool_d[j];
            int32_t id = s_pool_i[j];
            if (id >= 0 && val < hmax) {
                w_heap_d[hpos] = val;
                w_heap_i[hpos] = id;
                hmax = w_heap_d[0];
                hpos = 0;
                for (int m = 1; m < kk; ++m) {
                    if (w_heap_d[m] > hmax) { hmax = w_heap_d[m]; hpos = m; }
                }
            }
        }
        int out_base = wid * TOPK_MAX;
        for (int j = 0; j < kk; ++j) {
            s_pool_d[out_base + j] = w_heap_d[j];
            s_pool_i[out_base + j] = w_heap_i[j];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float heap_d[TOPK_MAX];
        int32_t heap_i[TOPK_MAX];
        for (int j = 0; j < kk; ++j) { heap_d[j] = 1e30f; heap_i[j] = -1; }
        float hmax = 1e30f;
        int hpos = 0;
        for (int w = 0; w < nwarps; ++w) {
            int base = w * TOPK_MAX;
            for (int j = 0; j < kk; ++j) {
                float val = s_pool_d[base + j];
                int32_t id = s_pool_i[base + j];
                if (id >= 0 && val < hmax) {
                    heap_d[hpos] = val;
                    heap_i[hpos] = id;
                    hmax = heap_d[0];
                    hpos = 0;
                    for (int m = 1; m < kk; ++m) {
                        if (heap_d[m] > hmax) { hmax = heap_d[m]; hpos = m; }
                    }
                }
            }
        }
        for (int a = 0; a < kk - 1; ++a) {
            for (int b = a + 1; b < kk; ++b) {
                if (heap_d[b] < heap_d[a]) {
                    float td = heap_d[a]; heap_d[a] = heap_d[b]; heap_d[b] = td;
                    int32_t ti = heap_i[a]; heap_i[a] = heap_i[b]; heap_i[b] = ti;
                }
            }
        }
        for (int j = 0; j < topk; ++j) {
            out_dists[qi * topk + j] = heap_d[j];
            out_indices[qi * topk + j] = heap_i[j];
        }
    }
}

/* Warp-parallel top-k threshold tightening for certified cascade pruning */
template <int THREAD_K>
__device__ __forceinline__ void update_cta_tau_parallel(
    const float (&best_d)[THREAD_K],
    float* __restrict__ s_buf,
    int topk,
    float& cta_tau_k
) {
    int nwarps = blockDim.x >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kk = (topk < TOPK_MAX) ? topk : TOPK_MAX;
    int w_keep = (kk < 16) ? kk : 16;

    float t_min1 = 1e30f, t_min2 = 1e30f;
    #pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        float v = best_d[i];
        if (v < t_min1) { t_min2 = t_min1; t_min1 = v; }
        else if (v < t_min2) { t_min2 = v; }
    }
    s_buf[threadIdx.x * 2 + 0] = t_min1;
    s_buf[threadIdx.x * 2 + 1] = t_min2;
    __syncthreads();

    if (lane == 0) {
        float wh[16];
        for (int j = 0; j < w_keep; ++j) wh[j] = 1e30f;
        float hmax = 1e30f; int hpos = 0;
        int base = wid * 64;
        for (int j = base; j < base + 64; ++j) {
            float val = s_buf[j];
            if (val < hmax) {
                wh[hpos] = val; hmax = wh[0]; hpos = 0;
                for (int m = 1; m < w_keep; ++m) if (wh[m] > hmax) { hmax = wh[m]; hpos = m; }
            }
        }
        for (int j = 0; j < w_keep; ++j) s_buf[wid * 16 + j] = wh[j];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float heap[TOPK_MAX];
        for (int j = 0; j < kk; ++j) heap[j] = 1e30f;
        float hmax = 1e30f; int hpos = 0;
        for (int w = 0; w < nwarps; ++w) {
            for (int j = 0; j < w_keep; ++j) {
                float val = s_buf[w * 16 + j];
                if (val < hmax) {
                    heap[hpos] = val; hmax = heap[0]; hpos = 0;
                    for (int m = 1; m < kk; ++m) if (heap[m] > hmax) { hmax = heap[m]; hpos = m; }
                }
            }
        }
        if (hmax < cta_tau_k) cta_tau_k = hmax;
    }
    __syncthreads();
}

/* ============================================================================
 * 1. HERA-Route: Fused Unit-Sphere BBP-Ellipsoid Coarse Routing Score Kernel
 * ============================================================================ */
__global__ void hera_ellipsoid_score_kernel(
    const float* __restrict__ d2_qc,              // [Q, K]
    const at::Half* __restrict__ raw_proj_fp16,   // [Q, K * max_proj_r]
    const float* __restrict__ b_proj,             // [K, max_proj_r]
    const float* __restrict__ bbp_route,          // [K, r_route]
    const float* __restrict__ tau_cell,           // [K]
    float* __restrict__ score_cells,              // [Q, K]
    int Q, int K, int max_proj_r, int r_route, float beta_guard
) {
    int qi = blockIdx.x;
    if (qi >= Q) return;
    const float* d2_row = d2_qc + (int64_t)qi * K;
    const at::Half* proj_row = raw_proj_fp16 + (int64_t)qi * K * max_proj_r;
    float* out_row = score_cells + (int64_t)qi * K;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float d2 = d2_row[k];
        float quad_bbp = 0.0f;
        const at::Half* pk = proj_row + k * max_proj_r;
        const float* bk = b_proj + k * max_proj_r;
        const float* bbp_k = bbp_route + k * r_route;
        #pragma unroll 4
        for (int r = 0; r < r_route; ++r) {
            float z = h2f(pk[r]) - bk[r];
            quad_bbp += bbp_k[r] * z * z;
        }
        float bonus = fminf(beta_guard * d2, 2.0f * tau_cell[k] * sqrtf(fmaxf(0.0f, quad_bbp)));
        out_row[k] = d2 - bonus;
    }
}

/* Quantize unit-norm float segment in shared memory into 8x uint32 bit-planes */
__device__ __forceinline__ void pack_segment_u32_device(
    const float* __restrict__ s_seg,
    int D_seg,
    int W_seg,
    uint32_t* __restrict__ out_planes,
    float& out_scale,
    float& out_min,
    float& out_sum,
    float* __restrict__ s_red
) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float lmin = 1e30f, lmax = -1e30f;
    for (int j = threadIdx.x; j < D_seg; j += blockDim.x) {
        float v = s_seg[j];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_down_sync(0xffffffff, lmin, off));
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffff, lmax, off));
    }
    if (lane == 0) {
        s_red[wid] = lmin;
        s_red[8 + wid] = lmax;
    }
    __syncthreads();
    if (wid == 0) {
        lmin = (lane < nwarps) ? s_red[lane] : 1e30f;
        lmax = (lane < nwarps) ? s_red[8 + lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            lmin = fminf(lmin, __shfl_down_sync(0xffffffff, lmin, off));
            lmax = fmaxf(lmax, __shfl_down_sync(0xffffffff, lmax, off));
        }
        if (lane == 0) {
            s_red[0] = lmin;
            s_red[1] = fmaxf(1e-8f, (lmax - lmin) / 255.0f);
        }
    }
    __syncthreads();

    float vmin = s_red[0];
    float sc = s_red[1];
    float inv_sc = 1.0f / sc;
    int32_t qi_sum_int = 0;

    for (int w = threadIdx.x; w < W_seg; w += blockDim.x) {
        uint32_t pw[Q_BITS] = {0};
        int base_j = w * 32;
        int lim = (base_j + 32 < D_seg) ? 32 : (D_seg - base_j);
        for (int bit = 0; bit < lim; ++bit) {
            int qi_val = __float2int_rn((s_seg[base_j + bit] - vmin) * inv_sc);
            if (qi_val < 0) qi_val = 0;
            if (qi_val > 255) qi_val = 255;
            qi_sum_int += qi_val;
            uint32_t mask = (1U << bit);
            #pragma unroll
            for (int b = 0; b < Q_BITS; ++b) {
                if ((qi_val >> b) & 1) pw[b] |= mask;
            }
        }
        #pragma unroll
        for (int b = 0; b < Q_BITS; ++b) out_planes[b * W_seg + w] = pw[b];
    }

    for (int off = 16; off > 0; off >>= 1) qi_sum_int += __shfl_down_sync(0xffffffff, qi_sum_int, off);
    if (lane == 0) reinterpret_cast<int32_t*>(s_red + 16)[wid] = qi_sum_int;
    __syncthreads();
    if (wid == 0) {
        int32_t tot_i = (lane < nwarps) ? reinterpret_cast<int32_t*>(s_red + 16)[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) tot_i += __shfl_down_sync(0xffffffff, tot_i, off);
        if (lane == 0) {
            out_min = vmin;
            out_scale = sc;
            out_sum = (float)tot_i;
        }
    }
    __syncthreads();
}

/* ============================================================================
 * 2. Fused Query Radial Deflation + INT8x4 Spikes + Head/Tail 32b Bit-Planes
 * ============================================================================ */
__global__ void hera_prepare_queries_kernel(
    const int32_t* __restrict__ top_cells,        // [Q * nprobe]
    const float* __restrict__ q_sq,               // [Q]
    const float* __restrict__ q_d2_sel,           // [Q * nprobe]
    const float* __restrict__ c_sq,               // [K]
    const float* __restrict__ c_norm,             // [K]
    const float* __restrict__ qM,                 // [Q, D_tot]
    const float* __restrict__ Mc,                 // [K, D_tot]
    const float* __restrict__ Mv,                 // [K, D_tot]
    const at::Half* __restrict__ raw_proj_fp16,   // [Q, K * max_proj_r] or null
    const float* __restrict__ b_proj,             // [K, max_proj_r] or null
    const at::Half* __restrict__ MW_sp_fp16,      // [K, r_spike, D_tot] or null
    float* __restrict__ q_rad_sel,                // [Q * nprobe]
    int32_t* __restrict__ q_spike_i8x4,           // [Q * nprobe, R_words4]
    float* __restrict__ q_spike_scale,            // [Q * nprobe]
    uint32_t* __restrict__ qh_planes,             // [Q * nprobe, Q_BITS, W_H]
    float* __restrict__ qh_sc,
    float* __restrict__ qh_mn,
    float* __restrict__ qh_su,
    float* __restrict__ qh_nm,
    uint32_t* __restrict__ qt_planes,             // [Q * nprobe, Q_BITS, W_T]
    float* __restrict__ qt_sc,
    float* __restrict__ qt_mn,
    float* __restrict__ qt_su,
    float* __restrict__ qt_nm,
    int Q, int nprobe, int K, int max_proj_r, int r_spike,
    int D_H_code, int W_H, int D_T_code, int W_T,
    bool enable_radial
) {
    int m = blockIdx.x;
    if (m >= Q * nprobe) return;
    int qi = m / nprobe;
    int cell = top_cells[m];
    int D_tot = D_H_code + D_T_code;
    int R_words4 = r_spike >> 2;

    extern __shared__ float smem_f[];
    float* s_zq = smem_f;              // [32]
    float* s_red = smem_f + 32;        // [32]
    float* s_u = smem_f + 64;          // [D_tot]

    float qd2 = q_d2_sel[m];
    float qrad = enable_radial ? ((q_sq[qi] - c_sq[cell] - qd2) / (2.0f * c_norm[cell])) : 0.0f;
    if (threadIdx.x == 0) q_rad_sel[m] = qrad;

    if (r_spike > 0) {
        if (threadIdx.x < 32) {
            float z = 0.0f;
            if (threadIdx.x < r_spike) {
                z = h2f(raw_proj_fp16[((int64_t)qi * K + cell) * max_proj_r + threadIdx.x]) - b_proj[cell * max_proj_r + threadIdx.x];
                s_zq[threadIdx.x] = z;
            }
            float zsq = z * z;
            float zam = fabsf(z);
            for (int off = 16; off > 0; off >>= 1) {
                zsq += __shfl_down_sync(0xffffffff, zsq, off);
                zam = fmaxf(zam, __shfl_down_sync(0xffffffff, zam, off));
            }
            if (threadIdx.x == 0) {
                s_red[0] = zsq;
                float qss = fmaxf(1e-8f, zam) / 127.0f;
                s_red[1] = qss;
                q_spike_scale[m] = qss;
            }
        }
        __syncthreads();
        if (threadIdx.x < R_words4) {
            float inv_qss = 1.0f / s_red[1];
            uint32_t packed = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int iv = __float2int_rn(s_zq[threadIdx.x * 4 + b] * inv_qss);
                if (iv < -127) iv = -127;
                if (iv > 127) iv = 127;
                packed |= (((uint32_t)(uint8_t)(int8_t)iv) << (b * 8));
            }
            q_spike_i8x4[m * R_words4 + threadIdx.x] = (int32_t)packed;
        }
    } else {
        if (threadIdx.x == 0) s_red[0] = 0.0f;
        __syncthreads();
    }

    float rem_norm_sq = fmaxf(1e-10f, qd2 - qrad * qrad - s_red[0]);

    const float* qM_row = qM + (int64_t)qi * D_tot;
    const float* Mc_row = Mc + (int64_t)cell * D_tot;
    const float* Mv_row = Mv + (int64_t)cell * D_tot;
    const at::Half* MW_cell = (r_spike > 0) ? (MW_sp_fp16 + ((int64_t)cell * r_spike) * D_tot) : nullptr;

    for (int j = threadIdx.x; j < D_tot; j += blockDim.x) {
        float val = qM_row[j] - Mc_row[j];
        if (enable_radial) val -= qrad * Mv_row[j];
        if (r_spike > 0) {
            const at::Half* col = MW_cell + j;
            #pragma unroll 4
            for (int r = 0; r < r_spike; ++r) {
                val -= s_zq[r] * h2f(col[r * D_tot]);
            }
        }
        s_u[j] = val;
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float qh_nm_sq = 0.0f;
    if (W_H > 0) {
        float lsq = 0.0f;
        for (int j = threadIdx.x; j < D_H_code; j += blockDim.x) {
            float v = s_u[j];
            lsq += v * v;
        }
        for (int off = 16; off > 0; off >>= 1) lsq += __shfl_down_sync(0xffffffff, lsq, off);
        if (lane == 0) s_red[8 + wid] = lsq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < nwarps) ? s_red[8 + lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
            if (lane == 0) s_red[2] = tot;
        }
        __syncthreads();
        qh_nm_sq = s_red[2];
        float h_nm = sqrtf(fmaxf(1e-10f, qh_nm_sq));
        float inv_h_nm = 1.0f / h_nm;
        if (threadIdx.x == 0) qh_nm[m] = h_nm;
        for (int j = threadIdx.x; j < D_H_code; j += blockDim.x) s_u[j] *= inv_h_nm;
        __syncthreads();

        float o_sc = 0.0f, o_mn = 0.0f, o_su = 0.0f;
        pack_segment_u32_device(s_u, D_H_code, W_H, qh_planes + (int64_t)m * (Q_BITS * W_H), o_sc, o_mn, o_su, s_red);
        if (threadIdx.x == 0) { qh_sc[m] = o_sc; qh_mn[m] = o_mn; qh_su[m] = o_su; }
    }

    if (W_T > 0) {
        float t_nm = (W_H > 0) ? sqrtf(fmaxf(1e-10f, rem_norm_sq - qh_nm_sq)) : sqrtf(rem_norm_sq);
        float inv_t_nm = 1.0f / t_nm;
        if (threadIdx.x == 0) qt_nm[m] = t_nm;
        float* s_ut = s_u + D_H_code;
        for (int j = threadIdx.x; j < D_T_code; j += blockDim.x) s_ut[j] *= inv_t_nm;
        __syncthreads();

        float t_sc = 0.0f, t_mn = 0.0f, t_su = 0.0f;
        pack_segment_u32_device(s_ut, D_T_code, W_T, qt_planes + (int64_t)m * (Q_BITS * W_T), t_sc, t_mn, t_su, s_red);
        if (threadIdx.x == 0) { qt_sc[m] = t_sc; qt_mn[m] = t_mn; qt_su[m] = t_su; }
    }
}

/* ============================================================================
 * 3. HERA-Cascade: Two-Pass Sub-Gaussian Certified Bit-Plane Search Kernel
 * ============================================================================ */
__global__ void hera_search_kernel(
    const int32_t* __restrict__ top_cells,       // [Q, nprobe]
    const int64_t* __restrict__ list_offsets,    // [K + 1]
    const int32_t* __restrict__ sorted_ids,      // [N]
    const int32_t* __restrict__ spike_i8x4,      // [N, R_words4]
    const float* __restrict__ spike_scale_x,     // [N]
    const float* __restrict__ radial_proj_x,     // [N]
    const float* __restrict__ base_d2_x,         // [N]
    const uint32_t* __restrict__ head_msb,       // [N, W_H]
    const uint32_t* __restrict__ head_ref,       // [N, B_H - 1, W_H]
    const float* __restrict__ head_norm_x,       // [N]
    const float* __restrict__ head_alpha1,       // [N]
    const float* __restrict__ head_scaleB,       // [N]
    const uint32_t* __restrict__ tail_msb,       // [N, W_T]
    const uint32_t* __restrict__ tail_ref,       // [N, B_T - 1, W_T]
    const float* __restrict__ tail_norm_x,       // [N]
    const float* __restrict__ tail_alpha1,       // [N]
    const float* __restrict__ tail_scaleB,       // [N]
    const float* __restrict__ q_d2_c,            // [Q, nprobe]
    const float* __restrict__ q_radial_proj,     // [Q, nprobe]
    const int32_t* __restrict__ q_spike_i8x4,    // [Q, nprobe, R_words4]
    const float* __restrict__ q_spike_scale,     // [Q, nprobe]
    const uint32_t* __restrict__ qh_planes,      // [Q * nprobe, Q_BITS, W_H]
    const float* __restrict__ qh_scale,
    const float* __restrict__ qh_min,
    const float* __restrict__ qh_sum,
    const float* __restrict__ qh_norm,
    const uint32_t* __restrict__ qt_planes,      // [Q * nprobe, Q_BITS, W_T]
    const float* __restrict__ qt_scale,
    const float* __restrict__ qt_min,
    const float* __restrict__ qt_sum,
    const float* __restrict__ qt_norm,
    int Q, int nprobe, int R_words4,
    int W_H, int D_H_code, int D_H_amb, int B_H,
    int W_T, int D_T_code, int D_T_amb, int B_T,
    int topk, bool cascade_enable, float z_cert,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_dists,
    int64_t* __restrict__ out_stats
) {
    int qi = blockIdx.x;
    if (qi >= Q) return;

    extern __shared__ char smem_raw[];
    uint32_t* s_qh = reinterpret_cast<uint32_t*>(smem_raw);
    uint32_t* s_qt = s_qh + Q_BITS * W_H;
    int32_t* s_qsp = reinterpret_cast<int32_t*>(s_qt + Q_BITS * W_T);
    float* s_scratch = reinterpret_cast<float*>(s_qsp + 16);

    const int THREAD_K = 8;
    float best_d[THREAD_K];
    int32_t best_id[THREAD_K];
    #pragma unroll
    for (int i = 0; i < THREAD_K; ++i) { best_d[i] = 1e30f; best_id[i] = -1; }
    float thread_max_d = 1e30f;
    int thread_max_pos = 0;

    int64_t local_scanned = 0;
    int64_t local_refined = 0;

    __shared__ float cta_tau_k;
    if (threadIdx.x == 0) cta_tau_k = 1e30f;
    __syncthreads();

    const float inv_sqrt_Dh = (D_H_code > 0) ? rsqrtf((float)D_H_code) : 0.0f;
    const float ratio_H = (D_H_code > 0) ? ((float)D_H_amb / (float)D_H_code) : 1.0f;
    const float inv_Dh_m1 = (D_H_amb > 1) ? (1.0f / (float)(D_H_amb - 1)) : 1.0f;
    const int64_t M_H_max = (int64_t)((1 << B_H) - 1);
    const int B_H_ref = (B_H > 1) ? (B_H - 1) : 0;

    const float inv_sqrt_Dt = (D_T_code > 0) ? rsqrtf((float)D_T_code) : 0.0f;
    const float ratio_T = (D_T_code > 0) ? ((float)D_T_amb / (float)D_T_code) : 1.0f;
    const float inv_Dt_m1 = 1.0f / fmaxf(1.0f, (float)(D_T_amb - 1));
    const int64_t M_T_max = (int64_t)((1 << B_T) - 1);
    const int B_T_ref = (B_T > 1) ? (B_T - 1) : 0;
    const bool has_any_ref = (B_H_ref > 0) || (B_T_ref > 0);
    bool seeded_tau = false;

    for (int pi = 0; pi < nprobe; ++pi) {
        int q_slot = qi * nprobe + pi;
        int cell = top_cells[q_slot];
        int64_t start = list_offsets[cell];
        int64_t end = list_offsets[cell + 1];
        if (end <= start) continue;

        if (W_H > 0) {
            const uint32_t* g_qh = qh_planes + (int64_t)q_slot * (Q_BITS * W_H);
            for (int t = threadIdx.x; t < Q_BITS * W_H; t += blockDim.x) s_qh[t] = g_qh[t];
        }
        if (W_T > 0) {
            const uint32_t* g_qt = qt_planes + (int64_t)q_slot * (Q_BITS * W_T);
            for (int t = threadIdx.x; t < Q_BITS * W_T; t += blockDim.x) s_qt[t] = g_qt[t];
        }
        if (R_words4 > 0 && threadIdx.x < R_words4) {
            s_qsp[threadIdx.x] = q_spike_i8x4[q_slot * R_words4 + threadIdx.x];
        }
        __syncthreads();

        float qd2 = q_d2_c[q_slot];
        float qrad = q_radial_proj[q_slot];
        float qss = (R_words4 > 0) ? q_spike_scale[q_slot] : 0.0f;

        float qhs = (W_H > 0) ? qh_scale[q_slot] : 0.0f;
        float qhm = (W_H > 0) ? qh_min[q_slot] : 0.0f;
        int64_t qh_isum = (W_H > 0) ? (int64_t)llroundf(qh_sum[q_slot]) : 0;
        float qhn = (W_H > 0) ? qh_norm[q_slot] : 0.0f;

        float qts = (W_T > 0) ? qt_scale[q_slot] : 0.0f;
        float qtm = (W_T > 0) ? qt_min[q_slot] : 0.0f;
        int64_t qt_isum = (W_T > 0) ? (int64_t)llroundf(qt_sum[q_slot]) : 0;
        float qtn = (W_T > 0) ? qt_norm[q_slot] : 0.0f;

        for (int64_t tile_base = start; tile_base < end; tile_base += blockDim.x) {
            int64_t idx = tile_base + threadIdx.x;
            float cur_tau = cta_tau_k;

            if (idx < end) {
                local_scanned += 1;
                float ip_exact_part = radial_proj_x[idx] * qrad;
                if (R_words4 > 0) {
                    int acc_sp = 0;
                    const int32_t* sx_ptr = spike_i8x4 + idx * R_words4;
                    #pragma unroll 4
                    for (int r = 0; r < R_words4; ++r) acc_sp = dp4a_i8(sx_ptr[r], s_qsp[r], acc_sp);
                    ip_exact_part += (float)acc_sp * (spike_scale_x[idx] * qss);
                }

                int32_t pop_h_msb = 0, ones_h_msb = 0;
                float xhn = 0.0f;
                if (W_H > 0) {
                    popdot_u32_plane(head_msb + idx * W_H, s_qh, W_H, pop_h_msb, ones_h_msb);
                    xhn = head_norm_x[idx];
                }

                int32_t pop_t_msb = 0, ones_t_msb = 0;
                float xtn = 0.0f;
                if (W_T > 0) {
                    popdot_u32_plane(tail_msb + idx * W_T, s_qt, W_T, pop_t_msb, ones_t_msb);
                    xtn = tail_norm_x[idx];
                }

                float d2_base = base_d2_x[idx] + qd2;
                float final_d2;

                if (!has_any_ref) {
                    float ip_tot = ip_exact_part;
                    if (W_H > 0) {
                        float dot1_h = qhs * (float)(2LL * (int64_t)pop_h_msb - qh_isum) + qhm * (float)(2 * ones_h_msb - D_H_code);
                        ip_tot += xhn * qhn * ((dot1_h * inv_sqrt_Dh) / head_alpha1[idx]);
                    }
                    if (W_T > 0) {
                        float dot1_t = qts * (float)(2LL * (int64_t)pop_t_msb - qt_isum) + qtm * (float)(2 * ones_t_msb - D_T_code);
                        ip_tot += xtn * qtn * ((dot1_t * inv_sqrt_Dt) / tail_alpha1[idx]);
                    }
                    final_d2 = d2_base - 2.0f * ip_tot;
                } else {
                    bool do_refine = true;
                    float d2_coarse = 0.0f;
                    float sigma_d2 = 0.0f;

                    if (cascade_enable && seeded_tau) {
                        float ip_c = ip_exact_part;
                        float var_ip = 0.0f;
                        if (W_H > 0) {
                            float alh = head_alpha1[idx];
                            float dot1_h = qhs * (float)(2LL * (int64_t)pop_h_msb - qh_isum) + qhm * (float)(2 * ones_h_msb - D_H_code);
                            float cos_h = (dot1_h * inv_sqrt_Dh) / alh;
                            ip_c += xhn * qhn * cos_h;
                            float chc = fminf(0.95f, fmaxf(-0.95f, cos_h));
                            var_ip += (xhn * qhn) * (xhn * qhn) * fmaxf(0.0f, (ratio_H - alh * alh) / (alh * alh) * inv_Dh_m1 * (1.0f - chc * chc));
                        }
                        if (W_T > 0) {
                            float alt = tail_alpha1[idx];
                            float dot1_t = qts * (float)(2LL * (int64_t)pop_t_msb - qt_isum) + qtm * (float)(2 * ones_t_msb - D_T_code);
                            float cos_t = (dot1_t * inv_sqrt_Dt) / alt;
                            ip_c += xtn * qtn * cos_t;
                            float ctc = fminf(0.95f, fmaxf(-0.95f, cos_t));
                            var_ip += (xtn * qtn) * (xtn * qtn) * fmaxf(0.0f, (ratio_T - alt * alt) / (alt * alt) * inv_Dt_m1 * (1.0f - ctc * ctc));
                        }
                        d2_coarse = d2_base - 2.0f * ip_c;
                        sigma_d2 = 2.0f * sqrtf(var_ip);
                        do_refine = (d2_coarse - z_cert * sigma_d2 <= cur_tau);
                    }

                    if (do_refine) {
                        local_refined += 1;
                        float ip_fine = ip_exact_part;
                        if (W_H > 0) {
                            if (B_H == 1) {
                                float dot1_h = qhs * (float)(2LL * (int64_t)pop_h_msb - qh_isum) + qhm * (float)(2 * ones_h_msb - D_H_code);
                                ip_fine += xhn * qhn * ((dot1_h * inv_sqrt_Dh) / head_alpha1[idx]);
                            } else {
                                int64_t wp_h = ((int64_t)pop_h_msb) << (B_H - 1);
                                int32_t wo_h = ones_h_msb << (B_H - 1);
                                const uint32_t* rh_base = head_ref + idx * (B_H_ref * W_H);
                                for (int r = 0; r < B_H_ref; ++r) {
                                    int32_t pr = 0, or_cnt = 0;
                                    popdot_u32_plane(rh_base + r * W_H, s_qh, W_H, pr, or_cnt);
                                    wp_h += (((int64_t)pr) << r);
                                    wo_h += (or_cnt << r);
                                }
                                float dotB_h = 0.5f * (qhs * (float)(2LL * wp_h - M_H_max * qh_isum) + qhm * (float)(2LL * (int64_t)wo_h - M_H_max * (int64_t)D_H_code));
                                ip_fine += xhn * qhn * (dotB_h * head_scaleB[idx]);
                            }
                        }
                        if (W_T > 0) {
                            if (B_T == 1) {
                                float dot1_t = qts * (float)(2LL * (int64_t)pop_t_msb - qt_isum) + qtm * (float)(2 * ones_t_msb - D_T_code);
                                ip_fine += xtn * qtn * ((dot1_t * inv_sqrt_Dt) / tail_alpha1[idx]);
                            } else {
                                int64_t wp_t = ((int64_t)pop_t_msb) << (B_T - 1);
                                int32_t wo_t = ones_t_msb << (B_T - 1);
                                const uint32_t* rt_base = tail_ref + idx * (B_T_ref * W_T);
                                for (int r = 0; r < B_T_ref; ++r) {
                                    int32_t pr = 0, or_cnt = 0;
                                    popdot_u32_plane(rt_base + r * W_T, s_qt, W_T, pr, or_cnt);
                                    wp_t += (((int64_t)pr) << r);
                                    wo_t += (or_cnt << r);
                                }
                                float dotB_t = 0.5f * (qts * (float)(2LL * wp_t - M_T_max * qt_isum) + qtm * (float)(2LL * (int64_t)wo_t - M_T_max * (int64_t)D_T_code));
                                ip_fine += xtn * qtn * (dotB_t * tail_scaleB[idx]);
                            }
                        }
                        final_d2 = d2_base - 2.0f * ip_fine;
                    } else {
                        final_d2 = d2_coarse + 0.25f * sigma_d2;
                    }
                }

                if (final_d2 < thread_max_d) {
                    best_d[thread_max_pos] = final_d2;
                    best_id[thread_max_pos] = sorted_ids[idx];
                    thread_max_d = best_d[0];
                    thread_max_pos = 0;
                    #pragma unroll
                    for (int i = 1; i < THREAD_K; ++i) {
                        if (best_d[i] > thread_max_d) { thread_max_d = best_d[i]; thread_max_pos = i; }
                    }
                }
            }

            if (cascade_enable && has_any_ref && !seeded_tau) {
                __syncthreads();
                update_cta_tau_parallel<THREAD_K>(best_d, s_scratch, topk, cta_tau_k);
                seeded_tau = (cta_tau_k < 1e29f);
            }
        }
        __syncthreads();

        if (cascade_enable && has_any_ref && (pi == 1 || pi == 5)) {
            update_cta_tau_parallel<THREAD_K>(best_d, s_scratch, topk, cta_tau_k);
        }
    }

    warp_parallel_topk_write<THREAD_K>(best_d, best_id, s_scratch, topk, qi, out_indices, out_dists);

    int lane = threadIdx.x & 31;
    __shared__ unsigned long long cta_scanned, cta_refined;
    if (threadIdx.x == 0) { cta_scanned = 0; cta_refined = 0; }
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        local_scanned += __shfl_down_sync(0xffffffff, local_scanned, off);
        local_refined += __shfl_down_sync(0xffffffff, local_refined, off);
    }
    if (lane == 0) {
        atomicAdd(&cta_scanned, (unsigned long long)local_scanned);
        atomicAdd(&cta_refined, (unsigned long long)local_refined);
    }
    __syncthreads();
    if (threadIdx.x == 0 && out_stats != nullptr) {
        out_stats[qi * 2 + 0] = (int64_t)cta_scanned;
        out_stats[qi * 2 + 1] = (int64_t)cta_refined;
    }
}

/* ============================================================================
 * 4. Offline uint8 Codes -> 32-Bit uint32 MSB + Refinement Bit-Plane Packer
 * ============================================================================ */
__global__ void pack_base_bitplanes32_kernel(
    const uint8_t* __restrict__ q_int,
    uint32_t* __restrict__ msb_codes,
    uint32_t* __restrict__ ref_codes,
    int64_t N, int D_code, int W_words, int B_total
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const uint8_t* row = q_int + idx * D_code;
    uint32_t* msb_out = msb_codes + idx * W_words;
    int B_ref = B_total - 1;
    uint32_t* ref_out = (B_ref > 0 && ref_codes != nullptr) ? (ref_codes + idx * (B_ref * W_words)) : nullptr;
    for (int w = 0; w < W_words; ++w) {
        uint32_t mw = 0U, rw[7] = {0U};
        int base_j = w * 32;
        int lim = (base_j + 32 < D_code) ? 32 : (D_code - base_j);
        for (int bit = 0; bit < lim; ++bit) {
            uint8_t code = row[base_j + bit];
            uint32_t mask = (1U << bit);
            if ((code >> (B_total - 1)) & 1) mw |= mask;
            for (int r = 0; r < B_ref; ++r) if ((code >> r) & 1) rw[r] |= mask;
        }
        msb_out[w] = mw;
        if (ref_out != nullptr) for (int r = 0; r < B_ref; ++r) ref_out[r * W_words + w] = rw[r];
    }
}

/* ============================================================================
 * Host Launchers & PyBind11 Bindings
 * ============================================================================ */
torch::Tensor hera_ellipsoid_score_launcher(
    torch::Tensor d2_qc,
    torch::Tensor raw_proj_fp16,
    torch::Tensor b_proj,
    torch::Tensor bbp_route,
    torch::Tensor tau_cell,
    int max_proj_r,
    int r_route,
    double beta_guard
) {
    TORCH_CHECK(d2_qc.is_cuda(), "d2_qc must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(d2_qc.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int Q = d2_qc.size(0);
    int K = d2_qc.size(1);
    auto score_cells = torch::empty_like(d2_qc);
    hera_ellipsoid_score_kernel<<<Q, 256, 0, stream>>>(
        d2_qc.data_ptr<float>(),
        raw_proj_fp16.data_ptr<at::Half>(),
        b_proj.data_ptr<float>(),
        bbp_route.data_ptr<float>(),
        tau_cell.data_ptr<float>(),
        score_cells.data_ptr<float>(),
        Q, K, max_proj_r, r_route, (float)beta_guard
    );
    return score_cells;
}

std::vector<torch::Tensor> hera_prepare_queries_launcher(
    torch::Tensor top_cells,
    torch::Tensor q_sq,
    torch::Tensor q_d2_sel,
    torch::Tensor c_sq,
    torch::Tensor c_norm,
    torch::Tensor qM,
    torch::Tensor Mc,
    torch::Tensor Mv,
    torch::Tensor raw_proj_fp16,
    torch::Tensor b_proj,
    torch::Tensor MW_sp_fp16,
    int K, int max_proj_r, int r_spike,
    int D_H_code, int W_H, int D_T_code, int W_T,
    bool enable_radial
) {
    TORCH_CHECK(top_cells.is_cuda(), "top_cells must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(top_cells.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int Q = top_cells.size(0);
    int nprobe = top_cells.size(1);
    int M_qn = Q * nprobe;
    int R_words4 = r_spike / 4;
    int D_tot = D_H_code + D_T_code;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(top_cells.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(top_cells.device());

    auto q_rad_sel = torch::empty({Q, nprobe}, opts_f32);
    auto q_spike_i8x4 = (R_words4 > 0) ? torch::empty({Q, nprobe, R_words4}, opts_i32) : torch::empty({0}, opts_i32);
    auto q_spike_scale = (R_words4 > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);

    auto qh_planes = (W_H > 0) ? torch::empty({M_qn, Q_BITS, W_H}, opts_i32) : torch::empty({0}, opts_i32);
    auto qh_sc = (W_H > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qh_mn = (W_H > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qh_su = (W_H > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qh_nm = (W_H > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);

    auto qt_planes = (W_T > 0) ? torch::empty({M_qn, Q_BITS, W_T}, opts_i32) : torch::empty({0}, opts_i32);
    auto qt_sc = (W_T > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qt_mn = (W_T > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qt_su = (W_T > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);
    auto qt_nm = (W_T > 0) ? torch::empty({Q, nprobe}, opts_f32) : torch::empty({0}, opts_f32);

    size_t smem = sizeof(float) * (64 + D_tot);
    hera_prepare_queries_kernel<<<M_qn, 128, smem, stream>>>(
        top_cells.data_ptr<int32_t>(),
        q_sq.data_ptr<float>(),
        q_d2_sel.data_ptr<float>(),
        c_sq.data_ptr<float>(),
        c_norm.data_ptr<float>(),
        qM.data_ptr<float>(),
        Mc.data_ptr<float>(),
        Mv.data_ptr<float>(),
        (r_spike > 0 && raw_proj_fp16.numel() > 0) ? raw_proj_fp16.data_ptr<at::Half>() : nullptr,
        (r_spike > 0 && b_proj.numel() > 0) ? b_proj.data_ptr<float>() : nullptr,
        (r_spike > 0 && MW_sp_fp16.numel() > 0) ? MW_sp_fp16.data_ptr<at::Half>() : nullptr,
        q_rad_sel.data_ptr<float>(),
        (R_words4 > 0) ? q_spike_i8x4.data_ptr<int32_t>() : nullptr,
        (R_words4 > 0) ? q_spike_scale.data_ptr<float>() : nullptr,
        (W_H > 0) ? reinterpret_cast<uint32_t*>(qh_planes.data_ptr<int32_t>()) : nullptr,
        (W_H > 0) ? qh_sc.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_mn.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_su.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_nm.data_ptr<float>() : nullptr,
        (W_T > 0) ? reinterpret_cast<uint32_t*>(qt_planes.data_ptr<int32_t>()) : nullptr,
        (W_T > 0) ? qt_sc.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_mn.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_su.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_nm.data_ptr<float>() : nullptr,
        Q, nprobe, K, max_proj_r, r_spike,
        D_H_code, W_H, D_T_code, W_T,
        enable_radial
    );
    return {q_rad_sel, q_spike_i8x4, q_spike_scale, qh_planes, qh_sc, qh_mn, qh_su, qh_nm, qt_planes, qt_sc, qt_mn, qt_su, qt_nm};
}

std::vector<torch::Tensor> pack_base_bitplanes32_launcher(torch::Tensor q_int, int B_total) {
    TORCH_CHECK(q_int.is_cuda(), "q_int must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(q_int.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int64_t N = q_int.size(0);
    int D_code = q_int.size(1);
    int W_words = (D_code + 31) / 32;
    int B_ref = B_total - 1;
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(q_int.device());
    auto msb = torch::empty({N, W_words}, opts_i32);
    auto ref = (B_ref > 0) ? torch::empty({N, B_ref, W_words}, opts_i32) : torch::empty({0}, opts_i32);
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    pack_base_bitplanes32_kernel<<<blocks, threads, 0, stream>>>(
        q_int.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(msb.data_ptr<int32_t>()),
        (B_ref > 0) ? reinterpret_cast<uint32_t*>(ref.data_ptr<int32_t>()) : nullptr,
        N, D_code, W_words, B_total
    );
    return {msb, ref};
}

std::vector<torch::Tensor> hera_search_launcher(
    torch::Tensor top_cells,
    torch::Tensor list_offsets,
    torch::Tensor sorted_ids,
    torch::Tensor spike_i8x4,
    torch::Tensor spike_scale_x,
    torch::Tensor radial_proj_x,
    torch::Tensor base_d2_x,
    torch::Tensor head_msb,
    torch::Tensor head_ref,
    torch::Tensor head_norm_x,
    torch::Tensor head_alpha1,
    torch::Tensor head_scaleB,
    torch::Tensor tail_msb,
    torch::Tensor tail_ref,
    torch::Tensor tail_norm_x,
    torch::Tensor tail_alpha1,
    torch::Tensor tail_scaleB,
    torch::Tensor q_d2_c,
    torch::Tensor q_radial_proj,
    torch::Tensor q_spike_i8x4,
    torch::Tensor q_spike_scale,
    torch::Tensor qh_planes,
    torch::Tensor qh_scale,
    torch::Tensor qh_min,
    torch::Tensor qh_sum,
    torch::Tensor qh_norm,
    torch::Tensor qt_planes,
    torch::Tensor qt_scale,
    torch::Tensor qt_min,
    torch::Tensor qt_sum,
    torch::Tensor qt_norm,
    int D_H_code, int D_H_amb, int B_H,
    int D_T_code, int D_T_amb, int B_T,
    int topk, bool cascade_enable, double z_cert
) {
    TORCH_CHECK(top_cells.is_cuda(), "top_cells must be a CUDA tensor");
    TORCH_CHECK(topk >= 1 && topk <= TOPK_MAX, "topk must be in [1, 100]");
    const c10::cuda::CUDAGuard device_guard(top_cells.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int Q = top_cells.size(0);
    int nprobe = top_cells.size(1);
    int R_words4 = (spike_i8x4.numel() > 0) ? spike_i8x4.size(1) : 0;
    int W_H = (head_msb.numel() > 0) ? head_msb.size(1) : 0;
    int W_T = (tail_msb.numel() > 0) ? tail_msb.size(1) : 0;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(top_cells.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(top_cells.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(top_cells.device());

    auto out_indices = torch::empty({Q, topk}, opts_i32);
    auto out_dists = torch::empty({Q, topk}, opts_f32);
    auto out_stats = torch::empty({Q, 2}, opts_i64);

    int threads = 256;
    int thread_k = 8;
    size_t smem_bytes = sizeof(uint32_t) * Q_BITS * (W_H + W_T)
                      + sizeof(int32_t) * 16
                      + (sizeof(float) + sizeof(int32_t)) * threads * thread_k
                      + 256;

    hera_search_kernel<<<Q, threads, smem_bytes, stream>>>(
        top_cells.data_ptr<int32_t>(),
        list_offsets.data_ptr<int64_t>(),
        sorted_ids.data_ptr<int32_t>(),
        (R_words4 > 0) ? spike_i8x4.data_ptr<int32_t>() : nullptr,
        (R_words4 > 0) ? spike_scale_x.data_ptr<float>() : nullptr,
        radial_proj_x.data_ptr<float>(),
        base_d2_x.data_ptr<float>(),
        (W_H > 0) ? reinterpret_cast<const uint32_t*>(head_msb.data_ptr<int32_t>()) : nullptr,
        (W_H > 0 && B_H > 1 && head_ref.numel() > 0) ? reinterpret_cast<const uint32_t*>(head_ref.data_ptr<int32_t>()) : nullptr,
        (W_H > 0) ? head_norm_x.data_ptr<float>() : nullptr,
        (W_H > 0) ? head_alpha1.data_ptr<float>() : nullptr,
        (W_H > 0 && B_H > 1 && head_scaleB.numel() > 0) ? head_scaleB.data_ptr<float>() : nullptr,
        (W_T > 0) ? reinterpret_cast<const uint32_t*>(tail_msb.data_ptr<int32_t>()) : nullptr,
        (W_T > 0 && B_T > 1 && tail_ref.numel() > 0) ? reinterpret_cast<const uint32_t*>(tail_ref.data_ptr<int32_t>()) : nullptr,
        (W_T > 0) ? tail_norm_x.data_ptr<float>() : nullptr,
        (W_T > 0) ? tail_alpha1.data_ptr<float>() : nullptr,
        (W_T > 0 && B_T > 1 && tail_scaleB.numel() > 0) ? tail_scaleB.data_ptr<float>() : nullptr,
        q_d2_c.data_ptr<float>(),
        q_radial_proj.data_ptr<float>(),
        (R_words4 > 0) ? q_spike_i8x4.data_ptr<int32_t>() : nullptr,
        (R_words4 > 0) ? q_spike_scale.data_ptr<float>() : nullptr,
        (W_H > 0) ? reinterpret_cast<const uint32_t*>(qh_planes.data_ptr<int32_t>()) : nullptr,
        (W_H > 0) ? qh_scale.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_min.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_sum.data_ptr<float>() : nullptr,
        (W_H > 0) ? qh_norm.data_ptr<float>() : nullptr,
        (W_T > 0) ? reinterpret_cast<const uint32_t*>(qt_planes.data_ptr<int32_t>()) : nullptr,
        (W_T > 0) ? qt_scale.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_min.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_sum.data_ptr<float>() : nullptr,
        (W_T > 0) ? qt_norm.data_ptr<float>() : nullptr,
        Q, nprobe, R_words4,
        W_H, D_H_code, D_H_amb, B_H,
        W_T, D_T_code, D_T_amb, B_T,
        topk, cascade_enable, (float)z_cert,
        out_indices.data_ptr<int32_t>(),
        out_dists.data_ptr<float>(),
        out_stats.data_ptr<int64_t>()
    );
    return {out_indices, out_dists, out_stats};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hera_ellipsoid_score", &hera_ellipsoid_score_launcher, "Fused Unit-Sphere BBP-Ellipsoid Routing Score");
    m.def("hera_prepare_queries", &hera_prepare_queries_launcher, "Fused Zero-Alloc Query Deflation & Bit-Plane Packing");
    m.def("pack_base_bitplanes32", &pack_base_bitplanes32_launcher, "Pack uint8 codes into 32-bit MSB and Refinement planes");
    m.def("hera_search", &hera_search_launcher, "HERA Two-Pass Sub-Gaussian Certified Bit-Plane Search");
}
