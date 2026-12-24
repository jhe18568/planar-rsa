// Native CUDA C++ RSA library (`librsa2d_native.so`) + C++ host seeding / CPU emulation.
// All core device math lives in `rsa2d_native_core.cuh`.

#include "rsa2d_native_core.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace rsa2d_native_impl {

#ifndef RSA2D_CPU_EMULATION

// On-GPU deterministic seeding (eliminates 327k-iteration Python seeding loop + H2D RNG upload).
__global__ void rsa_seed_init_kernel(
    const uint64_t* __restrict__ seeds,
    int64_t T,
    uint64_t* __restrict__ states_out
) {
    const int64_t traj = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (traj >= T) return;
    uint64_t s0 = 0ULL, s1 = 0ULL;
    initial_xoroshiro_from_seed(seeds[traj], s0, s1);
    states_out[traj * 2] = s0;
    states_out[traj * 2 + 1] = s1;
}

// Fast Path 1: Uniform-block compile-time N_VERT > 0 kernel with static __shared__ geometry.
template <int N_VERT, int LAYOUT, bool CENTER_FIRST>
__global__ RSA2D_LAUNCH_BOUNDS void rsa_convex_uniform_kernel(
    const double* __restrict__ vert_x, const double* __restrict__ vert_y,
    const double* __restrict__ norm_x, const double* __restrict__ norm_y,
    const double* __restrict__ supp_min, const double* __restrict__ supp_max,
    const int32_t* __restrict__ piece_vert_offsets,
    const ShapeParams* __restrict__ shape_params,
    const int32_t* __restrict__ traj_shape_idx,
    int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    __shared__ double s_vx[N_VERT], s_vy[N_VERT], s_nx[N_VERT], s_ny[N_VERT], s_smin[N_VERT], s_smax[N_VERT];
    __shared__ ShapeParams s_sp;

    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (threadIdx.x == 0) {
        const int32_t s0 = (block_start < total_trajectories) ? traj_shape_idx[block_start] : 0;
        s_sp = shape_params[s0];
    }
    __syncthreads();

    const int32_t v0 = piece_vert_offsets[s_sp.piece_start];
    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < N_VERT; k += static_cast<int32_t>(blockDim.x)) {
        s_vx[k] = vert_x[v0 + k]; s_vy[k] = vert_y[v0 + k];
        s_nx[k] = norm_x[v0 + k]; s_ny[k] = norm_y[v0 + k];
        s_smin[k] = supp_min[v0 + k]; s_smax[k] = supp_max[v0 + k];
    }
    __syncthreads();

    const int64_t traj = block_start + threadIdx.x;
    if (traj >= total_trajectories) return;

    run_convex_trajectory<N_VERT, LAYOUT, CENTER_FIRST, false>(
        s_vx, s_vy, s_nx, s_ny, s_smin, s_smax, &s_sp,
        traj, total_trajectories, max_capacity, max_cell_count,
        init_states, poses_xy, poses_cs, poses4, compact, particle_next, cell_heads,
        accepted_out, proposals_out, rejected_out, streak_out, reason_out
    );
}

// Fast Path 2: Generic dynamic-N_VERT / heterogeneous-block convex kernel.
template <int LAYOUT, bool CENTER_FIRST>
__global__ RSA2D_LAUNCH_BOUNDS void rsa_convex_generic_kernel(
    const double* __restrict__ vert_x, const double* __restrict__ vert_y,
    const double* __restrict__ norm_x, const double* __restrict__ norm_y,
    const double* __restrict__ supp_min, const double* __restrict__ supp_max,
    const int32_t* __restrict__ piece_vert_offsets,
    const ShapeParams* __restrict__ shape_params,
    const int32_t* __restrict__ traj_shape_idx,
    int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    int32_t smem_vert_cap,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    extern __shared__ double smem[];
    __shared__ ShapeParams s_sp0;
    __shared__ int32_t s_first_shape;

    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    const int64_t traj = block_start + threadIdx.x;
    if (threadIdx.x == 0) {
        const int32_t f_s = (block_start < total_trajectories) ? traj_shape_idx[block_start] : 0;
        s_first_shape = f_s;
        s_sp0 = shape_params[f_s];
    }
    __syncthreads();

    const int32_t my_shape = (traj < total_trajectories) ? traj_shape_idx[traj] : s_first_shape;
    const bool block_uniform =
        (__syncthreads_and(my_shape == s_first_shape) != 0) && (s_sp0.n_vertices <= smem_vert_cap);

    double* s_vx = smem;
    double* s_vy = s_vx + smem_vert_cap;
    double* s_nx = s_vy + smem_vert_cap;
    double* s_ny = s_nx + smem_vert_cap;
    double* s_smin = s_ny + smem_vert_cap;
    double* s_smax = s_smin + smem_vert_cap;

    if (block_uniform) {
        const int32_t v0 = piece_vert_offsets[s_sp0.piece_start];
        const int32_t nv0 = s_sp0.n_vertices;
        for (int32_t k = static_cast<int32_t>(threadIdx.x); k < nv0; k += static_cast<int32_t>(blockDim.x)) {
            s_vx[k] = vert_x[v0 + k]; s_vy[k] = vert_y[v0 + k];
            s_nx[k] = norm_x[v0 + k]; s_ny[k] = norm_y[v0 + k];
            s_smin[k] = supp_min[v0 + k]; s_smax[k] = supp_max[v0 + k];
        }
    }
    __syncthreads();

    if (traj >= total_trajectories) return;

    if (block_uniform) {
        run_convex_trajectory<0, LAYOUT, CENTER_FIRST, false>(
            s_vx, s_vy, s_nx, s_ny, s_smin, s_smax, &s_sp0,
            traj, total_trajectories, max_capacity, max_cell_count,
            init_states, poses_xy, poses_cs, poses4, compact, particle_next, cell_heads,
            accepted_out, proposals_out, rejected_out, streak_out, reason_out
        );
    } else {
        const ShapeParams sp = shape_params[my_shape];
        const int32_t v0 = piece_vert_offsets[sp.piece_start];
        run_convex_trajectory<0, LAYOUT, CENTER_FIRST, true>(
            vert_x + v0, vert_y + v0, norm_x + v0, norm_y + v0, supp_min + v0, supp_max + v0, &sp,
            traj, total_trajectories, max_capacity, max_cell_count,
            init_states, poses_xy, poses_cs, poses4, compact, particle_next, cell_heads,
            accepted_out, proposals_out, rejected_out, streak_out, reason_out
        );
    }
}

// Fast Path 3: Unified Multi-Convex-Piece Union RSA kernels (SMEM-only + global fallback).
template <int LAYOUT>
__global__ RSA2D_LAUNCH_BOUNDS void rsa_multi_piece_smem_kernel(
    const double* __restrict__ vert_x, const double* __restrict__ vert_y,
    const double* __restrict__ norm_x, const double* __restrict__ norm_y,
    const double* __restrict__ supp_min, const double* __restrict__ supp_max,
    const int32_t* __restrict__ piece_vert_offsets,
    const double* __restrict__ piece_cx, const double* __restrict__ piece_cy,
    const double* __restrict__ piece_outer_r, const double* __restrict__ piece_inner_r,
    const ShapeParams* __restrict__ shape_params, const int32_t* __restrict__ traj_shape_idx,
    int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    int32_t smem_vert_cap, int32_t smem_piece_cap,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    extern __shared__ double smem[];
    __shared__ ShapeParams s_sp0;
    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (threadIdx.x == 0) {
        const int32_t f_s = (block_start < total_trajectories) ? traj_shape_idx[block_start] : 0;
        s_sp0 = shape_params[f_s];
    }
    __syncthreads();

    double* s_vx = smem;
    double* s_vy = s_vx + smem_vert_cap;
    double* s_nx = s_vy + smem_vert_cap;
    double* s_ny = s_nx + smem_vert_cap;
    double* s_smin = s_ny + smem_vert_cap;
    double* s_smax = s_smin + smem_vert_cap;
    double* s_pcx = s_smax + smem_vert_cap;
    double* s_pcy = s_pcx + smem_piece_cap;
    double* s_prout = s_pcy + smem_piece_cap;
    double* s_prin = s_prout + smem_piece_cap;
    int32_t* s_poff = reinterpret_cast<int32_t*>(s_prin + smem_piece_cap);

    const int32_t p0_s = s_sp0.piece_start, p0_c = s_sp0.piece_count;
    const int32_t v0 = piece_vert_offsets[p0_s];
    const int32_t nv0 = piece_vert_offsets[p0_s + p0_c] - v0;
    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < nv0; k += static_cast<int32_t>(blockDim.x)) {
        s_vx[k] = vert_x[v0 + k]; s_vy[k] = vert_y[v0 + k];
        s_nx[k] = norm_x[v0 + k]; s_ny[k] = norm_y[v0 + k];
        s_smin[k] = supp_min[v0 + k]; s_smax[k] = supp_max[v0 + k];
    }
    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < p0_c; p += static_cast<int32_t>(blockDim.x)) {
        s_pcx[p] = piece_cx[p0_s + p]; s_pcy[p] = piece_cy[p0_s + p];
        s_prout[p] = piece_outer_r[p0_s + p]; s_prin[p] = piece_inner_r[p0_s + p];
    }
    for (int32_t p = static_cast<int32_t>(threadIdx.x); p <= p0_c; p += static_cast<int32_t>(blockDim.x)) {
        s_poff[p] = piece_vert_offsets[p0_s + p] - v0;
    }
    __syncthreads();

    const int64_t traj = block_start + threadIdx.x;
    if (traj >= total_trajectories) return;

    run_multi_piece_trajectory<LAYOUT, false>(
        s_vx, s_vy, s_nx, s_ny, s_smin, s_smax, s_poff, s_pcx, s_pcy, s_prout, s_prin,
        &s_sp0, 0, traj, total_trajectories, max_capacity, max_cell_count,
        init_states, poses_xy, poses_cs, poses4, compact, particle_next, cell_heads,
        accepted_out, proposals_out, rejected_out, streak_out, reason_out
    );
}

template <int LAYOUT>
__global__ RSA2D_LAUNCH_BOUNDS void rsa_multi_piece_global_kernel(
    const double* __restrict__ vert_x, const double* __restrict__ vert_y,
    const double* __restrict__ norm_x, const double* __restrict__ norm_y,
    const double* __restrict__ supp_min, const double* __restrict__ supp_max,
    const int32_t* __restrict__ piece_vert_offsets,
    const double* __restrict__ piece_cx, const double* __restrict__ piece_cy,
    const double* __restrict__ piece_outer_r, const double* __restrict__ piece_inner_r,
    const ShapeParams* __restrict__ shape_params, const int32_t* __restrict__ traj_shape_idx,
    int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    const int64_t traj = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (traj >= total_trajectories) return;
    const ShapeParams sp = shape_params[traj_shape_idx[traj]];
    run_multi_piece_trajectory<LAYOUT, true>(
        vert_x, vert_y, norm_x, norm_y, supp_min, supp_max,
        piece_vert_offsets, piece_cx, piece_cy, piece_outer_r, piece_inner_r,
        &sp, sp.piece_start, traj, total_trajectories, max_capacity, max_cell_count,
        init_states, poses_xy, poses_cs, poses4, compact, particle_next, cell_heads,
        accepted_out, proposals_out, rejected_out, streak_out, reason_out
    );
}

// Unpack into [T, C, 3] = (x, y, angle) directly on GPU (eliminates host Python atan2 loops!).
template <int LAYOUT>
__global__ void unpack_poses_xya_kernel(
    const double2* __restrict__ poses_xy, const double2* __restrict__ poses_cs,
    const double4* __restrict__ poses4, const CompactParticle* __restrict__ compact,
    const int32_t* __restrict__ accepted_out, int64_t T, int64_t C,
    double* __restrict__ out_xya
) {
    const int64_t traj = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (traj >= T) return;
    const int32_t cnt = accepted_out[traj];
    const int64_t pose_off = (LAYOUT == 2) ? traj : (traj * C);
    const int64_t stride_T = (LAYOUT == 2) ? T : 1;
    const double2* my_xy = (LAYOUT == 0 || LAYOUT == 2) ? (poses_xy + pose_off) : nullptr;
    const double2* my_cs = (LAYOUT == 0 || LAYOUT == 2) ? (poses_cs + pose_off) : nullptr;
    const double4* my_poses4 = (LAYOUT == 1) ? (poses4 + pose_off) : nullptr;
    const CompactParticle* my_compact = (LAYOUT == 3) ? (compact + pose_off) : nullptr;

    for (int32_t i = 0; i < cnt; ++i) {
        const int64_t dst = (traj * C + i) * 3;
        if constexpr (LAYOUT == 3) {
            const CompactParticle p = my_compact[i];
            double s = 0.0, c = 0.0;
            rsa2d_sincos(p.theta, s, c);
            out_xya[dst + 0] = p.x;
            out_xya[dst + 1] = p.y;
            out_xya[dst + 2] = wrap_angle_2pi(c, s);
        } else {
            const double2 xy = load_xy<LAYOUT>(my_xy, my_poses4, stride_T, i);
            const double2 cs = load_cs<LAYOUT>(my_cs, my_poses4, stride_T, i);
            out_xya[dst + 0] = xy.x;
            out_xya[dst + 1] = xy.y;
            out_xya[dst + 2] = wrap_angle_2pi(cs.x, cs.y);
        }
    }
}

template <typename KernelFn>
static void prefer_max_l1_carveout(KernelFn kernel_fn, int device_id) {
    static int last_dev = -1;
    if (last_dev == device_id) return;
    (void)cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel_fn),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxL1
    );
    (void)cudaGetLastError();
    last_dev = device_id;
}

template <int LAYOUT, bool CENTER_FIRST>
cudaError_t launch_convex_dispatch(
    int device_id, int32_t specialized_nvert, bool all_blocks_uniform, int32_t max_verts_per_shape,
    dim3 grid, dim3 block, cudaStream_t stream,
    const double* d_vx, const double* d_vy, const double* d_nx, const double* d_ny,
    const double* d_smin, const double* d_smax,
    const int32_t* d_poff, const ShapeParams* d_sp, const int32_t* d_tidx,
    int64_t T, int64_t C, int64_t M, const uint64_t* d_states,
    double2* d_xy, double2* d_cs, double4* d_p4, CompactParticle* d_c32,
    int32_t* d_next, int32_t* d_heads,
    int32_t* d_acc, int64_t* d_prop, int64_t* d_rej, int64_t* d_streak, int32_t* d_reason
) {
    if (all_blocks_uniform && specialized_nvert >= 3 && specialized_nvert <= 12) {
#define LAUNCH_NV(NV) \
    prefer_max_l1_carveout(rsa_convex_uniform_kernel<NV, LAYOUT, CENTER_FIRST>, device_id); \
    rsa_convex_uniform_kernel<NV, LAYOUT, CENTER_FIRST><<<grid, block, 0, stream>>>( \
        d_vx, d_vy, d_nx, d_ny, d_smin, d_smax, d_poff, d_sp, d_tidx, T, C, M, \
        d_states, d_xy, d_cs, d_p4, d_c32, d_next, d_heads, d_acc, d_prop, d_rej, d_streak, d_reason); \
    return cudaGetLastError();

        switch (specialized_nvert) {
            case 4:  { LAUNCH_NV(4) }
            case 6:  { LAUNCH_NV(6) }
            case 10: { LAUNCH_NV(10) }
#if defined(RSA2D_BUILD_ALL_LAYOUTS)
            case 3:  { LAUNCH_NV(3) }  case 5:  { LAUNCH_NV(5) }
            case 7:  { LAUNCH_NV(7) }  case 8:  { LAUNCH_NV(8) }
            case 9:  { LAUNCH_NV(9) }  case 11: { LAUNCH_NV(11) }
            case 12: { LAUNCH_NV(12) }
#else
            case 3: case 5: case 7: case 8: case 9: case 11: case 12:
                if constexpr (LAYOUT == 0 || LAYOUT == 3) {
                    if (specialized_nvert == 3)  { LAUNCH_NV(3) }
                    if (specialized_nvert == 5)  { LAUNCH_NV(5) }
                    if (specialized_nvert == 7)  { LAUNCH_NV(7) }
                    if (specialized_nvert == 8)  { LAUNCH_NV(8) }
                    if (specialized_nvert == 9)  { LAUNCH_NV(9) }
                    if (specialized_nvert == 11) { LAUNCH_NV(11) }
                    LAUNCH_NV(12)
                }
                break;
#endif
            default: break;
        }
#undef LAUNCH_NV
    }

    int32_t smem_vcap = max_verts_per_shape;
    size_t smem_bytes = static_cast<size_t>(6) * static_cast<size_t>(smem_vcap) * sizeof(double);
    if (smem_bytes > 40960) { smem_vcap = 0; smem_bytes = 0; }
    prefer_max_l1_carveout(rsa_convex_generic_kernel<LAYOUT, CENTER_FIRST>, device_id);
    rsa_convex_generic_kernel<LAYOUT, CENTER_FIRST><<<grid, block, smem_bytes, stream>>>(
        d_vx, d_vy, d_nx, d_ny, d_smin, d_smax, d_poff, d_sp, d_tidx, T, C, M, smem_vcap,
        d_states, d_xy, d_cs, d_p4, d_c32, d_next, d_heads, d_acc, d_prop, d_rej, d_streak, d_reason);
    return cudaGetLastError();
}

struct NativeWorkspace {
    int device_id = 0, layout = -1;
    int64_t cap_T = 0, cap_C = 0, cap_M = 0;
    int32_t cap_shapes = 0, cap_pieces = 0, cap_verts = 0;

    double *d_vx = nullptr, *d_vy = nullptr, *d_nx = nullptr, *d_ny = nullptr;
    double *d_smin = nullptr, *d_smax = nullptr;
    int32_t *d_poff = nullptr, *d_tidx = nullptr;
    double *d_pcx = nullptr, *d_pcy = nullptr, *d_prout = nullptr, *d_prin = nullptr;
    ShapeParams* d_sp = nullptr;
    uint64_t *d_seeds = nullptr, *d_states = nullptr;
    double2 *d_xy = nullptr, *d_cs = nullptr;
    double4* d_p4 = nullptr;
    CompactParticle* d_c32 = nullptr;
    int32_t *d_next = nullptr, *d_heads = nullptr, *d_acc = nullptr, *d_reason = nullptr;
    int64_t *d_prop = nullptr, *d_rej = nullptr, *d_streak = nullptr;
    size_t allocated_bytes = 0, high_water_bytes = 0;

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_vx); cf(d_vy); cf(d_nx); cf(d_ny); cf(d_smin); cf(d_smax);
        cf(d_poff); cf(d_pcx); cf(d_pcy); cf(d_prout); cf(d_prin);
        cf(d_sp); cf(d_tidx); cf(d_seeds); cf(d_states);
        cf(d_xy); cf(d_cs); cf(d_p4); cf(d_c32);
        cf(d_next); cf(d_heads); cf(d_acc); cf(d_prop); cf(d_rej); cf(d_streak); cf(d_reason);
        cap_T = cap_C = cap_M = 0; cap_shapes = cap_pieces = cap_verts = 0;
        layout = -1; allocated_bytes = 0;
    }

    cudaError_t reserve(int dev, int req_layout, int32_t ns, int32_t np, int32_t nv, int64_t T, int64_t C, int64_t M) {
        if (dev != device_id || req_layout != layout || ns > cap_shapes || np > cap_pieces ||
            nv > cap_verts || T > cap_T || C != cap_C || M != cap_M) {
            cudaError_t e = cudaSetDevice(dev);
            if (e != cudaSuccess) return e;
            free_all();
            size_t total = 0;
            auto alloc = [&total](auto** ptr, size_t count) -> cudaError_t {
                size_t bytes = count * sizeof(**ptr);
                if (bytes == 0) bytes = 16;
                cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
                if (err == cudaSuccess) total += bytes;
                return err;
            };
#define TRY_A(p, n) do { if ((e = alloc((p), static_cast<size_t>(n))) != cudaSuccess) { free_all(); return e; } } while (0)
            TRY_A(&d_vx, nv); TRY_A(&d_vy, nv); TRY_A(&d_nx, nv); TRY_A(&d_ny, nv);
            TRY_A(&d_smin, nv); TRY_A(&d_smax, nv);
            TRY_A(&d_poff, np + 1); TRY_A(&d_pcx, np); TRY_A(&d_pcy, np); TRY_A(&d_prout, np); TRY_A(&d_prin, np);
            TRY_A(&d_sp, ns); TRY_A(&d_tidx, T); TRY_A(&d_seeds, T); TRY_A(&d_states, T * 2);
            if (req_layout == 3) { TRY_A(&d_c32, T * C); }
            else if (req_layout == 1) { TRY_A(&d_p4, T * C); TRY_A(&d_next, T * C); }
            else { TRY_A(&d_xy, T * C); TRY_A(&d_cs, T * C); TRY_A(&d_next, T * C); }
            TRY_A(&d_heads, T * M);
            TRY_A(&d_acc, T); TRY_A(&d_prop, T); TRY_A(&d_rej, T); TRY_A(&d_streak, T); TRY_A(&d_reason, T);
#undef TRY_A
            device_id = dev; layout = req_layout;
            cap_shapes = ns; cap_pieces = np; cap_verts = nv;
            cap_T = T; cap_C = C; cap_M = M;
            allocated_bytes = total;
            if (total > high_water_bytes) high_water_bytes = total;
        }
        return cudaSuccess;
    }
};

static NativeWorkspace g_ws;

static bool check_all_blocks_uniform(const int32_t* tidx, int64_t T, int32_t ns, int tpb) {
    if (ns <= 1) return true;
    for (int64_t s = 0; s < T; s += tpb) {
        int64_t e = s + tpb;
        if (e > T) e = T;
        const int32_t first = tidx[s];
        for (int64_t i = s + 1; i < e; ++i) {
            if (tidx[i] != first) return false;
        }
    }
    return true;
}

#endif // !RSA2D_CPU_EMULATION

} // namespace rsa2d_native_impl

using namespace rsa2d_native_impl;

#ifndef RSA2D_CPU_EMULATION

extern "C" {

void rsa2d_native_workspace_reset() { g_ws.free_all(); }

int rsa2d_native_device_info(int device_id, int* cc_major, int* cc_minor, int* sm_count, size_t* total_mem, size_t* free_mem) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaDeviceProp prop;
    if ((err = cudaGetDeviceProperties(&prop, device_id)) != cudaSuccess) return static_cast<int>(err);
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (sm_count) *sm_count = prop.multiProcessorCount;
    size_t f = 0, t = 0;
    if ((err = cudaMemGetInfo(&f, &t)) != cudaSuccess) return static_cast<int>(err);
    if (total_mem) *total_mem = t;
    if (free_mem) *free_mem = f;
    return 0;
}

int rsa2d_native_kernel_attributes(
    int n_vert, int layout, int center_first, int multi_piece,
    int* num_regs, size_t* local_size_bytes, size_t* shared_size_bytes,
    size_t* const_size_bytes, int* max_threads_per_block
) {
    cudaFuncAttributes attr;
    cudaError_t err = cudaErrorInvalidValue;
    if (multi_piece) {
        if (layout == 0) err = cudaFuncGetAttributes(&attr, rsa_multi_piece_smem_kernel<0>);
        else if (layout == 1) err = cudaFuncGetAttributes(&attr, rsa_multi_piece_smem_kernel<1>);
        else if (layout == 2) err = cudaFuncGetAttributes(&attr, rsa_multi_piece_smem_kernel<2>);
        else err = cudaFuncGetAttributes(&attr, rsa_multi_piece_smem_kernel<3>);
    } else {
#define A_C(NV, L, CF) case NV: err = cudaFuncGetAttributes(&attr, rsa_convex_uniform_kernel<NV, L, CF>); break;
#define A_PRI(L, CF) switch (n_vert) { \
    A_C(3,L,CF) A_C(4,L,CF) A_C(5,L,CF) A_C(6,L,CF) A_C(7,L,CF) \
    A_C(8,L,CF) A_C(9,L,CF) A_C(10,L,CF) A_C(11,L,CF) A_C(12,L,CF) \
    default: err = cudaFuncGetAttributes(&attr, rsa_convex_generic_kernel<L, CF>); break; }
#if defined(RSA2D_BUILD_ALL_LAYOUTS)
#define A_SEC(L, CF) A_PRI(L, CF)
#else
#define A_SEC(L, CF) switch (n_vert) { \
    A_C(4,L,CF) A_C(6,L,CF) A_C(10,L,CF) \
    default: err = cudaFuncGetAttributes(&attr, rsa_convex_generic_kernel<L, CF>); break; }
#endif
        if (layout == 0 && center_first) { A_PRI(0, true) }
        else if (layout == 0) { A_PRI(0, false) }
        else if (layout == 1 && center_first) { A_SEC(1, true) }
        else if (layout == 1) { A_SEC(1, false) }
        else if (layout == 2 && center_first) { A_SEC(2, true) }
        else if (layout == 2) { A_SEC(2, false) }
        else if (layout == 3 && center_first) { A_PRI(3, true) }
        else { A_PRI(3, false) }
#undef A_C
#undef A_PRI
#undef A_SEC
    }
    if (err != cudaSuccess) return static_cast<int>(err);
    if (num_regs) *num_regs = attr.numRegs;
    if (local_size_bytes) *local_size_bytes = attr.localSizeBytes;
    if (shared_size_bytes) *shared_size_bytes = attr.sharedSizeBytes;
    if (const_size_bytes) *const_size_bytes = attr.constSizeBytes;
    if (max_threads_per_block) *max_threads_per_block = attr.maxThreadsPerBlock;
    return 0;
}

int rsa2d_native_run_batch(
    int device_id, int layout, int center_first, int force_multi_piece,
    int threads_per_block, int reuse_workspace,
    int32_t num_shapes, int32_t num_pieces, int32_t num_verts,
    int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    int32_t max_verts_per_shape, int32_t max_pieces_per_shape, int32_t uniform_nvert,
    const double* h_vx, const double* h_vy, const double* h_nx, const double* h_ny,
    const double* h_smin, const double* h_smax,
    const int32_t* h_poff, const double* h_pcx, const double* h_pcy,
    const double* h_prout, const double* h_prin,
    const ShapeParams* h_sp, const int32_t* h_tidx,
    const uint64_t* h_seeds, // raw uint64 replica seeds -> SplitMix64 runs on GPU!
    int keep_configurations,
    int32_t* h_accepted_out, int64_t* h_proposals_out, int64_t* h_rejected_out,
    int64_t* h_streak_out, int32_t* h_reason_out,
    double* h_poses_xya_out, // [T, C, 3] = (x, y, angle)
    double* out_kernel_seconds, size_t* out_allocated_bytes, size_t* out_peak_driver_used_bytes
) {
    if (total_trajectories <= 0) {
        if (out_kernel_seconds) *out_kernel_seconds = 0.0;
        if (out_allocated_bytes) *out_allocated_bytes = 0;
        if (out_peak_driver_used_bytes) *out_peak_driver_used_bytes = 0;
        return 0;
    }
    if (threads_per_block <= 0 || threads_per_block > RSA2D_LAUNCH_MAX_TPB || (threads_per_block % 32) != 0)
        return static_cast<int>(cudaErrorInvalidConfiguration);

    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ws.reserve(device_id, layout, num_shapes, num_pieces, num_verts, total_trajectories, max_capacity, max_cell_count);
    if (err != cudaSuccess) return static_cast<int>(err);

    auto h2d = [](void* dst, const void* src, size_t bytes) -> cudaError_t {
        return bytes ? cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) : cudaSuccess;
    };
    if ((err = h2d(g_ws.d_vx, h_vx, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_vy, h_vy, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_nx, h_nx, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_ny, h_ny, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_smin, h_smin, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_smax, h_smax, static_cast<size_t>(num_verts) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_poff, h_poff, static_cast<size_t>(num_pieces + 1) * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_pcx, h_pcx, static_cast<size_t>(num_pieces) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_pcy, h_pcy, static_cast<size_t>(num_pieces) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_prout, h_prout, static_cast<size_t>(num_pieces) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_prin, h_prin, static_cast<size_t>(num_pieces) * sizeof(double))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_sp, h_sp, static_cast<size_t>(num_shapes) * sizeof(ShapeParams))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_tidx, h_tidx, static_cast<size_t>(total_trajectories) * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = h2d(g_ws.d_seeds, h_seeds, static_cast<size_t>(total_trajectories) * sizeof(uint64_t))) != cudaSuccess) return err;

    // On-GPU SplitMix64 initialization + cell-head reset (excluded from RSA kernel event window).
    const uint32_t seed_blocks = static_cast<uint32_t>((total_trajectories + 255) / 256);
    rsa_seed_init_kernel<<<seed_blocks, 256>>>(g_ws.d_seeds, total_trajectories, g_ws.d_states);
    if ((err = cudaGetLastError()) != cudaSuccess) return static_cast<int>(err);
    if (max_cell_count > 0) {
        err = cudaMemset(g_ws.d_heads, 0xFF, static_cast<size_t>(total_trajectories) * static_cast<size_t>(max_cell_count) * sizeof(int32_t));
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    if (out_peak_driver_used_bytes) *out_peak_driver_used_bytes = total_mem - free_mem;
    if (out_allocated_bytes) *out_allocated_bytes = g_ws.allocated_bytes;

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    const uint32_t blocks = static_cast<uint32_t>((total_trajectories + threads_per_block - 1) / threads_per_block);
    dim3 grid(blocks), block(static_cast<uint32_t>(threads_per_block));
    const bool use_mp = (force_multi_piece != 0) || (max_pieces_per_shape > 1);
    const bool all_uniform = check_all_blocks_uniform(h_tidx, total_trajectories, num_shapes, threads_per_block);

    cudaEventRecord(ev_start, 0);
    if (!use_mp) {
#define DO_L(L, CF) launch_convex_dispatch<L, CF>( \
    device_id, uniform_nvert, all_uniform, max_verts_per_shape, grid, block, 0, \
    g_ws.d_vx, g_ws.d_vy, g_ws.d_nx, g_ws.d_ny, g_ws.d_smin, g_ws.d_smax, \
    g_ws.d_poff, g_ws.d_sp, g_ws.d_tidx, total_trajectories, max_capacity, max_cell_count, \
    g_ws.d_states, g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, g_ws.d_next, g_ws.d_heads, \
    g_ws.d_acc, g_ws.d_prop, g_ws.d_rej, g_ws.d_streak, g_ws.d_reason)
        if (layout == 0 && center_first) err = DO_L(0, true);
        else if (layout == 0) err = DO_L(0, false);
        else if (layout == 1 && center_first) err = DO_L(1, true);
        else if (layout == 1) err = DO_L(1, false);
        else if (layout == 2 && center_first) err = DO_L(2, true);
        else if (layout == 2) err = DO_L(2, false);
        else if (layout == 3 && center_first) err = DO_L(3, true);
        else err = DO_L(3, false);
#undef DO_L
    } else {
        const size_t smem_bytes =
            (static_cast<size_t>(6) * static_cast<size_t>(max_verts_per_shape) +
             static_cast<size_t>(4) * static_cast<size_t>(max_pieces_per_shape)) * sizeof(double) +
            static_cast<size_t>(max_pieces_per_shape + 2) * sizeof(int32_t);
        if (all_uniform && smem_bytes <= 40960) {
#define DO_MS(L) prefer_max_l1_carveout(rsa_multi_piece_smem_kernel<L>, device_id); \
    rsa_multi_piece_smem_kernel<L><<<grid, block, smem_bytes, 0>>>( \
        g_ws.d_vx, g_ws.d_vy, g_ws.d_nx, g_ws.d_ny, g_ws.d_smin, g_ws.d_smax, \
        g_ws.d_poff, g_ws.d_pcx, g_ws.d_pcy, g_ws.d_prout, g_ws.d_prin, \
        g_ws.d_sp, g_ws.d_tidx, total_trajectories, max_capacity, max_cell_count, \
        max_verts_per_shape, max_pieces_per_shape, g_ws.d_states, g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, \
        g_ws.d_next, g_ws.d_heads, g_ws.d_acc, g_ws.d_prop, g_ws.d_rej, g_ws.d_streak, g_ws.d_reason)
            if (layout == 0) { DO_MS(0); } else if (layout == 1) { DO_MS(1); } else if (layout == 2) { DO_MS(2); } else { DO_MS(3); }
#undef DO_MS
        } else {
#define DO_MG(L) prefer_max_l1_carveout(rsa_multi_piece_global_kernel<L>, device_id); \
    rsa_multi_piece_global_kernel<L><<<grid, block, 0, 0>>>( \
        g_ws.d_vx, g_ws.d_vy, g_ws.d_nx, g_ws.d_ny, g_ws.d_smin, g_ws.d_smax, \
        g_ws.d_poff, g_ws.d_pcx, g_ws.d_pcy, g_ws.d_prout, g_ws.d_prin, \
        g_ws.d_sp, g_ws.d_tidx, total_trajectories, max_capacity, max_cell_count, \
        g_ws.d_states, g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, \
        g_ws.d_next, g_ws.d_heads, g_ws.d_acc, g_ws.d_prop, g_ws.d_rej, g_ws.d_streak, g_ws.d_reason)
            if (layout == 0) { DO_MG(0); } else if (layout == 1) { DO_MG(1); } else if (layout == 2) { DO_MG(2); } else { DO_MG(3); }
#undef DO_MG
        }
        err = cudaGetLastError();
    }
    cudaEventRecord(ev_stop, 0);
    cudaError_t sync_err = cudaEventSynchronize(ev_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (sync_err != cudaSuccess) return static_cast<int>(sync_err);
    if (out_kernel_seconds) *out_kernel_seconds = static_cast<double>(ms) / 1000.0;

    auto d2h = [](void* dst, const void* src, size_t bytes) -> cudaError_t {
        return bytes ? cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) : cudaSuccess;
    };
    if ((err = d2h(h_accepted_out, g_ws.d_acc, static_cast<size_t>(total_trajectories) * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = d2h(h_proposals_out, g_ws.d_prop, static_cast<size_t>(total_trajectories) * sizeof(int64_t))) != cudaSuccess) return err;
    if ((err = d2h(h_rejected_out, g_ws.d_rej, static_cast<size_t>(total_trajectories) * sizeof(int64_t))) != cudaSuccess) return err;
    if ((err = d2h(h_streak_out, g_ws.d_streak, static_cast<size_t>(total_trajectories) * sizeof(int64_t))) != cudaSuccess) return err;
    if ((err = d2h(h_reason_out, g_ws.d_reason, static_cast<size_t>(total_trajectories) * sizeof(int32_t))) != cudaSuccess) return err;

    if (keep_configurations && h_poses_xya_out != nullptr) {
        double* d_tmp = nullptr;
        const size_t pbytes = static_cast<size_t>(total_trajectories) * static_cast<size_t>(max_capacity) * 3 * sizeof(double);
        if ((err = cudaMalloc(reinterpret_cast<void**>(&d_tmp), pbytes)) != cudaSuccess) return err;
        if (layout == 0) unpack_poses_xya_kernel<0><<<grid, block>>>(g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, g_ws.d_acc, total_trajectories, max_capacity, d_tmp);
        else if (layout == 1) unpack_poses_xya_kernel<1><<<grid, block>>>(g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, g_ws.d_acc, total_trajectories, max_capacity, d_tmp);
        else if (layout == 2) unpack_poses_xya_kernel<2><<<grid, block>>>(g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, g_ws.d_acc, total_trajectories, max_capacity, d_tmp);
        else unpack_poses_xya_kernel<3><<<grid, block>>>(g_ws.d_xy, g_ws.d_cs, g_ws.d_p4, g_ws.d_c32, g_ws.d_acc, total_trajectories, max_capacity, d_tmp);
        err = cudaDeviceSynchronize();
        if (err == cudaSuccess) err = d2h(h_poses_xya_out, d_tmp, pbytes);
        cudaFree(d_tmp);
        if (err != cudaSuccess) return err;
    }

    if (!reuse_workspace) g_ws.free_all();
    return 0;
}

} // extern "C"

#else // RSA2D_CPU_EMULATION

namespace {

template <int LAYOUT, bool CENTER_FIRST>
void cpu_emu_convex(
    int32_t nv, int64_t T, int64_t C, int64_t M,
    const double* vx, const double* vy, const double* nx, const double* ny,
    const double* smin, const double* smax, const int32_t* poff,
    const ShapeParams* sp_arr, const int32_t* tidx, const uint64_t* states,
    double2* xy, double2* cs, double4* p4, CompactParticle* c32, int32_t* pnext, int32_t* heads,
    int32_t* acc, int64_t* prop, int64_t* rej, int64_t* streak, int32_t* reason
) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
    #endif
    for (int64_t traj = 0; traj < T; ++traj) {
        const ShapeParams sp = sp_arr[tidx[traj]];
        const int32_t v0 = poff[sp.piece_start];
#define C_NV(N) case N: run_convex_trajectory<N, LAYOUT, CENTER_FIRST, false>(vx+v0, vy+v0, nx+v0, ny+v0, smin+v0, smax+v0, &sp, traj, T, C, M, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason); break;
        switch (nv) {
            C_NV(3) C_NV(4) C_NV(5) C_NV(6) C_NV(7) C_NV(8) C_NV(9) C_NV(10) C_NV(11) C_NV(12)
            default: run_convex_trajectory<0, LAYOUT, CENTER_FIRST, false>(vx+v0, vy+v0, nx+v0, ny+v0, smin+v0, smax+v0, &sp, traj, T, C, M, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason); break;
        }
#undef C_NV
    }
}

template <int LAYOUT>
void cpu_emu_multi(
    int64_t T, int64_t C, int64_t M,
    const double* vx, const double* vy, const double* nx, const double* ny,
    const double* smin, const double* smax, const int32_t* poff,
    const double* pcx, const double* pcy, const double* prout, const double* prin,
    const ShapeParams* sp_arr, const int32_t* tidx, const uint64_t* states,
    double2* xy, double2* cs, double4* p4, CompactParticle* c32, int32_t* pnext, int32_t* heads,
    int32_t* acc, int64_t* prop, int64_t* rej, int64_t* streak, int32_t* reason
) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
    #endif
    for (int64_t traj = 0; traj < T; ++traj) {
        const ShapeParams sp = sp_arr[tidx[traj]];
        run_multi_piece_trajectory<LAYOUT, false>(
            vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin, &sp, sp.piece_start,
            traj, T, C, M, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason
        );
    }
}

template <int LAYOUT>
void cpu_emu_unpack_xya(
    const double2* xy, const double2* cs, const double4* p4, const CompactParticle* c32,
    const int32_t* acc, int64_t T, int64_t C, double* out_xya
) {
    for (int64_t traj = 0; traj < T; ++traj) {
        const int32_t cnt = acc[traj];
        const int64_t off = (LAYOUT == 2) ? traj : (traj * C);
        const int64_t sT = (LAYOUT == 2) ? T : 1;
        const double2* my_xy = (LAYOUT == 0 || LAYOUT == 2) ? (xy + off) : nullptr;
        const double2* my_cs = (LAYOUT == 0 || LAYOUT == 2) ? (cs + off) : nullptr;
        const double4* my_p4 = (LAYOUT == 1) ? (p4 + off) : nullptr;
        const CompactParticle* my_c32 = (LAYOUT == 3) ? (c32 + off) : nullptr;
        for (int32_t i = 0; i < cnt; ++i) {
            const int64_t dst = (traj * C + i) * 3;
            if constexpr (LAYOUT == 3) {
                const CompactParticle p = my_c32[i];
                out_xya[dst + 0] = p.x;
                out_xya[dst + 1] = p.y;
                out_xya[dst + 2] = wrap_angle_2pi(cos(p.theta), sin(p.theta));
            } else {
                const double2 vxy = load_xy<LAYOUT>(my_xy, my_p4, sT, i);
                const double2 vcs = load_cs<LAYOUT>(my_cs, my_p4, sT, i);
                out_xya[dst + 0] = vxy.x;
                out_xya[dst + 1] = vxy.y;
                out_xya[dst + 2] = wrap_angle_2pi(vcs.x, vcs.y);
            }
        }
    }
}

} // namespace

extern "C" {

int rsa2d_cpu_emu_run_batch(
    int layout, int center_first, int force_multi_piece,
    int32_t num_shapes, int32_t num_pieces, int32_t num_verts,
    int64_t T, int64_t C, int64_t M, int32_t max_pieces_per_shape, int32_t uniform_nvert,
    const double* vx, const double* vy, const double* nx, const double* ny,
    const double* smin, const double* smax, const int32_t* poff,
    const double* pcx, const double* pcy, const double* prout, const double* prin,
    const ShapeParams* sp, const int32_t* tidx, const uint64_t* h_seeds,
    int keep_configurations,
    int32_t* acc, int64_t* prop, int64_t* rej, int64_t* streak, int32_t* reason,
    double* out_xya
) {
    (void)num_shapes; (void)num_pieces; (void)num_verts;
    if (T <= 0) return 0;
    const size_t np = static_cast<size_t>(T) * static_cast<size_t>(C);
    const size_t nh = static_cast<size_t>(T) * static_cast<size_t>(M);
    uint64_t* states = static_cast<uint64_t*>(malloc(static_cast<size_t>(T) * 2 * sizeof(uint64_t)));
    for (int64_t t = 0; t < T; ++t) initial_xoroshiro_from_seed(h_seeds[t], states[t * 2], states[t * 2 + 1]);

    double2* xy = (layout == 0 || layout == 2) ? static_cast<double2*>(calloc(np ? np : 1, sizeof(double2))) : nullptr;
    double2* cs = (layout == 0 || layout == 2) ? static_cast<double2*>(calloc(np ? np : 1, sizeof(double2))) : nullptr;
    double4* p4 = (layout == 1) ? static_cast<double4*>(calloc(np ? np : 1, sizeof(double4))) : nullptr;
    CompactParticle* c32 = (layout == 3) ? static_cast<CompactParticle*>(aligned_alloc(32, (np ? np : 1) * sizeof(CompactParticle))) : nullptr;
    int32_t* pnext = (layout != 3) ? static_cast<int32_t*>(malloc((np ? np : 1) * sizeof(int32_t))) : nullptr;
    int32_t* heads = static_cast<int32_t*>(malloc((nh ? nh : 1) * sizeof(int32_t)));
    if (pnext) memset(pnext, 0xFF, (np ? np : 1) * sizeof(int32_t));
    if (heads) memset(heads, 0xFF, (nh ? nh : 1) * sizeof(int32_t));

    if (!((force_multi_piece != 0) || (max_pieces_per_shape > 1))) {
        if (layout == 0 && center_first) cpu_emu_convex<0, true>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 0) cpu_emu_convex<0, false>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 1 && center_first) cpu_emu_convex<1, true>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 1) cpu_emu_convex<1, false>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 2 && center_first) cpu_emu_convex<2, true>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 2) cpu_emu_convex<2, false>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 3 && center_first) cpu_emu_convex<3, true>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else cpu_emu_convex<3, false>(uniform_nvert, T, C, M, vx, vy, nx, ny, smin, smax, poff, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
    } else {
        if (layout == 0) cpu_emu_multi<0>(T, C, M, vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 1) cpu_emu_multi<1>(T, C, M, vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else if (layout == 2) cpu_emu_multi<2>(T, C, M, vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
        else cpu_emu_multi<3>(T, C, M, vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin, sp, tidx, states, xy, cs, p4, c32, pnext, heads, acc, prop, rej, streak, reason);
    }

    if (keep_configurations && out_xya != nullptr) {
        if (layout == 0) cpu_emu_unpack_xya<0>(xy, cs, p4, c32, acc, T, C, out_xya);
        else if (layout == 1) cpu_emu_unpack_xya<1>(xy, cs, p4, c32, acc, T, C, out_xya);
        else if (layout == 2) cpu_emu_unpack_xya<2>(xy, cs, p4, c32, acc, T, C, out_xya);
        else cpu_emu_unpack_xya<3>(xy, cs, p4, c32, acc, T, C, out_xya);
    }
    free(states); free(xy); free(cs); free(p4); free(c32); free(pnext); free(heads);
    return 0;
}

// Fast exact C++ O(N^2) overlap counter for any convex or multi-convex-piece configuration.
int64_t rsa2d_count_overlaps_cpu(
    int32_t piece_count,
    const double* vx, const double* vy, const double* nx, const double* ny,
    const double* smin, const double* smax, const int32_t* poff,
    const double* pcx, const double* pcy, const double* prout, const double* prin,
    double circumradius, double box_length, double tol,
    int32_t n_poses, const double* poses_xya
) {
    return host_count_overlaps(
        piece_count, vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin,
        circumradius, box_length, tol, n_poses, poses_xya
    );
}

} // extern "C"

#endif // RSA2D_CPU_EMULATION
