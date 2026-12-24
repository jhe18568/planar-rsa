// Core C++17 / CUDA device & host math for rsa2d native engine.
// Shared identically by librsa2d_native.so (GPU), rsa2d_cuda_bench (GPU CLI),
// and CPU emulation / verification builds (-DRSA2D_CPU_EMULATION).

#pragma once

#ifndef RSA2D_CPU_EMULATION
#include <cuda_runtime.h>
#endif

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef RSA2D_CPU_EMULATION
#define RSA2D_HD static inline
#define RSA2D_DEVICE static inline
#define RSA2D_CONSTANT static constexpr
#define RSA2D_UNROLL
#define RSA2D_NO_UNROLL
struct double2 { double x, y; };
struct double4 { double x, y, z, w; };
static inline double2 make_double2(double x, double y) { return double2{x, y}; }
static inline double4 make_double4(double x, double y, double z, double w) { return double4{x, y, z, w}; }
#else
#define RSA2D_HD static __host__ __device__ __forceinline__
#define RSA2D_DEVICE static __device__ __forceinline__
#define RSA2D_CONSTANT __device__ __constant__ const
#ifdef __CUDACC__
#define RSA2D_UNROLL _Pragma("unroll")
#define RSA2D_NO_UNROLL _Pragma("unroll 1")
#else
#define RSA2D_UNROLL
#define RSA2D_NO_UNROLL
#endif

#ifndef RSA2D_LAUNCH_MAX_TPB
#define RSA2D_LAUNCH_MAX_TPB 256
#endif

#ifndef RSA2D_LAUNCH_MIN_BLOCKS
#define RSA2D_LAUNCH_MIN_BLOCKS 0
#endif

#if RSA2D_LAUNCH_MIN_BLOCKS > 0
#define RSA2D_LAUNCH_BOUNDS __launch_bounds__(RSA2D_LAUNCH_MAX_TPB, RSA2D_LAUNCH_MIN_BLOCKS)
#else
#define RSA2D_LAUNCH_BOUNDS __launch_bounds__(RSA2D_LAUNCH_MAX_TPB)
#endif
#endif

namespace rsa2d_native_impl {

static constexpr double INV_2_POW_53 = 1.0 / 9007199254740992.0; // 2^-53
static constexpr double TWO_PI = 6.283185307179586476925286766559; // 0x1.921fb54442d18p+2
static constexpr uint64_t SPLITMIX_GOLDEN = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t SPLITMIX_MIX1 = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t SPLITMIX_MIX2 = 0x94D049BB133111EBULL;

// Center-first 3x3 neighbor offsets: (0,0), 4 edge neighbors, 4 corner neighbors.
RSA2D_CONSTANT int8_t kCellOx[9] = {0, -1, 1, 0, 0, -1, 1, -1, 1};
RSA2D_CONSTANT int8_t kCellOy[9] = {0, 0, 0, -1, 1, -1, -1, 1, 1};

static constexpr int32_t RSA2D_SYM_HALF_AXES  = 1;
static constexpr int32_t RSA2D_SYM_HALF_VERTS = 2;

struct ShapeParams {
    double box_length;
    double cutoff_sq;
    double inner_overlap_cutoff_sq;
    double tolerance;
    double cell_width;
    int64_t stall_attempts;
    int64_t max_proposals;
    int32_t piece_start;
    int32_t piece_count;
    int32_t n_vertices;
    int32_t ncell;
    int32_t capacity;
    int32_t use_inner_disk;
    // Bit 0 (1): antiparallel-opposite normals (n[k+nv/2] == -n[k], unique axes = nv/2).
    // Bit 1 (2): origin-centered vertex symmetry (v[j+nv/2] == -v[j], pmax = max_{j<nv/2} |v_j.l|).
    // Zero preserves general convex SAT over all nv axes and nv vertices.
    int32_t symmetry_flags;
};
static_assert(sizeof(ShapeParams) == 88, "ShapeParams ABI size must remain 88 bytes");

// Exactly 32 bytes = one GPU L2 cache sector: loads (x, y, theta, next) in ONE transaction.
struct alignas(32) CompactParticle {
    double x;
    double y;
    double theta;
    int32_t next;
    int32_t _pad;
};
static_assert(sizeof(CompactParticle) == 32, "CompactParticle must be exactly 32 bytes");

// Exact deterministic SplitMix64 + xoroshiro128+ seeding.
RSA2D_HD uint64_t splitmix64_next(uint64_t& state) {
    state += SPLITMIX_GOLDEN;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * SPLITMIX_MIX1;
    z = (z ^ (z >> 27)) * SPLITMIX_MIX2;
    return z ^ (z >> 31);
}

RSA2D_HD void initial_xoroshiro_from_seed(uint64_t seed, uint64_t& s0, uint64_t& s1) {
    uint64_t st = seed;
    s0 = splitmix64_next(st);
    s1 = splitmix64_next(st);
    if (s0 == 0ULL && s1 == 0ULL) s1 = 1ULL;
}

template <typename T>
RSA2D_DEVICE T ro_load(const T* ptr) {
#ifdef RSA2D_CPU_EMULATION
    return *ptr;
#else
    return __ldg(ptr);
#endif
}

RSA2D_HD uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

RSA2D_HD uint64_t next_uint64_reg(uint64_t& s0, uint64_t& s1) {
    const uint64_t result = s0 + s1;
    s1 ^= s0;
    s0 = rotl64(s0, 55) ^ s1 ^ (s1 << 14);
    s1 = rotl64(s1, 36);
    return result;
}

RSA2D_HD double uniform_reg(uint64_t& s0, uint64_t& s1) {
    return static_cast<double>(next_uint64_reg(s0, s1) >> 11) * INV_2_POW_53;
}

RSA2D_DEVICE void rsa2d_sincos(double angle, double& s, double& c) {
#ifdef __CUDA_ARCH__
    sincos(angle, &s, &c);
#else
    s = sin(angle);
    c = cos(angle);
#endif
}

RSA2D_HD double minimum_image_scalar(double delta, double box_length) {
    return delta - box_length * floor(delta / box_length + 0.5);
}

// Division-free minimum image for delta = p - cand strictly inside (-box_length, box_length).
RSA2D_HD double minimum_image_fast(double delta, double box_length, double half_box_length) {
    if (delta >= half_box_length) return delta - box_length;
    if (delta < -half_box_length) return delta + box_length;
    return delta;
}

RSA2D_HD int32_t detect_convex_symmetry_flags(
    const double* vx, const double* vy,
    const double* nx, const double* ny,
    int32_t nv
) {
    if (nv < 4 || (nv & 1) != 0) return 0;
    const int32_t h = nv >> 1;
    for (int32_t k = 0; k < h; ++k) {
        if (fabs(nx[k] + nx[k + h]) > 1e-13 || fabs(ny[k] + ny[k + h]) > 1e-13) return 0;
    }
    int32_t flags = RSA2D_SYM_HALF_AXES;
    for (int32_t j = 0; j < h; ++j) {
        if (fabs(vx[j] + vx[j + h]) > 1e-14 || fabs(vy[j] + vy[j + h]) > 1e-14) return flags;
    }
    return flags | RSA2D_SYM_HALF_VERTS;
}

RSA2D_HD double wrap_angle_2pi(double c, double s) {
    double a = atan2(s, c);
    a = fmod(a, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    if (a >= TWO_PI) a = 0.0;
    return a;
}

// ---------------------------------------------------------------------------
// Pre-offset / strided memory layout helpers
// LAYOUT: 0=split_tc, 1=aos4_tc, 2=soa_ct, 3=compact32_tc
// ---------------------------------------------------------------------------

template <int LAYOUT>
RSA2D_DEVICE int32_t load_head(const int32_t* __restrict__ base_heads, int64_t stride_T, int32_t cell_id) {
    if constexpr (LAYOUT == 2) return base_heads[static_cast<int64_t>(cell_id) * stride_T];
    else return base_heads[cell_id];
}

template <int LAYOUT>
RSA2D_DEVICE void store_head(int32_t* __restrict__ base_heads, int64_t stride_T, int32_t cell_id, int32_t val) {
    if constexpr (LAYOUT == 2) base_heads[static_cast<int64_t>(cell_id) * stride_T] = val;
    else base_heads[cell_id] = val;
}

template <int LAYOUT>
RSA2D_DEVICE int32_t load_next(const int32_t* __restrict__ base_next, int64_t stride_T, int32_t idx) {
    if constexpr (LAYOUT == 2) return base_next[static_cast<int64_t>(idx) * stride_T];
    else return base_next[idx];
}

template <int LAYOUT>
RSA2D_DEVICE void store_next(int32_t* __restrict__ base_next, int64_t stride_T, int32_t idx, int32_t val) {
    if constexpr (LAYOUT == 2) base_next[static_cast<int64_t>(idx) * stride_T] = val;
    else base_next[idx] = val;
}

template <int LAYOUT>
RSA2D_DEVICE double2 load_xy(const double2* __restrict__ base_xy, const double4* __restrict__ base_poses4, int64_t stride_T, int32_t idx) {
    if constexpr (LAYOUT == 0) return base_xy[idx];
    else if constexpr (LAYOUT == 1) { const double4 p = base_poses4[idx]; return make_double2(p.x, p.y); }
    else return base_xy[static_cast<int64_t>(idx) * stride_T];
}

template <int LAYOUT>
RSA2D_DEVICE double2 load_cs(const double2* __restrict__ base_cs, const double4* __restrict__ base_poses4, int64_t stride_T, int32_t idx) {
    if constexpr (LAYOUT == 0) return base_cs[idx];
    else if constexpr (LAYOUT == 1) { const double4 p = base_poses4[idx]; return make_double2(p.z, p.w); }
    else return base_cs[static_cast<int64_t>(idx) * stride_T];
}

template <int LAYOUT>
RSA2D_DEVICE void store_pose_and_link(
    double2* __restrict__ base_xy, double2* __restrict__ base_cs,
    double4* __restrict__ base_poses4, CompactParticle* __restrict__ base_compact,
    int32_t* __restrict__ base_next, int32_t* __restrict__ base_heads,
    int64_t stride_T, int32_t accepted,
    double x, double y, double angle, double c, double s,
    int32_t ncell, int32_t cell_id
) {
    int32_t prev_head = -1;
    if (ncell >= 3) {
        prev_head = load_head<LAYOUT>(base_heads, stride_T, cell_id);
        store_head<LAYOUT>(base_heads, stride_T, cell_id, accepted);
    }
    if constexpr (LAYOUT == 3) {
        CompactParticle p{x, y, angle, prev_head, 0};
        base_compact[accepted] = p;
    } else {
        if constexpr (LAYOUT == 0) {
            base_xy[accepted] = make_double2(x, y);
            base_cs[accepted] = make_double2(c, s);
        } else if constexpr (LAYOUT == 1) {
            base_poses4[accepted] = make_double4(x, y, c, s);
        } else {
            const int64_t off = static_cast<int64_t>(accepted) * stride_T;
            base_xy[off] = make_double2(x, y);
            base_cs[off] = make_double2(c, s);
        }
        if (ncell >= 3) store_next<LAYOUT>(base_next, stride_T, accepted, prev_head);
    }
}

// ---------------------------------------------------------------------------
// Exact SAT (single convex polygon & multi-convex-piece union)
// ---------------------------------------------------------------------------

template <int N_VERT, bool USE_LDG>
RSA2D_DEVICE double geom_load(const double* __restrict__ arr, int32_t idx) {
    if constexpr (USE_LDG) return ro_load(arr + idx);
    else return arr[idx];
}

template <int N_VERT, bool USE_LDG>
RSA2D_DEVICE bool sat_test_single_axis(
    const double* __restrict__ vx, const double* __restrict__ vy,
    const double* __restrict__ nx_arr, const double* __restrict__ ny_arr,
    const double* __restrict__ smin_arr, const double* __restrict__ smax_arr,
    int32_t nv_rt, int32_t n_axes, bool sym_verts, int32_t axis_index,
    double dcx, double dcy, double dox, double doy, double f00, double f01, double tol
) {
    const int32_t nv = (N_VERT > 0) ? N_VERT : nv_rt;
    const bool is_cand = (axis_index < n_axes);
    const int32_t k = is_cand ? axis_index : (axis_index - n_axes);
    const double nx = geom_load<N_VERT, USE_LDG>(nx_arr, k);
    const double ny = geom_load<N_VERT, USE_LDG>(ny_arr, k);
    const double own_min = geom_load<N_VERT, USE_LDG>(smin_arr, k);
    const double own_max = geom_load<N_VERT, USE_LDG>(smax_arr, k);

    double trans, lx, ly;
    if (is_cand) {
        trans = dcx * nx + dcy * ny;
        lx =  f00 * nx + f01 * ny;
        ly = -f01 * nx + f00 * ny;
    } else {
        trans = dox * nx + doy * ny;
        lx = f00 * nx - f01 * ny;
        ly = f01 * nx + f00 * ny;
    }

    double pmin, pmax;
    if constexpr (N_VERT == 0 || (N_VERT % 2 == 0)) {
        if (sym_verts) {
            pmax = fabs(geom_load<N_VERT, USE_LDG>(vx, 0) * lx + geom_load<N_VERT, USE_LDG>(vy, 0) * ly);
            if constexpr (N_VERT > 0) {
                constexpr int HALF = N_VERT / 2;
                RSA2D_UNROLL
                for (int j = 1; j < HALF; ++j) {
                    const double proj = fabs(geom_load<N_VERT, USE_LDG>(vx, j) * lx + geom_load<N_VERT, USE_LDG>(vy, j) * ly);
                    pmax = fmax(pmax, proj);
                }
            } else {
                const int32_t half = nv >> 1;
                for (int32_t j = 1; j < half; ++j) {
                    const double proj = fabs(geom_load<N_VERT, USE_LDG>(vx, j) * lx + geom_load<N_VERT, USE_LDG>(vy, j) * ly);
                    pmax = fmax(pmax, proj);
                }
            }
            pmin = -pmax;
        } else {
            pmin = geom_load<N_VERT, USE_LDG>(vx, 0) * lx + geom_load<N_VERT, USE_LDG>(vy, 0) * ly;
            pmax = pmin;
            if constexpr (N_VERT > 0) {
                RSA2D_UNROLL
                for (int j = 1; j < N_VERT; ++j) {
                    const double proj = geom_load<N_VERT, USE_LDG>(vx, j) * lx + geom_load<N_VERT, USE_LDG>(vy, j) * ly;
                    pmin = fmin(pmin, proj);
                    pmax = fmax(pmax, proj);
                }
            } else {
                for (int32_t j = 1; j < nv; ++j) {
                    const double proj = geom_load<N_VERT, USE_LDG>(vx, j) * lx + geom_load<N_VERT, USE_LDG>(vy, j) * ly;
                    pmin = fmin(pmin, proj);
                    pmax = fmax(pmax, proj);
                }
            }
        }
    } else {
        (void)sym_verts;
        pmin = geom_load<N_VERT, USE_LDG>(vx, 0) * lx + geom_load<N_VERT, USE_LDG>(vy, 0) * ly;
        pmax = pmin;
        RSA2D_UNROLL
        for (int j = 1; j < N_VERT; ++j) {
            const double proj = geom_load<N_VERT, USE_LDG>(vx, j) * lx + geom_load<N_VERT, USE_LDG>(vy, j) * ly;
            pmin = fmin(pmin, proj);
            pmax = fmax(pmax, proj);
        }
    }

    if (is_cand) {
        const double o_min = pmin + trans;
        const double o_max = pmax + trans;
        if (own_max <= o_min + tol || o_max <= own_min + tol) return false;
    } else {
        const double o_min = own_min + trans;
        const double o_max = own_max + trans;
        if (pmax <= o_min + tol || o_max <= pmin + tol) return false;
    }
    return true;
}

template <int N_VERT, bool CENTER_FIRST, bool USE_LDG>
RSA2D_DEVICE bool sat_single_convex_pair(
    const double* __restrict__ vx, const double* __restrict__ vy,
    const double* __restrict__ nx_arr, const double* __restrict__ ny_arr,
    const double* __restrict__ smin_arr, const double* __restrict__ smax_arr,
    int32_t nv_rt, int32_t symmetry_flags,
    double cand_c, double cand_s, double other_c, double other_s,
    double dx, double dy, double tol
) {
    const int32_t nv = (N_VERT > 0) ? N_VERT : nv_rt;
    const bool half_axes = (N_VERT == 0 || (N_VERT % 2 == 0)) && ((symmetry_flags & RSA2D_SYM_HALF_AXES) != 0);
    const bool sym_verts = (N_VERT == 0 || (N_VERT % 2 == 0)) && ((symmetry_flags & RSA2D_SYM_HALF_VERTS) != 0);
    const int32_t n_axes = half_axes ? (nv >> 1) : nv;
    const double dcx =  cand_c * dx + cand_s * dy;
    const double dcy = -cand_s * dx + cand_c * dy;
    const double dox =  other_c * dx + other_s * dy;
    const double doy = -other_s * dx + other_c * dy;
    const double f00 =  other_c * cand_c + other_s * cand_s;
    const double f01 =  other_s * cand_c - other_c * cand_s;

    if constexpr (CENTER_FIRST) {
        double best_c = -1.0, best_o = -1.0;
        int32_t best_c_idx = 0, best_o_idx = 0;
        if constexpr (N_VERT > 0 && (N_VERT % 2 == 0)) {
            if (half_axes) {
                constexpr int HALF = N_VERT / 2;
                RSA2D_UNROLL
                for (int k = 0; k < HALF; ++k) {
                    const double nx = geom_load<N_VERT, USE_LDG>(nx_arr, k);
                    const double ny = geom_load<N_VERT, USE_LDG>(ny_arr, k);
                    const double ac = fabs(dcx * nx + dcy * ny);
                    if (ac > best_c) { best_c = ac; best_c_idx = k; }
                    const double ao = fabs(dox * nx + doy * ny);
                    if (ao > best_o) { best_o = ao; best_o_idx = k; }
                }
            } else {
                RSA2D_UNROLL
                for (int k = 0; k < N_VERT; ++k) {
                    const double nx = geom_load<N_VERT, USE_LDG>(nx_arr, k);
                    const double ny = geom_load<N_VERT, USE_LDG>(ny_arr, k);
                    const double ac = fabs(dcx * nx + dcy * ny);
                    if (ac > best_c) { best_c = ac; best_c_idx = k; }
                    const double ao = fabs(dox * nx + doy * ny);
                    if (ao > best_o) { best_o = ao; best_o_idx = k; }
                }
            }
        } else if constexpr (N_VERT > 0) {
            RSA2D_UNROLL
            for (int k = 0; k < N_VERT; ++k) {
                const double nx = geom_load<N_VERT, USE_LDG>(nx_arr, k);
                const double ny = geom_load<N_VERT, USE_LDG>(ny_arr, k);
                const double ac = fabs(dcx * nx + dcy * ny);
                if (ac > best_c) { best_c = ac; best_c_idx = k; }
                const double ao = fabs(dox * nx + doy * ny);
                if (ao > best_o) { best_o = ao; best_o_idx = k; }
            }
        } else {
            for (int32_t k = 0; k < n_axes; ++k) {
                const double nx = geom_load<N_VERT, USE_LDG>(nx_arr, k);
                const double ny = geom_load<N_VERT, USE_LDG>(ny_arr, k);
                const double ac = fabs(dcx * nx + dcy * ny);
                if (ac > best_c) { best_c = ac; best_c_idx = k; }
                const double ao = fabs(dox * nx + doy * ny);
                if (ao > best_o) { best_o = ao; best_o_idx = k; }
            }
        }
        const int32_t first_axis = (best_c >= best_o) ? best_c_idx : (n_axes + best_o_idx);
        if (!sat_test_single_axis<N_VERT, USE_LDG>(
                vx, vy, nx_arr, ny_arr, smin_arr, smax_arr,
                nv, n_axes, sym_verts, first_axis, dcx, dcy, dox, doy, f00, f01, tol)) return false;
        const int32_t total_axes = 2 * n_axes;
        RSA2D_NO_UNROLL
        for (int32_t a = 0; a < total_axes; ++a) {
            if (a == first_axis) continue;
            if (!sat_test_single_axis<N_VERT, USE_LDG>(
                    vx, vy, nx_arr, ny_arr, smin_arr, smax_arr,
                    nv, n_axes, sym_verts, a, dcx, dcy, dox, doy, f00, f01, tol)) return false;
        }
        return true;
    } else {
        const int32_t total_axes = 2 * n_axes;
        RSA2D_NO_UNROLL
        for (int32_t a = 0; a < total_axes; ++a) {
            if (!sat_test_single_axis<N_VERT, USE_LDG>(
                    vx, vy, nx_arr, ny_arr, smin_arr, smax_arr,
                    nv, n_axes, sym_verts, a, dcx, dcy, dox, doy, f00, f01, tol)) return false;
        }
        return true;
    }
}

template <bool USE_LDG>
RSA2D_DEVICE bool sat_two_pieces_body_frame(
    const double* __restrict__ vx, const double* __restrict__ vy,
    const double* __restrict__ nx, const double* __restrict__ ny,
    const double* __restrict__ smin, const double* __restrict__ smax,
    int32_t a_start, int32_t a_end, int32_t b_start, int32_t b_end,
    double dcx, double dcy, double dox, double doy, double f00, double f01, double tol
) {
    for (int32_t k = a_start; k < a_end; ++k) {
        const double n_x = geom_load<0, USE_LDG>(nx, k);
        const double n_y = geom_load<0, USE_LDG>(ny, k);
        const double a_min = geom_load<0, USE_LDG>(smin, k);
        const double a_max = geom_load<0, USE_LDG>(smax, k);
        const double trans = dcx * n_x + dcy * n_y;
        const double lx =  f00 * n_x + f01 * n_y;
        const double ly = -f01 * n_x + f00 * n_y;
        double b_min = geom_load<0, USE_LDG>(vx, b_start) * lx + geom_load<0, USE_LDG>(vy, b_start) * ly;
        double b_max = b_min;
        for (int32_t j = b_start + 1; j < b_end; ++j) {
            const double proj = geom_load<0, USE_LDG>(vx, j) * lx + geom_load<0, USE_LDG>(vy, j) * ly;
            b_min = fmin(b_min, proj);
            b_max = fmax(b_max, proj);
        }
        b_min += trans;
        b_max += trans;
        if (a_max <= b_min + tol || b_max <= a_min + tol) return false;
    }
    for (int32_t k = b_start; k < b_end; ++k) {
        const double n_x = geom_load<0, USE_LDG>(nx, k);
        const double n_y = geom_load<0, USE_LDG>(ny, k);
        const double trans = dox * n_x + doy * n_y;
        const double b_min = geom_load<0, USE_LDG>(smin, k) + trans;
        const double b_max = geom_load<0, USE_LDG>(smax, k) + trans;
        const double lx = f00 * n_x - f01 * n_y;
        const double ly = f01 * n_x + f00 * n_y;
        double a_min = geom_load<0, USE_LDG>(vx, a_start) * lx + geom_load<0, USE_LDG>(vy, a_start) * ly;
        double a_max = a_min;
        for (int32_t j = a_start + 1; j < a_end; ++j) {
            const double proj = geom_load<0, USE_LDG>(vx, j) * lx + geom_load<0, USE_LDG>(vy, j) * ly;
            a_min = fmin(a_min, proj);
            a_max = fmax(a_max, proj);
        }
        if (a_max <= b_min + tol || b_max <= a_min + tol) return false;
    }
    return true;
}

template <bool USE_LDG>
RSA2D_DEVICE bool pair_overlaps_pieces(
    const double* __restrict__ g_vx, const double* __restrict__ g_vy,
    const double* __restrict__ g_nx, const double* __restrict__ g_ny,
    const double* __restrict__ g_smin, const double* __restrict__ g_smax,
    const int32_t* __restrict__ g_poff,
    const double* __restrict__ g_pcx, const double* __restrict__ g_pcy,
    const double* __restrict__ g_prout, const double* __restrict__ g_prin,
    int32_t p_start, int32_t p_count,
    double cand_c, double cand_s, double oc, double os,
    double dx, double dy, double tol
) {
    const double dcx =  cand_c * dx + cand_s * dy;
    const double dcy = -cand_s * dx + cand_c * dy;
    const double dox =  oc * dx + os * dy;
    const double doy = -os * dx + oc * dy;
    const double f00 =  oc * cand_c + os * cand_s;
    const double f01 =  os * cand_c - oc * cand_s;

    for (int32_t pa = 0; pa < p_count; ++pa) {
        const int32_t a_id = p_start + pa;
        const double ax = geom_load<0, USE_LDG>(g_pcx, a_id);
        const double ay = geom_load<0, USE_LDG>(g_pcy, a_id);
        const double ar_out = geom_load<0, USE_LDG>(g_prout, a_id);
        const double ar_in = geom_load<0, USE_LDG>(g_prin, a_id);
        const double cax = cand_c * ax - cand_s * ay;
        const double cay = cand_s * ax + cand_c * ay;
        const int32_t a_v0 = USE_LDG ? ro_load(g_poff + a_id) : g_poff[a_id];
        const int32_t a_v1 = USE_LDG ? ro_load(g_poff + a_id + 1) : g_poff[a_id + 1];

        for (int32_t pb = 0; pb < p_count; ++pb) {
            const int32_t b_id = p_start + pb;
            if (p_count > 1) {
                const double bx = geom_load<0, USE_LDG>(g_pcx, b_id);
                const double by = geom_load<0, USE_LDG>(g_pcy, b_id);
                const double pdx = dx + (oc * bx - os * by) - cax;
                const double pdy = dy + (os * bx + oc * by) - cay;
                const double pdist2 = pdx * pdx + pdy * pdy;
                const double rsum = ar_out + geom_load<0, USE_LDG>(g_prout, b_id);
                if (pdist2 >= rsum * rsum) continue;
                const double br_in = geom_load<0, USE_LDG>(g_prin, b_id);
                if (ar_in > 0.0 && br_in > 0.0) {
                    const double isum = ar_in + br_in - tol;
                    if (isum > 0.0 && pdist2 < isum * isum) return true;
                }
            }
            const int32_t b_v0 = USE_LDG ? ro_load(g_poff + b_id) : g_poff[b_id];
            const int32_t b_v1 = USE_LDG ? ro_load(g_poff + b_id + 1) : g_poff[b_id + 1];
            if (sat_two_pieces_body_frame<USE_LDG>(
                    g_vx, g_vy, g_nx, g_ny, g_smin, g_smax,
                    a_v0, a_v1, b_v0, b_v1,
                    dcx, dcy, dox, doy, f00, f01, tol)) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Core single-trajectory RSA loops (convex & multi-convex-piece union)
// ---------------------------------------------------------------------------

template <int N_VERT, int LAYOUT, bool CENTER_FIRST, bool USE_LDG>
RSA2D_DEVICE void run_convex_trajectory(
    const double* __restrict__ vx, const double* __restrict__ vy,
    const double* __restrict__ nx_arr, const double* __restrict__ ny_arr,
    const double* __restrict__ smin_arr, const double* __restrict__ smax_arr,
    const ShapeParams* __restrict__ sp_ptr,
    int64_t traj, int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    const int64_t pose_off = (LAYOUT == 2) ? traj : (traj * max_capacity);
    const int64_t head_off = (LAYOUT == 2) ? traj : (traj * max_cell_count);
    const int64_t stride_T = (LAYOUT == 2) ? total_trajectories : 1;

    double2* __restrict__ my_xy = (LAYOUT == 0 || LAYOUT == 2) ? (poses_xy + pose_off) : nullptr;
    double2* __restrict__ my_cs = (LAYOUT == 0 || LAYOUT == 2) ? (poses_cs + pose_off) : nullptr;
    double4* __restrict__ my_poses4 = (LAYOUT == 1) ? (poses4 + pose_off) : nullptr;
    CompactParticle* __restrict__ my_compact = (LAYOUT == 3) ? (compact + pose_off) : nullptr;
    int32_t* __restrict__ my_next = (LAYOUT != 3) ? (particle_next + pose_off) : nullptr;
    int32_t* __restrict__ my_heads = cell_heads + head_off;

    uint64_t rng_s0 = init_states[traj * 2];
    uint64_t rng_s1 = init_states[traj * 2 + 1];

    const double box_length = sp_ptr->box_length;
    const double half_box_length = 0.5 * box_length;
    const double cutoff_sq = sp_ptr->cutoff_sq;
    const int32_t ncell = sp_ptr->ncell;
    const double ncell_d = static_cast<double>(ncell);
    const int32_t nv = (N_VERT > 0) ? N_VERT : sp_ptr->n_vertices;
    const int32_t symmetry_flags = sp_ptr->symmetry_flags;
    const bool use_inner_disk = (sp_ptr->use_inner_disk != 0) && (sp_ptr->inner_overlap_cutoff_sq > 0.0);

    int32_t accepted = 0;
    int64_t proposals = 0;
    int64_t rejection_streak = 0;
    int32_t terminal_reason = 1;
    const int32_t nb_count = (ncell >= 3) ? 9 : 1;

    while (proposals < sp_ptr->max_proposals) {
        const double ux = uniform_reg(rng_s0, rng_s1);
        const double uy = uniform_reg(rng_s0, rng_s1);
        const double cand_x = ux * box_length;
        const double cand_y = uy * box_length;
        const double cand_angle = uniform_reg(rng_s0, rng_s1) * TWO_PI;
        double cand_s = 0.0, cand_c = 0.0;
        rsa2d_sincos(cand_angle, cand_s, cand_c);
        proposals += 1;

        bool overlap = false;
        int32_t cand_cx = 0, cand_cy = 0;
        if (ncell >= 3) {
            cand_cx = static_cast<int32_t>(ux * ncell_d);
            cand_cy = static_cast<int32_t>(uy * ncell_d);
            if (cand_cx >= ncell) cand_cx = ncell - 1;
            if (cand_cy >= ncell) cand_cy = ncell - 1;
        }

        RSA2D_NO_UNROLL
        for (int32_t nb = 0; nb < nb_count; ++nb) {
            int32_t cursor;
            if (ncell >= 3) {
                int32_t ny = cand_cy + static_cast<int32_t>(kCellOy[nb]);
                if (ny < 0) ny += ncell; else if (ny >= ncell) ny -= ncell;
                int32_t nx_cell = cand_cx + static_cast<int32_t>(kCellOx[nb]);
                if (nx_cell < 0) nx_cell += ncell; else if (nx_cell >= ncell) nx_cell -= ncell;
                cursor = load_head<LAYOUT>(my_heads, stride_T, ny * ncell + nx_cell);
            } else {
                cursor = accepted - 1;
            }

            while (cursor >= 0) {
                int32_t next_cursor;
                if constexpr (LAYOUT == 3) {
                    const CompactParticle p = my_compact[cursor];
                    next_cursor = (ncell >= 3) ? p.next : (cursor - 1);
                    const double dx = minimum_image_fast(p.x - cand_x, box_length, half_box_length);
                    const double dy = minimum_image_fast(p.y - cand_y, box_length, half_box_length);
                    const double dist2 = dx * dx + dy * dy;
                    if (dist2 < cutoff_sq) {
                        if (use_inner_disk && dist2 < sp_ptr->inner_overlap_cutoff_sq) { overlap = true; break; }
                        double os = 0.0, oc = 0.0;
                        rsa2d_sincos(p.theta, os, oc);
                        if (sat_single_convex_pair<N_VERT, CENTER_FIRST, USE_LDG>(
                                vx, vy, nx_arr, ny_arr, smin_arr, smax_arr, nv, symmetry_flags,
                                cand_c, cand_s, oc, os, dx, dy, sp_ptr->tolerance)) {
                            overlap = true; break;
                        }
                    }
                } else {
                    const double2 oxy = load_xy<LAYOUT>(my_xy, my_poses4, stride_T, cursor);
                    const double dx = minimum_image_fast(oxy.x - cand_x, box_length, half_box_length);
                    const double dy = minimum_image_fast(oxy.y - cand_y, box_length, half_box_length);
                    const double dist2 = dx * dx + dy * dy;
                    if (dist2 < cutoff_sq) {
                        if (use_inner_disk && dist2 < sp_ptr->inner_overlap_cutoff_sq) { overlap = true; break; }
                        const double2 ocs = load_cs<LAYOUT>(my_cs, my_poses4, stride_T, cursor);
                        if (sat_single_convex_pair<N_VERT, CENTER_FIRST, USE_LDG>(
                                vx, vy, nx_arr, ny_arr, smin_arr, smax_arr, nv, symmetry_flags,
                                cand_c, cand_s, ocs.x, ocs.y, dx, dy, sp_ptr->tolerance)) {
                            overlap = true; break;
                        }
                    }
                    next_cursor = (ncell >= 3) ? load_next<LAYOUT>(my_next, stride_T, cursor) : (cursor - 1);
                }
                cursor = next_cursor;
            }
            if (overlap) break;
        }

        if (overlap) {
            rejection_streak += 1;
            if (rejection_streak >= sp_ptr->stall_attempts) { terminal_reason = 0; break; }
            continue;
        }
        if (accepted >= sp_ptr->capacity) { terminal_reason = 2; break; }

        store_pose_and_link<LAYOUT>(
            my_xy, my_cs, my_poses4, my_compact, my_next, my_heads, stride_T, accepted,
            cand_x, cand_y, cand_angle, cand_c, cand_s, ncell, cand_cy * ncell + cand_cx
        );
        accepted += 1;
        rejection_streak = 0;
    }

    const int64_t rejected = proposals - static_cast<int64_t>(accepted) - (terminal_reason == 2 ? 1 : 0);
    accepted_out[traj] = accepted;
    proposals_out[traj] = proposals;
    rejected_out[traj] = rejected;
    streak_out[traj] = rejection_streak;
    reason_out[traj] = terminal_reason;
}

template <int LAYOUT, bool USE_LDG>
RSA2D_DEVICE void run_multi_piece_trajectory(
    const double* __restrict__ g_vx, const double* __restrict__ g_vy,
    const double* __restrict__ g_nx, const double* __restrict__ g_ny,
    const double* __restrict__ g_smin, const double* __restrict__ g_smax,
    const int32_t* __restrict__ g_poff,
    const double* __restrict__ g_pcx, const double* __restrict__ g_pcy,
    const double* __restrict__ g_prout, const double* __restrict__ g_prin,
    const ShapeParams* __restrict__ sp_ptr, int32_t p_start,
    int64_t traj, int64_t total_trajectories, int64_t max_capacity, int64_t max_cell_count,
    const uint64_t* __restrict__ init_states,
    double2* __restrict__ poses_xy, double2* __restrict__ poses_cs,
    double4* __restrict__ poses4, CompactParticle* __restrict__ compact,
    int32_t* __restrict__ particle_next, int32_t* __restrict__ cell_heads,
    int32_t* __restrict__ accepted_out, int64_t* __restrict__ proposals_out,
    int64_t* __restrict__ rejected_out, int64_t* __restrict__ streak_out, int32_t* __restrict__ reason_out
) {
    const int64_t pose_off = (LAYOUT == 2) ? traj : (traj * max_capacity);
    const int64_t head_off = (LAYOUT == 2) ? traj : (traj * max_cell_count);
    const int64_t stride_T = (LAYOUT == 2) ? total_trajectories : 1;

    double2* __restrict__ my_xy = (LAYOUT == 0 || LAYOUT == 2) ? (poses_xy + pose_off) : nullptr;
    double2* __restrict__ my_cs = (LAYOUT == 0 || LAYOUT == 2) ? (poses_cs + pose_off) : nullptr;
    double4* __restrict__ my_poses4 = (LAYOUT == 1) ? (poses4 + pose_off) : nullptr;
    CompactParticle* __restrict__ my_compact = (LAYOUT == 3) ? (compact + pose_off) : nullptr;
    int32_t* __restrict__ my_next = (LAYOUT != 3) ? (particle_next + pose_off) : nullptr;
    int32_t* __restrict__ my_heads = cell_heads + head_off;

    uint64_t rng_s0 = init_states[traj * 2];
    uint64_t rng_s1 = init_states[traj * 2 + 1];

    const double box_length = sp_ptr->box_length;
    const double half_box_length = 0.5 * box_length;
    const double cutoff_sq = sp_ptr->cutoff_sq;
    const int32_t ncell = sp_ptr->ncell;
    const double ncell_d = static_cast<double>(ncell);
    const int32_t p_count = sp_ptr->piece_count;
    const bool use_inner_disk = (sp_ptr->use_inner_disk != 0) && (sp_ptr->inner_overlap_cutoff_sq > 0.0);

    int32_t accepted = 0;
    int64_t proposals = 0;
    int64_t rejection_streak = 0;
    int32_t terminal_reason = 1;
    const int32_t nb_count = (ncell >= 3) ? 9 : 1;

    while (proposals < sp_ptr->max_proposals) {
        const double ux = uniform_reg(rng_s0, rng_s1);
        const double uy = uniform_reg(rng_s0, rng_s1);
        const double cand_x = ux * box_length;
        const double cand_y = uy * box_length;
        const double cand_angle = uniform_reg(rng_s0, rng_s1) * TWO_PI;
        double cand_s = 0.0, cand_c = 0.0;
        rsa2d_sincos(cand_angle, cand_s, cand_c);
        proposals += 1;

        bool overlap = false;
        int32_t cand_cx = 0, cand_cy = 0;
        if (ncell >= 3) {
            cand_cx = static_cast<int32_t>(ux * ncell_d);
            cand_cy = static_cast<int32_t>(uy * ncell_d);
            if (cand_cx >= ncell) cand_cx = ncell - 1;
            if (cand_cy >= ncell) cand_cy = ncell - 1;
        }

        RSA2D_NO_UNROLL
        for (int32_t nb = 0; nb < nb_count; ++nb) {
            int32_t cursor;
            if (ncell >= 3) {
                int32_t ny = cand_cy + static_cast<int32_t>(kCellOy[nb]);
                if (ny < 0) ny += ncell; else if (ny >= ncell) ny -= ncell;
                int32_t nx_cell = cand_cx + static_cast<int32_t>(kCellOx[nb]);
                if (nx_cell < 0) nx_cell += ncell; else if (nx_cell >= ncell) nx_cell -= ncell;
                cursor = load_head<LAYOUT>(my_heads, stride_T, ny * ncell + nx_cell);
            } else {
                cursor = accepted - 1;
            }

            while (cursor >= 0) {
                int32_t next_cursor;
                if constexpr (LAYOUT == 3) {
                    const CompactParticle p = my_compact[cursor];
                    next_cursor = (ncell >= 3) ? p.next : (cursor - 1);
                    const double dx = minimum_image_fast(p.x - cand_x, box_length, half_box_length);
                    const double dy = minimum_image_fast(p.y - cand_y, box_length, half_box_length);
                    const double dist2 = dx * dx + dy * dy;
                    if (dist2 < cutoff_sq) {
                        if (use_inner_disk && dist2 < sp_ptr->inner_overlap_cutoff_sq) { overlap = true; break; }
                        double os = 0.0, oc = 0.0;
                        rsa2d_sincos(p.theta, os, oc);
                        if (pair_overlaps_pieces<USE_LDG>(
                                g_vx, g_vy, g_nx, g_ny, g_smin, g_smax, g_poff, g_pcx, g_pcy, g_prout, g_prin,
                                p_start, p_count, cand_c, cand_s, oc, os, dx, dy, sp_ptr->tolerance)) {
                            overlap = true; break;
                        }
                    }
                } else {
                    const double2 oxy = load_xy<LAYOUT>(my_xy, my_poses4, stride_T, cursor);
                    const double dx = minimum_image_fast(oxy.x - cand_x, box_length, half_box_length);
                    const double dy = minimum_image_fast(oxy.y - cand_y, box_length, half_box_length);
                    const double dist2 = dx * dx + dy * dy;
                    if (dist2 < cutoff_sq) {
                        if (use_inner_disk && dist2 < sp_ptr->inner_overlap_cutoff_sq) { overlap = true; break; }
                        const double2 ocs = load_cs<LAYOUT>(my_cs, my_poses4, stride_T, cursor);
                        if (pair_overlaps_pieces<USE_LDG>(
                                g_vx, g_vy, g_nx, g_ny, g_smin, g_smax, g_poff, g_pcx, g_pcy, g_prout, g_prin,
                                p_start, p_count, cand_c, cand_s, ocs.x, ocs.y, dx, dy, sp_ptr->tolerance)) {
                            overlap = true; break;
                        }
                    }
                    next_cursor = (ncell >= 3) ? load_next<LAYOUT>(my_next, stride_T, cursor) : (cursor - 1);
                }
                cursor = next_cursor;
            }
            if (overlap) break;
        }

        if (overlap) {
            rejection_streak += 1;
            if (rejection_streak >= sp_ptr->stall_attempts) { terminal_reason = 0; break; }
            continue;
        }
        if (accepted >= sp_ptr->capacity) { terminal_reason = 2; break; }

        store_pose_and_link<LAYOUT>(
            my_xy, my_cs, my_poses4, my_compact, my_next, my_heads, stride_T, accepted,
            cand_x, cand_y, cand_angle, cand_c, cand_s, ncell, cand_cy * ncell + cand_cx
        );
        accepted += 1;
        rejection_streak = 0;
    }

    const int64_t rejected = proposals - static_cast<int64_t>(accepted) - (terminal_reason == 2 ? 1 : 0);
    accepted_out[traj] = accepted;
    proposals_out[traj] = proposals;
    rejected_out[traj] = rejected;
    streak_out[traj] = rejection_streak;
    reason_out[traj] = terminal_reason;
}

// Host-side exact O(N^2) overlap counter for any convex or multi-convex-piece configuration.
// Available in both GPU builds (host verification of unpacked GPU poses) and CPU emulation builds.
static inline bool host_sat_two_pieces_body_frame(
    const double* vx, const double* vy,
    const double* nx, const double* ny,
    const double* smin, const double* smax,
    int32_t a_start, int32_t a_end, int32_t b_start, int32_t b_end,
    double dcx, double dcy, double dox, double doy, double f00, double f01, double tol
) {
    for (int32_t k = a_start; k < a_end; ++k) {
        const double n_x = nx[k], n_y = ny[k];
        const double a_min = smin[k], a_max = smax[k];
        const double trans = dcx * n_x + dcy * n_y;
        const double lx =  f00 * n_x + f01 * n_y;
        const double ly = -f01 * n_x + f00 * n_y;
        double b_min = vx[b_start] * lx + vy[b_start] * ly;
        double b_max = b_min;
        for (int32_t j = b_start + 1; j < b_end; ++j) {
            const double proj = vx[j] * lx + vy[j] * ly;
            b_min = fmin(b_min, proj);
            b_max = fmax(b_max, proj);
        }
        b_min += trans;
        b_max += trans;
        if (a_max <= b_min + tol || b_max <= a_min + tol) return false;
    }
    for (int32_t k = b_start; k < b_end; ++k) {
        const double n_x = nx[k], n_y = ny[k];
        const double trans = dox * n_x + doy * n_y;
        const double b_min = smin[k] + trans;
        const double b_max = smax[k] + trans;
        const double lx = f00 * n_x - f01 * n_y;
        const double ly = f01 * n_x + f00 * n_y;
        double a_min = vx[a_start] * lx + vy[a_start] * ly;
        double a_max = a_min;
        for (int32_t j = a_start + 1; j < a_end; ++j) {
            const double proj = vx[j] * lx + vy[j] * ly;
            a_min = fmin(a_min, proj);
            a_max = fmax(a_max, proj);
        }
        if (a_max <= b_min + tol || b_max <= a_min + tol) return false;
    }
    return true;
}

static inline bool host_pair_overlaps_pieces(
    const double* g_vx, const double* g_vy,
    const double* g_nx, const double* g_ny,
    const double* g_smin, const double* g_smax,
    const int32_t* g_poff,
    const double* g_pcx, const double* g_pcy,
    const double* g_prout, const double* g_prin,
    int32_t p_start, int32_t p_count,
    double cand_c, double cand_s, double oc, double os,
    double dx, double dy, double tol
) {
    const double dcx =  cand_c * dx + cand_s * dy;
    const double dcy = -cand_s * dx + cand_c * dy;
    const double dox =  oc * dx + os * dy;
    const double doy = -os * dx + oc * dy;
    const double f00 =  oc * cand_c + os * cand_s;
    const double f01 =  os * cand_c - oc * cand_s;

    for (int32_t pa = 0; pa < p_count; ++pa) {
        const int32_t a_id = p_start + pa;
        const double ax = g_pcx[a_id], ay = g_pcy[a_id];
        const double ar_out = g_prout[a_id], ar_in = g_prin[a_id];
        const double cax = cand_c * ax - cand_s * ay;
        const double cay = cand_s * ax + cand_c * ay;
        const int32_t a_v0 = g_poff[a_id], a_v1 = g_poff[a_id + 1];
        for (int32_t pb = 0; pb < p_count; ++pb) {
            const int32_t b_id = p_start + pb;
            if (p_count > 1) {
                const double bx = g_pcx[b_id], by = g_pcy[b_id];
                const double pdx = dx + (oc * bx - os * by) - cax;
                const double pdy = dy + (os * bx + oc * by) - cay;
                const double pdist2 = pdx * pdx + pdy * pdy;
                const double rsum = ar_out + g_prout[b_id];
                if (pdist2 >= rsum * rsum) continue;
                const double br_in = g_prin[b_id];
                if (ar_in > 0.0 && br_in > 0.0) {
                    const double isum = ar_in + br_in - tol;
                    if (isum > 0.0 && pdist2 < isum * isum) return true;
                }
            }
            const int32_t b_v0 = g_poff[b_id], b_v1 = g_poff[b_id + 1];
            if (host_sat_two_pieces_body_frame(
                    g_vx, g_vy, g_nx, g_ny, g_smin, g_smax,
                    a_v0, a_v1, b_v0, b_v1,
                    dcx, dcy, dox, doy, f00, f01, tol)) return true;
        }
    }
    return false;
}

static inline int64_t host_count_overlaps(
    int32_t piece_count,
    const double* vx, const double* vy, const double* nx, const double* ny,
    const double* smin, const double* smax, const int32_t* poff,
    const double* pcx, const double* pcy, const double* prout, const double* prin,
    double circumradius, double box_length, double tol,
    int32_t n_poses, const double* poses_xya
) {
    const double cutoff_sq = (2.0 * circumradius) * (2.0 * circumradius);
    int64_t overlaps = 0;
    for (int32_t i = 0; i < n_poses; ++i) {
        const double ax = poses_xya[i * 3 + 0], ay = poses_xya[i * 3 + 1], ath = poses_xya[i * 3 + 2];
        const double ac = cos(ath), as = sin(ath);
        for (int32_t j = i + 1; j < n_poses; ++j) {
            const double dx = minimum_image_scalar(poses_xya[j * 3 + 0] - ax, box_length);
            const double dy = minimum_image_scalar(poses_xya[j * 3 + 1] - ay, box_length);
            if (dx * dx + dy * dy >= cutoff_sq) continue;
            const double bth = poses_xya[j * 3 + 2];
            if (host_pair_overlaps_pieces(
                    vx, vy, nx, ny, smin, smax, poff, pcx, pcy, prout, prin,
                    0, piece_count, ac, as, cos(bth), sin(bth), dx, dy, tol)) {
                overlaps += 1;
            }
        }
    }
    return overlaps;
}

} // namespace rsa2d_native_impl
