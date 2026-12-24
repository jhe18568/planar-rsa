#pragma once

// ============================================================================
// GPU-STRICT-2D: Compact 12-Byte Dyadic Voxel + 3D Morton Z-Order +
//                Counter-Indexed Batched Speculative Phase A +
//                Three-Tier Pruning Funnel (Single-Owner Iv, Multi-Body Iv
//                Affine Farkas, 4-Corner Convexity, Private DFS, Tier-C GMP)
//                + Physics Observables (theta(tau) up to 10^12, S(k))
//
// Dual-target C++20 + CUDA:
//   - CUDA: nvcc -arch=native -O3 --fmad=false -std=c++20
//   - Host: g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20
//
// Zero x87 long double in any device/shared kernel!
// Zero std::vector or heap allocation inside __device__ / VX_HD code!
// ============================================================================

#include "voxel_geometry.cuh"
#include "../include/philox.cuh"

#if !defined(__CUDA_ARCH__)
#include "exact_fallback_gmp.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include "voxel_host_threads.hpp"
#include <cstdint>
#include <exception>
#include <numeric>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#endif

namespace rsa_voxel {

// ============================================================================
// 1. Counter-Based Proposal Streams (SplitMix64 default + Philox-4x32-10)
// ============================================================================

enum class RngKind : uint8_t {
    SplitMix64 = 0,
    Philox4x32_10 = 1,
};

inline const char* rng_kind_name(RngKind kind) noexcept {
    return (kind == RngKind::Philox4x32_10) ? "philox" : "splitmix";
}

VX_HD VX_INLINE uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 128-bit collision-free Philox-4x32-10 counter bijection aligned with moat/moat_general:
//   key     = (lo32(seed), hi32(seed))
//   counter = (lo32(proposal_idx), hi32(proposal_idx), lo32(block_idx), hi32(block_idx))
// Returns two independent 64-bit words packed little-endian (w0 for even stream_id, w1 for odd).
VX_HD VX_INLINE void philox_u64_pair(
    uint64_t seed, uint64_t proposal_idx, uint64_t block_idx,
    uint64_t& w0, uint64_t& w1
) noexcept {
    uint32_t out[4];
    rsa::philox4x32_10(
        static_cast<uint32_t>(proposal_idx),
        static_cast<uint32_t>(proposal_idx >> 32),
        static_cast<uint32_t>(block_idx),
        static_cast<uint32_t>(block_idx >> 32),
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        out);
    w0 = (static_cast<uint64_t>(out[1]) << 32) | static_cast<uint64_t>(out[0]);
    w1 = (static_cast<uint64_t>(out[3]) << 32) | static_cast<uint64_t>(out[2]);
}

VX_HD VX_INLINE uint64_t cbrng_u64(
    uint64_t seed, uint64_t proposal_idx, uint64_t stream_id,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    if (rng == RngKind::Philox4x32_10) {
        uint64_t w0 = 0ULL, w1 = 0ULL;
        philox_u64_pair(seed, proposal_idx, stream_id >> 1, w0, w1);
        return (stream_id & 1ULL) ? w1 : w0;
    }
    const uint64_t key = seed ^
                         (proposal_idx * 0x9e3779b97f4a7c15ULL) ^
                         (stream_id * 0xbf58476d1ce4e5b9ULL);
    return splitmix64_mix(key);
}

// Exact dyadic uniform double in [0, 1) with 53-bit precision: m * 2^-53
VX_HD VX_INLINE double u64_to_unit_double(uint64_t u) noexcept {
    return static_cast<double>(u >> 11) * (1.0 / 9007199254740992.0);
}

VX_HD VX_INLINE uint64_t mul_high_u64(uint64_t a, uint64_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// For |t| <= 1 and 0 <= u <= 1, compare u*t^2 <= 1-u exactly.
// For 1/2 < u < 1 write u=m/2^53 and |t|=k*2^(e-52).
// Both sides are then nonnegative integers with at most three product limbs.
VX_HD VX_INLINE bool haar_accept(double t, double u) noexcept {
    if (u <= 0.5 || t == 0.0) return true;
    if (u == 1.0) return false;
    constexpr uint64_t hidden = uint64_t{1} << 52;
    const uint64_t tbits = rsa_iv::detail::d2u(t) & 0x7fffffffffffffffULL;
    const int e = static_cast<int>(tbits >> 52) - 1023;
    if (e < -27) return true; // u*t^2 < 2^-54 <= 1-u
    const uint64_t m = hidden | (rsa_iv::detail::d2u(u) & (hidden-1));
    const uint64_t k = hidden | (tbits & (hidden-1));
    const uint64_t lo2 = k*k, hi2 = mul_high_u64(k, k);
    const uint64_t low = lo2*m, carry = mul_high_u64(lo2, m);
    const uint64_t mid = hi2*m + carry;
    const uint64_t high = mul_high_u64(hi2, m) + (mid < carry);

    // Right side = (2^53-m) << (104-2*e). Overflow beyond 192 bits
    // means it exceeds the product. Its low 64-bit limb is always zero.
    const uint64_t gap = 2*hidden - m;
    const int shift = 104 - 2*e;
    uint64_t right_high, right_mid = 0;
    if (shift >= 128) {
        if (gap > (~uint64_t{0} >> (shift-128))) return true;
        right_high = gap << (shift-128);
    } else {
        right_high = gap >> (128-shift);
        right_mid = gap << (shift-64);
    }
    if (high != right_high) return high < right_high;
    if (mid != right_mid) return mid < right_mid;
    return low == 0;
}

// Unbiased fast index in [0, bound) using counter-based stream
VX_HD VX_INLINE uint64_t cbrng_index(
    uint64_t seed, uint64_t proposal_idx, uint64_t stream_id, uint64_t bound,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    if (bound <= 1ULL) return 0ULL;
    // Multiply-high with rejection of the incomplete residue range.
    const uint64_t threshold = (0ULL - bound) % bound;
    uint64_t salt = 0ULL;
    while (true) {
        const uint64_t x = cbrng_u64(seed, proposal_idx, stream_id + salt * 13ULL, rng);
        const uint64_t lo = x * bound;
        const uint64_t hi = mul_high_u64(x, bound);
        if (lo >= threshold) return hi;
        ++salt;
    }
}

// ============================================================================
// 2. Device-Friendly Periodic CSR Cell List View & Pose Representation
// ============================================================================

struct DevicePose {
    double x;
    double y;
    double t;           // half-angle t in [-1, 1] (strict mode) OR theta in [0, theta_period) (FP64 mode)
    double ct;          // cos(theta)
    double st;          // sin(theta)
    int32_t chart_sign; // +1 or -1
    int32_t pad;
};

struct CsrGridView {
    double L;
    double half_L;
    double inv_cell;
    int32_t nc;
    int32_t periodic_lim;
    int32_t use_grid;
    int32_t n_placed;
    const int32_t* cell_offsets; // size nc*nc + 1
    const int32_t* cell_pids;    // size n_placed
    const DevicePose* placed;

    VX_HD VX_INLINE int32_t cell_coord(double v) const noexcept {
        int32_t c = static_cast<int32_t>(v * inv_cell);
        if (c < 0) c = 0;
        if (c >= nc) c = nc - 1;
        return c;
    }

    VX_HD VX_INLINE int8_t min_img_shift(double pb, double pa) const noexcept {
        const double d = pb - pa;
        if (d > half_L) return -1;
        if (d < -half_L) return +1;
        return 0;
    }

    VX_HD VX_INLINE double shifted_delta(double pb, double pa, int8_t s) const noexcept {
        if (s == 0) return pb - pa;
        return (pb - pa) + static_cast<double>(s) * L;
    }
};

// ============================================================================
// 3. Certified rsa_iv::Iv Multi-Body Affine Farkas & 4-Corner Convexity (VX_HD)
//    Uses device arithmetic. Works in HalfAngleRational
//    AND ThetaAngle modes!
// ============================================================================

struct CoverPlaneIv {
    double nx;
    double ny;
    double nt;
    double m; // Certified: true_margin(z) >= m + nx*zx + ny*zy + nt*zt for all z in [-1,1]^3!
};

struct CoverOwnerIv {
    CoverPlaneIv cuts[4];
    int32_t count;
    uint32_t pid;
    int8_t sx;
    int8_t sy;
    uint8_t owner_mode; // 0 = material ball, 1 = polygon, 2 = arc_inscribed_poly
    uint16_t pa;
    uint16_t pb;
};

// Normalize and insert a certified affine lower bound:
//   M_iv + Nx_iv*zx + Ny_iv*zy + Nt_iv*zt > 0 for all z in [-1, 1]^3.
// Absorbs interval radii of Nx, Ny, Nt downward into m_cert (strict outward rounding!).
// Returns true if valid (and leaves count unchanged if already globally positive on [-1,1]^3!).
VX_HD VX_INLINE bool add_cover_plane_iv(
    CoverOwnerIv& owner,
    Iv M_iv, Iv Nx_iv, Iv Ny_iv, Iv Nt_iv
) noexcept {
    if (M_iv.is_nan() || Nx_iv.is_nan() || Ny_iv.is_nan() || Nt_iv.is_nan()) return false;
    if (!M_iv.is_finite() || !Nx_iv.is_finite() || !Ny_iv.is_finite() || !Nt_iv.is_finite()) return false;

    const double nx = Nx_iv.mid();
    const double ny = Ny_iv.mid();
    const double nt = Nt_iv.mid();
    const double rad_sum = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(Nx_iv.radius(), Ny_iv.radius()),
        Nt_iv.radius());
    const double m_cert = rsa_iv::detail::sub_rd(M_iv.lo, rad_sum);

    const double range_hi = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(rsa_iv::detail::abs_d(nx), rsa_iv::detail::abs_d(ny)),
        rsa_iv::detail::abs_d(nt));

    // Globally strictly positive on the entire box [-1, 1]^3!
    if (m_cert > range_hi) return true;
    // Never positive anywhere on [-1, 1]^3 -> this owner cannot cover any point of the box
    if (rsa_iv::detail::add_ru(m_cert, range_hi) <= 0.0) return false;
    if (owner.count >= 4) return false;

    // Rescale by exact power of 2 (zero rounding error!) so |n_i| <= 1 for stable cofactors
    double max_n = rsa_iv::detail::abs_d(nx);
    if (rsa_iv::detail::abs_d(ny) > max_n) max_n = rsa_iv::detail::abs_d(ny);
    if (rsa_iv::detail::abs_d(nt) > max_n) max_n = rsa_iv::detail::abs_d(nt);
    if (!(max_n > 0.0)) return false;

    const Iv inv_s = rsa_iv::div(Iv(1.0), Iv(max_n));
    const Iv snx = rsa_iv::mul(Iv(nx), inv_s);
    const Iv sny = rsa_iv::mul(Iv(ny), inv_s);
    const Iv snt = rsa_iv::mul(Iv(nt), inv_s);
    const Iv sm  = rsa_iv::mul(Iv(m_cert), inv_s);

    const double fnx = snx.mid();
    const double fny = sny.mid();
    const double fnt = snt.mid();
    const double srad = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(snx.radius(), sny.radius()),
        snt.radius());
    const double fm = rsa_iv::detail::sub_rd(sm.lo, srad);
    if (!rsa_iv::detail::isfinite_d(fm)) return false;

    owner.cuts[owner.count++] = CoverPlaneIv{fnx, fny, fnt, fm};
    return true;
}

// Certified rsa_iv::Iv verification of a nonnegative Farkas combination of k <= 4 planes!
// ZERO x87 long double, ZERO ad-hoc roundoff() guesses!
VX_HD VX_INLINE bool positive_combination_iv(
    const CoverPlaneIv* const* p,
    const double* raw_weights,
    int k,
    double out_w[4]
) noexcept {
    if (k < 2 || k > 4) return false;
    const double sgn = (raw_weights[0] >= 0.0) ? 1.0 : -1.0;
    Iv M_sum(0.0), X_sum(0.0), Y_sum(0.0), T_sum(0.0);
    double max_w = 0.0;
    for (int i = 0; i < k; ++i) {
        const double wi = sgn * raw_weights[i];
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        if (wi > max_w) max_w = wi;
    }
    if (!(max_w > 0.0)) return false;

    for (int i = 0; i < k; ++i) {
        // Normalize weights to [0, 1] (only candidate weights; verification below is exact in Iv!)
        const double wi = (sgn * raw_weights[i]) / max_w;
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        out_w[i] = wi;
        const Iv iw(wi);
        M_sum = rsa_iv::add(M_sum, rsa_iv::mul(iw, Iv(p[i]->m)));
        X_sum = rsa_iv::add(X_sum, rsa_iv::mul(iw, Iv(p[i]->nx)));
        Y_sum = rsa_iv::add(Y_sum, rsa_iv::mul(iw, Iv(p[i]->ny)));
        T_sum = rsa_iv::add(T_sum, rsa_iv::mul(iw, Iv(p[i]->nt)));
    }
    const Iv rhs = rsa_iv::add(rsa_iv::add(rsa_iv::abs_iv(X_sum), rsa_iv::abs_iv(Y_sum)),
                               rsa_iv::abs_iv(T_sum));
    return M_sum.lo > rhs.hi;
}

VX_HD VX_INLINE double det3_plane(const CoverPlaneIv& a, const CoverPlaneIv& b, const CoverPlaneIv& c) noexcept {
    return a.nx * (b.ny * c.nt - b.nt * c.ny) +
           a.ny * (b.nt * c.nx - b.nx * c.nt) +
           a.nt * (b.nx * c.ny - b.ny * c.nx);
}

struct FarkasSolution {
    bool found;
    int32_t k;
    int32_t owner_idx[4];
    uint8_t cut_idx[4];
    double weight[4];
};

// Check if the newest selected plane contradicts any 1, 2, or 3 earlier planes via Farkas!
VX_HD VX_INLINE bool cover_contradiction_iv(
    const CoverPlaneIv* const* sel,
    const int32_t* sel_owner,
    const uint8_t* sel_cut,
    int depth,
    FarkasSolution* sol_out = nullptr
) noexcept {
    const CoverPlaneIv* d = sel[depth - 1];
    double w_norm[4]{0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i + 1 < depth; ++i) {
        const CoverPlaneIv* a = sel[i];
        const CoverPlaneIv* p2[2] = {a, d};
        const double an[3] = {a->nx, a->ny, a->nt};
        const double dn[3] = {d->nx, d->ny, d->nt};
        for (int h = 0; h < 3; ++h) {
            const double w[2] = {dn[h], -an[h]};
            if (positive_combination_iv(p2, w, 2, w_norm)) {
                if (sol_out) {
                    sol_out->found = true; sol_out->k = 2;
                    sol_out->owner_idx[0] = sel_owner[i]; sol_out->owner_idx[1] = sel_owner[depth - 1];
                    sol_out->cut_idx[0] = sel_cut[i]; sol_out->cut_idx[1] = sel_cut[depth - 1];
                    sol_out->weight[0] = w_norm[0]; sol_out->weight[1] = w_norm[1];
                }
                return true;
            }
        }
        // Also try equal weights (1, 1) in case normals already nearly cancel!
        {
            const double w[2] = {1.0, 1.0};
            if (positive_combination_iv(p2, w, 2, w_norm)) {
                if (sol_out) {
                    sol_out->found = true; sol_out->k = 2;
                    sol_out->owner_idx[0] = sel_owner[i]; sol_out->owner_idx[1] = sel_owner[depth - 1];
                    sol_out->cut_idx[0] = sel_cut[i]; sol_out->cut_idx[1] = sel_cut[depth - 1];
                    sol_out->weight[0] = w_norm[0]; sol_out->weight[1] = w_norm[1];
                }
                return true;
            }
        }

        for (int j = i + 1; j + 1 < depth; ++j) {
            const CoverPlaneIv* b = sel[j];
            const CoverPlaneIv* p3[3] = {a, b, d};
            const double bn[3] = {b->nx, b->ny, b->nt};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[3] = {
                    bn[u] * dn[v] - bn[v] * dn[u],
                    dn[u] * an[v] - dn[v] * an[u],
                    an[u] * bn[v] - an[v] * bn[u]
                };
                if (positive_combination_iv(p3, w, 3, w_norm)) {
                    if (sol_out) {
                        sol_out->found = true; sol_out->k = 3;
                        sol_out->owner_idx[0] = sel_owner[i];
                        sol_out->owner_idx[1] = sel_owner[j];
                        sol_out->owner_idx[2] = sel_owner[depth - 1];
                        sol_out->cut_idx[0] = sel_cut[i];
                        sol_out->cut_idx[1] = sel_cut[j];
                        sol_out->cut_idx[2] = sel_cut[depth - 1];
                        sol_out->weight[0] = w_norm[0];
                        sol_out->weight[1] = w_norm[1];
                        sol_out->weight[2] = w_norm[2];
                    }
                    return true;
                }
            }

            for (int l = j + 1; l + 1 < depth; ++l) {
                const CoverPlaneIv* c = sel[l];
                const CoverPlaneIv* p4[4] = {a, b, c, d};
                const double w[4] = {
                    det3_plane(*b, *c, *d),
                    -det3_plane(*a, *c, *d),
                    det3_plane(*a, *b, *d),
                    -det3_plane(*a, *b, *c)
                };
                if (positive_combination_iv(p4, w, 4, w_norm)) {
                    if (sol_out) {
                        sol_out->found = true; sol_out->k = 4;
                        sol_out->owner_idx[0] = sel_owner[i];
                        sol_out->owner_idx[1] = sel_owner[j];
                        sol_out->owner_idx[2] = sel_owner[l];
                        sol_out->owner_idx[3] = sel_owner[depth - 1];
                        sol_out->cut_idx[0] = sel_cut[i];
                        sol_out->cut_idx[1] = sel_cut[j];
                        sol_out->cut_idx[2] = sel_cut[l];
                        sol_out->cut_idx[3] = sel_cut[depth - 1];
                        sol_out->weight[0] = w_norm[0];
                        sol_out->weight[1] = w_norm[1];
                        sol_out->weight[2] = w_norm[2];
                        sol_out->weight[3] = w_norm[3];
                    }
                    return true;
                }
            }
        }
    }
    return false;
}

// Zero-recursion exact backtracking over n_owners in {2, 3, 4} on the device
VX_HD VX_INLINE bool all_failures_excluded_iv(
    const CoverOwnerIv* owners,
    int n_owners
) noexcept {
    if (n_owners < 2 || n_owners > 4) return false;
    for (int i = 0; i < n_owners; ++i) {
        if (owners[i].count <= 0 || owners[i].count > 4) return false;
    }
    const CoverPlaneIv* sel[4];
    int32_t sel_o[4] = {0, 1, 2, 3};
    uint8_t sel_c[4] = {0, 0, 0, 0};
    int budget = 128;

    for (int k0 = 0; k0 < owners[0].count; ++k0) {
        sel[0] = &owners[0].cuts[k0];
        sel_c[0] = static_cast<uint8_t>(k0);
        for (int k1 = 0; k1 < owners[1].count; ++k1) {
            if (--budget < 0) return false;
            sel[1] = &owners[1].cuts[k1];
            sel_c[1] = static_cast<uint8_t>(k1);
            if (cover_contradiction_iv(sel, sel_o, sel_c, 2, nullptr)) continue;
            if (n_owners == 2) return false;
            for (int k2 = 0; k2 < owners[2].count; ++k2) {
                if (--budget < 0) return false;
                sel[2] = &owners[2].cuts[k2];
                sel_c[2] = static_cast<uint8_t>(k2);
                if (cover_contradiction_iv(sel, sel_o, sel_c, 3, nullptr)) continue;
                if (n_owners == 3) return false;
                for (int k3 = 0; k3 < owners[3].count; ++k3) {
                    if (--budget < 0) return false;
                    sel[3] = &owners[3].cuts[k3];
                    sel_c[3] = static_cast<uint8_t>(k3);
                    if (!cover_contradiction_iv(sel, sel_o, sel_c, 4, nullptr)) return false;
                }
            }
        }
    }
    return true;
}

// Rotation linearization parameters for a box t_box (either HalfAngleRational or ThetaAngle):
//   R(t) u = R(tm) u + (t - tm) * omega_m * J * (R(tm) u) + e_2(t),
//   ||e_2(t)|| <= e2_coeff * ||u||,
//   ||R(t) u - R(tm) u|| <= chord_hi * ||u||.
struct RotLinIv {
    IvSinCos cs_mid;
    Iv omega_m;   // d(theta)/d(param) at midpoint: 2/(1+tm^2) for half-angle, 1.0 for theta
    Iv e2_coeff;  // quadratic Taylor remainder factor: 2*ht^2/(1+tmin^2)^(3/2) or 0.5*ht^2
    Iv chord;     // exact chord bound 2*sin(|dtheta|/2)
    double ht;
};

VX_HD VX_INLINE RotLinIv compute_rot_lin_iv(Iv t_box, int chart_sign, bool half_angle_mode, bool is_disk) noexcept {
    RotLinIv r{};
    if (is_disk) {
        r.cs_mid = IvSinCos{Iv(1.0, 1.0), Iv(0.0, 0.0)};
        r.omega_m = Iv(0.0);
        r.e2_coeff = Iv(0.0);
        r.chord = Iv(0.0);
        r.ht = 0.0;
        return r;
    }
    const double tm = t_box.mid();
    const double ht = t_box.radius();
    r.ht = ht;
    if (half_angle_mode) {
        r.cs_mid = rsa_iv::half_angle_sincos(Iv(tm), chart_sign);
        r.omega_m = rsa_iv::div(Iv(2.0), rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tm))));
        const double tmin = t_box.mig();
        const Iv base = rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tmin)));
        const Iv den = rsa_iv::mul(base, rsa_iv::sqrt_iv(base)); // (1 + tmin^2)^(3/2)
        const Iv ht2 = rsa_iv::sqr(Iv(ht));
        r.e2_coeff = rsa_iv::div(rsa_iv::mul(Iv(2.0), ht2), den);
        r.chord = half_angle_rot_chord_iv(t_box);
    } else {
        r.cs_mid = iv_trig::sincos_point_iv(tm);
        r.omega_m = Iv(1.0);
        r.e2_coeff = rsa_iv::mul(Iv(0.5), rsa_iv::sqr(Iv(ht)));
        r.chord = Iv(0.0, rsa_iv::detail::min_nan(2.0, ht));
    }
    return r;
}

// Certified rsa_iv::Iv Material Ball Owner (for Disk/Capsule/rounded pairs, and Disk-Hull arcs!)
// Device code avoids x87 long double.
VX_HD VX_NOINLINE bool build_material_ball_owner_iv(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    const DyadicBoxIv& box,
    const RotLinIv& rlin,
    const DevicePose& p_placed,
    int8_t sx, int8_t sy, double L,
    bool half_angle_mode,
    CoverOwnerIv& owner
) noexcept {
    owner.count = 0;
    owner.pa = pa;
    owner.pb = pb;
    owner.sx = sx;
    owner.sy = sy;
    owner.owner_mode = 0u;

    const IvSinCos cs_b = sh.is_centered_disk
        ? IvSinCos{Iv(1.0), Iv(0.0)}
        : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p_placed.t), p_placed.chart_sign)
                           : iv_trig::sincos_point_iv(p_placed.t));

    // Extract local cores (at most 2 endpoints for Capsule, 1 for Disk/Arc) and radii
    double ax0 = 0.0, ay0 = 0.0, ax1 = 0.0, ay1 = 0.0, ra = 0.0;
    double bx0 = 0.0, by0 = 0.0, bx1 = 0.0, by1 = 0.0, rb = 0.0;
    bool a_seg = false, b_seg = false;

    if (sh.mode == ShapeMode::ArcSpline) {
        if (pa == 0xFFFFu || pb == 0xFFFFu) {
            ra = sh.is_centered_disk ? sh.arc_rad[0] : sh.r_in;
            rb = ra;
        } else if (sh.is_disk_hull && pa < static_cast<uint16_t>(sh.n_arcs) && pb < static_cast<uint16_t>(sh.n_arcs)) {
            ax0 = sh.arc_cx[pa]; ay0 = sh.arc_cy[pa]; ra = sh.arc_rad[pa];
            bx0 = sh.arc_cx[pb]; by0 = sh.arc_cy[pb]; rb = sh.arc_rad[pb];
        } else {
            return false;
        }
    } else {
        const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
        const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
        ra = sh.prim_r[pa];
        rb = sh.prim_r[pb];
        if (ra + rb <= 0.0) return false;
        if (ka == PrimKind::Disk) {
            ax0 = sh.prim_x0[pa]; ay0 = sh.prim_y0[pa];
        } else if (ka == PrimKind::Capsule) {
            ax0 = sh.prim_x0[pa]; ay0 = sh.prim_y0[pa];
            ax1 = sh.prim_x1[pa]; ay1 = sh.prim_y1[pa];
            a_seg = true;
        } else {
            return false;
        }
        if (kb == PrimKind::Disk) {
            bx0 = sh.prim_x0[pb]; by0 = sh.prim_y0[pb];
        } else if (kb == PrimKind::Capsule) {
            bx0 = sh.prim_x0[pb]; by0 = sh.prim_y0[pb];
            bx1 = sh.prim_x1[pb]; by1 = sh.prim_y1[pb];
            b_seg = true;
        } else {
            return false;
        }
    }

    const Iv R = rsa_iv::add(Iv(ra), Iv(rb));
    if (R.lo <= 0.0) return false;

    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv shift_x = rsa_iv::add(rsa_iv::sub(Iv(p_placed.x), Iv(xm)),
                                   rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
    const Iv shift_y = rsa_iv::add(rsa_iv::sub(Iv(p_placed.y), Iv(ym)),
                                   rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));

    // Choose witness convex parameters (lam_a, lam_b) in [0, 1] at midpoint (never trusted — only proposes points in cores!)
    double lam_a = 0.0, lam_b = 0.0;
    if (a_seg || b_seg) {
        const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
        const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
        const double sxm = shift_x.mid(), sym = shift_y.mid();
        const Vec2 A0 = v2_rot({ax0, ay0}, cm1, sm1);
        const Vec2 A1 = a_seg ? v2_rot({ax1, ay1}, cm1, sm1) : A0;
        const Vec2 B0 = v2_add(v2_rot({bx0, by0}, cm2, sm2), {sxm, sym});
        const Vec2 B1 = b_seg ? v2_add(v2_rot({bx1, by1}, cm2, sm2), {sxm, sym}) : B0;
        double best_d2 = 1e300;
        auto try_uv = [&](double u, double v) noexcept {
            if (u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
            const double px = A0.x + u * (A1.x - A0.x);
            const double py = A0.y + u * (A1.y - A0.y);
            const double qx = B0.x + v * (B1.x - B0.x);
            const double qy = B0.y + v * (B1.y - B0.y);
            const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
            if (d2 < best_d2) { best_d2 = d2; lam_a = u; lam_b = v; }
        };
        const Vec2 ea = v2_sub(A1, A0), eb = v2_sub(B1, B0);
        const double eaa = v2_norm2(ea), ebb = v2_norm2(eb);
        if (a_seg && b_seg) {
            const double det = v2_cross(ea, eb);
            if (rsa_iv::detail::abs_d(det) > 1e-30) {
                const Vec2 w = v2_sub(B0, A0);
                const double u = v2_cross(w, eb) / det;
                const double v = v2_cross(w, ea) / det;
                if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) try_uv(u, v);
            }
        }
        if (b_seg && ebb > 0.0) {
            try_uv(0.0, v2_dot(v2_sub(A0, B0), eb) / ebb);
            if (a_seg) try_uv(1.0, v2_dot(v2_sub(A1, B0), eb) / ebb);
        } else {
            try_uv(0.0, 0.0);
            if (a_seg) try_uv(1.0, 0.0);
        }
        if (a_seg && eaa > 0.0) {
            try_uv(v2_dot(v2_sub(B0, A0), ea) / eaa, 0.0);
            if (b_seg) try_uv(v2_dot(v2_sub(B1, A0), ea) / eaa, 1.0);
        }
    }

    // Certified Iv enclosures of the two local material points U_a in C_a, U_b in C_b
    const IvVec2 Ua = a_seg ? iv_seg_point(IvVec2{Iv(ax0), Iv(ay0)}, IvVec2{Iv(ax1), Iv(ay1)}, lam_a)
                            : IvVec2{Iv(ax0), Iv(ay0)};
    const IvVec2 Ub = b_seg ? iv_seg_point(IvVec2{Iv(bx0), Iv(by0)}, IvVec2{Iv(bx1), Iv(by1)}, lam_b)
                            : IvVec2{Iv(bx0), Iv(by0)};

    const IvVec2 pa_rot = rsa_iv::rotate_point_iv(Ua.x, Ua.y, rlin.cs_mid.c, rlin.cs_mid.s);
    const IvVec2 pb_rot = rsa_iv::rotate_point_iv(Ub.x, Ub.y, cs_b.c, cs_b.s);
    const IvVec2 d0{rsa_iv::sub(rsa_iv::add(shift_x, pb_rot.x), pa_rot.x),
                    rsa_iv::sub(rsa_iv::add(shift_y, pb_rot.y), pa_rot.y)};

    // Velocity v_t = omega_m * (-pa_rot.y, +pa_rot.x)
    const IvVec2 vt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(pa_rot.y)),
                    rsa_iv::mul(rlin.omega_m, pa_rot.x)};
    const Iv lever = rsa_iv::hypot_iv(Ua.x, Ua.y);
    const Iv E2 = rsa_iv::mul(rlin.e2_coeff, lever);
    const Iv R_eff = rsa_iv::sub(R, E2);
    if (R_eff.lo <= 0.0) return false;

    const Iv step_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
    const Iv step_t = rsa_iv::mul(Iv(rlin.ht), rsa_iv::mul(rlin.omega_m, lever));
    const Iv L_max = rsa_iv::add(step_xy, step_t);

    const Iv d0_sq = rsa_iv::add(rsa_iv::sqr(d0.x), rsa_iv::sqr(d0.y));
    const Iv M_iv = rsa_iv::sub(rsa_iv::sub(rsa_iv::sqr(Iv(R_eff.lo)), d0_sq), rsa_iv::sqr(L_max));
    const Iv Nx_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.x, Iv(hx)));
    const Iv Ny_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.y, Iv(hy)));
    const Iv d0_dot_vt = rsa_iv::add(rsa_iv::mul(d0.x, vt.x), rsa_iv::mul(d0.y, vt.y));
    const Iv Nt_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0_dot_vt, Iv(rlin.ht)));

    return add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv);
}

// Certified rsa_iv::Iv Polygon-Polygon Owner (for Mode B Poly-Poly, r >= 0; works with r==0 exact!)
VX_HD VX_NOINLINE bool build_polygon_owner_iv(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    const DyadicBoxIv& box,
    const RotLinIv& rlin,
    const DevicePose& p_placed,
    int8_t sx, int8_t sy, double L,
    bool half_angle_mode,
    CoverOwnerIv& owner
) noexcept {
    owner.count = 0;
    owner.pa = pa;
    owner.pb = pb;
    owner.sx = sx;
    owner.sy = sy;
    owner.owner_mode = 1u;

    if (sh.mode != ShapeMode::PrimitiveUnion) return false;
    if (static_cast<PrimKind>(sh.prim_kind[pa]) != PrimKind::Poly ||
        static_cast<PrimKind>(sh.prim_kind[pb]) != PrimKind::Poly) {
        return false;
    }
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const int oa = static_cast<int>(sh.prim_voff[pa]);
    const int ob = static_cast<int>(sh.prim_voff[pb]);
    const double rsum = sh.prim_r[pa] + sh.prim_r[pb];
    // For unrounded convex polygons (rsum == 0), exact unnormalized edge normals have ZERO rounding error!
    // For rounded polygons (rsum > 0), also valid as inner polygon core (still 100% sound lower bound!).
    (void)rsum;

    const IvSinCos cs_b = half_angle_mode
        ? rsa_iv::half_angle_sincos(Iv(p_placed.t), p_placed.chart_sign)
        : iv_trig::sincos_point_iv(p_placed.t);

    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv shift_x = rsa_iv::add(rsa_iv::sub(Iv(p_placed.x), Iv(xm)),
                                   rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
    const Iv shift_y = rsa_iv::add(rsa_iv::sub(Iv(p_placed.y), Iv(ym)),
                                   rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));

    const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
    const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
    const Iv hxy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));

    // Helper: pick best support vertex index of A or B at midpoint (only chooses a valid vertex!)
    auto pick_va_idx = [&](double ux, double uy) noexcept -> int {
        double best = -1e300; int bi = 0;
        for (int i = 0; i < nva; ++i) {
            const Vec2 rv = v2_rot({sh.poly_vx[oa + i], sh.poly_vy[oa + i]}, cm1, sm1);
            const double val = rv.x * ux + rv.y * uy;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto pick_vb_idx = [&](double ux, double uy) noexcept -> int {
        double best = -1e300; int bi = 0;
        for (int i = 0; i < nvb; ++i) {
            const Vec2 rv = v2_rot({sh.poly_vx[ob + i], sh.poly_vy[ob + i]}, cm2, sm2);
            const double val = rv.x * ux + rv.y * uy;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };

    // 1. Rotating edge normals of A: u_local = -(dy, -dx) = (-dy, +dx) = inward normal of A
    for (int i = 0; i < nva; ++i) {
        const int i2 = (i + 1 == nva) ? 0 : (i + 1);
        const Iv vx0(sh.poly_vx[oa + i]), vy0(sh.poly_vy[oa + i]);
        const Iv vx1(sh.poly_vx[oa + i2]), vy1(sh.poly_vy[oa + i2]);
        // Exact unnormalized inward normal of A in local frame: n_in = (-(vy1 - vy0), +(vx1 - vx0))
        const Iv nloc_x = rsa_iv::sub(vy0, vy1);
        const Iv nloc_y = rsa_iv::sub(vx1, vx0);
        const Iv n_norm = rsa_iv::hypot_iv(nloc_x, nloc_y);
        if (n_norm.lo <= 0.0) return false;

        // Rotate into world frame at midpoint: u_mid = R(tm) n_in
        const IvVec2 u_mid = rsa_iv::rotate_point_iv(nloc_x, nloc_y, rlin.cs_mid.c, rlin.cs_mid.s);
        // Constant term: u(t) . (-R(t) v_a[i]) = -n_in . v_a[i]
        const Iv const_a = rsa_iv::neg(rsa_iv::add(rsa_iv::mul(nloc_x, vx0), rsa_iv::mul(nloc_y, vy0)));

        // Pick support vertex of B along u_mid
        const int kb = pick_vb_idx(u_mid.x.mid(), u_mid.y.mid());
        const IvVec2 vb_rot = rsa_iv::rotate_point_iv(Iv(sh.poly_vx[ob + kb]), Iv(sh.poly_vy[ob + kb]), cs_b.c, cs_b.s);
        const IvVec2 W{rsa_iv::add(shift_x, vb_rot.x), rsa_iv::add(shift_y, vb_rot.y)};

        // Linearization: u(t) . (W - (hx zx, hy zy)) + const_a
        //   u'(tm) = omega_m * (-u_mid.y, u_mid.x)
        const IvVec2 u_dt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(u_mid.y)),
                          rsa_iv::mul(rlin.omega_m, u_mid.x)};
        const Iv W_norm = rsa_iv::hypot_iv(W.x, W.y);
        const Iv rem_rot = rsa_iv::mul(rsa_iv::mul(rlin.e2_coeff, n_norm), W_norm);
        const Iv rem_cross = rsa_iv::mul(rsa_iv::mul(rlin.chord, n_norm), hxy);
        const Iv M0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(u_mid.x, W.x), rsa_iv::mul(u_mid.y, W.y)), const_a);
        const Iv M_iv = rsa_iv::sub(rsa_iv::sub(M0, rem_rot), rem_cross);
        const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(u_mid.x), Iv(hx));
        const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(u_mid.y), Iv(hy));
        const Iv Nt_iv = rsa_iv::mul(Iv(rlin.ht), rsa_iv::add(rsa_iv::mul(u_dt.x, W.x), rsa_iv::mul(u_dt.y, W.y)));

        if (!add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
    }

    // 2. Fixed outward edge normals of B: m_world = R(tb) (dy, -dx)
    for (int j = 0; j < nvb; ++j) {
        const int j2 = (j + 1 == nvb) ? 0 : (j + 1);
        const Iv vx0(sh.poly_vx[ob + j]), vy0(sh.poly_vy[ob + j]);
        const Iv vx1(sh.poly_vx[ob + j2]), vy1(sh.poly_vy[ob + j2]);
        const Iv mloc_x = rsa_iv::sub(vy1, vy0);
        const Iv mloc_y = rsa_iv::sub(vx0, vx1);
        const Iv m_norm = rsa_iv::hypot_iv(mloc_x, mloc_y);
        if (m_norm.lo <= 0.0) return false;

        const IvVec2 m_w = rsa_iv::rotate_point_iv(mloc_x, mloc_y, cs_b.c, cs_b.s);
        const IvVec2 vb_rot = rsa_iv::rotate_point_iv(vx0, vy0, cs_b.c, cs_b.s);

        // Pick support vertex of A maximizing (-m_w) . R(tm) v_a[k]
        const int ka = pick_va_idx(-m_w.x.mid(), -m_w.y.mid());
        const Iv lva_x(sh.poly_vx[oa + ka]), lva_y(sh.poly_vy[oa + ka]);
        const IvVec2 va_rot = rsa_iv::rotate_point_iv(lva_x, lva_y, rlin.cs_mid.c, rlin.cs_mid.s);
        const IvVec2 va_dt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(va_rot.y)),
                           rsa_iv::mul(rlin.omega_m, va_rot.x)};
        const Iv lever = rsa_iv::hypot_iv(lva_x, lva_y);

        const IvVec2 diff{rsa_iv::sub(rsa_iv::add(shift_x, vb_rot.x), va_rot.x),
                          rsa_iv::sub(rsa_iv::add(shift_y, vb_rot.y), va_rot.y)};
        const Iv rem_rot = rsa_iv::mul(m_norm, rsa_iv::mul(rlin.e2_coeff, lever));
        const Iv M0 = rsa_iv::add(rsa_iv::mul(m_w.x, diff.x), rsa_iv::mul(m_w.y, diff.y));
        const Iv M_iv = rsa_iv::sub(M0, rem_rot);
        const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(m_w.x), Iv(hx));
        const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(m_w.y), Iv(hy));
        const Iv Nt_iv = rsa_iv::mul(Iv(rlin.ht), rsa_iv::neg(rsa_iv::add(rsa_iv::mul(m_w.x, va_dt.x),
                                                                          rsa_iv::mul(m_w.y, va_dt.y))));

        if (!add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
    }
    return true;
}

// ============================================================================
// 4. Device-Safe Single-Voxel Tier A & Tier B Elimination Functions (VX_HD)
//    Shared by the GPU and host.
// ============================================================================

VX_HD VX_INLINE DyadicBoxIv voxel_to_box_iv(
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    double L, double theta_period,
    bool half_angle_mode, bool is_disk
) noexcept {
    if (half_angle_mode) {
        return dyadic_box_half_angle_iv(v.ix, v.iy, v.it, lx, ly, lt, L, is_disk);
    }
    const double sx = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double sy = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const Iv xb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(v.ix), sx)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(v.ix + 1u), sx)));
    const Iv yb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(v.iy), sy)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(v.iy + 1u), sy)));
    if (is_disk) return DyadicBoxIv{xb, yb, Iv(0.0, 0.0), +1};
    const double st = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
    const Iv tb(rsa_iv::detail::mul_rd(theta_period, rsa_iv::detail::mul_rd(static_cast<double>(v.it), st)),
                rsa_iv::detail::mul_ru(theta_period, rsa_iv::detail::mul_ru(static_cast<double>(v.it + 1u), st)));
    return DyadicBoxIv{xb, yb, tb, +1};
}

// Tier A: Certified Single-Owner Voxel Elimination (returns true + fills CertLeaf witness!)
VX_HD VX_INLINE bool tier_a_single_owner_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    int32_t min_pid,
    CertLeaf& out_leaf
) noexcept {
    const DyadicBoxIv box = voxel_to_box_iv(v, lx, ly, lt, grid.L, sh.theta_period, half_angle_mode, sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv h_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
    const Iv chord = sh.is_centered_disk
        ? Iv(0.0)
        : (half_angle_mode ? half_angle_rot_chord_iv(box.t) : Iv(0.0, rsa_iv::detail::min_nan(2.0, box.t.radius())));
    const IvSinCos cs1 = sh.is_centered_disk
        ? IvSinCos{Iv(1.0), Iv(0.0)}
        : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(tm), box.chart_sign)
                           : iv_trig::sincos_point_iv(tm));

    const double outer_fast = 2.0 * sh.r_max + 1e-3;
    const double outer_fast2 = outer_fast * outer_fast;

    auto test_particle_img = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double rdx = grid.shifted_delta(p.x, xm, sx);
        const double rdy = grid.shifted_delta(p.y, ym, sy);
        if (rdx * rdx + rdy * rdy >= outer_fast2) return false;
        const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xm)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
        const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ym)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
        const IvSinCos cs2 = sh.is_centered_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign)
                               : iv_trig::sincos_point_iv(p.t));
        uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
        if (shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, h_xy, chord, &pa, &pb) == TriBool::CertainTrue) {
            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::SingleOwner);
            out_leaf.k = 1u;
            out_leaf.sub_kind = 0u;
            out_leaf.pid[0] = static_cast<uint32_t>(pid);
            out_leaf.sx[0] = sx;
            out_leaf.sy[0] = sy;
            out_leaf.pa[0] = pa;
            out_leaf.pb[0] = pb;
            return true;
        }
        return false;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_particle_img(pid, sx, sy)) return true;
            }
            return false;
        }
        const int32_t cix = grid.cell_coord(xm);
        const int32_t ciy = grid.cell_coord(ym);
        for (int32_t dyc = -rad_cells; dyc <= rad_cells; ++dyc) {
            int32_t ny = (ciy + dyc) % grid.nc;
            if (ny < 0) ny += grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -rad_cells; dxc <= rad_cells; ++dxc) {
                int32_t nx = (cix + dxc) % grid.nc;
                if (nx < 0) nx += grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    if (pid < min_pid) continue;
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_particle_img(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    // Small-box multi-image scan
    for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_particle_img(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

// Fast Guarded FP64 Single-Owner Voxel Elimination (ONLY used in non-strict voxel_eliminated_fp64 mode!)
// NEVER called when --strict-cert is enabled (which uses pure outward-rounded rsa_iv::Iv).
VX_HD VX_INLINE bool tier_a_single_owner_kill_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    int32_t min_pid
) noexcept {
    const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hx = 0.5 * dx_step;
    const double hy = 0.5 * dy_step;
    const double h_xy = vx_sqrt(hx * hx + hy * hy);

    double tm = 0.0, cm1 = 1.0, sm1 = 0.0, chord = 0.0;
    if (!sh.is_centered_disk) {
        const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
        tm = (static_cast<double>(v.it) + 0.5) * dt_step;
        chord = (0.5 * dt_step < 2.0) ? (0.5 * dt_step) : 2.0;
#if defined(__CUDA_ARCH__)
        dd_math::dd_sincos(tm, cm1, sm1);
#else
        cm1 = std::cos(tm);
        sm1 = std::sin(tm);
#endif
    }

    const double safety = sh.geom_guard + 2.0 * sh.arc_junction_eps + 1e-11;
    const double outer = 2.0 * sh.r_max + 1e-6;
    const double outer2 = outer * outer;
    const double in_eff = 2.0 * sh.r_in - h_xy - safety;
    const double in_eff2 = (in_eff > 0.0) ? (in_eff * in_eff) : -1.0;

    auto test_img = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double dx = grid.shifted_delta(p.x, xm, sx);
        const double dy = grid.shifted_delta(p.y, ym, sy);
        const double d2 = dx * dx + dy * dy;
        if (d2 >= outer2) return false;
        if (in_eff2 > 0.0 && d2 < in_eff2) return true;

        if (sh.mode == ShapeMode::ArcSpline) {
            if (sh.is_centered_disk) return false; // exact inscribed check already tested 2*r - h_xy
            const double delta = h_xy + sh.r_max * chord + safety;
            return arc_spline_min_support_sum_fp64(sh, dx, dy, tm, cm1, sm1, p.t, p.ct, p.st, delta) > delta;
        }

        const Vec2 shift{dx, dy};
        if (sh.use_clusters) {
            const int G = sh.n_clusters;
            for (int gA = 0; gA < G; ++gA) {
                const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                const int a0 = sh.cl_start[gA];
                const int a1 = a0 + sh.cl_count[gA];
                double min_rc = sh.prim_rcore[a0];
                for (int a = a0 + 1; a < a1; ++a) if (sh.prim_rcore[a] < min_rc) min_rc = sh.prim_rcore[a];
                const double rA_eff = sh.cl_R[gA] - (h_xy + min_rc * chord);
                for (int gB = 0; gB < G; ++gB) {
                    const double cR = rA_eff + sh.cl_R[gB];
                    if (cR <= 0.0) continue;
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, p.ct, p.st);
                    const double cdx = (cB.x + dx) - cA.x;
                    const double cdy = (cB.y + dy) - cA.y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const int b0 = sh.cl_start[gB];
                    const int b1 = b0 + sh.cl_count[gB];
                    for (int a = a0; a < a1; ++a) {
                        const double da = h_xy + sh.prim_rcore[a] * chord + safety;
                        for (int b = b0; b < b1; ++b) {
                            if (poly_prim_pd_gt_tri(sh, a, b, cm1, sm1, p.ct, p.st, shift, da) == TriBool::CertainTrue) {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }
        for (int a = 0; a < sh.n_prims; ++a) {
            const double da = h_xy + sh.prim_rcore[a] * chord + safety;
            for (int b = 0; b < sh.n_prims; ++b) {
                if (poly_prim_pd_gt_tri(sh, a, b, cm1, sm1, p.ct, p.st, shift, da) == TriBool::CertainTrue) {
                    return true;
                }
            }
        }
        return false;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_img(pid, sx, sy)) return true;
            }
            return false;
        }
        const int32_t cix = grid.cell_coord(xm);
        const int32_t ciy = grid.cell_coord(ym);
        for (int32_t dyc = -rad_cells; dyc <= rad_cells; ++dyc) {
            int32_t ny = (ciy + dyc) % grid.nc;
            if (ny < 0) ny += grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -rad_cells; dxc <= rad_cells; ++dxc) {
                int32_t nx = (cix + dxc) % grid.nc;
                if (nx < 0) nx += grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    if (pid < min_pid) continue;
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_img(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_img(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

// Tier B-1: Certified 4-Corner Convex-Translation Owner (VX_HD, strict rsa_iv::Iv!)
VX_HD VX_NOINLINE bool tier_b_four_corner_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    CertLeaf& out_leaf
) noexcept {
    const DyadicBoxIv box = voxel_to_box_iv(v, lx, ly, lt, grid.L, sh.theta_period, half_angle_mode, sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv h_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
    const Iv chord = sh.is_centered_disk
        ? Iv(0.0)
        : (half_angle_mode ? half_angle_rot_chord_iv(box.t) : Iv(0.0, rsa_iv::detail::min_nan(2.0, box.t.radius())));
    const IvSinCos cs1 = sh.is_centered_disk
        ? IvSinCos{Iv(1.0), Iv(0.0)}
        : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(tm), box.chart_sign)
                           : iv_trig::sincos_point_iv(tm));
    const double xs[2] = {box.x.lo, box.x.hi};
    const double ys[2] = {box.y.lo, box.y.hi};

    auto test_pair_4corners = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double cx = grid.shifted_delta(p.x, xm, sx);
        const double cy = grid.shifted_delta(p.y, ym, sy);
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        if (cx * cx + cy * cy >= reach * reach) return false;

        const IvSinCos cs2 = sh.is_centered_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign)
                               : iv_trig::sincos_point_iv(p.t));

        if (sh.mode == ShapeMode::ArcSpline) {
            const Iv delta = rsa_iv::mul(Iv(sh.r_max), chord);
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xs[a])), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
                    const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ys[b])), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
                    if (arc_spline_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, delta) != TriBool::CertainTrue) {
                        return false;
                    }
                }
            }
            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::FourCornerConvex);
            out_leaf.k = 1u; out_leaf.sub_kind = 0u;
            out_leaf.pid[0] = static_cast<uint32_t>(pid);
            out_leaf.sx[0] = sx; out_leaf.sy[0] = sy;
            out_leaf.pa[0] = 0xFFFFu; out_leaf.pb[0] = 0xFFFFu;
            return true;
        }

        // Mode B: Fixed primitive pair (pa, pb) must cover all 4 spatial corners!
        const int G = sh.use_clusters ? sh.n_clusters : 1;
        for (int gA = 0; gA < G; ++gA) {
            const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
            const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
            for (int gB = 0; gB < G; ++gB) {
                if (sh.use_clusters) {
                    const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cs1.c.mid(), cs1.s.mid());
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, cs2.c.mid(), cs2.s.mid());
                    const double cdx = (cB.x + cx) - cA.x;
                    const double cdy = (cB.y + cy) - cA.y;
                    const double cR = sh.cl_R[gA] + sh.cl_R[gB] + h_xy.hi + 1e-6;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                }
                const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                for (int pa = a0; pa < a1; ++pa) {
                    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cs1.c.mid(), cs1.s.mid());
                    const Iv delta_a = rsa_iv::mul(Iv(sh.prim_rcore[pa]), chord);
                    for (int pb = b0; pb < b1; ++pb) {
                        // Cheap broad-phase primitive filter before 4-corner Iv check!
                        const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, cs2.c.mid(), cs2.s.mid());
                        const double pdx = (bcb.x + cx) - bca.x;
                        const double pdy = (bcb.y + cy) - bca.y;
                        const double p_outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta_a.lo + h_xy.hi + 1e-6;
                        if (p_outer <= 0.0 || pdx * pdx + pdy * pdy >= p_outer * p_outer) continue;
                        bool all4 = true;
                        for (int a = 0; a < 2 && all4; ++a) {
                            for (int b = 0; b < 2 && all4; ++b) {
                                const IvVec2 shf{
                                    rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xs[a])), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L))),
                                    rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ys[b])), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)))
                                };
                                if (poly_prim_pd_gt_iv(sh, pa, pb, cs1.c, cs1.s, cs2.c, cs2.s, shf, delta_a) != TriBool::CertainTrue) {
                                    all4 = false;
                                }
                            }
                        }
                        if (all4) {
                            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::FourCornerConvex);
                            out_leaf.k = 1u; out_leaf.sub_kind = 0u;
                            out_leaf.pid[0] = static_cast<uint32_t>(pid);
                            out_leaf.sx[0] = sx; out_leaf.sy[0] = sy;
                            out_leaf.pa[0] = static_cast<uint16_t>(pa);
                            out_leaf.pb[0] = static_cast<uint16_t>(pb);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_pair_4corners(pid, sx, sy)) return true;
            }
            return false;
        }
        const int32_t cix = grid.cell_coord(xm);
        const int32_t ciy = grid.cell_coord(ym);
        for (int32_t dyc = -rad_cells; dyc <= rad_cells; ++dyc) {
            int32_t ny = (ciy + dyc) % grid.nc;
            if (ny < 0) ny += grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -rad_cells; dxc <= rad_cells; ++dxc) {
                int32_t nx = (cix + dxc) % grid.nc;
                if (nx < 0) nx += grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_pair_4corners(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_pair_4corners(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

// Tier B-2: Certified Multi-Body Affine Farkas Voxel Elimination (VX_HD, strict rsa_iv::Iv!)
// Eliminates multi-particle contact pockets (2/3/4 neighbors) WITHOUT subdividing to 10^-12!
VX_HD VX_NOINLINE bool tier_b_farkas_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    CertLeaf& out_leaf
) noexcept {
    const DyadicBoxIv box = voxel_to_box_iv(v, lx, ly, lt, grid.L, sh.theta_period, half_angle_mode, sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const RotLinIv rlin = compute_rot_lin_iv(box.t, box.chart_sign, half_angle_mode, sh.is_centered_disk != 0);
    const double sweep = hx + hy + rlin.chord.hi * sh.r_core_max + 1e-6;

    CoverOwnerIv owners[6];
    int n_owners = 0;
    int attempts = 0;

    auto collect_particle = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> int {
        // Returns +1 if single owner covered the whole box (count==0!), 0 otherwise
        const DevicePose& b = grid.placed[pid];
        const double dx = grid.shifted_delta(b.x, xm, sx);
        const double dy = grid.shifted_delta(b.y, ym, sy);
        const double reach_global = 2.0 * sh.r_max + sweep;
        if (dx * dx + dy * dy >= reach_global * reach_global) return 0;

        if (sh.mode == ShapeMode::ArcSpline) {
            auto emit_arc_farkas_single = [&](const CoverOwnerIv& ow) noexcept {
                out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                out_leaf.k = 1u; out_leaf.sub_kind = 1u;
                out_leaf.pid[0] = ow.pid; out_leaf.sx[0] = ow.sx; out_leaf.sy[0] = ow.sy;
                out_leaf.pa[0] = ow.pa; out_leaf.pb[0] = ow.pb;
                out_leaf.owner_mode[0] = ow.owner_mode;
                out_leaf.cut_idx[0] = 0u;
                out_leaf.weight[0] = 1.0;
            };
            if (sh.is_centered_disk) {
                CoverOwnerIv ow{};
                ow.pid = static_cast<uint32_t>(pid);
                if (build_material_ball_owner_iv(sh, 0xFFFFu, 0xFFFFu, box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                    if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                    if (n_owners < 6) owners[n_owners++] = ow;
                }
                return 0;
            }
            if (sh.is_disk_hull) {
                // Check unique distinct disks (arc centers with rad > 0)
                for (int ia = 0; ia < sh.n_arcs && n_owners < 6 && attempts < 96; ++ia) {
                    if (sh.arc_rad[ia] <= 0.0) continue;
                    if (ia > 0 && sh.arc_cx[ia] == sh.arc_cx[ia - 1] && sh.arc_cy[ia] == sh.arc_cy[ia - 1] && sh.arc_rad[ia] == sh.arc_rad[ia - 1]) continue;
                    for (int ib = 0; ib < sh.n_arcs && n_owners < 6 && attempts < 96; ++ib) {
                        if (sh.arc_rad[ib] <= 0.0) continue;
                        if (ib > 0 && sh.arc_cx[ib] == sh.arc_cx[ib - 1] && sh.arc_cy[ib] == sh.arc_cy[ib - 1] && sh.arc_rad[ib] == sh.arc_rad[ib - 1]) continue;
                        ++attempts;
                        CoverOwnerIv ow{};
                        ow.pid = static_cast<uint32_t>(pid);
                        if (build_material_ball_owner_iv(sh, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib),
                                                         box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                            if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                            owners[n_owners++] = ow;
                        }
                    }
                }
            } else if (sh.r_in > 0.0) {
                // Inscribed disk fallback owner for general smooth ArcSpline
                CoverOwnerIv ow{};
                ow.pid = static_cast<uint32_t>(pid);
                if (build_material_ball_owner_iv(sh, 0xFFFFu, 0xFFFFu, box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                    if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                    if (n_owners < 6) owners[n_owners++] = ow;
                }
            }
            return 0;
        }

        // Mode B: PrimitiveUnion
        const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
        const double cm2 = b.ct, sm2 = b.st;
        const int G = sh.use_clusters ? sh.n_clusters : 1;
        for (int gA = 0; gA < G && n_owners < 6 && attempts < 128; ++gA) {
            const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
            const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
            for (int gB = 0; gB < G && n_owners < 6 && attempts < 128; ++gB) {
                if (sh.use_clusters) {
                    const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, cm2, sm2);
                    const double cdx = (cB.x + dx) - cA.x;
                    const double cdy = (cB.y + dy) - cA.y;
                    const double cR = sh.cl_R[gA] + sh.cl_R[gB] + sweep;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                }
                const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                for (int pa = a0; pa < a1 && n_owners < 6 && attempts < 128; ++pa) {
                    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cm1, sm1);
                    for (int pb = b0; pb < b1 && n_owners < 6 && attempts < 128; ++pb) {
                        const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, cm2, sm2);
                        const double pdx = (bcb.x + dx) - bca.x;
                        const double pdy = (bcb.y + dy) - bca.y;
                        const double pR = sh.prim_br[pa] + sh.prim_br[pb] + sweep;
                        if (pdx * pdx + pdy * pdy >= pR * pR) continue;
                        ++attempts;
                        CoverOwnerIv ow{};
                        ow.pid = static_cast<uint32_t>(pid);
                        const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
                        const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
                        bool ok = false;
                        if (ka == PrimKind::Poly && kb == PrimKind::Poly) {
                            ok = build_polygon_owner_iv(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                        box, rlin, b, sx, sy, grid.L, half_angle_mode, ow);
                        } else if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
                            ok = build_material_ball_owner_iv(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                              box, rlin, b, sx, sy, grid.L, half_angle_mode, ow);
                        }
                        if (!ok) continue;
                        if (ow.count == 0) {
                            // Single owner proved globally positive on the whole box via Farkas cuts!
                            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                            out_leaf.k = 1u;
                            out_leaf.sub_kind = 1u; // verified by single owner's certified cuts!
                            out_leaf.pid[0] = ow.pid; out_leaf.sx[0] = ow.sx; out_leaf.sy[0] = ow.sy;
                            out_leaf.pa[0] = ow.pa; out_leaf.pb[0] = ow.pb;
                            out_leaf.owner_mode[0] = ow.owner_mode;
                            out_leaf.cut_idx[0] = 0u;
                            out_leaf.weight[0] = 1.0;
                            return +1;
                        }
                        owners[n_owners++] = ow;
                    }
                }
            }
        }
        return 0;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + sweep;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = 0; pid < grid.n_placed && n_owners < 6 && attempts < 128; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (collect_particle(pid, sx, sy) > 0) return true;
            }
        } else {
            const int32_t cix = grid.cell_coord(xm);
            const int32_t ciy = grid.cell_coord(ym);
            for (int32_t dyc = -rad_cells; dyc <= rad_cells && n_owners < 6 && attempts < 128; ++dyc) {
                int32_t ny = (ciy + dyc) % grid.nc;
                if (ny < 0) ny += grid.nc;
                const int32_t row = ny * grid.nc;
                for (int32_t dxc = -rad_cells; dxc <= rad_cells && n_owners < 6 && attempts < 128; ++dxc) {
                    int32_t nx = (cix + dxc) % grid.nc;
                    if (nx < 0) nx += grid.nc;
                    const int32_t cidx = row + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1] && n_owners < 6 && attempts < 128; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                        const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                        if (collect_particle(pid, sx, sy) > 0) return true;
                    }
                }
            }
        }
    } else {
        for (int32_t pid = 0; pid < grid.n_placed && n_owners < 6 && attempts < 128; ++pid) {
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim && n_owners < 6; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim && n_owners < 6; ++sy) {
                    if (collect_particle(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy)) > 0) return true;
                }
            }
        }
    }

    if (n_owners < 2) return false;

    // 1. Fast path: try single-cut owners (count == 1) directly for O(1) weighted Farkas certificate!
    {
        const CoverPlaneIv* sel[6];
        int32_t sel_o[6];
        uint8_t sel_c[6];
        int m_single = 0;
        for (int i = 0; i < n_owners; ++i) {
            if (owners[i].count == 1) {
                sel[m_single] = &owners[i].cuts[0];
                sel_o[m_single] = i;
                sel_c[m_single] = 0u;
                ++m_single;
                if (m_single >= 2) {
                    FarkasSolution sol{};
                    if (cover_contradiction_iv(sel, sel_o, sel_c, m_single, &sol)) {
                        out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                        out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                        out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                        out_leaf.k = static_cast<uint8_t>(sol.k);
                        out_leaf.sub_kind = 0u; // Direct weighted single-cut Farkas!
                        for (int j = 0; j < 4; ++j) {
                            if (j < sol.k) {
                                const auto& ow = owners[sol.owner_idx[j]];
                                out_leaf.pid[j] = ow.pid;
                                out_leaf.sx[j] = ow.sx;
                                out_leaf.sy[j] = ow.sy;
                                out_leaf.pa[j] = ow.pa;
                                out_leaf.pb[j] = ow.pb;
                                out_leaf.owner_mode[j] = ow.owner_mode;
                                out_leaf.cut_idx[j] = sol.cut_idx[j];
                                out_leaf.weight[j] = sol.weight[j];
                            } else {
                                out_leaf.pid[j] = 0u; out_leaf.sx[j] = 0; out_leaf.sy[j] = 0;
                                out_leaf.pa[j] = 0u; out_leaf.pb[j] = 0u; out_leaf.owner_mode[j] = 0u;
                                out_leaf.cut_idx[j] = 0u; out_leaf.weight[j] = 0.0;
                            }
                        }
                        return true;
                    }
                }
            }
        }
    }

    // 2. General multi-cut polygon Farkas over up to 4 owners (k <= 4 so CertLeaf stores all k owners!)
    const int n_try = (n_owners > 4) ? 4 : n_owners;
    if (all_failures_excluded_iv(owners, n_try)) {
        out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
        out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
        out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
        out_leaf.k = static_cast<uint8_t>(n_try);
        out_leaf.sub_kind = 1u; // General multi-cut Farkas across these k <= 4 owners!
        for (int j = 0; j < 4; ++j) {
            if (j < n_try) {
                const auto& ow = owners[j];
                out_leaf.pid[j] = ow.pid;
                out_leaf.sx[j] = ow.sx;
                out_leaf.sy[j] = ow.sy;
                out_leaf.pa[j] = ow.pa;
                out_leaf.pb[j] = ow.pb;
                out_leaf.owner_mode[j] = ow.owner_mode;
                out_leaf.cut_idx[j] = 0u;
                out_leaf.weight[j] = 1.0;
            } else {
                out_leaf.pid[j] = 0u; out_leaf.sx[j] = 0; out_leaf.sy[j] = 0;
                out_leaf.pa[j] = 0u; out_leaf.pb[j] = 0u; out_leaf.owner_mode[j] = 0u;
                out_leaf.cut_idx[j] = 0u; out_leaf.weight[j] = 0.0;
            }
        }
        return true;
    }
    return false;
}

// ============================================================================
// 5. Device-Safe Batched Proposal Evaluation (Speculative Phase A Kernel Core)
// ============================================================================

enum ProposalStatus : uint8_t {
    PROP_THINNED = 0,
    PROP_REJECTED = 1,
    PROP_SURVIVOR = 2,
    PROP_AMBIGUOUS = 3,
};

struct ProposalCandidate {
    DevicePose pose;
    uint64_t proposal_idx;
    uint32_t voxel_idx;
    int32_t killer_pid;
    uint8_t status; // ProposalStatus
    uint8_t pad[7];
};

// Test a single candidate pose against the frozen CSR cell list snapshot.
// Returns PROP_REJECTED (with killer_pid), PROP_SURVIVOR, or PROP_AMBIGUOUS.
template<bool Strict>
VX_HD VX_INLINE uint8_t eval_pose_against_grid(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DevicePose& cand,
    int32_t& out_killer
) noexcept {
    out_killer = -1;
    bool any_ambig = false;

    const IvSinCos cs1 = (Strict && !sh.is_centered_disk)
        ? rsa_iv::half_angle_sincos(Iv(cand.t), cand.chart_sign)
        : IvSinCos{Iv(cand.ct), Iv(cand.st)};

    const double outer_fast = 2.0 * sh.r_max + 1e-3;
    const double outer_fast2 = outer_fast * outer_fast;

    auto test_pair = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> TriBool {
        const DevicePose& p = grid.placed[pid];
        const double dx_f = grid.shifted_delta(p.x, cand.x, sx);
        const double dy_f = grid.shifted_delta(p.y, cand.y, sy);
        if (!Strict && dx_f * dx_f + dy_f * dy_f >= outer_fast2) return TriBool::CertainFalse;
        if constexpr (Strict) {
            const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(cand.x)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
            const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(cand.y)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
            const Iv cutoff = rsa_iv::sqr(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)));
            if (rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy)).lo > cutoff.hi) return TriBool::CertainFalse;
            const IvSinCos cs2 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign);
            return shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
        } else {
            return shape_overlap_tri_fp64(sh, dx_f, dy_f, cand.t, cand.ct, cand.st, p.t, p.ct, p.st);
        }
    };

    if (grid.use_grid) {
        const int32_t ix = grid.cell_coord(cand.x);
        const int32_t iy = grid.cell_coord(cand.y);
        for (int32_t dyc = -1; dyc <= 1; ++dyc) {
            int32_t ny = iy + dyc;
            if (ny < 0) ny += grid.nc;
            else if (ny >= grid.nc) ny -= grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -1; dxc <= 1; ++dxc) {
                int32_t nx = ix + dxc;
                if (nx < 0) nx += grid.nc;
                else if (nx >= grid.nc) nx -= grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, cand.x);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, cand.y);
                    const TriBool r = test_pair(pid, sx, sy);
                    if (r == TriBool::CertainTrue) { out_killer = pid; return PROP_REJECTED; }
                    if (r == TriBool::Ambiguous) any_ambig = true;
                }
            }
        }
        return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
    }

    // Small-box self periodic overlap check
    for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
        for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
            if (sx == 0 && sy == 0) continue;
            TriBool r;
            if constexpr (Strict) {
                const Iv dx = rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L));
                const Iv dy = rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L));
                r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs1.c, cs1.s, Iv(0.0), Iv(0.0));
            } else {
                r = shape_overlap_tri_fp64(sh, sx * grid.L, sy * grid.L, cand.t, cand.ct, cand.st, cand.t, cand.ct, cand.st);
            }
            if (r == TriBool::CertainTrue) { out_killer = -2; return PROP_REJECTED; }
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
    }
    for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const TriBool r = test_pair(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy));
                if (r == TriBool::CertainTrue) { out_killer = pid; return PROP_REJECTED; }
                if (r == TriBool::Ambiguous) any_ambig = true;
            }
        }
    }
    return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
}

// Generate deterministic proposal `prop_idx` (either global prefill when active==nullptr, or active voxel Phase A!)
template<bool Strict>
VX_HD VX_INLINE void eval_batched_proposal_one(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel* active,
    uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt,
    uint64_t seed,
    uint64_t prop_idx,
    ProposalCandidate& out,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    out.proposal_idx = prop_idx;
    double x = 0.0, y = 0.0, t = 0.0;
    int32_t chart_sign = +1;
    uint32_t vidx = 0u;

    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL, r4 = 0ULL, r5 = 0ULL;
    if (rng == RngKind::Philox4x32_10) {
        philox_u64_pair(seed, prop_idx, 0ULL, r0, r1);
        philox_u64_pair(seed, prop_idx, 1ULL, r2, r3);
        if constexpr (Strict) {
            if (!sh.is_centered_disk) {
                philox_u64_pair(seed, prop_idx, 2ULL, r4, r5);
            }
        }
    } else {
        r1 = cbrng_u64(seed, prop_idx, 1ULL, rng);
        r2 = cbrng_u64(seed, prop_idx, 2ULL, rng);
        r3 = cbrng_u64(seed, prop_idx, 3ULL, rng);
    }

    const double ux = u64_to_unit_double(r1);
    const double uy = u64_to_unit_double(r2);
    const double ut = u64_to_unit_double(r3);

    if (active == nullptr) {
        x = ux * grid.L;
        y = uy * grid.L;
        if (sh.is_centered_disk) {
            t = 0.0;
            chart_sign = +1;
        } else if constexpr (Strict) {
            const int32_t nc = sh.strict_n_charts();
            const uint64_t raw_ch = (rng == RngKind::Philox4x32_10) ? r4 : cbrng_u64(seed, prop_idx, 4ULL, rng);
            const uint64_t ch = (nc == 2) ? (raw_ch & 1ULL) : 0ULL;
            chart_sign = (ch == 0ULL) ? +1 : -1;
            t = -1.0 + 2.0 * ut;
            // Exact comparison of the two sampled binary64 values at the Haar threshold.
            const uint64_t raw_thin = (rng == RngKind::Philox4x32_10) ? r5 : cbrng_u64(seed, prop_idx, 5ULL, rng);
            const double u_thin = u64_to_unit_double(raw_thin);
            if (!haar_accept(t, u_thin)) {
                out.status = PROP_THINNED;
                out.killer_pid = -1;
                out.voxel_idx = 0u;
                return;
            }
        } else {
            t = ut * sh.theta_period;
            chart_sign = +1;
        }
    } else {
        if (rng == RngKind::Philox4x32_10 && n_active > 1u) {
            const uint64_t bound = static_cast<uint64_t>(n_active);
            const uint64_t threshold = (0ULL - bound) % bound;
            const uint64_t lo = r0 * bound;
            const uint64_t hi = mul_high_u64(r0, bound);
            vidx = (lo >= threshold)
                ? static_cast<uint32_t>(hi)
                : static_cast<uint32_t>(cbrng_index(seed, prop_idx, 0ULL, bound, rng));
        } else {
            vidx = static_cast<uint32_t>(cbrng_index(seed, prop_idx, 0ULL, static_cast<uint64_t>(n_active), rng));
        }
        const DyadicVoxel v = active[vidx];
        const double step_x = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
        const double step_y = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
        x = (static_cast<double>(v.ix) + ux) * step_x;
        y = (static_cast<double>(v.iy) + uy) * step_y;
        if (x >= grid.L) x = 0.0;
        if (y >= grid.L) y = 0.0;
        if (sh.is_centered_disk) {
            t = 0.0;
            chart_sign = +1;
        } else if constexpr (Strict) {
            const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
            const uint32_t cidx = v.it >> lt;
            const uint32_t lit = v.it & mask;
            chart_sign = (cidx == 0u) ? +1 : -1;
            const double step_t = rsa_iv::detail::pow2_normal_exact(1 - static_cast<int>(lt));
            t = -1.0 + (static_cast<double>(lit) + ut) * step_t;
            if (t < -1.0) t = -1.0;
            if (t > 1.0) t = 1.0;
            const uint64_t raw_thin = (rng == RngKind::Philox4x32_10) ? r5 : cbrng_u64(seed, prop_idx, 5ULL, rng);
            const double u_thin = u64_to_unit_double(raw_thin);
            if (!haar_accept(t, u_thin)) {
                out.status = PROP_THINNED;
                out.killer_pid = -1;
                out.voxel_idx = vidx;
                return;
            }
        } else {
            const double step_t = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
            t = (static_cast<double>(v.it) + ut) * step_t;
            if (t >= sh.theta_period) t = 0.0;
            chart_sign = +1;
        }
    }

    double ct = 1.0, st = 0.0;
    if (!sh.is_centered_disk) {
        if constexpr (Strict) {
            const double t2 = t * t;
            const double inv = 1.0 / (1.0 + t2);
            ct = static_cast<double>(chart_sign) * (1.0 - t2) * inv;
            st = static_cast<double>(chart_sign) * (2.0 * t) * inv;
        } else {
#if defined(__CUDA_ARCH__)
            dd_math::dd_sincos(t, ct, st);
#else
            ct = std::cos(t);
            st = std::sin(t);
#endif
        }
    }

    out.pose = DevicePose{x, y, t, ct, st, chart_sign, 0};
    out.voxel_idx = vidx;
    out.status = eval_pose_against_grid<Strict>(sh, grid, out.pose, out.killer_pid);
}

// ============================================================================
// 6. Initial dyadic grid and CUDA kernels
// ============================================================================

// Scan columns in the original CSR/image order. A whole-column witness covers
// every orientation in its chart, so emit it only once.
template<bool Strict, class Keep, class Kill>
VX_HD inline void init_column(const Shape2D& sh, const CsrGridView& g, uint32_t ix, uint32_t iy,
                              uint8_t lx, uint8_t ly, uint8_t lt, uint32_t nt, double cutoff2,
                              Keep keep, Kill kill) {
    if (cutoff2 > 0.0) {
        double cx, cy;
        if constexpr (Strict) {
            const auto box = voxel_to_box_iv({ix, iy, 0}, lx, ly, 0, g.L, sh.theta_period, true, true);
            cx = box.x.mid(); cy = box.y.mid();
        } else {
            const double step = g.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
            cx = (static_cast<double>(ix) + 0.5) * step;
            cy = (static_cast<double>(iy) + 0.5) * step;
        }
        auto covered = [&](int32_t pid, int8_t sx, int8_t sy) {
            const DevicePose& p = g.placed[pid];
            if constexpr (Strict) {
                const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(cx)), rsa_iv::mul(Iv(sx), Iv(g.L)));
                const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(cy)), rsa_iv::mul(Iv(sy), Iv(g.L)));
                if (!(rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy)).hi < cutoff2)) return false;
                for (uint32_t c = 0; c < (nt >> lt); ++c) {
                    CertLeaf lf{};
                    lf.ix = ix; lf.iy = iy; lf.it = c;
                    lf.lx = lx; lf.ly = ly; lf.lt = 0;
                    lf.witness_kind = static_cast<uint8_t>(WitnessKind::SingleOwner);
                    lf.k = 1; lf.pid[0] = static_cast<uint32_t>(pid);
                    lf.sx[0] = sx; lf.sy[0] = sy;
                    lf.pa[0] = 0xFFFFu; lf.pb[0] = 0xFFFFu;
                    kill(lf);
                }
                return true;
            } else {
                const double dx = g.shifted_delta(p.x, cx, sx);
                const double dy = g.shifted_delta(p.y, cy, sy);
                return dx * dx + dy * dy < cutoff2;
            }
        };
        if (g.use_grid) {
            const int32_t ix0 = g.cell_coord(cx), iy0 = g.cell_coord(cy);
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t row = ((iy0 + dy + g.nc) % g.nc) * g.nc;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t cell = row + (ix0 + dx + g.nc) % g.nc;
                    for (int32_t j = g.cell_offsets[cell]; j < g.cell_offsets[cell + 1]; ++j) {
                        const int32_t pid = g.cell_pids[j];
                        if (covered(pid, g.min_img_shift(g.placed[pid].x, cx),
                                         g.min_img_shift(g.placed[pid].y, cy))) return;
                    }
                }
            }
        } else {
            for (int32_t pid = 0; pid < g.n_placed; ++pid) {
                for (int32_t sx = -g.periodic_lim; sx <= g.periodic_lim; ++sx) {
                    for (int32_t sy = -g.periodic_lim; sy <= g.periodic_lim; ++sy) {
                        if (covered(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return;
                    }
                }
            }
        }
    }
    for (uint32_t it = 0; it < nt; ++it) {
        const DyadicVoxel v{ix, iy, it};
        if constexpr (Strict) {
            CertLeaf lf{};
            if (tier_a_single_owner_kill_iv(sh, g, v, lx, ly, lt, true, 0, lf)) kill(lf);
            else keep(v);
        } else if (!tier_a_single_owner_kill_fp64(sh, g, v, lx, ly, lt, 0)) {
            keep(v);
        }
    }
}

#if defined(__CUDACC__)

// Atomic compaction order is private to the kernel. The host restores counter
// order before resolving conflicts, including the finite prefill clock cutoff.
template<bool Strict>
__global__ __launch_bounds__(128, Strict ? 1 : 4) void kernel_phase_a_propose(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base_idx, uint32_t batch_size,
    uint32_t* count, ProposalCandidate* survivors, RngKind rng = RngKind::SplitMix64
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    ProposalCandidate c{};
    eval_batched_proposal_one<Strict>(*shape, grid, active, n_active, lx, ly, lt, seed, base_idx + tid, c, rng);
    if (c.status == PROP_SURVIVOR || c.status == PROP_AMBIGUOUS) survivors[atomicAdd(count, 1u)] = c;
}

__global__ __launch_bounds__(128, 4) void kernel_tier_a_prune_fp64(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) killed[i] = tier_a_single_owner_kill_fp64(*shape, g, active[i], lx, ly, lt, min_pid);
}

__global__ void kernel_tier_a_prune_strict(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed, CertLeaf* leaves
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CertLeaf lf{};
    killed[i] = tier_a_single_owner_kill_iv(*shape, g, active[i], lx, ly, lt, true, min_pid, lf);
    if (killed[i]) leaves[i] = lf;
}

template<bool Strict>
__global__ __launch_bounds__(128, Strict ? 1 : 4) void kernel_init_grid_prune(
    const Shape2D* shape, CsrGridView grid, uint32_t nx, uint32_t first, uint32_t columns,
    uint8_t lx, uint8_t ly, uint8_t lt, uint32_t nt, double cutoff2,
    uint32_t* counts, DyadicVoxel* active, CertLeaf* leaves
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= columns) return;
    const uint32_t i = first + tid;
    auto keep = [&](DyadicVoxel v) { active[atomicAdd(counts, 1u)] = v; };
    auto kill = [&](const CertLeaf& lf) {
        if constexpr (Strict) leaves[atomicAdd(counts + 1, 1u)] = lf;
    };
    init_column<Strict>(*shape, grid, i % nx, i / nx, lx, ly, lt, nt, cutoff2, keep, kill);
}

__global__ void kernel_tier_b_farkas_corner(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, bool half_angle_mode, uint8_t* killed_flags, CertLeaf* out_leaves
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_active) return;
    CertLeaf lf{};
    bool dead = tier_b_four_corner_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    if (!dead) dead = tier_b_farkas_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    killed_flags[tid] = dead;
    if (dead && out_leaves != nullptr) out_leaves[tid] = lf;
}

// Host launch sites are excluded from the device-only compilation pass.
template __global__ void kernel_phase_a_propose<true>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind);
template __global__ void kernel_phase_a_propose<false>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind);
template __global__ void kernel_init_grid_prune<true>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_init_grid_prune<false>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);

#endif // defined(__CUDACC__)

// ============================================================================
// 7. Host Driver, Bounded Private DFS, Tier-C GMP Fallback & Physics Observables
// ============================================================================

#if !defined(__CUDA_ARCH__)

inline double init_column_cutoff(const Shape2D& sh, double L, uint8_t lx, bool strict) {
    const double step = std::ldexp(L, -static_cast<int>(lx));
    if (strict) {
        rsa_iv::FpuRoundUpGuard guard;
        const double h = rsa_iv::detail::mul_ru(0.5, step);
        const Iv r = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), rsa_iv::hypot_iv(Iv(h), Iv(h)));
        return r.lo > 0.0 ? rsa_iv::sqr(Iv(r.lo)).lo : -1.0;
    }
    const double r = 2.0 * sh.r_in - std::hypot(0.5 * step, 0.5 * step) - sh.geom_guard - 1e-11;
    return r > 0.0 ? r * r : -1.0;
}

inline void init_grid_host(const Shape2D& sh, const CsrGridView& g, uint32_t nx, uint32_t ny,
                           uint32_t nt, uint8_t lx, uint8_t ly, uint8_t lt, bool strict, double cutoff2,
                           std::vector<DyadicVoxel>& active, std::vector<CertLeaf>& leaves,
                           HostThreadPool* pool = nullptr) {
    if (!pool || pool->size() <= 1 || ny < 2u) {
        auto scan = [&]<bool Strict>() {
            for (uint32_t iy = 0; iy < ny; ++iy) {
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    init_column<Strict>(sh, g, ix, iy, lx, ly, lt, nt, cutoff2,
                        [&](DyadicVoxel v) { active.push_back(v); },
                        [&](const CertLeaf& lf) { leaves.push_back(lf); });
                }
            }
        };
        if (strict) {
            rsa_iv::FpuRoundUpGuard guard;
            scan.template operator()<true>();
        } else {
            scan.template operator()<false>();
        }
        return;
    }
    const size_t max_p = static_cast<size_t>(pool->size());
    std::vector<std::vector<DyadicVoxel>> chunk_act(max_p);
    std::vector<std::vector<CertLeaf>> chunk_lf(max_p);
    const size_t used_p = pool->parallel_chunks(ny, 1, [&](size_t cid, size_t y0, size_t y1) {
        auto& la = chunk_act[cid];
        auto& ll = chunk_lf[cid];
        auto scan_rows = [&]<bool Strict>() {
            for (uint32_t iy = static_cast<uint32_t>(y0); iy < static_cast<uint32_t>(y1); ++iy) {
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    init_column<Strict>(sh, g, ix, iy, lx, ly, lt, nt, cutoff2,
                        [&](DyadicVoxel v) { la.push_back(v); },
                        [&](const CertLeaf& lf) { ll.push_back(lf); });
                }
            }
        };
        if (strict) {
            rsa_iv::FpuRoundUpGuard guard;
            scan_rows.template operator()<true>();
        } else {
            scan_rows.template operator()<false>();
        }
    });
    size_t add_a = 0, add_l = 0;
    for (size_t p = 0; p < used_p; ++p) { add_a += chunk_act[p].size(); add_l += chunk_lf[p].size(); }
    active.reserve(active.size() + add_a);
    leaves.reserve(leaves.size() + add_l);
    for (size_t p = 0; p < used_p; ++p) {
        active.insert(active.end(), chunk_act[p].begin(), chunk_act[p].end());
        leaves.insert(leaves.end(), chunk_lf[p].begin(), chunk_lf[p].end());
    }
}

#if defined(__CUDACC__)
struct DeviceWorkspace;
#endif

struct VoxelRunConfig {
#if defined(__CUDACC__)
    DeviceWorkspace* workspace = nullptr;
#endif
    double L = 20.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    bool voxel_finish = true;
    bool strict_cert = false;      // Per-sample finite-box certificate on the half-angle representation
    std::string cert_out_path;     // Optional path to write binary *.rsa_cert
    double init_voxel_dx = 0.35;
    int init_lt = 4;               // 2^4 = 16 angle bins per chart
    int max_voxel_levels = 44;
    size_t max_active_voxels = 4000000;
    uint32_t phase_a_batch_size = 4096; // Adaptive feedback boundary: rebuilding the active set changes the next sampled voxel.
    bool compute_structure_factor = false;
    double sk_k_max = 18.0;
    int sk_n_bins = 60;
    bool dump_poses = false;
    bool use_gpu = true;           // Automatically falls back to host CPU when compiled without CUDA
    int gpu_id = 0;
    uint32_t prefill_batch_size = 0;    // Zero inherits phase_a_batch_size for existing programmatic callers.
    RngKind rng_kind = RngKind::SplitMix64;
    bool narrow_pocket_rescue = true;   // Measure-preserving tiny-active (<=64) focused sampling & local rescue
    int host_threads = 1;               // Intra-shard deterministic host CPU parallelism (1..affinity_cpus)
};

struct StructureFactorBin {
    double k_mean = 0.0;
    double S_k = 0.0;
    uint64_t n_modes = 0;
};

struct VoxelRunResult {
    std::string shape_name;
    double L = 0.0;
    uint64_t seed = 0;
    std::string endpoint_status; // STRICT_SATURATED | voxel_eliminated_fp64 | voxel_incomplete | rejection_stall
    bool zero_tolerance_verified = false;
    bool strict_cert_mode = false;
    RngKind rng_kind = RngKind::SplitMix64;

    int prefill_accepted = 0;
    int voxel_inserted = 0;
    int final_accepted = 0;
    double final_coverage = 0.0;

    // Rule 4 telemetry: strictly separated gross proposals vs accepted moves, kernel vs wall
    uint64_t gross_proposals = 0;
    uint64_t prefill_proposals = 0;
    uint64_t voxel_proposals = 0;
    uint64_t accepted_moves = 0;
    double kernel_ms = 0.0;
    double wall_ms = 0.0;
    double gross_proposals_per_sec = 0.0;
    double accepted_moves_per_sec = 0.0;

    // Voxel & certificate statistics
    uint64_t surviving_voxels = 0;
    uint64_t peak_voxels = 0;
    int final_level = 0;
    uint64_t n_cert_leaves = 0;
    uint64_t n_single_owner_leaves = 0;
    uint64_t n_farkas_leaves = 0;
    uint64_t n_corner_leaves = 0;
    uint64_t n_exact_fallback_leaves = 0;
    uint64_t n_ambiguous_proposals_resolved = 0;
    uint64_t deep_live_witness_voxels = 0;
    uint64_t deep_tight_undecided_voxels = 0;
    uint64_t narrow_rescue_rounds = 0;
    int overlap_pairs = -1;
    size_t cert_bytes = 0;
    std::string cert_sha256;

    // Physics observables
    double tau_90 = 0.0;
    double tau_95 = 0.0;
    double tau_99 = 0.0;
    double tau_last = 0.0;
    std::vector<std::pair<double, double>> tau_milestones; // (tau, theta(tau)) up to 1e12
    std::vector<StructureFactorBin> structure_factor;
    std::vector<CertPose> poses;
};

// Host CSR grid builder
struct HostCsrGrid {
    double L = 10.0;
    double half_L = 5.0;
    double inv_cell = 1.0;
    int32_t nc = 1;
    int32_t periodic_lim = 1;
    int32_t use_grid = 0;
    std::vector<int32_t> cell_offsets;
    std::vector<int32_t> cell_pids;

    void init(double box_L, double r_max) {
        L = box_L;
        half_L = 0.5 * L;
        const double min_cell = 2.0 * r_max + 1e-6;
        if (L > 3.5 * min_cell) {
            use_grid = 1;
            nc = static_cast<int32_t>(std::clamp(std::floor(L / min_cell), 3.0, 512.0));
            inv_cell = static_cast<double>(nc) / L;
            periodic_lim = 1;
        } else {
            use_grid = 0;
            nc = 1;
            inv_cell = 1.0 / L;
            const double images = std::ceil((2.0 * r_max + 0.5) / L);
            if (!(images <= INT8_MAX)) throw std::runtime_error("periodic image index exceeds certificate range");
            periodic_lim = std::max<int32_t>(1, static_cast<int32_t>(images));
        }
        cell_offsets.assign(static_cast<size_t>(nc * nc + 1), 0);
        cell_pids.clear();
    }

    void rebuild(const std::vector<DevicePose>& placed) {
        const size_t n = placed.size();
        const size_t ncells = static_cast<size_t>(nc * nc);
        cell_offsets.assign(ncells + 1, 0);
        cell_pids.resize(n);
        if (!use_grid) {
            for (size_t i = 0; i < n; ++i) cell_pids[i] = static_cast<int32_t>(i);
            cell_offsets[1] = static_cast<int32_t>(n);
            return;
        }
        auto cid = [&](double x, double y) noexcept -> int32_t {
            int32_t ix = static_cast<int32_t>(x * inv_cell);
            int32_t iy = static_cast<int32_t>(y * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
            if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
            return iy * nc + ix;
        };
        for (size_t i = 0; i < n; ++i) {
            cell_offsets[static_cast<size_t>(cid(placed[i].x, placed[i].y)) + 1] += 1;
        }
        for (size_t c = 0; c < ncells; ++c) {
            cell_offsets[c + 1] += cell_offsets[c];
        }
        std::vector<int32_t> cur = cell_offsets;
        for (size_t i = 0; i < n; ++i) {
            const int32_t c = cid(placed[i].x, placed[i].y);
            cell_pids[static_cast<size_t>(cur[static_cast<size_t>(c)]++)] = static_cast<int32_t>(i);
        }
    }

    CsrGridView view(const std::vector<DevicePose>& placed) const noexcept {
        return CsrGridView{
            L, half_L, inv_cell, nc, periodic_lim, use_grid,
            static_cast<int32_t>(placed.size()),
            cell_offsets.data(), cell_pids.data(), placed.data()
        };
    }
};

#if defined(__CUDACC__)
struct CudaFailure : std::runtime_error {
    cudaError_t code;
    CudaFailure(cudaError_t code_, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code_)), code(code_) {}
};

inline void check_cuda(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) throw CudaFailure(code, operation);
}

template<class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t capacity = 0;

    void release(cudaStream_t stream) {
        if (ptr) check_cuda(cudaFreeAsync(ptr, stream), "cudaFreeAsync");
        ptr = nullptr;
        capacity = 0;
    }

    T* reserve(size_t count, cudaStream_t stream) {
        if (count > capacity) {
            const size_t grown = std::max(count, capacity + capacity / 2);
            if (grown > SIZE_MAX / sizeof(T)) throw std::length_error("device allocation size overflow");
            release(stream);
            check_cuda(cudaMallocAsync(reinterpret_cast<void**>(&ptr), grown * sizeof(T), stream), "cudaMallocAsync");
            capacity = grown;
        }
        return ptr;
    }

    T* upload(const T* values, size_t count, cudaStream_t stream) {
        if (!count) return nullptr;
        reserve(count, stream);
        check_cuda(cudaMemcpyAsync(ptr, values, count * sizeof(T), cudaMemcpyHostToDevice, stream), "H2D");
        return ptr;
    }

    void download(T* values, size_t count, cudaStream_t stream) const {
        if (count) check_cuda(cudaMemcpyAsync(values, ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream), "D2H");
    }
};

// The shape is private to the worker as well: writing constant memory while a
// second stream reads it would be a race, even when both shapes are identical.
struct DeviceWorkspace {
    int device = -1;
    size_t uploaded_poses = SIZE_MAX;
    DeviceBuffer<Shape2D> shape;
    DeviceBuffer<DevicePose> poses;
    DeviceBuffer<int32_t> offsets, pids;
    DeviceBuffer<DyadicVoxel> voxels;
    DeviceBuffer<ProposalCandidate> proposals;
    DeviceBuffer<uint32_t> counts;
    DeviceBuffer<uint8_t> killed;
    DeviceBuffer<CertLeaf> leaves;
    uint32_t* host_counts = nullptr;
    ProposalCandidate* host_proposals = nullptr;
    size_t host_capacity = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    DeviceWorkspace() = default;
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;

    void begin_shard(int id, const Shape2D& sh, size_t batch_size) {
        if (device != -1 && device != id) throw std::logic_error("workspace changed device");
        check_cuda(cudaSetDevice(id), "cudaSetDevice");
        if (device == -1) {
            // This limit belongs to the device context shared by all streams.
            static std::mutex limit_mutex;
            std::lock_guard<std::mutex> lock(limit_mutex);
            constexpr size_t required_stack = 4096;
            size_t actual = 0;
            check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack");
            if (actual < required_stack) {
                check_cuda(cudaDeviceSetLimit(cudaLimitStackSize, required_stack), "cudaDeviceSetLimit stack");
                check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack readback");
                if (actual < required_stack) throw std::runtime_error("voxel device stack limit below 4 KiB");
            }
        }
        device = id;
        if (!stream) check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        if (!start) check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
        if (!stop) check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
        if (!host_counts) check_cuda(cudaMallocHost(&host_counts, 2 * sizeof(uint32_t)), "cudaMallocHost counts");
        // The host finisher may request the 512-proposal minimum even with a smaller CLI batch.
        batch_size = std::max<size_t>(512, batch_size);
        if (batch_size > host_capacity) {
            if (host_proposals) check_cuda(cudaFreeHost(host_proposals), "cudaFreeHost proposals");
            host_proposals = nullptr;
            host_capacity = 0;
            check_cuda(cudaMallocHost(&host_proposals, batch_size * sizeof(ProposalCandidate)), "cudaMallocHost proposals");
            host_capacity = batch_size;
        }
        counts.reserve(2, stream);
        proposals.reserve(batch_size, stream);
        shape.upload(&sh, 1, stream);
        uploaded_poses = SIZE_MAX;
    }

    CsrGridView grid_view(const HostCsrGrid& grid, const std::vector<DevicePose>& placed) {
        if (uploaded_poses != placed.size()) {
            poses.upload(placed.data(), placed.size(), stream);
            offsets.upload(grid.cell_offsets.data(), grid.cell_offsets.size(), stream);
            pids.upload(grid.cell_pids.data(), grid.cell_pids.size(), stream);
            uploaded_poses = placed.size();
        }
        CsrGridView view = grid.view(placed);
        view.placed = poses.ptr; view.cell_offsets = offsets.ptr; view.cell_pids = pids.ptr;
        return view;
    }

    void sync() { check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
    void start_kernel() { check_cuda(cudaEventRecord(start, stream), "cudaEventRecord start"); }
    void end_kernel() {
        check_cuda(cudaGetLastError(), "kernel launch");
        check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord stop");
    }
    double elapsed_ms() {
        sync();
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return ms;
    }

    double propose(CsrGridView g, const DyadicVoxel* active, uint32_t n,
                   uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base, uint32_t batch,
                   bool strict, RngKind rng, std::vector<ProposalCandidate>& survivors) {
        auto* act = voxels.upload(active, n, stream);
        check_cuda(cudaMemsetAsync(counts.ptr, 0, sizeof(uint32_t), stream), "clear proposal count");
        const uint32_t blocks = (batch - 1) / 128 + 1;
        start_kernel();
        if (strict) kernel_phase_a_propose<true><<<blocks, 128, 0, stream>>>(
            shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, counts.ptr, proposals.ptr, rng);
        else kernel_phase_a_propose<false><<<blocks, 128, 0, stream>>>(
            shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, counts.ptr, proposals.ptr, rng);
        end_kernel();
        counts.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const size_t k = host_counts[0];
        if (k > batch) throw std::runtime_error("invalid GPU proposal count");
        if (k) {
            proposals.download(host_proposals, k, stream);
            sync();
        }
        survivors.assign(host_proposals, host_proposals + k);
        std::sort(survivors.begin(), survivors.end(), [](const auto& a, const auto& b) {
            return a.proposal_idx < b.proposal_idx;
        });
        return ms;
    }

    double init_grid(CsrGridView g, uint32_t nx, uint32_t ny, uint32_t nt, uint8_t lx, uint8_t ly,
                     uint8_t lt, bool strict, double cutoff2, std::vector<DyadicVoxel>& active,
                     std::vector<CertLeaf>& cert) {
        // Bound the worst-case strict leaf allocation, including on large grids
        // with several simultaneous seeds. Chunks cover consecutive whole columns.
        const uint32_t ncol = nx * ny;
        const uint32_t chunk = std::min(ncol, 262144u / nt);
        const uint32_t capacity = chunk * nt;
        auto* dst = voxels.reserve(capacity, stream);
        auto* lf = strict ? leaves.reserve(capacity, stream) : nullptr;
        double ms = 0;
        auto column_order = [](const auto& a, const auto& b) {
            if (a.iy != b.iy) return a.iy < b.iy;
            if (a.ix != b.ix) return a.ix < b.ix;
            return a.it < b.it;
        };
        for (uint32_t first = 0; first < ncol; first += chunk) {
            const uint32_t nc = std::min(chunk, ncol - first);
            const uint32_t blocks = (nc + 127) / 128;
            check_cuda(cudaMemsetAsync(counts.ptr, 0, 2 * sizeof(uint32_t), stream), "clear init counts");
            start_kernel();
            if (strict) kernel_init_grid_prune<true><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, lf);
            else kernel_init_grid_prune<false><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, nullptr);
            end_kernel();
            counts.download(host_counts, 2, stream);
            ms += elapsed_ms();
            const uint32_t kept = host_counts[0], dead = host_counts[1];
            if (static_cast<uint64_t>(kept) + dead > nc * nt) throw std::runtime_error("invalid GPU init counts");
            const size_t a = active.size(), c = cert.size();
            if (kept) { active.resize(a + kept); voxels.download(active.data() + a, kept, stream); }
            if (dead) { cert.resize(c + dead); leaves.download(cert.data() + c, dead, stream); }
            sync();
            std::sort(active.begin() + a, active.end(), column_order);
            std::sort(cert.begin() + c, cert.end(), column_order);
        }
        return ms;
    }

    template<bool TierB>
    double prune(CsrGridView g, const std::vector<DyadicVoxel>& active, uint8_t lx, uint8_t ly,
                 uint8_t lt, bool strict, int32_t min_pid, std::vector<uint8_t>& flags,
                 std::vector<CertLeaf>& cert) {
        if (active.empty()) return 0;
        if (active.size() > UINT32_MAX) throw std::length_error("GPU prune index overflow");
        const uint32_t n = static_cast<uint32_t>(active.size());
        const uint32_t blocks = (n - 1) / 128 + 1;
        auto* act = voxels.upload(active.data(), n, stream);
        auto* kill = killed.reserve(n, stream);
        auto* lf = strict ? leaves.reserve(n, stream) : nullptr;
        flags.resize(n);
        if (strict) cert.resize(n);
        start_kernel();
        if constexpr (TierB) {
            kernel_tier_b_farkas_corner<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, strict, kill, lf);
        } else if (strict) {
            kernel_tier_a_prune_strict<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill, lf);
        } else {
            kernel_tier_a_prune_fp64<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
        }
        end_kernel();
        killed.download(flags.data(), n, stream);
        if (strict) leaves.download(cert.data(), n, stream);
        return elapsed_ms();
    }

    void release() {
        if (device == -1) return;
        check_cuda(cudaSetDevice(device), "cudaSetDevice on release");
        shape.release(stream); poses.release(stream); offsets.release(stream); pids.release(stream);
        voxels.release(stream); proposals.release(stream); counts.release(stream); killed.release(stream); leaves.release(stream);
        if (stream) {
            sync();
            check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
            stream = nullptr;
        }
        if (host_proposals) { check_cuda(cudaFreeHost(host_proposals), "cudaFreeHost proposals"); host_proposals = nullptr; }
        host_capacity = 0;
        if (host_counts) { check_cuda(cudaFreeHost(host_counts), "cudaFreeHost counts"); host_counts = nullptr; }
        if (start) { check_cuda(cudaEventDestroy(start), "cudaEventDestroy start"); start = nullptr; }
        if (stop) { check_cuda(cudaEventDestroy(stop), "cudaEventDestroy stop"); stop = nullptr; }
        device = -1;
    }

    ~DeviceWorkspace() {
        try { release(); }
        catch (const CudaFailure& err) { std::fprintf(stderr, "voxel workspace cleanup: %s\n", err.what()); }
    }
};
#endif

// Local adaptive split-axis selector: maximizes exact local worst-case displacement
// reduction for THIS individual voxel (accounting for local half-angle speed 2/(1+t^2)).
inline int choose_local_split_axis(
    const Shape2D& sh,
    double L,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    uint8_t max_axis_level = 30u
) noexcept {
    const double hx = 0.5 * L * std::ldexp(1.0, -static_cast<int>(lx));
    const double hy = 0.5 * L * std::ldexp(1.0, -static_cast<int>(ly));
    const double hxy = std::hypot(hx, hy);
    const double red_x = (lx < max_axis_level) ? (hxy - std::hypot(0.5 * hx, hy)) : -1.0;
    const double red_y = (ly < max_axis_level) ? (hxy - std::hypot(hx, 0.5 * hy)) : -1.0;

    double red_t = -1.0;
    if (!sh.is_centered_disk && lt < max_axis_level) {
        if (half_angle_mode) {
            const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
            const uint32_t lit = v.it & mask;
            const double st = std::ldexp(2.0, -static_cast<int>(lt));
            const double t_lo = -1.0 + static_cast<double>(lit) * st;
            const double t_hi = -1.0 + static_cast<double>(lit + 1u) * st;
            const double tm = 0.5 * (t_lo + t_hi);
            auto local_chord = [](double a, double b) noexcept -> double {
                const double m = 0.5 * (a + b);
                const double r = 0.5 * (b - a);
                const double tmin = (a <= 0.0 && b >= 0.0) ? 0.0 : std::min(std::abs(a), std::abs(b));
                return std::min(2.0, (2.0 * r) / std::sqrt((1.0 + tmin * tmin) * (1.0 + m * m)));
            };
            const double c_cur = local_chord(t_lo, t_hi);
            const double c_child = std::max(local_chord(t_lo, tm), local_chord(tm, t_hi));
            red_t = sh.r_core_max * std::max(0.0, c_cur - c_child);
        } else {
            const double ht_eff = 0.5 * sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt));
            red_t = sh.r_core_max * 0.5 * ht_eff;
        }
    }

    int axis = -1;
    double best = -1.0;
    if (red_x > best) { best = red_x; axis = 0; }
    if (red_y > best) { best = red_y; axis = 1; }
    if (red_t > best) { best = red_t; axis = 2; }
    return axis;
}

// Bounded Private DFS for Tier B (records every proven sub-leaf for strict certificates!)
inline bool private_dfs_prove_voxel(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    int& budget,
    int depth,
    int max_depth,
    std::vector<CertLeaf>& out_subleaves,
    bool skip_root_checks = false
) {
    if (budget <= 0) return false;
    --budget;

    if (!skip_root_checks || depth > 0) {
        CertLeaf lf{};
        if (tier_a_single_owner_kill_iv(sh, grid, v, lx, ly, lt, half_angle_mode, 0, lf)) {
            out_subleaves.push_back(lf);
            return true;
        }
        if (tier_b_four_corner_kill_iv(sh, grid, v, lx, ly, lt, half_angle_mode, lf)) {
            out_subleaves.push_back(lf);
            return true;
        }
        if (tier_b_farkas_kill_iv(sh, grid, v, lx, ly, lt, half_angle_mode, lf)) {
            out_subleaves.push_back(lf);
            return true;
        }
    }
    if (depth >= max_depth || budget < 2) return false;

    // Local adaptive split axis maximizing per-voxel displacement reduction (up to level 30)
    const int axis = choose_local_split_axis(sh, grid.L, v, lx, ly, lt, half_angle_mode, 30u);
    if (axis < 0) return false;

    const size_t mark = out_subleaves.size();
    for (uint32_t child_k = 0u; child_k < 2u; ++child_k) {
        DyadicVoxel cv = v;
        uint8_t nlx = lx, nly = ly, nlt = lt;
        if (axis == 0) { cv.ix = (v.ix << 1) | child_k; ++nlx; }
        else if (axis == 1) { cv.iy = (v.iy << 1) | child_k; ++nly; }
        else { cv.it = (v.it << 1) | child_k; ++nlt; }
        if (!private_dfs_prove_voxel(sh, grid, cv, nlx, nly, nlt, half_angle_mode, budget, depth + 1, max_depth, out_subleaves, false)) {
            out_subleaves.resize(mark);
            return false;
        }
    }
    return true;
}

// Tier C Host Exact GMP/MPFR Fallback Resolver for any deep residual leaf in --strict-cert mode!
// Runs outside FpuRoundUpGuard (MPFR manages its own exact directed rounding).
inline bool tier_c_resolve_leaf_exact_gmp(
    const Shape2D& sh,
    const HostCsrGrid& grid,
    const std::vector<DevicePose>& placed,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    int depth,
    int max_depth,
    std::vector<CertLeaf>& out_leaves
) {
    const double dx_step = grid.L * std::ldexp(1.0, -static_cast<int>(lx));
    const double dy_step = grid.L * std::ldexp(1.0, -static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hxy_d = 0.5 * std::hypot(dx_step, dy_step);
    const double reach = 2.0 * sh.r_max + hxy_d + 1e-3;

    double cm1 = 1.0, sm1 = 0.0, rot_sweep = 0.0;
    if (!sh.is_centered_disk) {
        const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
        const uint32_t cidx = v.it >> lt;
        const uint32_t lit = v.it & mask;
        const double st = std::ldexp(2.0, -static_cast<int>(lt));
        const double tm = -1.0 + (static_cast<double>(lit) + 0.5) * st;
        const double t2 = tm * tm;
        const double sgn = (cidx == 0u) ? 1.0 : -1.0;
        cm1 = sgn * (1.0 - t2) / (1.0 + t2);
        sm1 = sgn * (2.0 * tm) / (1.0 + t2);
        rot_sweep = sh.r_core_max * std::min(2.0, st);
    }

    auto try_exact_with_pid = [&](int32_t pid, int8_t sx, int8_t sy) -> bool {
        const auto& p = placed[static_cast<size_t>(pid)];
        const double dx = (p.x - xm) + static_cast<double>(sx) * grid.L;
        const double dy = (p.y - ym) + static_cast<double>(sy) * grid.L;
        if (dx * dx + dy * dy >= reach * reach) return false;
        const CertPose cp{p.x, p.y, p.t, p.chart_sign, 0};

        CertLeaf lf{};
        lf.ix = v.ix; lf.iy = v.iy; lf.it = v.it;
        lf.lx = lx; lf.ly = ly; lf.lt = lt;
        lf.witness_kind = static_cast<uint8_t>(WitnessKind::ExactRationalFallback);
        lf.k = 1u;
        lf.pid[0] = static_cast<uint32_t>(pid);
        lf.sx[0] = sx;
        lf.sy[0] = sy;

        if (sh.mode == ShapeMode::ArcSpline) {
            lf.pa[0] = 0xFFFFu; lf.pb[0] = 0xFFFFu;
            lf.sub_kind = 0u;
            if (rsa_exact::verify_single_owner_exact_mpfr(sh, lf, cp, grid.L)) {
                out_leaves.push_back(lf);
                return true;
            }
            lf.sub_kind = 1u;
            if (rsa_exact::verify_four_corner_exact_mpfr(sh, lf, cp, grid.L)) {
                out_leaves.push_back(lf);
                return true;
            }
            return false;
        }

        // Broad-phase primitive pair filter (only skips pairs far too separated to cover the voxel)
        const double prim_pad = hxy_d + rot_sweep + 1e-3;
        for (int pa = 0; pa < sh.n_prims; ++pa) {
            const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cm1, sm1);
            for (int pb = 0; pb < sh.n_prims; ++pb) {
                const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, p.ct, p.st);
                const double pdx = (bcb.x + dx) - bca.x;
                const double pdy = (bcb.y + dy) - bca.y;
                const double p_reach = sh.prim_br[pa] + sh.prim_br[pb] + prim_pad;
                if (pdx * pdx + pdy * pdy >= p_reach * p_reach) continue;
                lf.pa[0] = static_cast<uint16_t>(pa);
                lf.pb[0] = static_cast<uint16_t>(pb);
                lf.sub_kind = 0u;
                if (rsa_exact::verify_single_owner_exact_mpfr(sh, lf, cp, grid.L)) {
                    out_leaves.push_back(lf);
                    return true;
                }
                lf.sub_kind = 1u;
                if (rsa_exact::verify_four_corner_exact_mpfr(sh, lf, cp, grid.L)) {
                    out_leaves.push_back(lf);
                    return true;
                }
            }
        }
        return false;
    };

    for (int32_t pid = 0; pid < static_cast<int32_t>(placed.size()); ++pid) {
        if (grid.use_grid) {
            const int8_t sx = (placed[pid].x - xm > grid.half_L) ? -1 : ((placed[pid].x - xm < -grid.half_L) ? +1 : 0);
            const int8_t sy = (placed[pid].y - ym > grid.half_L) ? -1 : ((placed[pid].y - ym < -grid.half_L) ? +1 : 0);
            if (try_exact_with_pid(pid, sx, sy)) return true;
        } else {
            for (int8_t sx = static_cast<int8_t>(-grid.periodic_lim); sx <= grid.periodic_lim; ++sx) {
                for (int8_t sy = static_cast<int8_t>(-grid.periodic_lim); sy <= grid.periodic_lim; ++sy) {
                    if (try_exact_with_pid(pid, sx, sy)) return true;
                }
            }
        }
    }

    if (depth >= max_depth) return false;
    const int axis = choose_local_split_axis(sh, grid.L, v, lx, ly, lt, true, 30u);
    if (axis < 0) return false;

    const size_t mark = out_leaves.size();
    for (uint32_t ck = 0u; ck < 2u; ++ck) {
        DyadicVoxel cv = v;
        uint8_t nlx = lx, nly = ly, nlt = lt;
        if (axis == 0) { cv.ix = (v.ix << 1) | ck; ++nlx; }
        else if (axis == 1) { cv.iy = (v.iy << 1) | ck; ++nly; }
        else { cv.it = (v.it << 1) | ck; ++nlt; }
        if (!tier_c_resolve_leaf_exact_gmp(sh, grid, placed, cv, nlx, nly, nlt, depth + 1, max_depth, out_leaves)) {
            out_leaves.resize(mark);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 7B. Strictly Read-Only Zero-Tolerance Residual Voxel Diagnostics
// ============================================================================

// Probe a fixed set of poses without inserting any of them. A negative result
// leaves the cell undecided. Only strict mode confirms witnesses with GMP/MPFR.
inline bool diagnose_residual_voxel_exact(
    const Shape2D& sh,
    const HostCsrGrid& grid,
    const std::vector<DevicePose>& placed,
    const DyadicVoxel& dv,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode
) {
    const double dx_step = grid.L * std::ldexp(1.0, -static_cast<int>(lx));
    const double dy_step = grid.L * std::ldexp(1.0, -static_cast<int>(ly));
    const double x_lo = static_cast<double>(dv.ix) * dx_step;
    const double y_lo = static_cast<double>(dv.iy) * dy_step;
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const uint32_t cidx = sh.is_centered_disk ? 0u : (dv.it >> lt);
    const uint32_t lit = sh.is_centered_disk ? 0u : (dv.it & mask);
    const int32_t chart_sign = (cidx == 0u) ? +1 : -1;
    const double t_step = sh.is_centered_disk
        ? 0.0
        : (half_angle_mode ? std::ldexp(2.0, -static_cast<int>(lt))
                           : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));
    const double t_lo = sh.is_centered_disk
        ? 0.0
        : (half_angle_mode ? (-1.0 + static_cast<double>(lit) * t_step)
                           : (static_cast<double>(dv.it) * t_step));

    const CsrGridView gv = grid.view(placed);

    auto test_point_strict_legal = [&](double ux, double uy, double ut) -> bool {
        double x = x_lo + ux * dx_step;
        double y = y_lo + uy * dy_step;
        if (!(x >= 0.0 && x < grid.L && y >= 0.0 && y < grid.L)) return false;
        double t = 0.0, ct = 1.0, st = 0.0;
        if (!sh.is_centered_disk) {
            t = t_lo + ut * t_step;
            if (half_angle_mode) {
                if (t < -1.0 || t > 1.0) return false;
                const double t2 = t * t;
                const double inv = 1.0 / (1.0 + t2);
                ct = static_cast<double>(chart_sign) * (1.0 - t2) * inv;
                st = static_cast<double>(chart_sign) * (2.0 * t) * inv;
            } else {
                if (t < 0.0 || t >= sh.theta_period) return false;
                ct = std::cos(t);
                st = std::sin(t);
            }
        }
        const DevicePose cand{x, y, t, ct, st, chart_sign, 0};

        // Fast Iv/FP64 pre-screen to reject obvious overlaps immediately
        int32_t killer = -1;
        uint8_t status = PROP_REJECTED;
        if (half_angle_mode) {
            rsa_iv::FpuRoundUpGuard guard;
            status = eval_pose_against_grid<true>(sh, gv, cand, killer);
        } else {
            status = eval_pose_against_grid<false>(sh, gv, cand, killer);
        }
        if (status == PROP_REJECTED) return false;

        if (!half_angle_mode) {
            return status == PROP_SURVIVOR;
        }

        // Zero-tolerance exact GMP/MPFR confirmation against ALL periodic images & placed particles!
        const CertPose ca{x, y, t, chart_sign, 0};
        const double cutoff = 2.0 * sh.r_max + 1e-6;
        const double cutoff2 = cutoff * cutoff;
        if (!grid.use_grid) {
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    const double dx = static_cast<double>(sx) * grid.L;
                    const double dy = static_cast<double>(sy) * grid.L;
                    if (dx * dx + dy * dy > cutoff2) continue;
                    if (rsa_exact::exact_poses_overlap_strict(sh, ca, ca, sx, sy, grid.L) != 0) return false;
                }
            }
        }
        for (const auto& p : placed) {
            const CertPose cb{p.x, p.y, p.t, p.chart_sign, 0};
            if (grid.use_grid) {
                const int8_t sx = (p.x - x > grid.half_L) ? -1 : ((p.x - x < -grid.half_L) ? +1 : 0);
                const int8_t sy = (p.y - y > grid.half_L) ? -1 : ((p.y - y < -grid.half_L) ? +1 : 0);
                const double dx = (p.x - x) + static_cast<double>(sx) * grid.L;
                const double dy = (p.y - y) + static_cast<double>(sy) * grid.L;
                if (dx * dx + dy * dy > cutoff2) continue;
                if (rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, grid.L) != 0) return false;
            } else {
                for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                    for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                        const double dx = (p.x - x) + static_cast<double>(sx) * grid.L;
                        const double dy = (p.y - y) + static_cast<double>(sy) * grid.L;
                        if (dx * dx + dy * dy > cutoff2) continue;
                        if (rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, grid.L) != 0) return false;
                    }
                }
            }
        }
        return true;
    };

    // 1. Exact dyadic interior stencil: midpoint + {0.25, 0.5, 0.75}^d + {0.125, 0.875}^d
    if (test_point_strict_legal(0.5, 0.5, 0.5)) return true;
    static constexpr double kGrid3[3] = {0.25, 0.5, 0.75};
    const int nt3 = sh.is_centered_disk ? 1 : 3;
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int it = 0; it < nt3; ++it) {
                if (ix == 1 && iy == 1 && (sh.is_centered_disk || it == 1)) continue;
                if (test_point_strict_legal(kGrid3[ix], kGrid3[iy], kGrid3[it])) return true;
            }
        }
    }
    static constexpr double kGrid2[2] = {0.125, 0.875};
    const int nt2 = sh.is_centered_disk ? 1 : 2;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int it = 0; it < nt2; ++it) {
                if (test_point_strict_legal(kGrid2[ix], kGrid2[iy], kGrid2[it])) return true;
            }
        }
    }
    // 2. 64 deterministic Philox interior probe points (read-only witness search)
    const uint64_t diag_seed = (static_cast<uint64_t>(dv.ix) << 32) ^ static_cast<uint64_t>(dv.iy) ^
                               (static_cast<uint64_t>(dv.it) * 0x9e3779b97f4a7c15ULL);
    for (uint64_t k = 0; k < 64ULL; ++k) {
        uint64_t w0 = 0ULL, w1 = 0ULL, w2 = 0ULL, w3 = 0ULL;
        philox_u64_pair(diag_seed, k, 0xD1A60000ULL, w0, w1);
        philox_u64_pair(diag_seed, k, 0xD1A60001ULL, w2, w3);
        (void)w3;
        if (test_point_strict_legal(u64_to_unit_double(w0), u64_to_unit_double(w1), u64_to_unit_double(w2))) {
            return true;
        }
    }
    return false;
}

// Compute radially binned 2D structure factor S(k) on periodic torus [0, L)^2
inline std::vector<StructureFactorBin> compute_structure_factor_2d(
    const std::vector<DevicePose>& placed,
    double L,
    double k_max,
    int n_bins
) {
    std::vector<StructureFactorBin> bins(static_cast<size_t>(std::max(1, n_bins)));
    if (placed.empty() || !(k_max > 0.0) || n_bins <= 0) return bins;
    const double dk_lat = VX_TWO_PI / L;
    const int n_max = static_cast<int>(std::floor(k_max / dk_lat));
    const double bin_w = k_max / static_cast<double>(n_bins);
    const double inv_N = 1.0 / static_cast<double>(placed.size());

    std::vector<double> sum_k(static_cast<size_t>(n_bins), 0.0);
    std::vector<double> sum_S(static_cast<size_t>(n_bins), 0.0);
    std::vector<uint64_t> cnt(static_cast<size_t>(n_bins), 0ULL);

    // Half-plane of reciprocal lattice vectors (nx > 0, or nx == 0 && ny > 0) since S(-k) = S(k)
    for (int nx = 0; nx <= n_max; ++nx) {
        const int ny_start = (nx == 0) ? 1 : -n_max;
        for (int ny = ny_start; ny <= n_max; ++ny) {
            const double kx = dk_lat * static_cast<double>(nx);
            const double ky = dk_lat * static_cast<double>(ny);
            const double kmag = std::hypot(kx, ky);
            if (kmag <= 0.0 || kmag >= k_max) continue;
            const int b = std::min(n_bins - 1, static_cast<int>(kmag / bin_w));
            double re = 0.0, im = 0.0;
            for (const auto& p : placed) {
                const double ph = kx * p.x + ky * p.y;
                re += std::cos(ph);
                im -= std::sin(ph);
            }
            const double sk = (re * re + im * im) * inv_N;
            sum_k[static_cast<size_t>(b)] += kmag;
            sum_S[static_cast<size_t>(b)] += sk;
            cnt[static_cast<size_t>(b)] += 1ULL;
        }
    }
    for (int b = 0; b < n_bins; ++b) {
        const size_t idx = static_cast<size_t>(b);
        bins[idx].n_modes = cnt[idx];
        if (cnt[idx] > 0ULL) {
            bins[idx].k_mean = sum_k[idx] / static_cast<double>(cnt[idx]);
            bins[idx].S_k = sum_S[idx] / static_cast<double>(cnt[idx]);
        } else {
            bins[idx].k_mean = (static_cast<double>(b) + 0.5) * bin_w;
            bins[idx].S_k = 0.0;
        }
    }
    return bins;
}

// ============================================================================
// 8. Complete Unified GPU/CPU Voxel-Strict RSA Engine Entrypoint
// ============================================================================

struct UndecidedOverlap {};

inline bool require_decided_overlap(int verdict) {
    if (verdict < 0) throw UndecidedOverlap{};
    return verdict != 0;
}

inline VoxelRunResult run_voxel_strict_rsa_impl(const Shape2D& sh, const VoxelRunConfig& cfg) {
    const auto wall_t0 = std::chrono::steady_clock::now();

    VoxelRunResult res{};
    res.shape_name = sh.name;
    res.L = cfg.L;
    res.seed = cfg.seed;
    res.strict_cert_mode = cfg.strict_cert;
    res.rng_kind = cfg.rng_kind;

    const bool half_angle_mode = cfg.strict_cert;
    const bool strict_iv_mode = cfg.strict_cert;
    const double L = cfg.L;
    const double area_box = L * L;
    const int32_t n_charts = half_angle_mode ? sh.strict_n_charts() : 1;
    const double domain_theta_measure = sh.is_centered_disk
        ? 1.0
        : (half_angle_mode ? (static_cast<double>(n_charts) * VX_PI) : sh.theta_period);

    std::vector<DevicePose> placed;
    placed.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64);
    std::vector<double> insert_taus;
    insert_taus.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64);

    const int host_threads = std::max(1, cfg.host_threads);
    HostThreadPool pool(host_threads);

    HostCsrGrid grid;
    grid.init(L, sh.r_max);
    grid.rebuild(placed);

    auto strict_pair_overlap = [&](const DevicePose& a, const DevicePose& b, int sx, int sy) {
        {
            rsa_iv::FpuRoundUpGuard guard;
            const auto delta = [&](double x1, double x2, int shift) {
                return rsa_iv::add(rsa_iv::sub(Iv(x2), Iv(x1)), rsa_iv::mul(Iv(static_cast<double>(shift)), Iv(L)));
            };
            const Iv dx = delta(a.x, b.x, sx);
            const Iv dy = delta(a.y, b.y, sy);
            const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
            if (d2.lo > rsa_iv::sqr(rsa_iv::mul(Iv(2), Iv(sh.r_max))).hi) return false;
            const IvSinCos cs1 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(a.t), a.chart_sign);
            const IvSinCos cs2 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(b.t), b.chart_sign);
            const TriBool r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
            if (r == TriBool::CertainTrue) return true;
            if (r == TriBool::CertainFalse) return false;
        }
        const CertPose ca{a.x, a.y, a.t, a.chart_sign, 0};
        const CertPose cb{b.x, b.y, b.t, b.chart_sign, 0};
        return require_decided_overlap(rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, L));
    };

    // Helper: exact host pair overlap check (handles both Mode A and Mode B, including strict rational!)
    auto exact_host_pair_overlap = [&](const DevicePose& a, const DevicePose& b) -> bool {
        if (grid.use_grid) {
            const int8_t sx = (b.x - a.x > grid.half_L) ? -1 : ((b.x - a.x < -grid.half_L) ? +1 : 0);
            const int8_t sy = (b.y - a.y > grid.half_L) ? -1 : ((b.y - a.y < -grid.half_L) ? +1 : 0);
            const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
            const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
            if (!half_angle_mode && dx * dx + dy * dy >= (2.0 * sh.r_max + 1e-6) * (2.0 * sh.r_max + 1e-6)) return false;
            if (half_angle_mode) return strict_pair_overlap(a, b, sx, sy);
            const TriBool r = shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st);
            return r != TriBool::CertainFalse;
        }
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (half_angle_mode) {
                    if (strict_pair_overlap(a, b, sx, sy)) return true;
                } else {
                    const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
                    const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
                    if (shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st) != TriBool::CertainFalse) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    auto exact_host_against_all_placed = [&](const DevicePose& cand) -> bool {
        if (!grid.use_grid) {
            // Check self periodic overlap
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (half_angle_mode) {
                        if (strict_pair_overlap(cand, cand, sx, sy)) return true;
                    } else {
                        if (shape_overlap_tri_fp64(sh, sx * L, sy * L, cand.t, cand.ct, cand.st, cand.t, cand.ct, cand.st) != TriBool::CertainFalse) {
                            return true;
                        }
                    }
                }
            }
        }
        for (const auto& p : placed) {
            if (exact_host_pair_overlap(cand, p)) return true;
        }
        return false;
    };

    uint64_t global_prop_idx = 0ULL;
    uint64_t gross_proposals = 0;
    double tau_phys = 0.0;
    double kernel_ms_accum = 0.0;
    const uint32_t prefill_batch = cfg.prefill_batch_size ? cfg.prefill_batch_size : cfg.phase_a_batch_size;
#if defined(__CUDACC__)
    DeviceWorkspace local_workspace;
    auto& ws = cfg.workspace ? *cfg.workspace : local_workspace;
    if (cfg.use_gpu) ws.begin_shard(cfg.gpu_id, sh, std::max(prefill_batch, cfg.phase_a_batch_size));
#endif

    // Helper: run one deterministic speculative batch (on GPU when CUDA, on host otherwise)
    std::vector<ProposalCandidate> batch_cands;
    auto run_proposal_batch = [&](
        const DyadicVoxel* active_ptr,
        uint32_t n_active,
        uint8_t lx, uint8_t ly, uint8_t lt,
        uint32_t batch_sz,
        double rate_env,
        double tau_limit,
        std::vector<uint32_t>* out_accepted_voxels
    ) -> uint32_t {
        batch_cands.clear();
#if defined(__CUDACC__)
        if (cfg.use_gpu) {
            kernel_ms_accum += ws.propose(ws.grid_view(grid, placed), active_ptr, n_active,
                lx, ly, lt, cfg.seed, global_prop_idx, batch_sz, strict_iv_mode, cfg.rng_kind, batch_cands);
        } else
#endif
        {
            const auto gv = grid.view(placed);
            if (pool.size() <= 1 || batch_sz < 256u) {
                auto evaluate = [&]<bool Strict>() {
                    for (uint32_t k = 0; k < batch_sz; ++k) {
                        ProposalCandidate candidate{};
                        eval_batched_proposal_one<Strict>(sh, gv, active_ptr, n_active, lx, ly, lt,
                            cfg.seed, global_prop_idx + k, candidate, cfg.rng_kind);
                        if (candidate.status == PROP_SURVIVOR || candidate.status == PROP_AMBIGUOUS)
                            batch_cands.push_back(candidate);
                    }
                };
                if (strict_iv_mode) {
                    rsa_iv::FpuRoundUpGuard guard;
                    evaluate.template operator()<true>();
                } else {
                    evaluate.template operator()<false>();
                }
            } else {
                std::vector<std::vector<ProposalCandidate>> chunk_cands(static_cast<size_t>(pool.size()));
                const size_t used_p = pool.parallel_chunks(batch_sz, 128, [&](size_t cid, size_t k0, size_t k1) {
                    auto& out = chunk_cands[cid];
                    auto eval_range = [&]<bool Strict>() {
                        for (size_t k = k0; k < k1; ++k) {
                            ProposalCandidate candidate{};
                            eval_batched_proposal_one<Strict>(sh, gv, active_ptr, n_active, lx, ly, lt,
                                cfg.seed, global_prop_idx + static_cast<uint64_t>(k), candidate, cfg.rng_kind);
                            if (candidate.status == PROP_SURVIVOR || candidate.status == PROP_AMBIGUOUS)
                                out.push_back(candidate);
                        }
                    };
                    if (strict_iv_mode) {
                        rsa_iv::FpuRoundUpGuard guard;
                        eval_range.template operator()<true>();
                    } else {
                        eval_range.template operator()<false>();
                    }
                });
                size_t total_c = 0;
                for (size_t p = 0; p < used_p; ++p) total_c += chunk_cands[p].size();
                batch_cands.reserve(total_c);
                for (size_t p = 0; p < used_p; ++p) {
                    batch_cands.insert(batch_cands.end(), chunk_cands[p].begin(), chunk_cands[p].end());
                }
            }
        }

        // Resolve accepted proposals in their original counter order.
        std::vector<DevicePose> batch_accepted;
        uint32_t processed = 0u;
        auto survivor = batch_cands.cbegin();
        for (uint32_t k = 0; k < batch_sz; ++k) {
            const uint64_t pidx = global_prop_idx + static_cast<uint64_t>(k);
            const double u_exp = std::max(1e-16, 1.0 - u64_to_unit_double(cbrng_u64(cfg.seed, pidx, 7ULL, cfg.rng_kind)));
            const double dt = (-std::log(u_exp)) / std::max(1e-300, rate_env);
            if (tau_limit > 0.0 && tau_phys + dt > tau_limit) {
                tau_phys = tau_limit;
                ++processed; // this waiting-time stream value was examined and conditioned
                break;
            }
            tau_phys += dt;
            ++gross_proposals;
            ++processed;

            if (survivor == batch_cands.cend() || survivor->proposal_idx != pidx) continue;
            const auto& c = *survivor++;

            if (c.status == PROP_AMBIGUOUS) {
                ++res.n_ambiguous_proposals_resolved;
                if (exact_host_against_all_placed(c.pose)) continue;
            }

            // Check against earlier accepted survivors in THIS SAME batch (strictly ascending k!)
            bool conflict = false;
            for (const auto& prev : batch_accepted) {
                if (exact_host_pair_overlap(c.pose, prev)) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) continue;

            batch_accepted.push_back(c.pose);
            placed.push_back(c.pose);
            insert_taus.push_back(tau_phys);
            if (out_accepted_voxels) out_accepted_voxels->push_back(c.voxel_idx);
        }
        global_prop_idx += static_cast<uint64_t>(processed);
        if (!batch_accepted.empty()) {
            grid.rebuild(placed);
        }
        return static_cast<uint32_t>(batch_accepted.size());
    };

    // ------------------------------------------------------------------------
    // Stage 1: Counter-Indexed Batched Speculative Prefill
    // ------------------------------------------------------------------------
    // Continuous envelope used to set the finite-precision proposal clock: each chart covers t in [-1,1] with envelope density 2*dt,
    // so envelope measure = L^2 * (n_charts * 4) vs true Haar measure L^2 * (n_charts * pi).
    // Thinning rate = pi / 4 -> rate_env = L^2 * (4 / pi) for non-disk half-angle, or L^2 otherwise!
    const double prefill_rate_env = (!sh.is_centered_disk && half_angle_mode)
        ? (area_box * (4.0 / VX_PI))
        : area_box;

    const uint64_t pre_prop_start = gross_proposals;
    // On an empty grid every disk proposal reaches the serial conflict scan.
    // Use the larger transfer batch once its projected survivor count fits
    // within one ordinary batch. The prefill domain and rate stay fixed.
    uint32_t prefill_window = std::min(prefill_batch, cfg.phase_a_batch_size);
    while (tau_phys < cfg.tau_prefill) {
        const double rem_tau = cfg.tau_prefill - tau_phys;
        const double est_props = rem_tau * prefill_rate_env;
        const uint32_t bsz = std::max<uint32_t>(
            256u,
            std::min<uint32_t>(prefill_window,
                               static_cast<uint32_t>(std::min<double>(1e8, est_props + 64.0))));
        run_proposal_batch(nullptr, 0u, 0u, 0u, 0u, bsz, prefill_rate_env, cfg.tau_prefill, nullptr);
        if (batch_cands.size() * uint64_t(prefill_batch) <= uint64_t(bsz) * prefill_window)
            prefill_window = prefill_batch;
    }
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_proposals = gross_proposals - pre_prop_start;

    // ------------------------------------------------------------------------
    // Stage 2: Exact Dyadic 3D Voxel-Elimination Finisher (Tiers A + B + C)
    // ------------------------------------------------------------------------
    std::vector<CertLeaf> cert_leaves;
    bool strict_complete = false;

    if (!cfg.voxel_finish) {
        res.endpoint_status = "rejection_stall";
    } else {
        // Choose initial dyadic levels (power of 2 on every axis for exact partition!)
        int lx_i = static_cast<int>(std::ceil(std::log2(std::max(4.0, L / std::max(0.05, cfg.init_voxel_dx)))));
        lx_i = std::max(2, std::min(10, lx_i));
        uint8_t lx = static_cast<uint8_t>(lx_i);
        uint8_t ly = lx;
        uint8_t lt = sh.is_centered_disk ? 0u : static_cast<uint8_t>(std::max(2, std::min(7, cfg.init_lt)));

        const uint32_t nx0 = 1u << lx;
        const uint32_t ny0 = 1u << ly;
        const uint32_t nt_per_chart = 1u << lt;
        const uint32_t nt_tot = static_cast<uint32_t>(n_charts) * nt_per_chart;

        std::vector<DyadicVoxel> active;
        active.reserve(65536);

        const double column_cutoff = init_column_cutoff(sh, L, lx, strict_iv_mode);
#if defined(__CUDACC__)
        if (cfg.use_gpu) {
            kernel_ms_accum += ws.init_grid(ws.grid_view(grid, placed), nx0, ny0, nt_tot,
                lx, ly, lt, strict_iv_mode, column_cutoff, active, cert_leaves);
        } else
#endif
        {
            init_grid_host(sh, grid.view(placed), nx0, ny0, nt_tot, lx, ly, lt,
                           strict_iv_mode, column_cutoff, active, cert_leaves, &pool);
        }

        uint64_t peak_vox = active.size();
        const uint64_t vox_prop_start = gross_proposals;
        int level = 0;
        bool aborted = false;
        bool in_narrow_rescue = false;

        std::vector<DyadicVoxel> next_active;
        std::vector<uint8_t> killed_flags;
        std::vector<CertLeaf> tmp_leaves;

        // Increase the number of proposals on small active sets. Each proposal
        // still uses the active measure for its waiting time and sampling law.
        auto phase_a_max_streak = [&](size_t n_act, int eff_depth, bool rescue_active) noexcept -> uint64_t {
            uint64_t ms = std::max<uint64_t>(2048ULL, std::min<uint64_t>(65536ULL, 4ULL * n_act));
            if (n_act <= 128) ms = std::max<uint64_t>(1024ULL, 16ULL * n_act);
            if (cfg.narrow_pocket_rescue && n_act <= 64) {
                if (eff_depth >= 16 || rescue_active) ms = std::max<uint64_t>(ms, 32768ULL);
                if (n_act <= 16 && (eff_depth >= 20 || rescue_active)) ms = std::max<uint64_t>(ms, 131072ULL);
                if (n_act <= 4 && (eff_depth >= 24 || rescue_active)) ms = std::max<uint64_t>(ms, 262144ULL);
            }
            return ms;
        };

        // Record the remaining cells separately from certified leaves.
        auto run_residual_diagnostics = [&](const std::vector<DyadicVoxel>& rem, uint8_t rlx, uint8_t rly, uint8_t rlt) {
            if (rem.empty()) return;
            const size_t n_rem = rem.size();
            std::vector<uint8_t> is_live(n_rem, 0u);
            pool.parallel_chunks(n_rem, 1, [&](size_t /*cid*/, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if (diagnose_residual_voxel_exact(sh, grid, placed, rem[i], rlx, rly, rlt, half_angle_mode)) {
                        is_live[i] = 1u;
                    }
                }
            });
            for (size_t i = 0; i < n_rem; ++i) {
                if (is_live[i]) ++res.deep_live_witness_voxels;
                else ++res.deep_tight_undecided_voxels;
            }
        };

        // Keep input order when pruning: voxel indices drive subsequent counter-based sampling.
        auto prune_tier_a = [&](std::vector<DyadicVoxel>& cells, uint8_t xbits, uint8_t ybits,
                                uint8_t tbits, int32_t min_pid) {
#if defined(__CUDACC__)
            if (cfg.use_gpu && cells.size() >= 512) {
                kernel_ms_accum += ws.prune<false>(ws.grid_view(grid, placed), cells, xbits, ybits,
                    tbits, cfg.strict_cert, min_pid, killed_flags, tmp_leaves);
                size_t kept = 0;
                for (size_t i = 0; i < cells.size(); ++i) {
                    if (!killed_flags[i]) cells[kept++] = cells[i];
                    else if (cfg.strict_cert) cert_leaves.push_back(tmp_leaves[i]);
                }
                cells.resize(kept);
                return;
            }
#endif
            const auto gv = grid.view(placed);
            const size_t n_cells = cells.size();
            if (pool.size() <= 1 || n_cells < 128) {
                size_t kept = 0;
                if (cfg.strict_cert) {
                    rsa_iv::FpuRoundUpGuard guard;
                    for (const auto v : cells) {
                        CertLeaf leaf{};
                        if (tier_a_single_owner_kill_iv(sh, gv, v, xbits, ybits, tbits, true, min_pid, leaf))
                            cert_leaves.push_back(leaf);
                        else cells[kept++] = v;
                    }
                } else {
                    for (const auto v : cells)
                        if (!tier_a_single_owner_kill_fp64(sh, gv, v, xbits, ybits, tbits, min_pid))
                            cells[kept++] = v;
                }
                cells.resize(kept);
                return;
            }
            killed_flags.assign(n_cells, 0u);
            if (cfg.strict_cert) tmp_leaves.resize(n_cells);
            pool.parallel_chunks(n_cells, 64, [&](size_t /*cid*/, size_t b, size_t e) {
                if (cfg.strict_cert) {
                    rsa_iv::FpuRoundUpGuard guard;
                    for (size_t i = b; i < e; ++i) {
                        CertLeaf leaf{};
                        if (tier_a_single_owner_kill_iv(sh, gv, cells[i], xbits, ybits, tbits, true, min_pid, leaf)) {
                            killed_flags[i] = 1u;
                            tmp_leaves[i] = leaf;
                        }
                    }
                } else {
                    for (size_t i = b; i < e; ++i) {
                        if (tier_a_single_owner_kill_fp64(sh, gv, cells[i], xbits, ybits, tbits, min_pid)) {
                            killed_flags[i] = 1u;
                        }
                    }
                }
            });
            size_t kept = 0;
            for (size_t i = 0; i < n_cells; ++i) {
                if (killed_flags[i]) {
                    if (cfg.strict_cert) cert_leaves.push_back(tmp_leaves[i]);
                } else {
                    cells[kept++] = cells[i];
                }
            }
            cells.resize(kept);
        };

        while (!active.empty()) {
            // Sort active voxels by 3D Morton Z-order key (with exact tiebreak) for L2 cache locality!
            if (active.size() > 64) {
                std::sort(active.begin(), active.end(), [](const DyadicVoxel& a, const DyadicVoxel& b) {
                    const uint64_t ma = morton3d(a.ix, a.iy, a.it);
                    const uint64_t mb = morton3d(b.ix, b.iy, b.it);
                    if (ma != mb) return ma < mb;
                    return std::tie(a.ix, a.iy, a.it) < std::tie(b.ix, b.iy, b.it);
                });
            }

            // ----------------------------------------------------------------
            // Phase A: Counter-Indexed Batched Speculative Sampling
            // ----------------------------------------------------------------
            const int32_t n_at_level_start = static_cast<int32_t>(placed.size());
            const double vox_dx = L * std::ldexp(1.0, -static_cast<int>(lx));
            const double vox_dy = L * std::ldexp(1.0, -static_cast<int>(ly));
            const double vox_dt_env = sh.is_centered_disk
                ? 1.0
                : (half_angle_mode ? std::ldexp(4.0, -static_cast<int>(lt)) // 2 * (2 / 2^lt) = 4 / 2^lt
                                   : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));

            uint64_t streak = 0ULL;
            uint64_t max_streak = phase_a_max_streak(active.size(), level, in_narrow_rescue);

            while (!active.empty() && streak < max_streak) {
                const double env_vol = static_cast<double>(active.size()) * vox_dx * vox_dy * vox_dt_env;
                const double rate_env = env_vol / domain_theta_measure;
                const uint32_t bsz = std::max<uint32_t>(
                    512u,
                    std::min<uint32_t>(cfg.phase_a_batch_size, static_cast<uint32_t>(max_streak - streak + 511ULL)));
                const uint32_t n_acc = run_proposal_batch(
                    active.data(), static_cast<uint32_t>(active.size()),
                    lx, ly, lt, bsz, rate_env, -1.0, nullptr);
                if (n_acc > 0u) {
                    streak = 0ULL;
                    // Immediately prune voxels killed by newly inserted particles
                    const int32_t new_min_pid = static_cast<int32_t>(placed.size()) - static_cast<int32_t>(n_acc);
                    prune_tier_a(active, lx, ly, lt, new_min_pid);

                    max_streak = phase_a_max_streak(active.size(), level, in_narrow_rescue);
                } else {
                    streak += bsz;
                }
            }
            if (active.empty()) break;

            // ----------------------------------------------------------------
            // Tier B: Multi-Body Affine Farkas + 4-Corner Convexity + Private DFS
            // ----------------------------------------------------------------
            const bool run_tier_b = (sh.n_prims > 4)
                ? ((level >= 10 && active.size() <= 8192) || active.size() <= 1024 || level >= 14)
                : ((level >= 6) || (active.size() <= 2048) || (active.size() >= 32768));
            if (run_tier_b) {
                const CsrGridView gv = grid.view(placed);
                const size_t na = active.size();
                killed_flags.assign(na, 0u);
                if (cfg.strict_cert) tmp_leaves.resize(na);

#if defined(__CUDACC__)
                if (cfg.use_gpu && na >= 256) {
                    kernel_ms_accum += ws.prune<true>(ws.grid_view(grid, placed), active, lx, ly, lt,
                                                 cfg.strict_cert, 0, killed_flags, tmp_leaves);
                } else
#endif
                {
                    pool.parallel_chunks(na, 32, [&](size_t /*cid*/, size_t b, size_t e) {
                        rsa_iv::FpuRoundUpGuard guard;
                        for (size_t i = b; i < e; ++i) {
                            CertLeaf lf{};
                            bool dead = tier_b_four_corner_kill_iv(sh, gv, active[i], lx, ly, lt, half_angle_mode, lf);
                            if (!dead) {
                                dead = tier_b_farkas_kill_iv(sh, gv, active[i], lx, ly, lt, half_angle_mode, lf);
                            }
                            if (dead) {
                                killed_flags[i] = 1u;
                                if (cfg.strict_cert) tmp_leaves[i] = lf;
                            }
                        }
                    });
                }


                size_t kept = 0;
                for (size_t i = 0; i < na; ++i) {
                    if (killed_flags[i]) {
                        if (cfg.strict_cert) cert_leaves.push_back(tmp_leaves[i]);
                    } else {
                        active[kept++] = active[i];
                    }
                }
                active.resize(kept);
                if (active.empty()) break;

                // Adaptive bounded private DFS on persistent sheets (deterministic parallel,
                // thread-count independent leaf order, lifts rigid 4096/budget=31 ceilings!)
                const int dfs_min_level = (sh.n_prims > 4) ? 9 : 8;
                if (level >= dfs_min_level && active.size() <= 32768) {
                    int dfs_budget = 15;
                    int dfs_max_depth = 4;
                    if (active.size() <= 64) {
                        dfs_budget = 255;
                        dfs_max_depth = 12;
                    } else if (active.size() <= 512) {
                        dfs_budget = 127;
                        dfs_max_depth = 10;
                    } else if (active.size() <= 4096) {
                        dfs_budget = 63;
                        dfs_max_depth = 8;
                    }
                    const size_t n_dfs = active.size();
                    std::vector<uint8_t> dfs_killed(n_dfs, 0u);
                    std::vector<std::vector<CertLeaf>> dfs_out(cfg.strict_cert ? n_dfs : 0);
                    pool.parallel_chunks(n_dfs, 8, [&](size_t /*cid*/, size_t b, size_t e) {
                        rsa_iv::FpuRoundUpGuard guard;
                        std::vector<CertLeaf> local_sub;
                        for (size_t i = b; i < e; ++i) {
                            local_sub.clear();
                            int budget = dfs_budget;
                            if (private_dfs_prove_voxel(sh, gv, active[i], lx, ly, lt, half_angle_mode,
                                                        budget, 0, dfs_max_depth, local_sub, true)) {
                                dfs_killed[i] = 1u;
                                if (cfg.strict_cert) dfs_out[i] = std::move(local_sub);
                            }
                        }
                    });
                    size_t kept2 = 0;
                    for (size_t i = 0; i < n_dfs; ++i) {
                        if (dfs_killed[i]) {
                            if (cfg.strict_cert) {
                                cert_leaves.insert(cert_leaves.end(), dfs_out[i].begin(), dfs_out[i].end());
                            }
                        } else {
                            active[kept2++] = active[i];
                        }
                    }
                    active.resize(kept2);
                    if (active.empty()) break;
                }
            }

            // ----------------------------------------------------------------
            // Tier C Cutoff / Single-Axis Equal-Volume Dyadic Subdivision (2x)
            // ----------------------------------------------------------------
            const bool can_split_further = (lx < 30u || ly < 30u || (!sh.is_centered_disk && lt < 30u));
            bool deep_hit = !can_split_further;
            if (!deep_hit && level >= cfg.max_voxel_levels) {
                if (cfg.narrow_pocket_rescue &&
                    ((!in_narrow_rescue && active.size() <= 64) ||
                     (in_narrow_rescue && active.size() <= 128 && res.narrow_rescue_rounds < 48ULL))) {
                    in_narrow_rescue = true;
                    ++res.narrow_rescue_rounds;
                } else {
                    deep_hit = true;
                }
            }
            if (deep_hit) {
                if (cfg.strict_cert) {
                    // Deterministic parallel Tier C exact GMP/MPFR resolution!
                    const size_t n_tc = active.size();
                    std::vector<uint8_t> tc_killed(n_tc, 0u);
                    std::vector<std::vector<CertLeaf>> tc_out(n_tc);
                    pool.parallel_chunks(n_tc, 1, [&](size_t /*cid*/, size_t b, size_t e) {
                        for (size_t i = b; i < e; ++i) {
                            std::vector<CertLeaf> ex_sub;
                            if (tier_c_resolve_leaf_exact_gmp(sh, grid, placed, active[i], lx, ly, lt, 0, 6, ex_sub)) {
                                tc_killed[i] = 1u;
                                tc_out[i] = std::move(ex_sub);
                            }
                        }
                    });
                    std::vector<DyadicVoxel> still_alive;
                    for (size_t i = 0; i < n_tc; ++i) {
                        if (tc_killed[i]) {
                            cert_leaves.insert(cert_leaves.end(), tc_out[i].begin(), tc_out[i].end());
                        } else {
                            still_alive.push_back(active[i]);
                        }
                    }
                    active.swap(still_alive);
                    if (active.empty()) break;
                }
                // Diagnostic hits do not change the incomplete verdict.
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }

            // Choose optimal single split axis minimizing max displacement delta (up to 30 bits/axis)
            const double hx = 0.5 * vox_dx;
            const double hy = 0.5 * vox_dy;
            const double hxy = std::hypot(hx, hy);
            const double red_x = (lx < 30u) ? (hxy - std::hypot(0.5 * hx, hy)) : -1.0;
            const double red_y = (ly < 30u) ? (hxy - std::hypot(hx, 0.5 * hy)) : -1.0;
            const double ht_eff = sh.is_centered_disk
                ? 0.0
                : (half_angle_mode ? std::ldexp(2.0, -static_cast<int>(lt))
                                   : (0.5 * sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));
            const double red_t = (sh.is_centered_disk || lt >= 30u)
                ? -1.0
                : (sh.r_core_max * 0.5 * ht_eff);

            int axis = -1;
            double best_red = -1.0;
            if (red_x > best_red) { best_red = red_x; axis = 0; }
            if (red_y > best_red) { best_red = red_y; axis = 1; }
            if (red_t > best_red) { best_red = red_t; axis = 2; }
            if (axis < 0) {
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }

            const uint8_t nlx = (axis == 0) ? static_cast<uint8_t>(lx + 1u) : lx;
            const uint8_t nly = (axis == 1) ? static_cast<uint8_t>(ly + 1u) : ly;
            const uint8_t nlt = (axis == 2) ? static_cast<uint8_t>(lt + 1u) : lt;

            // Expand into 2x children and prune via Tier A (GPU kernel when CUDA, host Iv otherwise!)
            next_active.clear();
            const size_t n_children = active.size() * 2;
            if (n_children > cfg.max_active_voxels) {
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }
            next_active.reserve(n_children);
            for (const auto& pv : active) {
                DyadicVoxel c0 = pv, c1 = pv;
                if (axis == 0) { c0.ix = (pv.ix << 1); c1.ix = c0.ix | 1u; }
                else if (axis == 1) { c0.iy = (pv.iy << 1); c1.iy = c0.iy | 1u; }
                else { c0.it = (pv.it << 1); c1.it = c0.it | 1u; }
                next_active.push_back(c0);
                next_active.push_back(c1);
            }

            prune_tier_a(next_active, nlx, nly, nlt, 0);
            active.swap(next_active);
            lx = nlx; ly = nly; lt = nlt;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
            (void)n_at_level_start;
        }

        res.voxel_proposals = gross_proposals - vox_prop_start;
        res.surviving_voxels = active.size();
        res.peak_voxels = peak_vox;
        res.final_level = level;
        strict_complete = (!aborted && active.empty());
    }

    // ------------------------------------------------------------------------
    // Stage 3: Exhaustive Zero-Overlap Audit & Strict Certificate Emission
    // ------------------------------------------------------------------------
    res.final_accepted = static_cast<int>(placed.size());
    res.voxel_inserted = res.final_accepted - res.prefill_accepted;
    res.final_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
    res.gross_proposals = gross_proposals;
    res.accepted_moves = static_cast<uint64_t>(placed.size());

    std::atomic<int> ov_atom{0};
    const size_t n_pl = placed.size();
    if (half_angle_mode) {
        std::vector<std::vector<std::array<int, 4>>> ambig_chunks(static_cast<size_t>(pool.size()));
        const size_t used_p = pool.parallel_chunks(n_pl, 16, [&](size_t cid, size_t i0, size_t i1) {
            rsa_iv::FpuRoundUpGuard guard;
            const Iv cutoff2 = rsa_iv::sqr(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)));
            int local_ov = 0;
            auto& amb = ambig_chunks[cid];
            for (size_t i = i0; i < i1; ++i) {
                const auto& a = placed[i];
                const IvSinCos cs1 = sh.is_centered_disk
                    ? IvSinCos{Iv(1.0), Iv(0.0)}
                    : rsa_iv::half_angle_sincos(Iv(a.t), a.chart_sign);
                for (size_t j = i + 1; j < n_pl; ++j) {
                    const auto& b = placed[j];
                    auto check_img = [&](int sx, int sy) -> bool {
                        const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(b.x), Iv(a.x)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
                        const Iv dx2 = rsa_iv::sqr(dx);
                        if (dx2.lo > cutoff2.hi) return false;
                        const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(b.y), Iv(a.y)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));
                        if (rsa_iv::add(dx2, rsa_iv::sqr(dy)).lo > cutoff2.hi) return false;
                        const IvSinCos cs2 = sh.is_centered_disk
                            ? IvSinCos{Iv(1.0), Iv(0.0)}
                            : rsa_iv::half_angle_sincos(Iv(b.t), b.chart_sign);
                        const TriBool r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
                        if (r == TriBool::CertainTrue) { ++local_ov; return true; }
                        if (r == TriBool::Ambiguous) amb.push_back({static_cast<int>(i), static_cast<int>(j), sx, sy});
                        return false;
                    };
                    if (grid.use_grid) {
                        const int8_t sx = (b.x - a.x > grid.half_L) ? -1 : ((b.x - a.x < -grid.half_L) ? +1 : 0);
                        const int8_t sy = (b.y - a.y > grid.half_L) ? -1 : ((b.y - a.y < -grid.half_L) ? +1 : 0);
                        check_img(sx, sy);
                    } else {
                        bool hit = false;
                        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim && !hit; ++sx) {
                            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim && !hit; ++sy) {
                                hit = check_img(sx, sy);
                            }
                        }
                    }
                }
            }
            if (local_ov > 0) ov_atom.fetch_add(local_ov, std::memory_order_relaxed);
        });
        // Resolve any ambiguous pairs outside FpuRoundUpGuard in exact GMP/MPFR
        for (size_t p = 0; p < used_p; ++p) {
            for (const auto& q : ambig_chunks[p]) {
                const auto& a = placed[static_cast<size_t>(q[0])];
                const auto& b = placed[static_cast<size_t>(q[1])];
                const CertPose ca{a.x, a.y, a.t, a.chart_sign, 0};
                const CertPose cb{b.x, b.y, b.t, b.chart_sign, 0};
                if (require_decided_overlap(rsa_exact::exact_poses_overlap_strict(sh, ca, cb, q[2], q[3], L))) {
                    ov_atom.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    } else {
        pool.parallel_chunks(n_pl, 16, [&](size_t /*cid*/, size_t i0, size_t i1) {
            int local_ov = 0;
            for (size_t i = i0; i < i1; ++i) {
                for (size_t j = i + 1; j < n_pl; ++j) {
                    if (exact_host_pair_overlap(placed[i], placed[j])) ++local_ov;
                }
            }
            if (local_ov > 0) ov_atom.fetch_add(local_ov, std::memory_order_relaxed);
        });
    }
    const int ov = ov_atom.load(std::memory_order_relaxed);
    res.overlap_pairs = ov;

    // Certificate stats & optional binary *.rsa_cert write
    if (cfg.strict_cert && strict_complete && ov == 0) {
        for (const auto& lf : cert_leaves) {
            const WitnessKind wk = static_cast<WitnessKind>(lf.witness_kind);
            if (wk == WitnessKind::SingleOwner) ++res.n_single_owner_leaves;
            else if (wk == WitnessKind::MultiBodyFarkas) ++res.n_farkas_leaves;
            else if (wk == WitnessKind::FourCornerConvex) ++res.n_corner_leaves;
            else if (wk == WitnessKind::ExactRationalFallback) ++res.n_exact_fallback_leaves;
        }
        res.n_cert_leaves = cert_leaves.size();

        // Independently verify exact dyadic partition right before writing
        std::string part_err;
        const bool part_ok = rsa_exact::verify_exact_dyadic_partition(
            cert_leaves, static_cast<uint32_t>(n_charts), sh.is_centered_disk != 0, part_err);

        std::vector<CertPose> cposes;
        cposes.reserve(placed.size());
        for (const auto& p : placed) cposes.push_back(CertPose{p.x, p.y, p.t, p.chart_sign, 0});

        CertHeader hdr{};
        std::memcpy(hdr.magic, "RSACERT2", 8);
        hdr.version = 1u;
        hdr.n_charts = static_cast<uint32_t>(n_charts);
        hdr.is_centered_disk = sh.is_centered_disk;
        hdr.shape_bytes = sizeof(Shape2D);
        hdr.L = L;
        hdr.seed = cfg.seed;
        hdr.n_placed = static_cast<uint32_t>(cposes.size());
        hdr.n_leaves = static_cast<uint64_t>(cert_leaves.size());
        hdr.n_single_owner_leaves = res.n_single_owner_leaves;
        hdr.n_farkas_leaves = res.n_farkas_leaves;
        hdr.n_corner_leaves = res.n_corner_leaves;
        hdr.n_exact_fallback_leaves = res.n_exact_fallback_leaves;
        hdr.final_coverage = res.final_coverage;

        if (!cfg.cert_out_path.empty()) {
            if (!rsa_exact::write_rsa_cert_file(cfg.cert_out_path, hdr, sh, cposes, cert_leaves,
                                                &res.cert_sha256, &res.cert_bytes)) {
                throw std::runtime_error("certificate write failed: " + cfg.cert_out_path);
            }
        } else {
            const auto bytes = rsa_exact::serialize_rsa_cert(hdr, sh, cposes, cert_leaves);
            res.cert_bytes = bytes.size();
            res.cert_sha256 = rsa_devices::Sha256::hash_bytes(bytes.data(), bytes.size());
        }

        // Note: STRICT_SATURATED requires full partition + zero overlap + zero surviving voxels!
        if (part_ok) {
            res.zero_tolerance_verified = true;
            res.endpoint_status = "STRICT_SATURATED";
        } else {
            res.zero_tolerance_verified = false;
            res.endpoint_status = "voxel_incomplete";
        }
    } else if (!cfg.voxel_finish) {
        res.endpoint_status = "rejection_stall";
    } else if (strict_complete && ov == 0) {
        res.endpoint_status = "voxel_eliminated_fp64";
    } else {
        res.endpoint_status = "voxel_incomplete";
    }

    // ------------------------------------------------------------------------
    // Stage 4: Built-In Pure C++ Physics Observables (theta(tau) up to 1e12, S(k))
    // ------------------------------------------------------------------------
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) -> double {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = qtau(0.90);
        res.tau_95 = qtau(0.95);
        res.tau_99 = qtau(0.99);
        res.tau_last = insert_taus.back();

        static constexpr double kTauGrid[] = {
            1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12
        };
        for (double tm : kTauGrid) {
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            const size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_milestones.push_back({tm, (static_cast<double>(cnt) * sh.area) / area_box});
        }
    }

    if (cfg.compute_structure_factor) {
        res.structure_factor = compute_structure_factor_2d(placed, L, cfg.sk_k_max, cfg.sk_n_bins);
    }

    if (cfg.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) res.poses.push_back(CertPose{p.x, p.y, p.t, p.chart_sign, 0});
    }

    const auto wall_t1 = std::chrono::steady_clock::now();
    res.wall_ms = std::max(1e-6, std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count());
#if defined(__CUDACC__)
    local_workspace.release();
#endif
    res.kernel_ms = kernel_ms_accum;
    const double wall_s = res.wall_ms / 1000.0;
    res.gross_proposals_per_sec = static_cast<double>(res.gross_proposals) / wall_s;
    res.accepted_moves_per_sec = static_cast<double>(res.accepted_moves) / wall_s;
    return res;
}

inline VoxelRunResult run_voxel_strict_rsa(const Shape2D& sh, const VoxelRunConfig& cfg) {
    try {
        return run_voxel_strict_rsa_impl(sh, cfg);
    } catch (const UndecidedOverlap&) {
        VoxelRunResult res{};
        res.shape_name = sh.name;
        res.L = cfg.L;
        res.seed = cfg.seed;
        res.strict_cert_mode = cfg.strict_cert;
        res.rng_kind = cfg.rng_kind;
        res.endpoint_status = "voxel_undecided";
        return res;
    }
}

#endif // !defined(__CUDA_ARCH__)

} // namespace rsa_voxel
