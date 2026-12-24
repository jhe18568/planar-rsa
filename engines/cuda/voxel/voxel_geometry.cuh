#pragma once

// ============================================================================
// GPU-STRICT-2D: Unified 2D Shape Geometry, double-double + Iv Trig,
//                Zero-Register-Spill Gauss-Map Merge, & Tri-State Exact PD
//
// Dual-target header for:
//   - CUDA GPU: nvcc -arch=native -O3 --fmad=false -std=c++20
//   - Host CPU: g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20
//
// Hard invariants:
//   - Zero x87 long double in any device/shared path
//   - Zero std::vector / dynamic allocation in any __device__ / VX_HD function
//   - Zero per-thread double[MAX_ARCS] arrays in Gauss-map support merge
//   - Compact Shape2D (< 32 KB) fits directly in __constant__ memory
// ============================================================================

#include "../include/iv_math.cuh"

#include <cstdint>
#include <cstring>

#if !defined(__CUDA_ARCH__)
#include <algorithm>
#include <array>
#include <cctype>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#endif

#if defined(__CUDACC__)
#define VX_HD __host__ __device__
#define VX_INLINE inline
#define VX_NOINLINE __noinline__ inline
#else
#define VX_HD
#define VX_INLINE inline
#define VX_NOINLINE inline
#endif

namespace rsa_voxel {

using rsa_iv::Iv;
using rsa_iv::IvSinCos;
using rsa_iv::IvVec2;

static constexpr int MAX_ARCS = 64;
static constexpr int MAX_PRIMS = 160;
static constexpr int MAX_CLUSTERS = 48;
static constexpr int MAX_POLY_VERTS_TOTAL = 256;
static constexpr int MAX_SINGLE_POLY_VERTS = 64;

static constexpr double VX_PI = 3.141592653589793238462643383279502884;
static constexpr double VX_TWO_PI = 6.283185307179586476925286766559005768;
static constexpr double VX_HALF_PI = 1.570796326794896619231321691639751442;
static constexpr double VX_FP_GUARD = 128.0 * 2.220446049250313080847263336181640625e-16;

VX_HD VX_INLINE double vx_roundoff(double scale) noexcept {
    return VX_FP_GUARD * scale + 64.0 * 4.940656458412465441765687928682213724e-324;
}

// ============================================================================
// 1. Strict FMA-Based Double-Double (dd_math)
//    Replaces x87 80-bit long double everywhere in rotation verification.
//    NOTE: dd_math runs in FE_TONEAREST (outside FpuRoundUpGuard on CPU);
//          inside FpuRoundUpGuard / strict mode, use certified sincos_point_iv!
// ============================================================================

namespace dd_math {

struct DD {
    double hi;
    double lo;
};

VX_HD VX_INLINE double fma_rn(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return ::fma(a, b, c);
#endif
}

VX_HD VX_INLINE double add_rn(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

VX_HD VX_INLINE double sub_rn(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

VX_HD VX_INLINE double mul_rn(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

VX_HD VX_INLINE double div_rn(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

VX_HD VX_INLINE DD two_sum(double a, double b) noexcept {
    const double s = add_rn(a, b);
    const double v = sub_rn(s, a);
    const double e = add_rn(sub_rn(a, sub_rn(s, v)), sub_rn(b, v));
    return {s, e};
}

VX_HD VX_INLINE DD quick_two_sum(double a, double b) noexcept {
    const double s = add_rn(a, b);
    const double e = sub_rn(b, sub_rn(s, a));
    return {s, e};
}

VX_HD VX_INLINE DD two_prod(double a, double b) noexcept {
    const double p = mul_rn(a, b);
    const double e = fma_rn(a, b, -p);
    return {p, e};
}

VX_HD VX_INLINE DD dd_add(DD a, DD b) noexcept {
    const DD s = two_sum(a.hi, b.hi);
    const DD t = two_sum(a.lo, b.lo);
    const DD c = quick_two_sum(s.hi, add_rn(s.lo, t.hi));
    return quick_two_sum(c.hi, add_rn(c.lo, t.lo));
}

VX_HD VX_INLINE DD dd_sub(DD a, DD b) noexcept {
    return dd_add(a, {-b.hi, -b.lo});
}

VX_HD VX_INLINE DD dd_mul(DD a, DD b) noexcept {
    const DD p = two_prod(a.hi, b.hi);
    const double c = add_rn(p.lo, add_rn(mul_rn(a.hi, b.lo), mul_rn(a.lo, b.hi)));
    return quick_two_sum(p.hi, c);
}

VX_HD VX_INLINE DD dd_div_d(DD a, double b) noexcept {
    const double q1 = div_rn(a.hi, b);
    const DD p = two_prod(q1, b);
    const DD r = dd_sub(a, p);
    const double q2 = div_rn(r.hi, b);
    return quick_two_sum(q1, q2);
}

// High-precision (~105-bit) sin/cos for |angle| <= 8.0 via 4 halvings + degree-23 Taylor
// + 4 double-angle doublings. Zero libm calls, zero x87 long double, device compatible.
VX_HD VX_INLINE void dd_sincos(double angle, double& c_out, double& s_out) noexcept {
    // 4 exact halvings: t = angle / 16 -> |t| <= 0.5
    const DD t{mul_rn(angle, 0.0625), 0.0};
    const DD neg_t2 = dd_mul({-t.hi, -t.lo}, t);
    DD ct{1.0, 0.0};
    DD st = t;
    DD c = ct;
    DD s = st;
    for (int k = 1; k <= 12; ++k) {
        ct = dd_div_d(dd_mul(ct, neg_t2), static_cast<double>((2 * k - 1) * (2 * k)));
        st = dd_div_d(dd_mul(st, neg_t2), static_cast<double>((2 * k) * (2 * k + 1)));
        c = dd_add(c, ct);
        s = dd_add(s, st);
    }
    for (int k = 0; k < 4; ++k) {
        const DD sc = dd_mul(s, c);
        const DD next_s{mul_rn(2.0, sc.hi), mul_rn(2.0, sc.lo)};
        const DD c2 = dd_mul(c, c);
        const DD s2 = dd_mul(s, s);
        c = dd_sub(c2, s2);
        s = next_s;
    }
    c_out = c.hi;
    s_out = s.hi;
}

// Device-compatible replacement for cover_rotation_bound (runs in FE_TONEAREST!).
VX_HD VX_INLINE bool cover_rotation_bound_dd(double angle, double ct, double st) noexcept {
    if (!(rsa_iv::detail::abs_d(angle) <= 8.0)) return false;
    double c_ref = 0.0, s_ref = 0.0;
    dd_sincos(angle, c_ref, s_ref);
    constexpr double eps = 8.0 * 2.220446049250313080847263336181640625e-16;
    return (rsa_iv::detail::abs_d(c_ref - ct) <= eps) &&
           (rsa_iv::detail::abs_d(s_ref - st) <= eps);
}

} // namespace dd_math

// ============================================================================
// 2. Certified Outward-Rounded sincos_iv (Zero libm Trust, Runs in FE_UPWARD!)
//    Reuses rsa_iv::constants::INV_FACT_DN/UP & EXP_REM_COEFF_UP directly.
// ============================================================================

namespace iv_trig {

// Certified scalar sin/cos for |x| <= 8.0 via exact power-of-2 halvings (|t| <= 0.25),
// degree-12/13 unrolled Taylor series with rigorous Lagrange remainder, and interval doublings.
VX_HD VX_INLINE IvSinCos sincos_point_small_iv(double x) noexcept {
    if (rsa_iv::detail::isnan_d(x) || rsa_iv::detail::isinf_d(x)) {
        return IvSinCos{Iv::nan(), Iv::nan()};
    }
    if (x == 0.0) return IvSinCos{Iv(1.0, 1.0), Iv(0.0, 0.0)};

    // Use 4 halvings (2^-4 = 0.0625) when |x| <= 4.0 (covers [-pi, pi] at 2x tighter width!),
    // else 5 halvings (2^-5 = 0.03125) for 4.0 < |x| <= 8.0. Both keep |t| <= 0.25!
    const bool use4 = (rsa_iv::detail::abs_d(x) <= 4.0);
    const double scale = use4 ? 0.0625 : 0.03125;
    const int n_dbl = use4 ? 4 : 5;
    const double t_val = rsa_iv::detail::mul_rd(x, scale);
    const double t_hi = rsa_iv::detail::mul_ru(x, scale);
    const Iv t(t_val, t_hi);
    const Iv u = rsa_iv::sqr(t); // u = t^2 in [0, 1/16]

    // cos(t) = 1 - u/2! + u^2/4! - u^3/6! + u^4/8! - u^5/10! + u^6/12! + R_c
    // Unrolled Horner using scalar constants (zero device constexpr array issues in CUDA 12.6!)
    Iv pc(rsa_iv::constants::INV_FACT_12_DN, rsa_iv::constants::INV_FACT_12_UP);
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_10_DN, rsa_iv::constants::INV_FACT_10_UP), rsa_iv::mul(u, pc));
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_8_DN,  rsa_iv::constants::INV_FACT_8_UP),  rsa_iv::mul(u, pc));
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_6_DN,  rsa_iv::constants::INV_FACT_6_UP),  rsa_iv::mul(u, pc));
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_4_DN,  rsa_iv::constants::INV_FACT_4_UP),  rsa_iv::mul(u, pc));
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_2_DN,  rsa_iv::constants::INV_FACT_2_UP),  rsa_iv::mul(u, pc));
    pc = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_0_DN,  rsa_iv::constants::INV_FACT_0_UP),  rsa_iv::mul(u, pc));

    // sin(t)/t = 1 - u/3! + u^2/5! - u^3/7! + u^4/9! - u^5/11! + u^6/13! + R_s
    Iv ps(rsa_iv::constants::INV_FACT_13_DN, rsa_iv::constants::INV_FACT_13_UP);
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_11_DN, rsa_iv::constants::INV_FACT_11_UP), rsa_iv::mul(u, ps));
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_9_DN,  rsa_iv::constants::INV_FACT_9_UP),  rsa_iv::mul(u, ps));
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_7_DN,  rsa_iv::constants::INV_FACT_7_UP),  rsa_iv::mul(u, ps));
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_5_DN,  rsa_iv::constants::INV_FACT_5_UP),  rsa_iv::mul(u, ps));
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_3_DN,  rsa_iv::constants::INV_FACT_3_UP),  rsa_iv::mul(u, ps));
    ps = rsa_iv::sub(Iv(rsa_iv::constants::INV_FACT_1_DN,  rsa_iv::constants::INV_FACT_1_UP),  rsa_iv::mul(u, ps));
    Iv s = rsa_iv::mul(t, ps);

    // Rigorous Lagrange remainders:
    //   |R_c| <= u_hi^7 / 14! < EXP_REM_COEFF_UP * u_hi^7  (since EXP_REM_COEFF_UP >= 2/14!)
    //   |R_s| <= |t|_hi * u_hi^7 / 15! < EXP_REM_COEFF_UP * |t|_hi * u_hi^7
    const double u2 = rsa_iv::detail::mul_ru(u.hi, u.hi);
    const double u4 = rsa_iv::detail::mul_ru(u2, u2);
    const double u7 = rsa_iv::detail::mul_ru(rsa_iv::detail::mul_ru(u4, u2), u.hi);
    const double rem_c = rsa_iv::detail::mul_ru(rsa_iv::constants::EXP_REM_COEFF_UP, u7);
    const double rem_s = rsa_iv::detail::mul_ru(rem_c, t.mag());

    Iv c(rsa_iv::detail::sub_rd(pc.lo, rem_c), rsa_iv::detail::add_ru(pc.hi, rem_c));
    s = Iv(rsa_iv::detail::sub_rd(s.lo, rem_s), rsa_iv::detail::add_ru(s.hi, rem_s));

    // Exact interval double-angle steps:
    //   s' = 2*s*c, c' = c^2 - s^2, intersected with [-1, 1]
    for (int k = 0; k < n_dbl; ++k) {
        const Iv next_s = rsa_iv::intersect(rsa_iv::mul(Iv(2.0), rsa_iv::mul(s, c)), Iv(-1.0, 1.0));
        const Iv next_c = rsa_iv::intersect(rsa_iv::sub(rsa_iv::sqr(c), rsa_iv::sqr(s)), Iv(-1.0, 1.0));
        c = next_c;
        s = next_s;
    }
    return IvSinCos{c, s};
}

// Certified scalar sin/cos for any finite x (reduces modulo 2*pi if |x| > 8.0).
VX_HD VX_INLINE IvSinCos sincos_point_iv(double x) noexcept {
    if (rsa_iv::detail::isnan_d(x) || rsa_iv::detail::isinf_d(x)) {
        return IvSinCos{Iv::nan(), Iv::nan()};
    }
    if (rsa_iv::detail::abs_d(x) <= 8.0) {
        return sincos_point_small_iv(x);
    }
    // General range reduction: x_red in Iv(x) - k * TWO_PI_IV()
    const double inv_2pi = 0.15915494309189533577;
    const double z = x * inv_2pi;
    const long long k = (z >= 0.0) ? static_cast<long long>(z + 0.5)
                                   : static_cast<long long>(z - 0.5);
    const Iv x_red = rsa_iv::sub(Iv(x), rsa_iv::mul(Iv(static_cast<double>(k)), rsa_iv::TWO_PI_IV()));
    if (x_red.width() >= rsa_iv::constants::TWO_PI_DN || x_red.mag() > 8.0) {
        return IvSinCos{Iv(-1.0, 1.0), Iv(-1.0, 1.0)};
    }
    // Evaluate at endpoints and enclose with Lipschitz bound |x_red.width()|
    const double mid = x_red.mid();
    const double rad = x_red.radius();
    const IvSinCos m = sincos_point_small_iv(mid);
    const Iv c = rsa_iv::intersect(Iv(rsa_iv::detail::sub_rd(m.c.lo, rad),
                                      rsa_iv::detail::add_ru(m.c.hi, rad)),
                                   Iv(-1.0, 1.0));
    const Iv s = rsa_iv::intersect(Iv(rsa_iv::detail::sub_rd(m.s.lo, rad),
                                      rsa_iv::detail::add_ru(m.s.hi, rad)),
                                   Iv(-1.0, 1.0));
    return IvSinCos{c, s};
}

// Certified interval sin/cos for any interval theta = [lo, hi].
VX_HD VX_INLINE IvSinCos sincos_iv(Iv theta) noexcept {
    if (theta.is_nan()) return IvSinCos{Iv::nan(), Iv::nan()};
    if (theta.lo == theta.hi) return sincos_point_iv(theta.lo);
    if (theta.width() >= rsa_iv::constants::TWO_PI_DN) {
        return IvSinCos{Iv(-1.0, 1.0), Iv(-1.0, 1.0)};
    }
    // 1-Lipschitz centered form intersected with [-1, 1] is super fast and tight for small voxels;
    // for larger intervals, check endpoints + critical points at multiples of pi/2.
    const double m = theta.mid();
    const double r = theta.radius();
    const IvSinCos cm = sincos_point_iv(m);
    const Iv c_lip = rsa_iv::intersect(
        Iv(rsa_iv::detail::sub_rd(cm.c.lo, r), rsa_iv::detail::add_ru(cm.c.hi, r)), Iv(-1.0, 1.0));
    const Iv s_lip = rsa_iv::intersect(
        Iv(rsa_iv::detail::sub_rd(cm.s.lo, r), rsa_iv::detail::add_ru(cm.s.hi, r)), Iv(-1.0, 1.0));
    if (r <= 1e-4) {
        return IvSinCos{c_lip, s_lip};
    }
    const IvSinCos a = sincos_point_iv(theta.lo);
    const IvSinCos b = sincos_point_iv(theta.hi);
    Iv c = rsa_iv::hull(a.c, b.c);
    Iv s = rsa_iv::hull(a.s, b.s);
    // Check if any critical angle k * pi/2 lies inside theta
    const double inv_hp = 0.63661977236758134308;
    const long long k0 = static_cast<long long>(theta.lo * inv_hp) - 2;
    const long long k1 = static_cast<long long>(theta.hi * inv_hp) + 2;
    for (long long k = k0; k <= k1; ++k) {
        const Iv crit = rsa_iv::mul(Iv(static_cast<double>(k)), rsa_iv::HALF_PI_IV());
        if (theta.overlaps(crit)) {
            const int mod4 = static_cast<int>(((k % 4) + 4) % 4);
            if (mod4 == 0) c.hi = 1.0;
            else if (mod4 == 1) s.hi = 1.0;
            else if (mod4 == 2) c.lo = -1.0;
            else s.lo = -1.0;
        }
    }
    return IvSinCos{rsa_iv::intersect(c, c_lip), rsa_iv::intersect(s, s_lip)};
}

} // namespace iv_trig

// ============================================================================
// 3. Basic 2D Vector & Tri-State Logic Types
// ============================================================================

struct Vec2 {
    double x;
    double y;
};

VX_HD VX_INLINE Vec2 v2_add(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
VX_HD VX_INLINE Vec2 v2_sub(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
VX_HD VX_INLINE Vec2 v2_scale(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
VX_HD VX_INLINE double v2_dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
VX_HD VX_INLINE double v2_cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
VX_HD VX_INLINE double v2_norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
VX_HD VX_INLINE Vec2 v2_rot(Vec2 a, double ct, double st) noexcept {
    return {a.x * ct - a.y * st, a.x * st + a.y * ct};
}

VX_HD VX_INLINE double vx_sqrt(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(x);
#else
    return std::sqrt(x);
#endif
}

VX_HD VX_INLINE double vx_wrap_0_2pi(double a) noexcept {
    const double q = a * (1.0 / VX_TWO_PI);
    const double k = (q >= 0.0) ? static_cast<double>(static_cast<long long>(q))
                                : static_cast<double>(static_cast<long long>(q) - 1LL);
    double r = a - k * VX_TWO_PI;
    if (r < 0.0) r += VX_TWO_PI;
    if (r >= VX_TWO_PI) r -= VX_TWO_PI;
    if (r < 0.0 || r >= VX_TWO_PI) r = 0.0;
    return r;
}

enum class TriBool : int8_t {
    CertainFalse = 0,
    CertainTrue = 1,
    Ambiguous = 2,
};

// ============================================================================
// 4. Unified Compact Shape2D Struct (< 32 KB, Fits in __constant__ Memory!)
// ============================================================================

enum class ShapeMode : uint8_t {
    ArcSpline = 0,
    PrimitiveUnion = 1,
};

enum class PrimKind : uint8_t {
    Disk = 0,
    Capsule = 1,
    Poly = 2,
};

struct Shape2D {
    // Metadata header
    ShapeMode mode;
    uint8_t all_disks;
    uint8_t all_capsules;
    uint8_t is_centered_disk;
    uint8_t use_clusters;
    uint8_t is_disk_hull;
    uint8_t is_c2_symmetric;
    uint8_t is_c4_symmetric;

    int32_t n_arcs;        // Mode A: M <= 64
    int32_t n_prims;       // Mode B: m <= 160
    int32_t n_clusters;    // Mode B: G <= 48
    int32_t n_poly_verts;  // Mode B: <= 256

    double area;
    double perimeter;
    double vex_exact;
    double r_max;
    double r_core_max;
    double r_in;
    double theta_period;
    double geom_guard;
    double squared_guard;
    double arc_junction_eps;

    char name[64];

    // Mode A: Exact Gauss-Map Convex Arc-Spline (M <= 64)
    double arc_cx[MAX_ARCS];
    double arc_cy[MAX_ARCS];
    double arc_rad[MAX_ARCS];
    double arc_ang[MAX_ARCS + 1]; // arc_ang[0]=0, arc_ang[M]=2*pi, span <= pi/2
    double arc_ux[MAX_ARCS + 1];  // cos(arc_ang[i])
    double arc_uy[MAX_ARCS + 1];  // sin(arc_ang[i])

    // Mode B: Primitive Union (stored directly in spatial cluster order!)
    uint8_t prim_kind[MAX_PRIMS];
    uint16_t prim_voff[MAX_PRIMS];
    uint16_t prim_nv[MAX_PRIMS];

    double prim_r[MAX_PRIMS];
    double prim_br[MAX_PRIMS];
    double prim_rin[MAX_PRIMS];
    double prim_rcore[MAX_PRIMS];
    double prim_bcx[MAX_PRIMS];
    double prim_bcy[MAX_PRIMS];

    // Direct endpoints for Disk (x0,y0) and Capsule ((x0,y0)-(x1,y1))
    double prim_x0[MAX_PRIMS];
    double prim_y0[MAX_PRIMS];
    double prim_x1[MAX_PRIMS];
    double prim_y1[MAX_PRIMS];

    // Packed CCW vertices and unit outward edge normals for Poly primitives
    double poly_vx[MAX_POLY_VERTS_TOTAL];
    double poly_vy[MAX_POLY_VERTS_TOTAL];
    double poly_nx[MAX_POLY_VERTS_TOTAL];
    double poly_ny[MAX_POLY_VERTS_TOTAL];

    // 2-level spatial clusters (4-5 primitives/cluster)
    double cl_cx[MAX_CLUSTERS];
    double cl_cy[MAX_CLUSTERS];
    double cl_R[MAX_CLUSTERS];
    uint16_t cl_start[MAX_CLUSTERS];
    uint16_t cl_count[MAX_CLUSTERS];

    VX_HD VX_INLINE int32_t strict_n_charts() const noexcept {
        if (is_centered_disk) return 1;
        return is_c2_symmetric ? 1 : 2;
    }
};

static_assert(sizeof(Shape2D) <= 32768, "Shape2D must fit comfortably inside 32 KB __constant__ memory!");

// ============================================================================
// 4B. Compact 12-Byte Dyadic Voxel, 3D Morton Z-Order & Certificate PODs
// ============================================================================

struct DyadicVoxel {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
};
static_assert(sizeof(DyadicVoxel) == 12, "DyadicVoxel must be exactly 12 bytes!");

VX_HD VX_INLINE uint64_t split_by_3_u21(uint32_t v) noexcept {
    uint64_t x = static_cast<uint64_t>(v) & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

VX_HD VX_INLINE uint64_t morton3d(uint32_t ix, uint32_t iy, uint32_t it) noexcept {
    return split_by_3_u21(ix) | (split_by_3_u21(iy) << 1) | (split_by_3_u21(it) << 2);
}

enum class WitnessKind : uint8_t {
    SingleOwner = 0,
    MultiBodyFarkas = 1,
    FourCornerConvex = 2,
    ExactRationalFallback = 3,
};

struct CertPose {
    double x;
    double y;
    double t;          // exact half-angle t in [-1, 1] in strict mode, or angle theta in FP64 mode
    int32_t chart_sign; // +1 or -1 (always +1 in ThetaAngle mode or disk)
    int32_t pad;
};
static_assert(sizeof(CertPose) == 32);

struct CertLeaf {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t witness_kind; // WitnessKind
    uint8_t k;            // 1 for SingleOwner/FourCorner, 2..4 for Farkas
    uint8_t sub_kind;     // 0=single, 1=four-corner, 2=farkas (used by ExactRationalFallback)
    uint8_t owner_mode[4]; // 0=material_ball, 1=polygon, 2=arc_inscribed_poly
    uint8_t cut_idx[4];    // selected facet index per owner in Farkas
    int8_t sx[4];
    int8_t sy[4];
    uint16_t pa[4];       // primitive index on probe A (0xFFFF = ArcSpline / inscribed-circle)
    uint16_t pb[4];       // primitive index on placed B (0xFFFF = ArcSpline / inscribed-circle)
    uint32_t pid[4];      // placed particle indices
    double weight[4];     // nonnegative Farkas dual weights
};

struct CertHeader {
    char magic[8];        // "RSACERT2"
    uint32_t version;     // 1
    uint32_t n_charts;    // 1 or 2
    uint32_t is_centered_disk;
    uint32_t shape_bytes; // sizeof(Shape2D)
    double L;
    uint64_t seed;
    uint32_t n_placed;
    uint32_t reserved;
    uint64_t n_leaves;
    uint64_t n_single_owner_leaves;
    uint64_t n_farkas_leaves;
    uint64_t n_corner_leaves;
    uint64_t n_exact_fallback_leaves;
    double final_coverage;
};

// Exact outward-rounded dyadic box bounds for (ix, iy, it) at levels (lx, ly, lt)
// in HalfAngleRational mode:
//   x in [L * ix / 2^lx, L * (ix+1) / 2^lx]
//   y in [L * iy / 2^ly, L * (iy+1) / 2^ly]
//   chart_idx = (it >> lt) in {0, 1}, chart_sign = (chart_idx == 0 ? +1 : -1)
//   local_it  = it & ((1u << lt) - 1)
//   t in [-1 + 2 * local_it / 2^lt, -1 + 2 * (local_it+1) / 2^lt]  (100% EXACT in FP64!)
struct DyadicBoxIv {
    Iv x;
    Iv y;
    Iv t;
    int chart_sign;
};

VX_HD VX_INLINE DyadicBoxIv dyadic_box_half_angle_iv(
    uint32_t ix, uint32_t iy, uint32_t it,
    uint8_t lx, uint8_t ly, uint8_t lt,
    double L, bool is_disk
) noexcept {
    const double sx = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double sy = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const Iv xb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(ix), sx)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(ix + 1u), sx)));
    const Iv yb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(iy), sy)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(iy + 1u), sy)));
    if (is_disk) {
        return DyadicBoxIv{xb, yb, Iv(0.0, 0.0), +1};
    }
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const uint32_t chart_idx = it >> lt;
    const uint32_t lit = it & mask;
    const double st = rsa_iv::detail::pow2_normal_exact(1 - static_cast<int>(lt));
    // Exact in FP64 for lt <= 30 (pure binary fractions in [-1, 1]):
    const double t_lo = rsa_iv::detail::add_rd(-1.0, rsa_iv::detail::mul_rd(static_cast<double>(lit), st));
    const double t_hi = rsa_iv::detail::add_ru(-1.0, rsa_iv::detail::mul_ru(static_cast<double>(lit + 1u), st));
    return DyadicBoxIv{xb, yb, Iv(t_lo, t_hi), (chart_idx == 0u) ? +1 : -1};
}

// Exact algebraic upper bound on rotational chord distance 2*sin(|theta(t) - theta(t_mid)|/2)
// over t in t_box around t_mid = t_box.mid():
//   exact identity: chord(t, tm) = 2 * |t - tm| / sqrt((1 + t^2) * (1 + tm^2))
//   ZERO transcendentals! 100% outward-rounded in rsa_iv::Iv!
VX_HD VX_INLINE Iv half_angle_rot_chord_iv(Iv t_box) noexcept {
    if (t_box.lo == t_box.hi) return Iv(0.0, 0.0);
    const double tm = t_box.mid();
    const double rad = t_box.radius();
    const double tmin = t_box.mig();
    const Iv den = rsa_iv::sqrt_iv(rsa_iv::mul(
        rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tmin))),
        rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tm)))
    ));
    const Iv chord = rsa_iv::div(rsa_iv::mul(Iv(2.0), Iv(rad)), den);
    return Iv(0.0, rsa_iv::detail::min_nan(2.0, chord.hi));
}

// ============================================================================
// 5. Mode A: Zero-Register-Spill On-the-Fly 2-Pointer Cyclic Gauss-Map Merge
// ============================================================================

// Fast FP64 version: ZERO per-thread double[MAX_ARCS] arrays!
// Evaluates PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u)) directly from read-only Shape2D.
VX_HD VX_INLINE double arc_spline_min_support_sum_fp64(
    const Shape2D& sh,
    double dx, double dy, // x2 - x1
    double t1, double c1, double s1,
    double t2, double c2, double s2,
    double early_exit_thresh
) noexcept {
    if (sh.is_centered_disk) {
        const double dist = vx_sqrt(dx * dx + dy * dy);
        return 2.0 * sh.arc_rad[0] - dist;
    }

    // Transform into frame of particle 1
    const double d_x = c1 * dx + s1 * dy;
    const double d_y = -s1 * dx + c1 * dy;
    const double cr = c1 * c2 + s1 * s2;
    const double sr = c1 * s2 - s1 * c2;
    const double psi = vx_wrap_0_2pi(t2 - t1 + VX_PI);
    const int M = sh.n_arcs;

    auto get_b_ang = [&](int j) noexcept -> double {
        double ba = sh.arc_ang[j] + psi;
        if (ba >= VX_TWO_PI) ba -= VX_TWO_PI;
        if (ba >= VX_TWO_PI || ba < 0.0) ba = 0.0;
        return ba;
    };

    // O(log M) binary search for cyclic wrap index j0 (first j where arc_ang[j] + psi >= 2*pi)
    int lo = 0, hi = M;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh.arc_ang[mid] + psi < VX_TWO_PI) lo = mid + 1;
        else hi = mid;
    }
    int j0 = (lo < M) ? lo : 0;
    // Guard against exact boundary tie at 2*pi
    if (j0 > 0 && get_b_ang(j0 - 1) < get_b_ang(j0)) --j0;
    if (j0 + 1 < M && get_b_ang(j0 + 1) < get_b_ang(j0)) ++j0;

    const double b_ang0 = get_b_ang(j0);
    int ib = (b_ang0 <= 1e-14) ? j0 : ((j0 + M - 1) % M);
    int kb = (b_ang0 <= 1e-14) ? 1 : 0;
    int ia = 0;
    int ka = 1;

    // On-the-fly center of active arc ib of -B' (only updated when ib changes!)
    double c2x = -d_x - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
    double c2y = -d_y - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);

    double cur_ang = 0.0;
    double cur_ux = 1.0;
    double cur_uy = 0.0;
    double min_f = 1e300;

    // Evaluate at phi = 0
    {
        const double wx = sh.arc_cx[ia] + c2x;
        const double wy = sh.arc_cy[ia] + c2y;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];
        const double f0 = cur_ux * wx + cur_uy * wy + rho;
        if (f0 < min_f) min_f = f0;
        if (min_f <= early_exit_thresh) return min_f;
    }

    int guard_iters = 0;
    const int max_iters = 2 * M + 4;
    while (cur_ang < VX_TWO_PI - 1e-13 && guard_iters++ < max_iters) {
        const double next_a = (ka <= M) ? sh.arc_ang[ka] : VX_TWO_PI;
        const int idx_b = (kb < M) ? ((j0 + kb) % M) : 0;
        const double next_b = (kb < M) ? get_b_ang(idx_b) : VX_TWO_PI;

        double nxt_ang = VX_TWO_PI;
        double nxt_ux = 1.0;
        double nxt_uy = 0.0;
        bool adv_a = false, adv_b = false;

        if (next_a < next_b - 1e-13) {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
        } else if (next_b < next_a - 1e-13) {
            nxt_ang = next_b;
            // On-the-fly negated rotated unit normal: -R_{t_rel} u[idx_b]
            nxt_ux = -(cr * sh.arc_ux[idx_b] - sr * sh.arc_uy[idx_b]);
            nxt_uy = -(sr * sh.arc_ux[idx_b] + cr * sh.arc_uy[idx_b]);
            adv_b = true;
        } else {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
            adv_b = (kb < M);
        }

        const double wx = sh.arc_cx[ia] + c2x;
        const double wy = sh.arc_cy[ia] + c2y;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];

        // 1. Right endpoint value
        const double f_hi = nxt_ux * wx + nxt_uy * wy + rho;
        if (f_hi < min_f) min_f = f_hi;
        if (min_f <= early_exit_thresh) return min_f;

        // 2. Interior stationary minimum at u = -w/||w|| inside cone (cur_u, nxt_u)
        if (nxt_ang - cur_ang > 1e-13) {
            const double c_lo = wx * cur_uy - wy * cur_ux;
            const double c_hi = nxt_ux * wy - nxt_uy * wx;
            if (c_lo > 0.0 && c_hi > 0.0) {
                const double w2 = wx * wx + wy * wy;
                if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9) {
                    const double margin = rho - early_exit_thresh;
                    if (margin <= 0.0 || w2 >= margin * margin) {
                        const double f_int = rho - vx_sqrt(w2);
                        if (f_int < min_f) min_f = f_int;
                        if (min_f <= early_exit_thresh) return min_f;
                    }
                } else {
                    const double f_int = rho - vx_sqrt(w2);
                    if (f_int < min_f) min_f = f_int;
                    if (min_f <= early_exit_thresh) return min_f;
                }
            }
        }

        cur_ang = nxt_ang;
        cur_ux = nxt_ux;
        cur_uy = nxt_uy;
        if (adv_a) {
            ia = (ka < M) ? ka : 0;
            ++ka;
        }
        if (adv_b) {
            ib = idx_b;
            ++kb;
            c2x = -d_x - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
            c2y = -d_y - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);
        }
    }
    return min_f;
}

// Certified outward-rounded rsa_iv::Iv version of ArcSpline PD(A, B) > delta!
// ZERO per-thread arrays! ZERO libm calls! Runs inside FpuRoundUpGuard on CPU and on CUDA devices.
VX_HD VX_NOINLINE TriBool arc_spline_pd_gt_iv(
    const Shape2D& sh,
    Iv dx, Iv dy,
    Iv c1, Iv s1,
    Iv c2, Iv s2,
    Iv delta
) noexcept {
    if (sh.is_centered_disk) {
        const Iv r_sum = rsa_iv::add(Iv(sh.arc_rad[0]), Iv(sh.arc_rad[0]));
        const Iv eff = rsa_iv::sub(r_sum, delta);
        if (eff.hi <= 0.0) return TriBool::CertainFalse;
        const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
        if (eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(eff.lo)).lo) return TriBool::CertainTrue;
        if (d2.lo >= rsa_iv::sqr(Iv(eff.hi)).hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Fast broad-phase & inscribed-circle bounds in strict Iv
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    const Iv r_max_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)), delta);
    if (r_max_eff.hi <= 0.0) return TriBool::CertainFalse;
    if (d2.lo >= rsa_iv::sqr(Iv(r_max_eff.hi)).hi) return TriBool::CertainFalse;

    const Iv r_in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), delta);
    if (r_in_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(r_in_eff.lo)).lo) return TriBool::CertainTrue;

    // Transform into frame of particle 1
    const Iv d_x = rsa_iv::add(rsa_iv::mul(c1, dx), rsa_iv::mul(s1, dy));
    const Iv d_y = rsa_iv::sub(rsa_iv::mul(c1, dy), rsa_iv::mul(s1, dx));
    const Iv cr = rsa_iv::add(rsa_iv::mul(c1, c2), rsa_iv::mul(s1, s2));
    const Iv sr = rsa_iv::sub(rsa_iv::mul(c1, s2), rsa_iv::mul(s1, c2));

    // Branch-cut-free certified relative negated angle psi = theta_2 - theta_1 + pi in [0, 4*pi)
    Iv psi;
    if (cr.hi < 0.0) {
        // -cr > 0 -> atan2(-sr, -cr) in (-pi/2, pi/2), zero branch cut!
        psi = rsa_iv::atan2_iv(rsa_iv::neg(sr), rsa_iv::neg(cr));
        if (psi.lo < 0.0) psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());
    } else if (cr.lo > 0.0) {
        // cr > 0 -> atan2(sr, cr) in (-pi/2, pi/2), add pi -> (pi/2, 3*pi/2)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.lo > 0.0) {
        // sr > 0 -> atan2(sr, cr) in (0, pi), add pi -> (pi, 2*pi)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.hi < 0.0) {
        // sr < 0 -> atan2(sr, cr) in (-pi, 0), add pi -> (0, pi)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else {
        return TriBool::Ambiguous;
    }
    if (psi.is_nan() || psi.width() > 0.25) return TriBool::Ambiguous;

    // Normalize psi.lo into [0, 2*pi)
    while (psi.lo >= rsa_iv::constants::TWO_PI_DN) {
        psi = rsa_iv::sub(psi, rsa_iv::TWO_PI_IV());
    }
    while (psi.lo < 0.0) {
        psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());
    }

    const int M = sh.n_arcs;
    // Exact junction discontinuity guard (2 * max junction gap across both bodies)
    const double junc_guard = rsa_iv::detail::mul_ru(2.0, sh.arc_junction_eps);

    double min_lo = rsa_iv::detail::pos_inf_d();
    double min_hi = rsa_iv::detail::pos_inf_d();

    // Helper: evaluate certified lower & upper bounds on min_{phi in [p0, p1]} (w . u(phi) + rho)
    auto eval_subcone = [&](int ia, int ib, double p0, double p1,
                            bool strict_overlap, double sp0, double sp1) noexcept {
        const Iv rbx = rsa_iv::sub(rsa_iv::mul(cr, Iv(sh.arc_cx[ib])), rsa_iv::mul(sr, Iv(sh.arc_cy[ib])));
        const Iv rby = rsa_iv::add(rsa_iv::mul(sr, Iv(sh.arc_cx[ib])), rsa_iv::mul(cr, Iv(sh.arc_cy[ib])));
        const Iv wx = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cx[ia]), d_x), rbx);
        const Iv wy = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cy[ia]), d_y), rby);
        const Iv rho = rsa_iv::add(Iv(sh.arc_rad[ia]), Iv(sh.arc_rad[ib]));

        const IvSinCos u0 = iv_trig::sincos_point_iv(p0);
        const IvSinCos u1 = iv_trig::sincos_point_iv(p1);
        const Iv f0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, u0.c), rsa_iv::mul(wy, u0.s)), rho);
        const Iv f1 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, u1.c), rsa_iv::mul(wy, u1.s)), rho);
        double sub_lo = rsa_iv::detail::min_nan(f0.lo, f1.lo);

        // Interior stationary minimum u* = -w/||w|| if -w might lie inside cone (u0, u1)
        const Iv c_lo = rsa_iv::sub(rsa_iv::mul(wx, u0.s), rsa_iv::mul(wy, u0.c));
        const Iv c_hi = rsa_iv::sub(rsa_iv::mul(u1.c, wy), rsa_iv::mul(u1.s, wx));
        if (c_lo.hi >= 0.0 && c_hi.hi >= 0.0) {
            const Iv f_int = rsa_iv::sub(rho, rsa_iv::hypot_iv(wx, wy));
            sub_lo = rsa_iv::detail::min_nan(sub_lo, f_int.lo);
        }
        if (sub_lo < min_lo) min_lo = sub_lo;

        // Upper bound (only at strictly valid angles inside BOTH cones!)
        if (strict_overlap && sp1 >= sp0) {
            const double pm = 0.5 * (sp0 + sp1);
            const IvSinCos um = iv_trig::sincos_point_iv(pm);
            const Iv fm = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, um.c), rsa_iv::mul(wy, um.s)), rho);
            if (fm.hi < min_hi) min_hi = fm.hi;
            // Also check endpoints of strict overlap & stationary point if strictly inside
            const IvSinCos su0 = iv_trig::sincos_point_iv(sp0);
            const IvSinCos su1 = iv_trig::sincos_point_iv(sp1);
            const Iv sf0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, su0.c), rsa_iv::mul(wy, su0.s)), rho);
            const Iv sf1 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, su1.c), rsa_iv::mul(wy, su1.s)), rho);
            min_hi = rsa_iv::detail::min_nan(min_hi, rsa_iv::detail::min_nan(sf0.hi, sf1.hi));
            const Iv sc_lo = rsa_iv::sub(rsa_iv::mul(wx, su0.s), rsa_iv::mul(wy, su0.c));
            const Iv sc_hi = rsa_iv::sub(rsa_iv::mul(su1.c, wy), rsa_iv::mul(su1.s, wx));
            if (sc_lo.lo > 0.0 && sc_hi.lo > 0.0) {
                const Iv f_int = rsa_iv::sub(rho, rsa_iv::hypot_iv(wx, wy));
                if (f_int.hi < min_hi) min_hi = f_int.hi;
            }
        }
    };

    // On-the-fly 2-pointer cyclic walk with conservative overlap of breakpoint intervals!
    // Find initial cyclic pointer ib_cursor starting 1 arc before wrap so 0 is strictly covered.
    int lo = 0, hi = M;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rsa_iv::detail::add_ru(sh.arc_ang[mid], psi.hi) < rsa_iv::constants::TWO_PI_DN) lo = mid + 1;
        else hi = mid;
    }
    int ib_cursor = (lo + M - 2) % M;

    for (int ia = 0; ia < M; ++ia) {
        const double a0 = sh.arc_ang[ia];
        const double a1 = sh.arc_ang[ia + 1];

        bool found_any = false;
        int last_hit_ib = -1;
        for (int scanned = 0; scanned < M; ++scanned) {
            const int ib = (ib_cursor + scanned) % M;
            const double b_raw_lo = rsa_iv::detail::add_rd(sh.arc_ang[ib], psi.lo);
            const double b_raw_hi = rsa_iv::detail::add_ru(sh.arc_ang[ib + 1], psi.hi);
            const double b_str_lo = rsa_iv::detail::add_ru(sh.arc_ang[ib], psi.hi);
            const double b_str_hi = rsa_iv::detail::add_rd(sh.arc_ang[ib + 1], psi.lo);

            bool any_hit = false;
            // Test periodic shifts k in {0, -1, -2} (arc_ang in [0, 2pi], psi in [0, 2pi+0.25])
            for (int k = 0; k >= -2; --k) {
                const double shift_lo = (k == 0) ? 0.0 : (k == -1 ? -rsa_iv::constants::TWO_PI_UP : -2.0 * rsa_iv::constants::TWO_PI_UP);
                const double shift_hi = (k == 0) ? 0.0 : (k == -1 ? -rsa_iv::constants::TWO_PI_DN : -2.0 * rsa_iv::constants::TWO_PI_DN);
                const double blo = rsa_iv::detail::add_rd(b_raw_lo, shift_lo);
                const double bhi = rsa_iv::detail::add_ru(b_raw_hi, shift_hi);
                const double o0 = (a0 > blo) ? a0 : blo;
                const double o1 = (a1 < bhi) ? a1 : bhi;
                if (o0 <= o1) {
                    any_hit = true;
                    const double sblo = rsa_iv::detail::add_ru(b_str_lo, shift_hi);
                    const double sbhi = rsa_iv::detail::add_rd(b_str_hi, shift_lo);
                    const double so0 = (a0 > sblo) ? a0 : sblo;
                    const double so1 = (a1 < sbhi) ? a1 : sbhi;
                    eval_subcone(ia, ib, o0, o1, so0 <= so1, so0, so1);
                    if (rsa_iv::detail::add_ru(min_hi, junc_guard) <= delta.lo) {
                        return TriBool::CertainFalse;
                    }
                }
            }
            if (any_hit) {
                found_any = true;
                last_hit_ib = ib;
            } else if (found_any) {
                // Past the contiguous cyclic window of arcs overlapping [a0, a1]
                break;
            }
        }
        if (last_hit_ib >= 0) {
            ib_cursor = last_hit_ib;
        }
    }

    const double cert_lo = rsa_iv::detail::sub_rd(min_lo, junc_guard);
    const double cert_hi = rsa_iv::detail::add_ru(min_hi, junc_guard);
    if (cert_lo > delta.hi) return TriBool::CertainTrue;
    if (cert_hi <= delta.lo) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// ============================================================================
// 6. Mode B: Certified Tri-State Primitive-Pair PD > delta Kernels
//    (Zero std::vector, Zero Register Spill, Dual FP64 & rsa_iv::Iv!)
// ============================================================================

VX_HD VX_INLINE double dist2_point_seg_fp64(Vec2 p, Vec2 a, Vec2 b) noexcept {
    const Vec2 e = v2_sub(b, a);
    const Vec2 w = v2_sub(p, a);
    const double ee = v2_norm2(e);
    if (ee == 0.0) return v2_norm2(w);
    const double t = v2_dot(w, e) / ee;
    if (t <= 0.0) return v2_norm2(w);
    if (t >= 1.0) return v2_norm2(v2_sub(p, b));
    const Vec2 d = v2_sub(w, v2_scale(t, e));
    return v2_norm2(d);
}

VX_HD VX_INLINE double cap_core_depth_fp64(Vec2 a, Vec2 ea, Vec2 b, Vec2 eb) noexcept {
    const double la = vx_sqrt(v2_norm2(ea));
    const double lb = vx_sqrt(v2_norm2(eb));
    if (la <= 0.0 || lb <= 0.0) return -1e300;
    const Vec2 d = v2_sub(b, a);
    auto margin = [](Vec2 e, Vec2 v, Vec2 f, double inv_len) noexcept -> double {
        const double h = v2_cross(e, v);
        const double k = v2_cross(e, f);
        const double mn = (h < h + k) ? h : (h + k);
        const double mx = (h > h + k) ? h : (h + k);
        const double m = (-mn < mx) ? -mn : mx;
        return m * inv_len;
    };
    const double ma = margin(ea, d, eb, 1.0 / la);
    const double mb = margin(eb, {-d.x, -d.y}, ea, 1.0 / lb);
    return (ma < mb) ? ma : mb;
}

// Fast guarded FP64 Tri-State Disk-Disk PD > delta
VX_HD VX_INLINE TriBool disk_disk_pd_gt_tri(
    Vec2 a, double ra, Vec2 b, double rb, Vec2 shift, double delta, double sq_guard
) noexcept {
    const double r = (ra + rb) - delta;
    if (r < -1e-15) return TriBool::CertainFalse;
    if (r <= 0.0) return TriBool::Ambiguous;
    const double dx = (b.x + shift.x) - a.x;
    const double dy = (b.y + shift.y) - a.y;
    const double gap = r * r - (dx * dx + dy * dy);
    if (gap > sq_guard) return TriBool::CertainTrue;
    if (gap < -sq_guard) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified Iv Disk-Disk PD > delta
VX_HD VX_INLINE TriBool disk_disk_pd_gt_iv(
    IvVec2 a, Iv ra, IvVec2 b, Iv rb, IvVec2 shift, Iv delta
) noexcept {
    const Iv r_eff = rsa_iv::sub(rsa_iv::add(ra, rb), delta);
    if (r_eff.hi <= 0.0) return TriBool::CertainFalse;
    const Iv dx = rsa_iv::sub(rsa_iv::add(b.x, shift.x), a.x);
    const Iv dy = rsa_iv::sub(rsa_iv::add(b.y, shift.y), a.y);
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    if (r_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(r_eff.lo)).lo) return TriBool::CertainTrue;
    if (d2.lo >= rsa_iv::sqr(Iv(r_eff.hi)).hi) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified Iv point on segment [p0, p1] at scalar parameter u clamped to [0, 1]
VX_HD VX_INLINE IvVec2 iv_seg_point(IvVec2 p0, IvVec2 p1, double u) noexcept {
    if (u <= 0.0) return p0;
    if (u >= 1.0) return p1;
    const Iv iu(u);
    const Iv omu = rsa_iv::sub(Iv(1.0), iu);
    return IvVec2{
        rsa_iv::add(rsa_iv::mul(omu, p0.x), rsa_iv::mul(iu, p1.x)),
        rsa_iv::add(rsa_iv::mul(omu, p0.y), rsa_iv::mul(iu, p1.y))
    };
}

// Certified Iv Disk-Capsule / Capsule-Capsule PD > delta!
// Primal witness: clamped convex-combination points (p in A, q in B) with ||p-q||^2 < thr_lo^2.
// Dual witness: separating direction w with min(w.A) - max(w.B) >= thr_hi * ||w||.
// Core-intersection case (thr.lo <= 0): exact parallelogram 4-facet depth in Iv!
VX_HD VX_NOINLINE TriBool capsule_capsule_pd_gt_iv(
    IvVec2 a0, IvVec2 a1, bool a_disk, Iv ra,
    IvVec2 b0, IvVec2 b1, bool b_disk, Iv rb,
    IvVec2 shift, Iv delta
) noexcept {
    if (a_disk && b_disk) {
        return disk_disk_pd_gt_iv(a0, ra, b0, rb, shift, delta);
    }

    const IvVec2 bs0{rsa_iv::add(b0.x, shift.x), rsa_iv::add(b0.y, shift.y)};
    const IvVec2 bs1 = b_disk ? bs0 : IvVec2{rsa_iv::add(b1.x, shift.x), rsa_iv::add(b1.y, shift.y)};
    const Iv thr = rsa_iv::sub(rsa_iv::add(ra, rb), delta);

    if (thr.hi <= 0.0) {
        if (a_disk || b_disk) return TriBool::CertainFalse;
        // Two segments must strictly cross with core_PD > need = -thr >= 0
        const Iv need = rsa_iv::neg(thr);
        const IvVec2 ea{rsa_iv::sub(a1.x, a0.x), rsa_iv::sub(a1.y, a0.y)};
        const IvVec2 eb{rsa_iv::sub(bs1.x, bs0.x), rsa_iv::sub(bs1.y, bs0.y)};
        const Iv la = rsa_iv::hypot_iv(ea.x, ea.y);
        const Iv lb = rsa_iv::hypot_iv(eb.x, eb.y);
        if (la.lo <= 0.0 || lb.lo <= 0.0) return TriBool::Ambiguous;
        const IvVec2 d{rsa_iv::sub(bs0.x, a0.x), rsa_iv::sub(bs0.y, a0.y)};

        auto check_axis = [&](IvVec2 e, IvVec2 v, IvVec2 f, Iv len) noexcept -> Iv {
            const Iv h = rsa_iv::sub(rsa_iv::mul(e.x, v.y), rsa_iv::mul(e.y, v.x));
            const Iv k = rsa_iv::sub(rsa_iv::mul(e.x, f.y), rsa_iv::mul(e.y, f.x));
            const Iv hk = rsa_iv::add(h, k);
            const Iv mn = rsa_iv::min_iv(h, hk);
            const Iv mx = rsa_iv::max_iv(h, hk);
            return rsa_iv::div(rsa_iv::min_iv(rsa_iv::neg(mn), mx), len);
        };
        const Iv ma = check_axis(ea, d, eb, la);
        const Iv mb = check_axis(eb, IvVec2{rsa_iv::neg(d.x), rsa_iv::neg(d.y)}, ea, lb);
        const Iv core_pd = rsa_iv::min_iv(ma, mb);
        if (core_pd.lo > need.hi) return TriBool::CertainTrue;
        if (core_pd.hi <= need.lo) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Midpoint scalar coordinates for proposing primal/dual witnesses (never trusted!)
    const Vec2 am0{a0.x.mid(), a0.y.mid()};
    const Vec2 am1 = a_disk ? am0 : Vec2{a1.x.mid(), a1.y.mid()};
    const Vec2 bm0{bs0.x.mid(), bs0.y.mid()};
    const Vec2 bm1 = b_disk ? bm0 : Vec2{bs1.x.mid(), bs1.y.mid()};

    double best_u = 0.0, best_v = 0.0;
    double best_d2 = 1e300;
    auto try_uv = [&](double u, double v) noexcept {
        if (u < 0.0) u = 0.0;
        if (u > 1.0) u = 1.0;
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        const double px = am0.x + u * (am1.x - am0.x);
        const double py = am0.y + u * (am1.y - am0.y);
        const double qx = bm0.x + v * (bm1.x - bm0.x);
        const double qy = bm0.y + v * (bm1.y - bm0.y);
        const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
        if (d2 < best_d2) { best_d2 = d2; best_u = u; best_v = v; }
    };

    const Vec2 ea = v2_sub(am1, am0);
    const Vec2 eb = v2_sub(bm1, bm0);
    const double eaa = v2_norm2(ea);
    const double ebb = v2_norm2(eb);

    // Candidate 1: segment-segment intersection
    if (!a_disk && !b_disk) {
        const double det = v2_cross(ea, eb);
        if (rsa_iv::detail::abs_d(det) > 1e-30) {
            const Vec2 w = v2_sub(bm0, am0);
            const double u = v2_cross(w, eb) / det;
            const double v = v2_cross(w, ea) / det;
            if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) try_uv(u, v);
        }
    }
    // Candidate 2: endpoint projections
    if (!b_disk && ebb > 0.0) {
        try_uv(0.0, v2_dot(v2_sub(am0, bm0), eb) / ebb);
        if (!a_disk) try_uv(1.0, v2_dot(v2_sub(am1, bm0), eb) / ebb);
    } else {
        try_uv(0.0, 0.0);
        if (!a_disk) try_uv(1.0, 0.0);
    }
    if (!a_disk && eaa > 0.0) {
        try_uv(v2_dot(v2_sub(bm0, am0), ea) / eaa, 0.0);
        if (!b_disk) try_uv(v2_dot(v2_sub(bm1, am0), ea) / eaa, 1.0);
    }

    // 1. Primal Iv certification (CertainTrue)
    const IvVec2 pa = a_disk ? a0 : iv_seg_point(a0, a1, best_u);
    const IvVec2 pb = b_disk ? bs0 : iv_seg_point(bs0, bs1, best_v);
    const Iv dx = rsa_iv::sub(pa.x, pb.x);
    const Iv dy = rsa_iv::sub(pa.y, pb.y);
    const Iv d2_iv = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    if (thr.lo > 0.0 && d2_iv.hi < rsa_iv::sqr(Iv(thr.lo)).lo) {
        return TriBool::CertainTrue;
    }

    // 2. Dual Iv Hahn-Banach separation certification (CertainFalse)
    const double wx = pa.x.mid() - pb.x.mid();
    const double wy = pa.y.mid() - pb.y.mid();
    if (wx != 0.0 || wy != 0.0) {
        const Iv iwx(wx), iwy(wy);
        const Iv da0 = rsa_iv::add(rsa_iv::mul(iwx, a0.x), rsa_iv::mul(iwy, a0.y));
        const Iv min_a = a_disk ? da0 : rsa_iv::min_iv(da0, rsa_iv::add(rsa_iv::mul(iwx, a1.x), rsa_iv::mul(iwy, a1.y)));
        const Iv db0 = rsa_iv::add(rsa_iv::mul(iwx, bs0.x), rsa_iv::mul(iwy, bs0.y));
        const Iv max_b = b_disk ? db0 : rsa_iv::max_iv(db0, rsa_iv::add(rsa_iv::mul(iwx, bs1.x), rsa_iv::mul(iwy, bs1.y)));
        const Iv gap = rsa_iv::sub(min_a, max_b);
        const Iv req = rsa_iv::mul(Iv(thr.hi), rsa_iv::hypot_iv(iwx, iwy));
        if (gap.lo >= req.hi) {
            return TriBool::CertainFalse;
        }
    }
    return TriBool::Ambiguous;
}

// Fast guarded FP64 Capsule-Capsule / Disk-Capsule Tri-State PD > delta
VX_HD VX_INLINE TriBool capsule_capsule_pd_gt_tri(
    Vec2 a0, Vec2 a1, bool a_disk, double ra, double bra,
    Vec2 b0, Vec2 b1, bool b_disk, double rb, double brb,
    Vec2 shift, double delta, double guard, double sq_guard
) noexcept {
    const Vec2 abc = a_disk ? a0 : Vec2{0.5 * (a0.x + a1.x), 0.5 * (a0.y + a1.y)};
    const Vec2 bbc = b_disk ? b0 : Vec2{0.5 * (b0.x + b1.x), 0.5 * (b0.y + b1.y)};
    const double cdx = (bbc.x + shift.x) - abc.x;
    const double cdy = (bbc.y + shift.y) - abc.y;
    const double cd2 = cdx * cdx + cdy * cdy;
    const double outer = (bra + brb) - delta;
    if (outer <= 0.0 || cd2 >= (outer + guard) * (outer + guard)) return TriBool::CertainFalse;
    const double inner = (ra + rb - delta) - guard;
    if (inner > 0.0 && cd2 < inner * inner) return TriBool::CertainTrue;
    if (a_disk && b_disk) return disk_disk_pd_gt_tri(a0, ra, b0, rb, shift, delta, sq_guard);

    const double thr = (ra + rb) - delta;
    if (thr < -guard && (a_disk || b_disk)) return TriBool::CertainFalse;

    const Vec2 bs0 = v2_add(b0, shift);
    const Vec2 bs1 = v2_add(b1, shift);
    if (a_disk) {
        const double d2 = dist2_point_seg_fp64(a0, bs0, bs1);
        if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
        const double hi = (thr > 0.0 ? thr : 0.0) + guard;
        if (d2 > hi * hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }
    if (b_disk) {
        const double d2 = dist2_point_seg_fp64(bs0, a0, a1);
        if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
        const double hi = (thr > 0.0 ? thr : 0.0) + guard;
        if (d2 > hi * hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Both capsules: fast AABB reject
    const double a_minx = (a0.x < a1.x) ? a0.x : a1.x;
    const double a_maxx = (a0.x > a1.x) ? a0.x : a1.x;
    const double a_miny = (a0.y < a1.y) ? a0.y : a1.y;
    const double a_maxy = (a0.y > a1.y) ? a0.y : a1.y;
    const double b_minx = (bs0.x < bs1.x) ? bs0.x : bs1.x;
    const double b_maxx = (bs0.x > bs1.x) ? bs0.x : bs1.x;
    const double b_miny = (bs0.y < bs1.y) ? bs0.y : bs1.y;
    const double b_maxy = (bs0.y > bs1.y) ? bs0.y : bs1.y;
    const double pad = (thr > 0.0 ? thr : 0.0) + guard;
    if (a_maxx + pad < b_minx || b_maxx + pad < a_minx ||
        a_maxy + pad < b_miny || b_maxy + pad < a_miny) {
        return TriBool::CertainFalse;
    }

    double d2 = 1e300;
    if (thr > guard) {
        const double in2 = (thr - guard) * (thr - guard);
        d2 = dist2_point_seg_fp64(a0, bs0, bs1);
        if (d2 < in2) return TriBool::CertainTrue;
        const double d2b = dist2_point_seg_fp64(a1, bs0, bs1);
        if (d2b < in2) return TriBool::CertainTrue;
        if (d2b < d2) d2 = d2b;
        const double d2c = dist2_point_seg_fp64(bs0, a0, a1);
        if (d2c < in2) return TriBool::CertainTrue;
        if (d2c < d2) d2 = d2c;
        const double d2d = dist2_point_seg_fp64(bs1, a0, a1);
        if (d2d < in2) return TriBool::CertainTrue;
        if (d2d < d2) d2 = d2d;
    }
    const double core = cap_core_depth_fp64(a0, v2_sub(a1, a0), bs0, v2_sub(bs1, bs0));
    if (core > guard && core + thr > guard) return TriBool::CertainTrue;
    if (core >= -guard || thr <= guard) {
        if (core + thr < -guard) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }
    if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
    const double hi = (thr > 0.0 ? thr : 0.0) + guard;
    if (d2 > hi * hi) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified Iv Poly-Poly / Capsule-Poly / Disk-Poly PD > delta!
// Works directly from read-only Shape2D primitive indices (pa, pb) with zero dynamic memory.
VX_HD VX_NOINLINE TriBool poly_prim_pd_gt_iv(
    const Shape2D& sh, int pa, int pb,
    Iv c1, Iv s1, Iv c2, Iv s2,
    IvVec2 shift, Iv delta
) noexcept {
    const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
    const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const Iv ra(sh.prim_r[pa]);
    const Iv rb(sh.prim_r[pb]);

    auto get_va = [&](int idx) noexcept -> IvVec2 {
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + idx;
            return rsa_iv::rotate_point_iv(Iv(sh.poly_vx[o]), Iv(sh.poly_vy[o]), c1, s1);
        }
        const double lx = (idx == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
        const double ly = (idx == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
        return rsa_iv::rotate_point_iv(Iv(lx), Iv(ly), c1, s1);
    };
    auto get_vb = [&](int idx) noexcept -> IvVec2 {
        IvVec2 r;
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + idx;
            r = rsa_iv::rotate_point_iv(Iv(sh.poly_vx[o]), Iv(sh.poly_vy[o]), c2, s2);
        } else {
            const double lx = (idx == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
            const double ly = (idx == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
            r = rsa_iv::rotate_point_iv(Iv(lx), Iv(ly), c2, s2);
        }
        return IvVec2{rsa_iv::add(r.x, shift.x), rsa_iv::add(r.y, shift.y)};
    };

    // Bounding / inscribed circle quick filter in Iv (covers Disk, Capsule, and Poly!)
    const IvVec2 bca = rsa_iv::rotate_point_iv(Iv(sh.prim_bcx[pa]), Iv(sh.prim_bcy[pa]), c1, s1);
    const IvVec2 bcb0 = rsa_iv::rotate_point_iv(Iv(sh.prim_bcx[pb]), Iv(sh.prim_bcy[pb]), c2, s2);
    const IvVec2 dbc{rsa_iv::sub(rsa_iv::add(bcb0.x, shift.x), bca.x),
                     rsa_iv::sub(rsa_iv::add(bcb0.y, shift.y), bca.y)};
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dbc.x), rsa_iv::sqr(dbc.y));
    const Iv outer = rsa_iv::sub(rsa_iv::add(Iv(sh.prim_br[pa]), Iv(sh.prim_br[pb])), delta);
    if (outer.hi <= 0.0 || d2.lo >= rsa_iv::sqr(Iv(outer.hi)).hi) return TriBool::CertainFalse;
    const Iv inner = rsa_iv::sub(rsa_iv::add(Iv(sh.prim_rin[pa]), Iv(sh.prim_rin[pb])), delta);
    if (inner.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(inner.lo)).lo) return TriBool::CertainTrue;

    // Fast Disk/Capsule specialization
    if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
        if (ka == PrimKind::Disk && kb == PrimKind::Disk) {
            return disk_disk_pd_gt_iv(bca, ra, bcb0, rb, shift, delta);
        }
        const IvVec2 a0 = (ka == PrimKind::Disk) ? bca : get_va(0);
        const IvVec2 a1 = (ka == PrimKind::Disk) ? bca : get_va(1);
        const IvVec2 b0_un = (kb == PrimKind::Disk) ? bcb0 : rsa_iv::rotate_point_iv(Iv(sh.prim_x0[pb]), Iv(sh.prim_y0[pb]), c2, s2);
        const IvVec2 b1_un = (kb == PrimKind::Disk) ? bcb0 : rsa_iv::rotate_point_iv(Iv(sh.prim_x1[pb]), Iv(sh.prim_y1[pb]), c2, s2);
        return capsule_capsule_pd_gt_iv(a0, a1, ka == PrimKind::Disk, ra,
                                        b0_un, b1_un, kb == PrimKind::Disk, rb, shift, delta);
    }

    const Iv rsum = rsa_iv::add(ra, rb);
    const Iv need = rsa_iv::sub(delta, rsum); // core_PD must be > need

    // Helper: compute exact outward normal of edge i of Poly p directly from rotated vertices
    // (avoids trusting stored normal rounding when checking exact polygon overlap!)
    auto poly_edge_normal_iv = [&](const IvVec2& v0, const IvVec2& v1) noexcept -> IvVec2 {
        // CCW polygon: outward normal is (dy, -dx)
        return IvVec2{rsa_iv::sub(v1.y, v0.y), rsa_iv::sub(v0.x, v1.x)};
    };

    // Case 1: need.lo >= 0.0 (cores MUST intersect with core_PD > need >= 0)
    // Pure exact SAT over all edges of A and B!
    if (need.lo >= 0.0) {
        if (ka == PrimKind::Disk || kb == PrimKind::Disk) return TriBool::CertainFalse;
        bool all_strict_pos = true;

        auto test_axis_sat = [&](IvVec2 u_raw) noexcept -> int {
            const Iv ulen = rsa_iv::hypot_iv(u_raw.x, u_raw.y);
            if (ulen.lo <= 0.0) return 0; // ambiguous degenerate edge
            // h_A(u) = max_i u.v_a[i], h_{-B}(u) = max_j (-u).v_b[j] = -min_j u.v_b[j]
            // Core penetration along u/||u|| > need iff (h_A(u) - min_B(u)) > need * ||u||!
            Iv max_a = rsa_iv::add(rsa_iv::mul(u_raw.x, get_va(0).x), rsa_iv::mul(u_raw.y, get_va(0).y));
            for (int k = 1; k < nva; ++k) {
                const IvVec2 vk = get_va(k);
                max_a = rsa_iv::max_iv(max_a, rsa_iv::add(rsa_iv::mul(u_raw.x, vk.x), rsa_iv::mul(u_raw.y, vk.y)));
            }
            Iv min_b = rsa_iv::add(rsa_iv::mul(u_raw.x, get_vb(0).x), rsa_iv::mul(u_raw.y, get_vb(0).y));
            for (int k = 1; k < nvb; ++k) {
                const IvVec2 vk = get_vb(k);
                min_b = rsa_iv::min_iv(min_b, rsa_iv::add(rsa_iv::mul(u_raw.x, vk.x), rsa_iv::mul(u_raw.y, vk.y)));
            }
            const Iv lhs = rsa_iv::sub(max_a, min_b);
            const Iv rhs = rsa_iv::mul(need, ulen);
            if (lhs.hi <= rhs.lo) return -1; // strictly separated / insufficient depth
            if (lhs.lo > rhs.hi) return +1;  // strictly greater
            return 0;                        // ambiguous
        };

        // Edges of A
        const int ea_n = (ka == PrimKind::Poly) ? nva : 1;
        for (int i = 0; i < ea_n; ++i) {
            const IvVec2 v0 = get_va(i);
            const IvVec2 v1 = get_va((i + 1) % nva);
            const IvVec2 u = poly_edge_normal_iv(v0, v1);
            const int r1 = test_axis_sat(u);
            if (r1 < 0) return TriBool::CertainFalse;
            if (r1 == 0) all_strict_pos = false;
            if (ka == PrimKind::Capsule) {
                const int r2 = test_axis_sat(IvVec2{rsa_iv::neg(u.x), rsa_iv::neg(u.y)});
                if (r2 < 0) return TriBool::CertainFalse;
                if (r2 == 0) all_strict_pos = false;
            }
        }
        // Edges of B
        const int eb_n = (kb == PrimKind::Poly) ? nvb : 1;
        for (int i = 0; i < eb_n; ++i) {
            const IvVec2 v0 = get_vb(i);
            const IvVec2 v1 = get_vb((i + 1) % nvb);
            const IvVec2 m = poly_edge_normal_iv(v0, v1);
            const IvVec2 neg_m{rsa_iv::neg(m.x), rsa_iv::neg(m.y)};
            const int r1 = test_axis_sat(neg_m);
            if (r1 < 0) return TriBool::CertainFalse;
            if (r1 == 0) all_strict_pos = false;
            if (kb == PrimKind::Capsule) {
                const int r2 = test_axis_sat(m);
                if (r2 < 0) return TriBool::CertainFalse;
                if (r2 == 0) all_strict_pos = false;
            }
        }
        return all_strict_pos ? TriBool::CertainTrue : TriBool::Ambiguous;
    }

    // Case 2: thr = rsum - delta > 0 (or straddling 0).
    // Need dist(core_A, core_B) < thr!
    // Use midpoint GJK to propose EITHER:
    //   (a) a witness triangle of M = core_A - core_B containing 0 (certified in Iv -> CertainTrue),
    //   (b) a pair of closest points (p in A, q in B) with ||p-q||^2 < thr_lo^2 (certified -> CertainTrue),
    //   (c) a separating direction w with min(w.A) - max(w.B) >= thr_hi * ||w|| (certified -> CertainFalse).
    const Iv thr = rsa_iv::neg(need);
    const double cm1 = c1.mid(), sm1 = s1.mid();
    const double cm2 = c2.mid(), sm2 = s2.mid();
    const double shx = shift.x.mid(), shy = shift.y.mid();

    auto supp_a_idx = [&](Vec2 dir) noexcept -> int {
        double best = -1e300;
        int bi = 0;
        for (int i = 0; i < nva; ++i) {
            double lx, ly;
            if (ka == PrimKind::Poly) {
                const int o = static_cast<int>(sh.prim_voff[pa]) + i;
                lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
            } else {
                lx = (i == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
                ly = (i == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
            }
            const double rx = lx * cm1 - ly * sm1;
            const double ry = lx * sm1 + ly * cm1;
            const double val = rx * dir.x + ry * dir.y;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto supp_b_idx = [&](Vec2 dir) noexcept -> int {
        double best = -1e300;
        int bi = 0;
        for (int i = 0; i < nvb; ++i) {
            double lx, ly;
            if (kb == PrimKind::Poly) {
                const int o = static_cast<int>(sh.prim_voff[pb]) + i;
                lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
            } else {
                lx = (i == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
                ly = (i == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
            }
            const double rx = lx * cm2 - ly * sm2;
            const double ry = lx * sm2 + ly * cm2;
            const double val = rx * dir.x + ry * dir.y;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto get_va_mid = [&](int idx) noexcept -> Vec2 {
        double lx, ly;
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + idx;
            lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
        } else {
            lx = (idx == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
            ly = (idx == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
        }
        return {lx * cm1 - ly * sm1, lx * sm1 + ly * cm1};
    };
    auto get_vb_mid = [&](int idx) noexcept -> Vec2 {
        double lx, ly;
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + idx;
            lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
        } else {
            lx = (idx == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
            ly = (idx == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
        }
        return {lx * cm2 - ly * sm2 + shx, lx * sm2 + ly * cm2 + shy};
    };

    // GJK tracking simplex vertex indices (ia[k], ib[k]) in A and B!
    int sia[3]{0, 0, 0}, sib[3]{0, 0, 0};
    Vec2 sp[3]{};
    Vec2 dir = (d2.mid() > 1e-24) ? Vec2{dbc.x.mid(), dbc.y.mid()} : Vec2{1.0, 0.0};
    sia[0] = supp_a_idx(dir);
    sib[0] = supp_b_idx({-dir.x, -dir.y});
    sp[0] = v2_sub(get_va_mid(sia[0]), get_vb_mid(sib[0]));
    int n_simp = 1;
    Vec2 v = sp[0];
    double lam = 0.0; // convex weight along segment [sp[0], sp[1]] when n_simp == 2

    auto certify_simplex_dist = [&]() noexcept -> bool {
        if (thr.lo <= 0.0) return false;
        IvVec2 pa_w, pb_w;
        if (n_simp == 1) {
            pa_w = get_va(sia[0]);
            pb_w = get_vb(sib[0]);
        } else {
            pa_w = iv_seg_point(get_va(sia[0]), get_va(sia[1]), lam);
            pb_w = iv_seg_point(get_vb(sib[0]), get_vb(sib[1]), lam);
        }
        const Iv dx = rsa_iv::sub(pa_w.x, pb_w.x);
        const Iv dy = rsa_iv::sub(pa_w.y, pb_w.y);
        const Iv d2w = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
        return d2w.hi < rsa_iv::sqr(Iv(thr.lo)).lo;
    };

    auto certify_dual_sep = [&](Vec2 wdir) noexcept -> bool {
        if (wdir.x == 0.0 && wdir.y == 0.0) return false;
        const Iv wx(wdir.x), wy(wdir.y);
        Iv min_a = rsa_iv::add(rsa_iv::mul(wx, get_va(0).x), rsa_iv::mul(wy, get_va(0).y));
        for (int i = 1; i < nva; ++i) {
            const IvVec2 vi = get_va(i);
            min_a = rsa_iv::min_iv(min_a, rsa_iv::add(rsa_iv::mul(wx, vi.x), rsa_iv::mul(wy, vi.y)));
        }
        Iv max_b = rsa_iv::add(rsa_iv::mul(wx, get_vb(0).x), rsa_iv::mul(wy, get_vb(0).y));
        for (int i = 1; i < nvb; ++i) {
            const IvVec2 vi = get_vb(i);
            max_b = rsa_iv::max_iv(max_b, rsa_iv::add(rsa_iv::mul(wx, vi.x), rsa_iv::mul(wy, vi.y)));
        }
        const Iv gap = rsa_iv::sub(min_a, max_b);
        const Iv req = (thr.hi <= 0.0) ? Iv(0.0) : rsa_iv::mul(Iv(thr.hi), rsa_iv::hypot_iv(wx, wy));
        return gap.lo >= req.hi;
    };

    auto certify_origin_in_tri = [&](int i0a, int i0b, int i1a, int i1b, int i2a, int i2b) noexcept -> bool {
        if (thr.lo <= 0.0) return false;
        const IvVec2 p0{rsa_iv::sub(get_va(i0a).x, get_vb(i0b).x), rsa_iv::sub(get_va(i0a).y, get_vb(i0b).y)};
        const IvVec2 p1{rsa_iv::sub(get_va(i1a).x, get_vb(i1b).x), rsa_iv::sub(get_va(i1a).y, get_vb(i1b).y)};
        const IvVec2 p2{rsa_iv::sub(get_va(i2a).x, get_vb(i2b).x), rsa_iv::sub(get_va(i2a).y, get_vb(i2b).y)};
        // Check if all 3 edges have consistent strict sign around origin (0,0)
        auto edge_cross = [](IvVec2 a, IvVec2 b) noexcept -> Iv {
            // cross(b - a, -a) = -(b.x - a.x)*a.y + (b.y - a.y)*a.x = a.x*b.y - a.y*b.x
            return rsa_iv::sub(rsa_iv::mul(a.x, b.y), rsa_iv::mul(a.y, b.x));
        };
        const Iv c0 = edge_cross(p0, p1);
        const Iv c1e = edge_cross(p1, p2);
        const Iv c2e = edge_cross(p2, p0);
        if (c0.lo > 0.0 && c1e.lo > 0.0 && c2e.lo > 0.0) return true;
        if (c0.hi < 0.0 && c1e.hi < 0.0 && c2e.hi < 0.0) return true;
        return false;
    };

    for (int iter = 0; iter < 20; ++iter) {
        if (certify_simplex_dist()) return TriBool::CertainTrue;
        const double v2 = v2_norm2(v);
        if (v2 == 0.0) break;

        const int wa = supp_a_idx({-v.x, -v.y});
        const int wb = supp_b_idx(v);
        const Vec2 w = v2_sub(get_va_mid(wa), get_vb_mid(wb));
        const double wv = v2_dot(w, v);
        if (wv > 0.0 && certify_dual_sep(v)) return TriBool::CertainFalse;
        if (v2 - wv <= 1e-13 * v2) break;

        if (n_simp == 1) {
            const Vec2 e = v2_sub(w, sp[0]);
            const double ee = v2_norm2(e);
            if (ee <= 1e-30) break;
            const double t = -v2_dot(sp[0], e) / ee;
            if (t <= 0.0) {
                v = sp[0]; n_simp = 1; lam = 0.0;
            } else if (t >= 1.0) {
                sia[0] = wa; sib[0] = wb; sp[0] = w; v = w; n_simp = 1; lam = 0.0;
            } else {
                sia[1] = wa; sib[1] = wb; sp[1] = w; lam = t;
                v = v2_add(sp[0], v2_scale(t, e));
                n_simp = 2;
            }
        } else {
            if (certify_origin_in_tri(sia[0], sib[0], sia[1], sib[1], wa, wb)) {
                return TriBool::CertainTrue;
            }
            auto proj_seg = [](Vec2 p0, Vec2 p1, Vec2& ov, double& ot) noexcept -> double {
                const Vec2 e = v2_sub(p1, p0);
                const double ee = v2_norm2(e);
                if (ee <= 1e-30) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                const double t = -v2_dot(p0, e) / ee;
                if (t <= 0.0) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                if (t >= 1.0) { ot = 1.0; ov = p1; return v2_norm2(p1); }
                ot = t; ov = v2_add(p0, v2_scale(t, e)); return v2_norm2(ov);
            };
            Vec2 vA, vB;
            double tA = 0.0, tB = 0.0;
            const double d2A = proj_seg(sp[0], w, vA, tA);
            const double d2B = proj_seg(sp[1], w, vB, tB);
            if (d2A <= d2B) {
                v = vA;
                if (tA <= 0.0) { n_simp = 1; lam = 0.0; }
                else if (tA >= 1.0) { sia[0] = wa; sib[0] = wb; sp[0] = w; n_simp = 1; lam = 0.0; }
                else { sia[1] = wa; sib[1] = wb; sp[1] = w; lam = tA; n_simp = 2; }
            } else {
                v = vB;
                if (tB <= 0.0) { sia[0] = sia[1]; sib[0] = sib[1]; sp[0] = sp[1]; n_simp = 1; lam = 0.0; }
                else if (tB >= 1.0) { sia[0] = wa; sib[0] = wb; sp[0] = w; n_simp = 1; lam = 0.0; }
                else { sia[0] = sia[1]; sib[0] = sib[1]; sp[0] = sp[1]; sia[1] = wa; sib[1] = wb; sp[1] = w; lam = tB; n_simp = 2; }
            }
        }
    }
    if (certify_simplex_dist()) return TriBool::CertainTrue;
    if (certify_dual_sep(v)) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Fast guarded FP64 Tri-State Poly-Poly / Capsule-Poly / Disk-Poly PD > delta
VX_HD VX_NOINLINE TriBool poly_prim_pd_gt_tri(
    const Shape2D& sh, int pa, int pb,
    double c1, double s1, double c2, double s2,
    Vec2 shift, double delta
) noexcept {
    const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
    const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
    const double ra = sh.prim_r[pa];
    const double rb = sh.prim_r[pb];

    if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
        const Vec2 a0 = v2_rot({sh.prim_x0[pa], sh.prim_y0[pa]}, c1, s1);
        const Vec2 a1 = (ka == PrimKind::Disk) ? a0 : v2_rot({sh.prim_x1[pa], sh.prim_y1[pa]}, c1, s1);
        const Vec2 b0 = v2_rot({sh.prim_x0[pb], sh.prim_y0[pb]}, c2, s2);
        const Vec2 b1 = (kb == PrimKind::Disk) ? b0 : v2_rot({sh.prim_x1[pb], sh.prim_y1[pb]}, c2, s2);
        return capsule_capsule_pd_gt_tri(a0, a1, ka == PrimKind::Disk, ra, sh.prim_br[pa],
                                         b0, b1, kb == PrimKind::Disk, rb, sh.prim_br[pb],
                                         shift, delta, sh.geom_guard, sh.squared_guard);
    }

    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, c1, s1);
    const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, c2, s2);
    const Vec2 dbc{(bcb.x + shift.x) - bca.x, (bcb.y + shift.y) - bca.y};
    const double d2 = v2_norm2(dbc);
    const double guard = sh.geom_guard;
    const double outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta;
    if (outer <= 0.0 || d2 >= (outer + guard) * (outer + guard)) return TriBool::CertainFalse;
    const double inner = (sh.prim_rin[pa] + sh.prim_rin[pb]) - delta - guard;
    if (inner > 0.0 && d2 < inner * inner) return TriBool::CertainTrue;

    const double rsum = ra + rb;
    const double need = delta - rsum;
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);

    auto get_va = [&](int i) noexcept -> Vec2 {
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + i;
            return v2_rot({sh.poly_vx[o], sh.poly_vy[o]}, c1, s1);
        }
        return v2_rot({i == 0 ? sh.prim_x0[pa] : sh.prim_x1[pa], i == 0 ? sh.prim_y0[pa] : sh.prim_y1[pa]}, c1, s1);
    };
    auto get_vb = [&](int i) noexcept -> Vec2 {
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + i;
            return v2_rot({sh.poly_vx[o], sh.poly_vy[o]}, c2, s2);
        }
        return v2_rot({i == 0 ? sh.prim_x0[pb] : sh.prim_x1[pb], i == 0 ? sh.prim_y0[pb] : sh.prim_y1[pb]}, c2, s2);
    };
    auto supp_a = [&](Vec2 u) noexcept -> double {
        double best = v2_dot(get_va(0), u);
        for (int i = 1; i < nva; ++i) {
            const double val = v2_dot(get_va(i), u);
            if (val > best) best = val;
        }
        return best;
    };
    auto supp_b = [&](Vec2 u) noexcept -> double {
        double best = v2_dot(get_vb(0), u);
        for (int i = 1; i < nvb; ++i) {
            const double val = v2_dot(get_vb(i), u);
            if (val > best) best = val;
        }
        return best;
    };

    if (need >= 0.0) {
        if (ka == PrimKind::Disk || kb == PrimKind::Disk) return TriBool::CertainFalse;
        bool any_ambig = false;
        if (ka == PrimKind::Poly) {
            const int oa = static_cast<int>(sh.prim_voff[pa]);
            for (int i = 0; i < nva; ++i) {
                const Vec2 u = v2_rot({sh.poly_nx[oa + i], sh.poly_ny[oa + i]}, c1, s1);
                const double hA = v2_dot(get_va(i), u);
                const double hBn = supp_b({-u.x, -u.y}) - v2_dot(shift, u);
                const double m = (hA + hBn) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        } else {
            const Vec2 e = v2_sub(get_va(1), get_va(0));
            const double len = vx_sqrt(v2_norm2(e));
            if (len <= 1e-30) return TriBool::Ambiguous;
            const Vec2 u{e.y / len, -e.x / len};
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                const Vec2 us{sgn * u.x, sgn * u.y};
                const double m = (supp_a(us) + supp_b({-us.x, -us.y}) - v2_dot(shift, us)) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        }
        if (kb == PrimKind::Poly) {
            const int ob = static_cast<int>(sh.prim_voff[pb]);
            for (int i = 0; i < nvb; ++i) {
                const Vec2 u = v2_rot({sh.poly_nx[ob + i], sh.poly_ny[ob + i]}, c2, s2);
                const double hB = v2_dot(get_vb(i), u) + v2_dot(shift, u);
                const double hAn = supp_a({-u.x, -u.y});
                const double m = (hAn + hB) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        } else {
            const Vec2 e = v2_sub(get_vb(1), get_vb(0));
            const double len = vx_sqrt(v2_norm2(e));
            if (len <= 1e-30) return TriBool::Ambiguous;
            const Vec2 u{e.y / len, -e.x / len};
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                const Vec2 us{sgn * u.x, sgn * u.y};
                const double m = (supp_a({-us.x, -us.y}) + supp_b(us) + v2_dot(shift, us)) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainTrue;
    }

    // Case B: need < 0 -> delegate to fast Disk-Poly or GJK
    if (ka == PrimKind::Disk || kb == PrimKind::Disk) {
        const bool a_is_d = (ka == PrimKind::Disk);
        const Vec2 q = a_is_d ? v2_sub(get_va(0), shift) : v2_add(get_vb(0), shift);
        const int poly_p = a_is_d ? pb : pa;
        const double cp = a_is_d ? c2 : c1;
        const double sp = a_is_d ? s2 : s1;
        const int nv = static_cast<int>(sh.prim_nv[poly_p]);
        const int op = static_cast<int>(sh.prim_voff[poly_p]);
        double max_s = -1e300;
        for (int i = 0; i < nv; ++i) {
            const Vec2 vi = v2_rot({sh.poly_vx[op + i], sh.poly_vy[op + i]}, cp, sp);
            const Vec2 ni = v2_rot({sh.poly_nx[op + i], sh.poly_ny[op + i]}, cp, sp);
            const double s = v2_dot(v2_sub(q, vi), ni);
            if (s > max_s) max_s = s;
        }
        double pd = 0.0;
        if (max_s <= -guard) {
            pd = (-max_s) + rsum;
        } else if (max_s >= guard) {
            double best_d2 = 1e300;
            for (int i = 0; i < nv; ++i) {
                const int j = (i + 1 == nv) ? 0 : (i + 1);
                const Vec2 vi = v2_rot({sh.poly_vx[op + i], sh.poly_vy[op + i]}, cp, sp);
                const Vec2 vj = v2_rot({sh.poly_vx[op + j], sh.poly_vy[op + j]}, cp, sp);
                const double sd2 = dist2_point_seg_fp64(q, vi, vj);
                if (sd2 < best_d2) best_d2 = sd2;
            }
            pd = rsum - vx_sqrt(best_d2);
        } else {
            return TriBool::Ambiguous;
        }
        if (pd - delta > guard) return TriBool::CertainTrue;
        if (pd - delta < -guard) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Rounded Poly-Poly / Capsule-Poly with thr = rsum - delta > 0: GJK
    const double thr = -need;
    const double lo_t = (thr > guard) ? (thr - guard) : 0.0;
    const double hi_t = thr + guard;
    auto supp_pt_a = [&](Vec2 u) noexcept -> Vec2 {
        Vec2 bp = get_va(0);
        double best = v2_dot(bp, u);
        for (int i = 1; i < nva; ++i) {
            const Vec2 p = get_va(i);
            const double val = v2_dot(p, u);
            if (val > best) { best = val; bp = p; }
        }
        return bp;
    };
    auto supp_pt_b = [&](Vec2 u) noexcept -> Vec2 {
        Vec2 bp = get_vb(0);
        double best = v2_dot(bp, u);
        for (int i = 1; i < nvb; ++i) {
            const Vec2 p = get_vb(i);
            const double val = v2_dot(p, u);
            if (val > best) { best = val; bp = p; }
        }
        return bp;
    };
    auto gjk_s = [&](Vec2 d) noexcept -> Vec2 {
        const Vec2 a = supp_pt_a(d);
        const Vec2 b = supp_pt_b({-d.x, -d.y});
        return {a.x - b.x - shift.x, a.y - b.y - shift.y};
    };

    Vec2 s0 = gjk_s((d2 > 1e-24) ? dbc : Vec2{1.0, 0.0});
    Vec2 s1p{0.0, 0.0};
    Vec2 v = s0;
    int ns = 1;
    for (int it = 0; it < 20; ++it) {
        const double v2 = v2_norm2(v);
        if (v2 < lo_t * lo_t) return TriBool::CertainTrue;
        const Vec2 w = gjk_s({-v.x, -v.y});
        const double wv = v2_dot(w, v);
        if (wv > 0.0 && wv * wv > hi_t * hi_t * v2) return TriBool::CertainFalse;
        if (v2 - wv <= 1e-13 * v2) return TriBool::Ambiguous;
        if (ns == 1) {
            const Vec2 e = v2_sub(w, s0);
            const double ee = v2_norm2(e);
            if (ee <= 1e-28) return TriBool::Ambiguous;
            const double t = -v2_dot(s0, e) / ee;
            if (t <= 0.0) { v = s0; ns = 1; }
            else if (t >= 1.0) { s0 = w; v = w; ns = 1; }
            else { s1p = w; v = v2_add(s0, v2_scale(t, e)); ns = 2; }
        } else {
            const double cr = v2_cross(v2_sub(s1p, s0), v2_sub(w, s0));
            if (rsa_iv::detail::abs_d(cr) > 1e-26) {
                Vec2 t0 = s0, t1p = s1p, t2 = w;
                if (cr < 0.0) { const Vec2 tmp = t0; t0 = t1p; t1p = tmp; }
                auto in_e = [&](Vec2 p, Vec2 q) noexcept -> bool {
                    const Vec2 e = v2_sub(q, p);
                    return v2_cross(e, {-p.x, -p.y}) >
                           guard * (rsa_iv::detail::abs_d(e.x) + rsa_iv::detail::abs_d(e.y) +
                                    rsa_iv::detail::abs_d(p.x) + rsa_iv::detail::abs_d(p.y));
                };
                if (in_e(t0, t1p) && in_e(t1p, t2) && in_e(t2, t0)) return TriBool::CertainTrue;
            }
            auto proj = [](Vec2 p0, Vec2 p1, Vec2& ov, double& ot) noexcept -> double {
                const Vec2 e = v2_sub(p1, p0);
                const double ee = v2_norm2(e);
                if (ee <= 1e-28) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                const double t = -v2_dot(p0, e) / ee;
                if (t <= 0.0) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                if (t >= 1.0) { ot = 1.0; ov = p1; return v2_norm2(p1); }
                ot = t; ov = v2_add(p0, v2_scale(t, e)); return v2_norm2(ov);
            };
            Vec2 vA, vB; double tA = 0.0, tB = 0.0;
            const double d2A = proj(s0, w, vA, tA);
            const double d2B = proj(s1p, w, vB, tB);
            if (d2A <= d2B) {
                v = vA;
                if (tA <= 0.0) ns = 1;
                else if (tA >= 1.0) { s0 = w; ns = 1; }
                else { s1p = w; ns = 2; }
            } else {
                v = vB;
                if (tB <= 0.0) { s0 = s1p; ns = 1; }
                else if (tB >= 1.0) { s0 = w; ns = 1; }
                else { s0 = s1p; s1p = w; ns = 2; }
            }
        }
    }
    return TriBool::Ambiguous;
}

// ============================================================================
// 7. Unified Whole-Shape Overlap & Elimination Predicates (Mode A + Mode B)
//    On-the-fly 2-level cluster pruning -> ZERO local arrays on the device.
// ============================================================================

// Fast FP64 Tri-State overlap check between two posed shapes (dx = x2 - x1, dy = y2 - y1).
VX_HD VX_INLINE TriBool shape_overlap_tri_fp64(
    const Shape2D& sh,
    double dx, double dy,
    double t1, double c1, double s1,
    double t2, double c2, double s2
) noexcept {
    const double d2 = dx * dx + dy * dy;
    const double rmax2 = 2.0 * sh.r_max + sh.geom_guard;
    if (d2 >= rmax2 * rmax2) return TriBool::CertainFalse;
    if (sh.r_in > sh.geom_guard) {
        const double rin2 = 2.0 * sh.r_in - sh.geom_guard;
        if (d2 < rin2 * rin2) return TriBool::CertainTrue;
    }

    if (sh.mode == ShapeMode::ArcSpline) {
        if (sh.is_centered_disk) {
            return disk_disk_pd_gt_tri({0.0, 0.0}, sh.arc_rad[0], {0.0, 0.0}, sh.arc_rad[0],
                                       {dx, dy}, 0.0, sh.squared_guard);
        }
        const double g = sh.geom_guard + 2.0 * sh.arc_junction_eps;
        const double pd = arc_spline_min_support_sum_fp64(sh, dx, dy, t1, c1, s1, t2, c2, s2, -g);
        if (pd > g) return TriBool::CertainTrue;
        if (pd < -g) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Mode B: PrimitiveUnion with on-the-fly 2-level cluster pruning
    bool any_ambig = false;
    const Vec2 shift{dx, dy};
    if (sh.use_clusters) {
        const int G = sh.n_clusters;
        for (int gA = 0; gA < G; ++gA) {
            const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, c1, s1);
            const double rA = sh.cl_R[gA];
            const int a0 = sh.cl_start[gA];
            const int a1 = a0 + sh.cl_count[gA];
            for (int gB = 0; gB < G; ++gB) {
                const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, c2, s2);
                const double cdx = (cB.x + dx) - cA.x;
                const double cdy = (cB.y + dy) - cA.y;
                const double cR = rA + sh.cl_R[gB];
                if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                const int b0 = sh.cl_start[gB];
                const int b1 = b0 + sh.cl_count[gB];
                for (int a = a0; a < a1; ++a) {
                    for (int b = b0; b < b1; ++b) {
                        const TriBool r = poly_prim_pd_gt_tri(sh, a, b, c1, s1, c2, s2, shift, 0.0);
                        if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
                        if (r == TriBool::Ambiguous) any_ambig = true;
                    }
                }
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
    }

    const int m = sh.n_prims;
    for (int a = 0; a < m; ++a) {
        for (int b = 0; b < m; ++b) {
            const TriBool r = poly_prim_pd_gt_tri(sh, a, b, c1, s1, c2, s2, shift, 0.0);
            if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
    }
    return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
}

// Certified rsa_iv::Iv Tri-State overlap / elimination test!
// When delta_per_core_rad > 0 (voxel sweep): tests whether PD(K_a, K_b) > h_xy + r_core[a] * rot_chord.
// Outputs winning primitive pair (out_pa, out_pb) when CertainTrue (0xFFFF for ArcSpline/inscribed).
VX_HD VX_INLINE TriBool shape_pd_gt_iv(
    const Shape2D& sh,
    Iv dx, Iv dy,
    Iv c1, Iv s1,
    Iv c2, Iv s2,
    Iv h_xy, Iv rot_chord,
    uint16_t* out_pa = nullptr,
    uint16_t* out_pb = nullptr
) noexcept {
    // Fast global bounding / inscribed filters in Iv
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    const Iv r_max_iv(sh.r_max);
    const Iv outer_full = rsa_iv::mul(Iv(2.0), r_max_iv);
    if (d2.lo >= rsa_iv::sqr(Iv(outer_full.hi)).hi) return TriBool::CertainFalse;

    // Theta-independent inscribed-circle kill: needs dist < 2*r_in - h_xy
    if (sh.r_in > 0.0) {
        const Iv in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), h_xy);
        if (in_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(in_eff.lo)).lo) {
            if (out_pa) *out_pa = 0xFFFFu;
            if (out_pb) *out_pb = 0xFFFFu;
            return TriBool::CertainTrue;
        }
    }

    if (sh.mode == ShapeMode::ArcSpline) {
        const Iv delta = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.r_max), rot_chord));
        const TriBool res = arc_spline_pd_gt_iv(sh, dx, dy, c1, s1, c2, s2, delta);
        if (res == TriBool::CertainTrue) {
            if (out_pa) *out_pa = 0xFFFFu;
            if (out_pb) *out_pb = 0xFFFFu;
        }
        return res;
    }

    // Mode B: PrimitiveUnion with certified Iv 2-level cluster pruning!
    bool any_ambig = false;
    const IvVec2 shift{dx, dy};
    if (sh.use_clusters) {
        const int G = sh.n_clusters;
        for (int gA = 0; gA < G; ++gA) {
            const IvVec2 cA = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gA]), Iv(sh.cl_cy[gA]), c1, s1);
            const int a0 = sh.cl_start[gA];
            const int a1 = a0 + sh.cl_count[gA];
            // Minimum possible delta inside cluster gA (lower bound for safe cluster rejection)
            double min_rcore_a = sh.prim_rcore[a0];
            for (int a = a0 + 1; a < a1; ++a) {
                if (sh.prim_rcore[a] < min_rcore_a) min_rcore_a = sh.prim_rcore[a];
            }
            const Iv cl_min_delta = rsa_iv::add(h_xy, rsa_iv::mul(Iv(min_rcore_a), rot_chord));
            const Iv rA_eff = rsa_iv::sub(Iv(sh.cl_R[gA]), Iv(cl_min_delta.lo));
            for (int gB = 0; gB < G; ++gB) {
                const Iv cR = rsa_iv::add(rA_eff, Iv(sh.cl_R[gB]));
                if (cR.hi <= 0.0) continue;
                const IvVec2 cB = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gB]), Iv(sh.cl_cy[gB]), c2, s2);
                const Iv cdx = rsa_iv::sub(rsa_iv::add(cB.x, dx), cA.x);
                const Iv cdy = rsa_iv::sub(rsa_iv::add(cB.y, dy), cA.y);
                const Iv cd2 = rsa_iv::add(rsa_iv::sqr(cdx), rsa_iv::sqr(cdy));
                if (cd2.lo >= rsa_iv::sqr(Iv(cR.hi)).hi) continue;
                const int b0 = sh.cl_start[gB];
                const int b1 = b0 + sh.cl_count[gB];
                for (int a = a0; a < a1; ++a) {
                    const Iv delta_a = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.prim_rcore[a]), rot_chord));
                    for (int b = b0; b < b1; ++b) {
                        const TriBool r = poly_prim_pd_gt_iv(sh, a, b, c1, s1, c2, s2, shift, delta_a);
                        if (r == TriBool::CertainTrue) {
                            if (out_pa) *out_pa = static_cast<uint16_t>(a);
                            if (out_pb) *out_pb = static_cast<uint16_t>(b);
                            return TriBool::CertainTrue;
                        }
                        if (r == TriBool::Ambiguous) any_ambig = true;
                    }
                }
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
    }

    const int m = sh.n_prims;
    for (int a = 0; a < m; ++a) {
        const Iv delta_a = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.prim_rcore[a]), rot_chord));
        for (int b = 0; b < m; ++b) {
            const TriBool r = poly_prim_pd_gt_iv(sh, a, b, c1, s1, c2, s2, shift, delta_a);
            if (r == TriBool::CertainTrue) {
                if (out_pa) *out_pa = static_cast<uint16_t>(a);
                if (out_pb) *out_pb = static_cast<uint16_t>(b);
                return TriBool::CertainTrue;
            }
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
    }
    return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
}

// ============================================================================
// 8. Host-Only Exact Shape Constructors & Self-Contained JSON Loader
//    (Zero Python! Built-ins: disk, ckk_hw140_r025, w2a_rt0.44_ds0.04_db0.22,
//     vc8_apex_ogive_c28_s58, E8 C-ring, T10 iso-radial twins, unit_square)
// ============================================================================

#if !defined(__CUDA_ARCH__)

namespace detail_host {

struct RawArc {
    double cx, cy, R, a0, a1;
};

struct HostPrim {
    PrimKind kind = PrimKind::Disk;
    double r = 0.0;
    int nv = 0;
    std::array<Vec2, MAX_SINGLE_POLY_VERTS> v{};
    std::array<Vec2, MAX_SINGLE_POLY_VERTS> n{};
    Vec2 bc{};
    double br = 0.0;
    double r_in_bc = 0.0;
    double r_core = 0.0;
    double r_outer = 0.0;

    // Caller holds FE_UPWARD. For a capsule, any verified point on the
    // segment carries a material disk; the projection only chooses a witness.
    double inscribed_at(Vec2 center) const {
        const Iv x(center.x), y(center.y);
        if (kind == PrimKind::Poly) {
            double depth = std::numeric_limits<double>::infinity();
            for (int i = 0; i < nv; ++i) {
                const Vec2 a = v[i], b = v[(i+1) % nv];
                const Iv dx = rsa_iv::sub(Iv(b.x),Iv(a.x)), dy = rsa_iv::sub(Iv(b.y),Iv(a.y));
                const Iv cross = rsa_iv::sub(rsa_iv::mul(dx,rsa_iv::sub(y,Iv(a.y))),
                                             rsa_iv::mul(dy,rsa_iv::sub(x,Iv(a.x))));
                const Iv length = rsa_iv::hypot_iv(dx,dy);
                if (!(length.lo > 0 && cross.lo >= 0)) return 0.0;
                depth = std::min(depth, rsa_iv::div(cross,length).lo);
            }
            return rsa_iv::add(Iv(depth),Iv(r)).lo;
        }
        IvVec2 point{Iv(v[0].x), Iv(v[0].y)};
        if (kind == PrimKind::Capsule) {
            const Vec2 e = v2_sub(v[1], v[0]);
            const double u = std::clamp(v2_dot(v2_sub(center,v[0]),e) / v2_norm2(e), 0.0, 1.0);
            if (std::isfinite(u))
                point = iv_seg_point(point, {Iv(v[1].x), Iv(v[1].y)}, u);
        }
        const Iv d = rsa_iv::hypot_iv(rsa_iv::sub(x,point.x), rsa_iv::sub(y,point.y));
        return std::max(0.0, rsa_iv::sub(Iv(r),d).lo);
    }

    void finalize() {
        if (!(r >= 0.0) || !std::isfinite(r) || nv < 1 || nv > MAX_SINGLE_POLY_VERTS)
            throw std::runtime_error("Invalid primitive radius or count");
        for (int i = 0; i < nv; ++i)
            if (!std::isfinite(v[i].x) || !std::isfinite(v[i].y))
                throw std::runtime_error("Nonfinite primitive vertex");
        if (kind == PrimKind::Disk) {
            nv = 1;
            if (!(r > 0.0)) throw std::runtime_error("Disk radius must be > 0");
            bc = v[0];
        } else if (kind == PrimKind::Capsule) {
            nv = 2;
            if (!(r > 0.0)) throw std::runtime_error("Capsule radius must be > 0");
            const Vec2 e = v2_sub(v[1], v[0]);
            const double len = std::hypot(e.x, e.y);
            if (len == 0.0) {
                kind = PrimKind::Disk;
                nv = 1;
                bc = v[0];
            } else {
                n[0] = {e.y / len, -e.x / len};
                n[1] = {-e.y / len, e.x / len};
                bc = {0.5 * (v[0].x + v[1].x), 0.5 * (v[0].y + v[1].y)};
            }
        } else {
            if (nv < 3 || nv > MAX_SINGLE_POLY_VERTS) {
                throw std::runtime_error("Poly vertex count out of [3, 64]");
            }
            if (r < 0.0) throw std::runtime_error("Poly radius must be >= 0");
            double area2 = 0.0;
            for (int i = 0; i < nv; ++i) {
                area2 += v2_cross(v[i], v[(i + 1) % nv]);
            }
            if (area2 < 0.0) {
                std::reverse(v.begin(), v.begin() + nv);
                area2 = -area2;
            }
            if (area2 <= 1e-18) throw std::runtime_error("Degenerate zero-area Poly");
            // Every oriented edge must support the entire polygon. Local turns alone
            // also accept self-intersecting star orderings. Coordinates are exact dyadics.
            using Q = boost::multiprecision::cpp_rational;
            for (int i = 0; i < nv; ++i) {
                const Vec2 a = v[i], b = v[(i+1) % nv];
                const Q dx = Q(b.x) - Q(a.x), dy = Q(b.y) - Q(a.y);
                for (int j = 0; j < nv; ++j) {
                    if (j == i) continue;
                    const Vec2 q = v[j];
                    if ((q.x == a.x && q.y == a.y) ||
                        dx * (Q(q.y) - Q(a.y)) < dy * (Q(q.x) - Q(a.x)))
                        throw std::runtime_error("Non-convex or degenerate Poly primitive");
                }
            }
            Vec2 c{0.0, 0.0};
            for (int i = 0; i < nv; ++i) {
                const Vec2 e = v2_sub(v[(i + 1) % nv], v[i]);
                const double el = std::hypot(e.x, e.y);
                n[i] = {e.y / el, -e.x / el};
                c.x += v[i].x;
                c.y += v[i].y;
            }
            bc = {c.x / static_cast<double>(nv), c.y / static_cast<double>(nv)};
        }
        rsa_iv::FpuRoundUpGuard guard;
        r_in_bc = inscribed_at(bc);
        if (r_in_bc == 0.0) {
            bc = v[0];
            r_in_bc = r;
        }
        br = r_core = 0.0;
        for (int i = 0; i < nv; ++i) {
            const Iv vx(v[i].x), vy(v[i].y);
            r_core = std::max(r_core, rsa_iv::hypot_iv(vx,vy).hi);
            const Iv dist = rsa_iv::hypot_iv(rsa_iv::sub(vx,Iv(bc.x)), rsa_iv::sub(vy,Iv(bc.y)));
            br = std::max(br, rsa_iv::add(dist,Iv(r)).hi);
        }
        r_outer = rsa_iv::add(Iv(r_core),Iv(r)).hi;
        if (!std::isfinite(r_outer) || !std::isfinite(br))
            throw std::runtime_error("Primitive bounds exceed binary64 range");
    }
};

inline void set_shape_name(Shape2D& sh, const std::string& id) noexcept {
    std::memset(sh.name, 0, sizeof(sh.name));
    const size_t n = std::min(id.size(), sizeof(sh.name) - 1);
    std::memcpy(sh.name, id.data(), n);
}

inline void compute_arc_body_moments(
    const std::vector<RawArc>& raw,
    double& out_area,
    Vec2& out_centroid,
    double& out_perim
) {
    double A = 0.0, Mx = 0.0, My = 0.0, P = 0.0;
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& ar = raw[i];
        const auto& nxt = raw[(i + 1) % n];
        double da = ar.a1 - ar.a0;
        if (da < -1e-12) throw std::runtime_error("Negative arc span");
        if (da < 0.0) da = 0.0;

        const Vec2 p0{ar.cx + ar.R * std::cos(ar.a0), ar.cy + ar.R * std::sin(ar.a0)};
        const Vec2 p1{ar.cx + ar.R * std::cos(ar.a1), ar.cy + ar.R * std::sin(ar.a1)};
        const Vec2 q0{nxt.cx + nxt.R * std::cos(nxt.a0), nxt.cy + nxt.R * std::sin(nxt.a0)};

        if (da > 1e-15 && ar.R > 0.0) {
            const int splits = std::max(1, static_cast<int>(std::ceil(da / VX_HALF_PI)));
            const double step = da / splits;
            for (int s = 0; s < splits; ++s) {
                const double t0 = ar.a0 + s * step;
                const double t1 = ar.a0 + (s + 1) * step;
                const double dt = t1 - t0;
                const Vec2 s0{ar.cx + ar.R * std::cos(t0), ar.cy + ar.R * std::sin(t0)};
                const Vec2 s1{ar.cx + ar.R * std::cos(t1), ar.cy + ar.R * std::sin(t1)};
                const double cr = v2_cross(s0, s1);
                A += 0.5 * cr;
                Mx += (1.0 / 6.0) * cr * (s0.x + s1.x);
                My += (1.0 / 6.0) * cr * (s0.y + s1.y);

                const double a_cap = 0.5 * ar.R * ar.R * (dt - std::sin(dt));
                const double sh_v = std::sin(0.5 * dt);
                const double m_rad = (2.0 / 3.0) * ar.R * ar.R * ar.R * sh_v * sh_v * sh_v;
                const double mid = 0.5 * (t0 + t1);
                A += a_cap;
                Mx += a_cap * ar.cx + m_rad * std::cos(mid);
                My += a_cap * ar.cy + m_rad * std::sin(mid);
                P += ar.R * dt;
            }
        } else {
            const double cr = v2_cross(p0, p1);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p0.x + p1.x);
            My += (1.0 / 6.0) * cr * (p0.y + p1.y);
        }
        const double seg_len = std::hypot(q0.x - p1.x, q0.y - p1.y);
        if (seg_len > 1e-15) {
            const double cr = v2_cross(p1, q0);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p1.x + q0.x);
            My += (1.0 / 6.0) * cr * (p1.y + q0.y);
            P += seg_len;
        }
    }
    if (A <= 1e-14) throw std::runtime_error("Non-positive arc body area");
    out_area = A;
    out_centroid = {Mx / A, My / A};
    out_perim = P;
}

inline Shape2D finalize_arc_body(
    const std::string& id,
    std::vector<RawArc> raw,
    bool is_disk_hull_flag = false,
    double requested_period = VX_TWO_PI,
    bool normalize_area = true
) {
    if (raw.empty()) throw std::runtime_error("Empty arc list: " + id);
    double A0 = 0.0, P0 = 0.0;
    Vec2 C0{0.0, 0.0};
    compute_arc_body_moments(raw, A0, C0, P0);
    if (normalize_area) {
        const double sc = 1.0 / std::sqrt(A0);
        for (auto& ar : raw) {
            ar.cx = (ar.cx - C0.x) * sc;
            ar.cy = (ar.cy - C0.y) * sc;
            ar.R *= sc;
        }
        compute_arc_body_moments(raw, A0, C0, P0);
        if (std::abs(A0 - 1.0) > 1e-12 || std::hypot(C0.x, C0.y) > 1e-12) {
            const double sc2 = 1.0 / std::sqrt(A0);
            for (auto& ar : raw) {
                ar.cx = (ar.cx - C0.x) * sc2;
                ar.cy = (ar.cy - C0.y) * sc2;
                ar.R *= sc2;
            }
            compute_arc_body_moments(raw, A0, C0, P0);
        }
    }

    struct Piece { double cx, cy, R, a0, a1; };
    std::vector<Piece> pieces;
    for (const auto& ar : raw) {
        double a0 = ar.a0, a1 = ar.a1;
        while (a0 < 0.0) { a0 += VX_TWO_PI; a1 += VX_TWO_PI; }
        while (a0 >= VX_TWO_PI) { a0 -= VX_TWO_PI; a1 -= VX_TWO_PI; }
        if (a1 - a0 <= 1e-13) continue;
        if (a1 <= VX_TWO_PI + 1e-13) {
            pieces.push_back({ar.cx, ar.cy, ar.R, a0, std::min(a1, VX_TWO_PI)});
        } else {
            if (VX_TWO_PI - a0 > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.R, a0, VX_TWO_PI});
            double rem = a1 - VX_TWO_PI;
            while (rem > VX_TWO_PI) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, VX_TWO_PI});
                rem -= VX_TWO_PI;
            }
            if (rem > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, rem});
        }
    }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& p, const Piece& q) { return p.a0 < q.a0; });
    if (pieces.empty() || std::abs(pieces.front().a0) > 1e-7 ||
        std::abs(pieces.back().a1 - VX_TWO_PI) > 1e-7) {
        throw std::runtime_error("Incomplete arc Gauss map: " + id);
    }
    pieces.front().a0 = 0.0;
    pieces.back().a1 = VX_TWO_PI;
    for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        const double gap = pieces[i + 1].a0 - pieces[i].a1;
        if (std::abs(gap) > 1e-7) throw std::runtime_error("Gauss-map gap in " + id);
        const double mid = 0.5 * (pieces[i].a1 + pieces[i + 1].a0);
        pieces[i].a1 = mid;
        pieces[i + 1].a0 = mid;
    }

    std::vector<Piece> final_arcs;
    constexpr double MAX_SPAN = VX_HALF_PI - 1e-4;
    for (const auto& p : pieces) {
        const double span = p.a1 - p.a0;
        if (span <= 1e-13) continue;
        const int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
        for (int k = 0; k < nsub; ++k) {
            const double t0 = (k == 0) ? p.a0 : (p.a0 + span * k / nsub);
            const double t1 = (k + 1 == nsub) ? p.a1 : (p.a0 + span * (k + 1) / nsub);
            final_arcs.push_back({p.cx, p.cy, p.R, t0, t1});
        }
    }
    const int M = static_cast<int>(final_arcs.size());
    if (M <= 0 || M > MAX_ARCS) {
        throw std::runtime_error("ArcSpline arc count out of [1, 64] for " + id + ": " + std::to_string(M));
    }

    Shape2D sh{};
    sh.mode = ShapeMode::ArcSpline;
    sh.is_disk_hull = is_disk_hull_flag ? 1 : 0;
    set_shape_name(sh, id);
    sh.n_arcs = M;
    sh.area = A0;
    sh.perimeter = P0;
    sh.vex_exact = 2.0 * A0 + (P0 * P0) / VX_TWO_PI;

    double max_junc_gap = 0.0;
    for (int i = 0; i < M; ++i) {
        sh.arc_cx[i] = final_arcs[i].cx;
        sh.arc_cy[i] = final_arcs[i].cy;
        sh.arc_rad[i] = final_arcs[i].R;
        sh.arc_ang[i] = final_arcs[i].a0;
        sh.arc_ux[i] = std::cos(final_arcs[i].a0);
        sh.arc_uy[i] = std::sin(final_arcs[i].a0);
    }
    sh.arc_ang[M] = VX_TWO_PI;
    sh.arc_ux[M] = 1.0;
    sh.arc_uy[M] = 0.0;

    for (int i = 0; i < M; ++i) {
        const int nxt = (i + 1) % M;
        const double ux = sh.arc_ux[i + 1], uy = sh.arc_uy[i + 1];
        const double h1 = ux * sh.arc_cx[i] + uy * sh.arc_cy[i] + sh.arc_rad[i];
        const double h2 = ux * sh.arc_cx[nxt] + uy * sh.arc_cy[nxt] + sh.arc_rad[nxt];
        const double diff = std::abs(h1 - h2);
        if (diff > 1e-6) throw std::runtime_error("ArcSpline support discontinuity in " + id);
        if (diff > max_junc_gap) max_junc_gap = diff;
    }
    sh.arc_junction_eps = max_junc_gap + 1e-14;

    // On each arc (span < pi), support extrema occur at the two ends or
    // at +/-c/|c| inside its cone. Include stationary points on uncertain signs.
    double rmax = 0.0, rin = std::numeric_limits<double>::infinity();
    bool centered_disk = true;
    {
        rsa_iv::FpuRoundUpGuard guard;
        for (int i = 0; i < M; ++i) {
            const Iv radius(sh.arc_rad[i]);
            const Iv cx(sh.arc_cx[i]), cy(sh.arc_cy[i]);
            const Iv cn = rsa_iv::hypot_iv(cx, cy);
            const auto a = iv_trig::sincos_point_iv(sh.arc_ang[i]);
            const auto b = i+1 == M ? IvSinCos{Iv(1.0), Iv(0.0)}
                                    : iv_trig::sincos_point_iv(sh.arc_ang[i+1]);
            const auto support = [&](IvSinCos u) {
                return rsa_iv::add(radius, rsa_iv::add(rsa_iv::mul(cx,u.c), rsa_iv::mul(cy,u.s)));
            };
            const Iv ha = support(a), hb = support(b);
            rmax = std::max(rmax, std::max(ha.hi, hb.hi));
            rin = std::min(rin, std::min(ha.lo, hb.lo));
            const Iv left  = rsa_iv::sub(rsa_iv::mul(a.c,cy), rsa_iv::mul(a.s,cx));
            const Iv right = rsa_iv::sub(rsa_iv::mul(cx,b.s), rsa_iv::mul(cy,b.c));
            if (left.hi >= 0 && right.hi >= 0) rmax = std::max(rmax, rsa_iv::add(radius,cn).hi);
            if (left.lo <= 0 && right.lo <= 0) rin = std::min(rin, rsa_iv::sub(radius,cn).lo);
            centered_disk = centered_disk && sh.arc_cx[i] == 0.0 && sh.arc_cy[i] == 0.0
                                          && sh.arc_rad[i] == sh.arc_rad[0];
        }
    }
    sh.r_max = sh.r_core_max = rmax;
    sh.r_in = std::max(0.0, rin);
    sh.geom_guard = vx_roundoff(sh.r_max);
    sh.squared_guard = vx_roundoff(16.0 * sh.r_max * sh.r_max);
    sh.is_centered_disk = centered_disk;
    sh.is_c2_symmetric = centered_disk;
    sh.is_c4_symmetric = centered_disk;
    if (requested_period != VX_TWO_PI) {
        if (!std::isfinite(requested_period) || !(requested_period > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for " + id);
        }
        const double order_d = std::round(VX_TWO_PI / requested_period);
        if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
              requested_period == VX_TWO_PI / order_d && centered_disk)) {
            throw std::runtime_error("ArcSpline " + id + " lacks verified exact symmetry for requested theta_period");
        }
    }
    sh.theta_period = VX_TWO_PI;
    return sh;
}

inline Shape2D build_disk_hull_arc_shape(
    const std::string& id,
    const std::vector<std::array<double, 3>>& input_disks,
    double requested_period = VX_TWO_PI
) {
    struct Dk { double x, y, r; };
    std::vector<Dk> disks;
    for (const auto& d : input_disks) {
        if (!std::isfinite(d[0]) || !std::isfinite(d[1]) || !(d[2] >= 0.0) || !std::isfinite(d[2]))
            throw std::runtime_error("Invalid disk-hull geometry");
        disks.push_back({d[0], d[1], d[2]});
    }
    std::vector<bool> keep(disks.size(), true);
    {
        rsa_iv::FpuRoundUpGuard guard;
        for (size_t i = 0; i < disks.size(); ++i) {
            for (size_t j = 0; j < disks.size(); ++j) {
                if (i == j || !keep[j] || disks[j].r < disks[i].r) continue;
                if (i < j && disks[i].r == disks[j].r) continue;
                const Iv dx = rsa_iv::sub(Iv(disks[i].x), Iv(disks[j].x));
                const Iv dy = rsa_iv::sub(Iv(disks[i].y), Iv(disks[j].y));
                const Iv dr = rsa_iv::sub(Iv(disks[j].r), Iv(disks[i].r));
                if (rsa_iv::add(rsa_iv::sqr(dx),rsa_iv::sqr(dy)).hi <= rsa_iv::sqr(dr).lo) {
                    keep[i] = false;
                    break;
                }
            }
        }
    }
    std::vector<Dk> active;
    for (size_t i = 0; i < disks.size(); ++i) if (keep[i]) active.push_back(disks[i]);
    if (active.size() == 1) {
        if (!(active[0].r > 0.0)) throw std::runtime_error("Degenerate disk hull: " + id);
        // A single disk has known centroid and unit-area normalization.
        return finalize_arc_body(id, {{0.0, 0.0, 1.0 / std::sqrt(VX_PI), 0.0, VX_TWO_PI}},
                                 true, requested_period, false);
    }

    struct Edge { int from, to; double psi; };
    std::vector<Edge> edges;
    const int n = static_cast<int>(active.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = active[j].x - active[i].x;
            const double dy = active[j].y - active[i].y;
            const double L = std::hypot(dx, dy);
            const double dr = active[i].r - active[j].r;
            if (L <= std::abs(dr) + 1e-12) continue;
            const double ex = dx / L, ey = dy / L;
            const double epx = ey, epy = -ex;
            const double c = dr / L;
            const double s = std::sqrt(std::max(0.0, 1.0 - c * c));
            const double nx = c * ex + s * epx;
            const double ny = c * ey + s * epy;
            const double tx = -ny, ty = nx;
            const double H = nx * active[i].x + ny * active[i].y + active[i].r;
            const double ti = tx * (active[i].x + active[i].r * nx) + ty * (active[i].y + active[i].r * ny);
            const double tj = tx * (active[j].x + active[j].r * nx) + ty * (active[j].y + active[j].r * ny);
            bool ok = (tj >= ti - 1e-11);
            for (int m = 0; m < n && ok; ++m) {
                if (m == i || m == j) continue;
                const double hm = nx * active[m].x + ny * active[m].y + active[m].r;
                if (hm > H + 1e-10) ok = false;
                else if (hm >= H - 1e-10) {
                    const double tm = tx * (active[m].x + active[m].r * nx) + ty * (active[m].y + active[m].r * ny);
                    if (tm < ti - 1e-10 || tm > tj + 1e-10) ok = false;
                }
            }
            if (ok) edges.push_back({i, j, vx_wrap_0_2pi(std::atan2(ny, nx))});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.psi < b.psi; });
    std::vector<Edge> clean;
    for (const auto& e : edges) {
        if (!clean.empty() && std::abs(e.psi - clean.back().psi) < 1e-9) continue;
        clean.push_back(e);
    }
    if (clean.size() >= 2 && (VX_TWO_PI - clean.back().psi + clean.front().psi) < 1e-9) clean.pop_back();

    std::vector<RawArc> raw;
    const size_t E = clean.size();
    for (size_t q = 0; q < E; ++q) {
        const auto& prev = clean[(q + E - 1) % E];
        const auto& curr = clean[q];
        double a0 = prev.psi, a1 = curr.psi;
        if (a1 <= a0 + 1e-12) a1 += VX_TWO_PI;
        const auto& dk = active[curr.from];
        raw.push_back({dk.x, dk.y, dk.r, a0, a1});
    }
    return finalize_arc_body(id, std::move(raw), true, requested_period);
}

// Mirror-symmetric variable-curvature C^1 arc-spline constructor
inline Shape2D build_var_curv_triangle(
    const std::string& id,
    double psi_side, double r_base, double r_tip, double L_side,
    double delta_side, double delta_base_mid,
    double d_tip0 = 0.0, double r_tip_cap = -1.0
) {
    struct Seg { bool is_arc; double a0, a1, val; };
    std::vector<Seg> right_segs;

    const double a_base_end = -VX_HALF_PI + delta_base_mid;
    const double a_side_lo = psi_side - delta_side;
    const double a_side_hi = psi_side + delta_side;
    const double a_tip_cap_lo = VX_HALF_PI - d_tip0;

    right_segs.push_back({true, a_base_end, a_side_lo, r_base});
    if (delta_side > 1e-9) {
        const double R_side = L_side / (2.0 * std::sin(delta_side));
        right_segs.push_back({true, a_side_lo, a_side_hi, R_side});
    } else {
        right_segs.push_back({false, psi_side, psi_side, L_side});
    }
    if (d_tip0 > 1e-9) {
        const double rc = (r_tip_cap > 0.0) ? r_tip_cap : r_tip;
        right_segs.push_back({true, a_side_hi, a_tip_cap_lo, r_tip});
        right_segs.push_back({true, a_tip_cap_lo, VX_HALF_PI, rc});
    } else {
        right_segs.push_back({true, a_side_hi, VX_HALF_PI, r_tip});
    }

    double dx_rest = 0.0;
    for (const auto& s : right_segs) {
        if (s.is_arc) dx_rest += s.val * (std::cos(s.a1) - std::cos(s.a0));
        else dx_rest += -s.val * std::sin(s.a0);
    }
    const double L_base = -2.0 * dx_rest;
    if (L_base <= 1e-7) throw std::runtime_error("Invalid closure L_base in " + id);

    std::vector<Seg> full_segs;
    const bool last_arc = right_segs.back().is_arc;
    const size_t n_copy = last_arc ? (right_segs.size() - 1) : right_segs.size();
    for (size_t i = 0; i < n_copy; ++i) full_segs.push_back(right_segs[i]);
    if (last_arc) {
        const auto& top = right_segs.back();
        full_segs.push_back({true, top.a0, VX_PI - top.a0, top.val});
    }
    for (size_t idx = n_copy; idx > 0; --idx) {
        const auto& s = right_segs[idx - 1];
        if (s.is_arc) full_segs.push_back({true, VX_PI - s.a1, VX_PI - s.a0, s.val});
        else full_segs.push_back({false, VX_PI - s.a0, VX_PI - s.a0, s.val});
    }
    if (delta_base_mid > 1e-9) {
        const double R_base = L_base / (2.0 * std::sin(delta_base_mid));
        full_segs.push_back({true, 1.5 * VX_PI - delta_base_mid, 1.5 * VX_PI + delta_base_mid, R_base});
    } else {
        full_segs.push_back({false, 1.5 * VX_PI, 1.5 * VX_PI, L_base});
    }

    double px = 0.0, py = 0.0;
    std::vector<RawArc> raw;
    for (const auto& s : full_segs) {
        if (s.is_arc) {
            const double cx = px - s.val * std::cos(s.a0);
            const double cy = py - s.val * std::sin(s.a0);
            raw.push_back({cx, cy, s.val, s.a0, s.a1});
            px = cx + s.val * std::cos(s.a1);
            py = cy + s.val * std::sin(s.a1);
        } else {
            px += s.val * (-std::sin(s.a0));
            py += s.val * std::cos(s.a0);
        }
    }
    if (std::hypot(px, py) > 1e-10) throw std::runtime_error("Arc-spline failed to close: " + id);
    return finalize_arc_body(id, std::move(raw), false, VX_TWO_PI);
}

// Analytical Green's theorem area/centroid for arbitrary finite primitive unions
struct BndElem {
    bool is_arc = false;
    int owner = -1;
    Vec2 p0{}, p1{}, nrm{}, core0{}, core1{};
    Vec2 c{};
    double rad = 0.0, a0 = 0.0, a1 = 0.0;
};

inline double signed_dist_point_host_prim(Vec2 p, const HostPrim& k) noexcept {
    if (k.kind == PrimKind::Disk) return std::hypot(p.x - k.v[0].x, p.y - k.v[0].y) - k.r;
    if (k.kind == PrimKind::Capsule) return std::sqrt(dist2_point_seg_fp64(p, k.v[0], k.v[1])) - k.r;
    double max_s = -1e300;
    for (int i = 0; i < k.nv; ++i) {
        const double s = v2_dot(v2_sub(p, k.v[i]), k.n[i]);
        if (s > max_s) max_s = s;
    }
    if (max_s <= 0.0) return max_s - k.r;
    double best_d2 = 1e300;
    for (int i = 0; i < k.nv; ++i) {
        const double d2 = dist2_point_seg_fp64(p, k.v[i], k.v[(i + 1) % k.nv]);
        if (d2 < best_d2) best_d2 = d2;
    }
    return std::sqrt(best_d2) - k.r;
}

inline void emit_host_prim_boundary(const HostPrim& k, int owner, std::vector<BndElem>& out) {
    if (k.kind == PrimKind::Disk) {
        BndElem e; e.is_arc = true; e.owner = owner; e.c = k.v[0]; e.rad = k.r; e.a0 = 0.0; e.a1 = VX_TWO_PI;
        out.push_back(e);
    } else if (k.kind == PrimKind::Capsule) {
        const Vec2 d = v2_sub(k.v[1], k.v[0]);
        const double alpha = std::atan2(d.y, d.x);
        const double ar = alpha - VX_HALF_PI, al = alpha + VX_HALF_PI;
        const Vec2 nr = k.n[0], nl = k.n[1];
        BndElem s0; s0.is_arc = false; s0.owner = owner; s0.core0 = k.v[0]; s0.core1 = k.v[1]; s0.rad = k.r;
        s0.p0 = v2_add(k.v[0], v2_scale(k.r, nr)); s0.p1 = v2_add(k.v[1], v2_scale(k.r, nr)); s0.nrm = nr;
        out.push_back(s0);
        BndElem a1; a1.is_arc = true; a1.owner = owner; a1.c = k.v[1]; a1.rad = k.r; a1.a0 = ar; a1.a1 = al;
        out.push_back(a1);
        BndElem s1; s1.is_arc = false; s1.owner = owner; s1.core0 = k.v[1]; s1.core1 = k.v[0]; s1.rad = k.r;
        s1.p0 = v2_add(k.v[1], v2_scale(k.r, nl)); s1.p1 = v2_add(k.v[0], v2_scale(k.r, nl)); s1.nrm = nl;
        out.push_back(s1);
        BndElem a0; a0.is_arc = true; a0.owner = owner; a0.c = k.v[0]; a0.rad = k.r; a0.a0 = al; a0.a1 = ar + VX_TWO_PI;
        out.push_back(a0);
    } else {
        for (int i = 0; i < k.nv; ++i) {
            const int j = (i + 1) % k.nv;
            const Vec2 ni = k.n[i];
            BndElem s; s.is_arc = false; s.owner = owner; s.core0 = k.v[i]; s.core1 = k.v[j]; s.rad = k.r;
            s.p0 = v2_add(k.v[i], v2_scale(k.r, ni)); s.p1 = v2_add(k.v[j], v2_scale(k.r, ni)); s.nrm = ni;
            out.push_back(s);
            if (k.r > 0.0) {
                const Vec2 nj = k.n[j];
                double a0 = std::atan2(ni.y, ni.x), a1 = std::atan2(nj.y, nj.x);
                if (a1 < a0) a1 += VX_TWO_PI;
                if (a1 > a0 + 1e-13) {
                    BndElem a; a.is_arc = true; a.owner = owner; a.c = k.v[j]; a.rad = k.r; a.a0 = a0; a.a1 = a1;
                    out.push_back(a);
                }
            }
        }
    }
}

inline void add_ang_range(double ang, double a0, double a1, std::vector<double>& brks) {
    const double k0 = std::floor((a0 - ang) / VX_TWO_PI);
    for (int m = 0; m <= 2; ++m) {
        const double a = ang + (k0 + m) * VX_TWO_PI;
        if (a > a0 + 1e-13 && a < a1 - 1e-13) brks.push_back(a);
    }
}

inline bool boundary_midpoint_inside(const BndElem& el, double t, const HostPrim& body) noexcept {
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
    __extension__ using F128 = __float128;
#else
    using F128 = long double;
#endif
    F128 x, y;
    if (el.is_arc) {
        // Renormalization removes the radial error of the binary64 trig pair.
        const F128 c = static_cast<F128>(std::cos(t));
        const F128 s = static_cast<F128>(std::sin(t));
        const F128 r = static_cast<F128>(el.rad) *
            (static_cast<F128>(1.0) - (c * c + s * s - static_cast<F128>(1.0)) * static_cast<F128>(0.5));
        x = static_cast<F128>(el.c.x) + r * c;
        y = static_cast<F128>(el.c.y) + r * s;
    } else {
        const F128 ft = static_cast<F128>(t);
        x = static_cast<F128>(el.p0.x) + ft * (static_cast<F128>(el.p1.x) - static_cast<F128>(el.p0.x));
        y = static_cast<F128>(el.p0.y) + ft * (static_cast<F128>(el.p1.y) - static_cast<F128>(el.p0.y));
    }
    const F128 rr = static_cast<F128>(body.r) * static_cast<F128>(body.r);
    if (body.kind == PrimKind::Disk) {
        const F128 dx = x - static_cast<F128>(body.v[0].x);
        const F128 dy = y - static_cast<F128>(body.v[0].y);
        return dx * dx + dy * dy < rr;
    }
    bool in_core = (body.kind == PrimKind::Poly);
    for (int i = 0; i < body.nv; ++i) {
        const Vec2 a = body.v[i];
        const Vec2 b = body.v[(i + 1) % body.nv];
        const F128 wx = x - static_cast<F128>(a.x);
        const F128 wy = y - static_cast<F128>(a.y);
        const F128 dx = static_cast<F128>(b.x) - static_cast<F128>(a.x);
        const F128 dy = static_cast<F128>(b.y) - static_cast<F128>(a.y);
        const F128 cr = dx * wy - dy * wx;
        const F128 proj = dx * wx + dy * wy;
        const F128 dd = dx * dx + dy * dy;
        if (cr <= static_cast<F128>(0.0)) in_core = false;
        const bool shared = el.is_arc && el.rad == body.r && el.c.x == a.x && el.c.y == a.y;
        if ((!shared && wx * wx + wy * wy < rr) ||
            (proj > static_cast<F128>(0.0) && proj < dd && cr * cr < dd * rr)) {
            return true;
        }
    }
    return in_core;
}

// The signed-distance band in is_covered only triggers a closer look. It
// cannot decide coincidence: two opposing walls can bound a real narrow slot.
// Match carriers consistently when splitting and when classifying subedges.
inline bool same_line_carrier(const BndElem& a, const BndElem& b) noexcept {
    const Vec2 ab = v2_sub(a.p1, a.p0), cd = v2_sub(b.p1, b.p0);
    if (ab.x == 0 && cd.x == 0) return a.p0.x == b.p0.x;
    if (ab.y == 0 && cd.y == 0) return a.p0.y == b.p0.y;
    // A rotated T joint can have a rounded vertex in the middle of a long
    // edge. Bound its perpendicular error at the scale of the input points.
    const bool first_longer = v2_norm2(ab) >= v2_norm2(cd);
    const BndElem& line = first_longer ? a : b;
    const BndElem& part = first_longer ? b : a;
    const Vec2 d = first_longer ? ab : cd;
    const double scale = std::max({std::abs(line.p0.x), std::abs(line.p0.y),
                                   std::abs(line.p1.x), std::abs(line.p1.y),
                                   std::abs(part.p0.x), std::abs(part.p0.y),
                                   std::abs(part.p1.x), std::abs(part.p1.y)});
    const double limit = 8 * std::numeric_limits<double>::epsilon() * scale * std::hypot(d.x, d.y);
    return std::abs(v2_cross(d, v2_sub(part.p0, line.p0))) <= limit &&
           std::abs(v2_cross(d, v2_sub(part.p1, line.p0))) <= limit;
}

inline void compute_union_moments(
    const std::vector<HostPrim>& prims,
    double& out_area, double& out_perim, Vec2& out_centroid
) {
    if (prims.size() == 1 && prims[0].kind == PrimKind::Disk) {
        out_area = VX_PI * prims[0].r * prims[0].r;
        out_perim = VX_TWO_PI * prims[0].r;
        out_centroid = prims[0].v[0];
        return;
    }
    if (prims.size() == 1 && prims[0].kind == PrimKind::Capsule) {
        const double len = std::hypot(prims[0].v[1].x - prims[0].v[0].x, prims[0].v[1].y - prims[0].v[0].y);
        out_area = prims[0].r * (VX_PI * prims[0].r + 2.0 * len);
        out_perim = VX_TWO_PI * prims[0].r + 2.0 * len;
        out_centroid = {0.5 * (prims[0].v[0].x + prims[0].v[1].x), 0.5 * (prims[0].v[0].y + prims[0].v[1].y)};
        return;
    }
    if (prims.size() == 1 && prims[0].kind == PrimKind::Poly && prims[0].r == 0.0) {
        double A = 0.0, Mx = 0.0, My = 0.0, P = 0.0;
        const auto& p = prims[0];
        for (int i = 0; i < p.nv; ++i) {
            const Vec2 a = p.v[i], b = p.v[(i + 1) % p.nv];
            const double cr = v2_cross(a, b);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (a.x + b.x);
            My += (1.0 / 6.0) * cr * (a.y + b.y);
            P += std::hypot(b.x - a.x, b.y - a.y);
        }
        out_area = A; out_perim = P; out_centroid = {Mx / A, My / A};
        return;
    }

    std::vector<BndElem> elems;
    elems.reserve(prims.size() * 8);
    std::vector<size_t> prim_elem_start;
    prim_elem_start.reserve(prims.size() + 1);
    for (int i = 0; i < static_cast<int>(prims.size()); ++i) {
        prim_elem_start.push_back(elems.size());
        emit_host_prim_boundary(prims[i], i, elems);
    }
    prim_elem_start.push_back(elems.size());

    double area = 0.0, perim = 0.0, mx = 0.0, my = 0.0;
    std::vector<double> brks;
    brks.reserve(64);

    auto line_circ = [](const BndElem& seg, const BndElem& arc, auto&& visit) {
        if (seg.rad == arc.rad) {
            if (std::hypot(seg.core0.x - arc.c.x, seg.core0.y - arc.c.y) < 1e-13) { visit(0.0); return; }
            if (std::hypot(seg.core1.x - arc.c.x, seg.core1.y - arc.c.y) < 1e-13) { visit(1.0); return; }
        }
        const double dx = seg.p1.x - seg.p0.x, dy = seg.p1.y - seg.p0.y;
        const double fx = seg.p0.x - arc.c.x, fy = seg.p0.y - arc.c.y;
        const double dd = dx * dx + dy * dy;
        const double cr = fx * dy - fy * dx;
        const double disc = arc.rad * arc.rad * dd - cr * cr;
        if (dd <= 0.0) return;
        if (disc < 0.0) {
            // Only re-evaluate in high precision inside the knife-edge tangency band
            // so FP64 cancellation cannot disagree with boundary_midpoint_inside.
            if (disc < -1e-12 * arc.rad * arc.rad * dd) return;
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
            __extension__ using F128 = __float128;
#else
            using F128 = long double;
#endif
            const F128 dxq = static_cast<F128>(seg.p1.x) - static_cast<F128>(seg.p0.x);
            const F128 dyq = static_cast<F128>(seg.p1.y) - static_cast<F128>(seg.p0.y);
            const F128 fxq = static_cast<F128>(seg.p0.x) - static_cast<F128>(arc.c.x);
            const F128 fyq = static_cast<F128>(seg.p0.y) - static_cast<F128>(arc.c.y);
            const F128 ddq = dxq * dxq + dyq * dyq;
            const F128 crq = fxq * dyq - fyq * dxq;
            const F128 discq = static_cast<F128>(arc.rad) * static_cast<F128>(arc.rad) * ddq - crq * crq;
            if (discq < static_cast<F128>(0.0)) return;
            const F128 rtq = static_cast<F128>(std::sqrt(static_cast<long double>(discq)));
            const F128 midq = -(fxq * dxq + fyq * dyq);
            for (double t : {static_cast<double>((midq - rtq) / ddq), static_cast<double>((midq + rtq) / ddq)}) {
                if (t > 1e-13 && t < 1.0 - 1e-13) visit(t);
            }
            return;
        }
        const double rt = std::sqrt(std::max(0.0, disc));
        const double mid = -(fx * dx + fy * dy);
        for (double t : {(mid - rt) / dd, (mid + rt) / dd}) {
            if (t > 1e-13 && t < 1.0 - 1e-13) visit(t);
        }
    };

    auto is_covered = [&](Vec2 pm, const BndElem& el, double param) -> bool {
        for (int b = 0; b < static_cast<int>(prims.size()); ++b) {
            if (b == el.owner) continue;
            const double sd = signed_dist_point_host_prim(pm, prims[b]);
            const double eps = 1e-11 * (1.0 + prims[b].r_outer);
            if (sd < -eps) return true;
            if (sd > eps) continue;
            // Inside the |sd| <= eps boundary coincidence band:
            // - Opposite-normal collinear straight edges form an interior seam (material on both sides)
            //   and must cancel on BOTH sides.
            // - Equal-normal collinear straight edges or coincident circular arcs contribute once (b < owner).
            // - Non-coincident grazes/tangencies fall back to high-precision interior test.
            bool same = false;
            for (size_t j = prim_elem_start[b]; j < prim_elem_start[b + 1]; ++j) {
                const auto& q = elems[j];
                if (el.is_arc != q.is_arc) continue;
                if (el.is_arc) {
                    if (el.c.x == q.c.x && el.c.y == q.c.y && el.rad == q.rad &&
                        vx_wrap_0_2pi(param - q.a0) <= q.a1 - q.a0) {
                        same = true;
                        break;
                    }
                } else {
                    if (std::abs(v2_cross(el.nrm, q.nrm)) <= 1e-9 && same_line_carrier(el, q)) {
                        const Vec2 qe = v2_sub(q.p1, q.p0);
                        const double qee = v2_norm2(qe);
                        const double s_proj = (qee > 0.0) ? (v2_dot(v2_sub(pm, q.p0), qe) / qee) : -1.0;
                        if (s_proj > 0.0 && s_proj < 1.0) {
                            const double ndot = v2_dot(el.nrm, q.nrm);
                            if (ndot < -0.5) return true;
                            if (ndot > 0.5) {
                                same = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (same ? (b < el.owner) : boundary_midpoint_inside(el, param, prims[b])) return true;
        }
        return false;
    };

    for (size_t i = 0; i < elems.size(); ++i) {
        const auto& el = elems[i];
        brks.clear();
        if (!el.is_arc) {
            brks.push_back(0.0);
            brks.push_back(1.0);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                if (elems[j].is_arc) {
                    line_circ(el, elems[j], [&](double t) { brks.push_back(t); });
                } else {
                    const double dx = el.p1.x - el.p0.x, dy = el.p1.y - el.p0.y;
                    const double ex = elems[j].p1.x - elems[j].p0.x, ey = elems[j].p1.y - elems[j].p0.y;
                    const double fx = elems[j].p0.x - el.p0.x, fy = elems[j].p0.y - el.p0.y;
                    const double den = dx * ey - dy * ex;
                    const double dd = dx * dx + dy * dy;
                    const double ee = ex * ex + ey * ey;
                    const double scale_de = std::sqrt(dd * ee);
                    if (scale_de > 0 && std::abs(den) <= 1e-9 * scale_de &&
                        same_line_carrier(el, elems[j])) {
                        const double wx1 = elems[j].p1.x - el.p0.x, wy1 = elems[j].p1.y - el.p0.y;
                        const double t0 = (fx * dx + fy * dy) / dd;
                        const double t1 = (wx1 * dx + wy1 * dy) / dd;
                        if (t0 > 0 && t0 < 1) brks.push_back(t0);
                        if (t1 > 0 && t1 < 1) brks.push_back(t1);
                    } else if (den != 0.0) {
                        const double u = (fx * dy - fy * dx) / den;
                        const double t = (fx * ey - fy * ex) / den;
                        if (u >= -1e-12 && u <= 1.0 + 1e-12 && t > 1e-13 && t < 1.0 - 1e-13) brks.push_back(t);
                    }
                }
            }
            std::sort(brks.begin(), brks.end());
            for (size_t k = 0; k + 1 < brks.size(); ++k) {
                const double t0 = brks[k], t1 = brks[k + 1];
                if (t1 - t0 <= 1e-13) continue;
                const double tm = 0.5 * (t0 + t1);
                const Vec2 pm{el.p0.x + tm * (el.p1.x - el.p0.x), el.p0.y + tm * (el.p1.y - el.p0.y)};
                if (is_covered(pm, el, tm)) continue;
                const Vec2 q0{el.p0.x + t0 * (el.p1.x - el.p0.x), el.p0.y + t0 * (el.p1.y - el.p0.y)};
                const Vec2 q1{el.p0.x + t1 * (el.p1.x - el.p0.x), el.p0.y + t1 * (el.p1.y - el.p0.y)};
                area += 0.5 * v2_cross(q0, q1);
                perim += std::hypot(q1.x - q0.x, q1.y - q0.y);
                mx += (q1.y - q0.y) * (q0.x * q0.x + q0.x * q1.x + q1.x * q1.x) / 6.0;
                my -= (q1.x - q0.x) * (q0.y * q0.y + q0.y * q1.y + q1.y * q1.y) / 6.0;
            }
        } else {
            brks.push_back(el.a0);
            brks.push_back(el.a1);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                if (!elems[j].is_arc) {
                    line_circ(elems[j], el, [&](double t) {
                        const double x = elems[j].p0.x + t * (elems[j].p1.x - elems[j].p0.x) - el.c.x;
                        const double y = elems[j].p0.y + t * (elems[j].p1.y - elems[j].p0.y) - el.c.y;
                        add_ang_range(std::atan2(y, x), el.a0, el.a1, brks);
                    });
                } else {
                    const double dx = elems[j].c.x - el.c.x, dy = elems[j].c.y - el.c.y;
                    const double dd = dx * dx + dy * dy;
                    if (dd == 0.0) {
                        if (elems[j].rad == el.rad) {
                            add_ang_range(elems[j].a0, el.a0, el.a1, brks);
                            add_ang_range(elems[j].a1, el.a0, el.a1, brks);
                        }
                        continue;
                    }
                    const double sum = el.rad + elems[j].rad, diff = el.rad - elems[j].rad;
                    const double u = sum * sum - dd, v = dd - diff * diff;
                    if (u < 0.0 || v < 0.0) {
                        const double tang_band = 1e-12 * (sum * sum + 1.0);
                        if (u < -tang_band || v < -tang_band) continue;
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
                        __extension__ using F128 = __float128;
#else
                        using F128 = long double;
#endif
                        const F128 dxq = static_cast<F128>(elems[j].c.x) - static_cast<F128>(el.c.x);
                        const F128 dyq = static_cast<F128>(elems[j].c.y) - static_cast<F128>(el.c.y);
                        const F128 ddq = dxq * dxq + dyq * dyq;
                        const F128 sumq = static_cast<F128>(el.rad) + static_cast<F128>(elems[j].rad);
                        const F128 diffq = static_cast<F128>(el.rad) - static_cast<F128>(elems[j].rad);
                        const F128 uq = sumq * sumq - ddq;
                        const F128 vq = ddq - diffq * diffq;
                        if (uq < static_cast<F128>(0.0) || vq < static_cast<F128>(0.0)) continue;
                        const double base = std::atan2(dy, dx);
                        const double uvq = static_cast<double>(uq * vq);
                        const double ang = std::atan2(std::sqrt(std::max(0.0, uvq)),
                                                      static_cast<double>(ddq + sumq * diffq));
                        add_ang_range(base - ang, el.a0, el.a1, brks);
                        add_ang_range(base + ang, el.a0, el.a1, brks);
                        continue;
                    }
                    const double base = std::atan2(dy, dx);
                    const double ang = std::atan2(std::sqrt(std::max(0.0, u * v)), dd + sum * diff);
                    add_ang_range(base - ang, el.a0, el.a1, brks);
                    add_ang_range(base + ang, el.a0, el.a1, brks);
                }
            }
            std::sort(brks.begin(), brks.end());
            const double cx = el.c.x, cy = el.c.y, R = el.rad;
            for (size_t k = 0; k + 1 < brks.size(); ++k) {
                const double a0 = brks[k], a1 = brks[k + 1];
                if (a1 - a0 <= 1e-13) continue;
                const double am = 0.5 * (a0 + a1);
                const Vec2 pm{cx + R * std::cos(am), cy + R * std::sin(am)};
                if (is_covered(pm, el, am)) continue;
                const double s0 = std::sin(a0), c0 = std::cos(a0);
                const double s1 = std::sin(a1), c1 = std::cos(a1);
                const double da = a1 - a0;
                area += 0.5 * (R * R * da + R * cx * (s1 - s0) - R * cy * (c1 - c0));
                perim += R * da;
                auto Fx = [&](double a, double sa, double ca) {
                    return cx * cx * sa + 2.0 * cx * R * (0.5 * a + 0.5 * sa * ca) + R * R * (sa - (1.0 / 3.0) * sa * sa * sa);
                };
                auto Fy = [&](double a, double sa, double ca) {
                    return -cy * cy * ca + 2.0 * cy * R * (0.5 * a - 0.5 * sa * ca) + R * R * (-ca + (1.0 / 3.0) * ca * ca * ca);
                };
                mx += 0.5 * R * (Fx(a1, s1, c1) - Fx(a0, s0, c0));
                my += 0.5 * R * (Fy(a1, s1, c1) - Fy(a0, s0, c0));
            }
        }
    }
    if (!(area > 0.0) || !std::isfinite(area)) throw std::runtime_error("Non-positive union area");
    out_area = area;
    out_perim = perim;
    out_centroid = {mx / area, my / area};
}

inline bool prims_rotation_matches(const std::vector<HostPrim>& prims, Vec2 center, double ct, double st, double tol = 1e-11) {
    std::vector<bool> used(prims.size(), false);
    for (const auto& p : prims) {
        bool ok = false;
        for (size_t j = 0; j < prims.size() && !ok; ++j) {
            const auto& q = prims[j];
            if (used[j] || p.kind != q.kind || std::abs(p.r - q.r) > tol || p.nv != q.nv) continue;
            for (int shift = 0; shift < p.nv && !ok; ++shift) {
                int k = 0;
                for (; k < p.nv; ++k) {
                    const Vec2 u = v2_rot(v2_sub(p.v[k], center), ct, st);
                    const Vec2 w = v2_sub(q.v[(k + shift) % q.nv], center);
                    if (std::abs(u.x - w.x) > tol || std::abs(u.y - w.y) > tol) break;
                }
                ok = (k == p.nv);
            }
            if (ok) used[j] = true;
        }
        if (!ok) return false;
    }
    return true;
}

inline Shape2D compile_primitive_union(
    const std::string& id,
    std::vector<HostPrim> prims,
    bool normalize_area = true,
    double requested_period = VX_TWO_PI,
    bool builtin_symmetry = false
) {
    if (prims.empty() || static_cast<int>(prims.size()) > MAX_PRIMS) {
        throw std::runtime_error("Primitive count out of [1, 160] for " + id);
    }
    for (auto& p : prims) p.finalize();

    double A0 = 0.0, P0 = 0.0;
    Vec2 C0{0.0, 0.0};
    compute_union_moments(prims, A0, P0, C0);

    // Preserve exact antipodal symmetry if centrally symmetric
    Vec2 lo = prims[0].v[0], hi = lo;
    for (const auto& p : prims) {
        for (int k = 0; k < p.nv; ++k) {
            lo.x = std::min(lo.x, p.v[k].x); hi.x = std::max(hi.x, p.v[k].x);
            lo.y = std::min(lo.y, p.v[k].y); hi.y = std::max(hi.y, p.v[k].y);
        }
    }
    const Vec2 bmid{0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y)};
    if (prims_rotation_matches(prims, bmid, -1.0, 0.0, 0.0)) {
        C0 = bmid;
    }

    if (normalize_area) {
        const double sc = 1.0 / std::sqrt(A0);
        for (auto& p : prims) {
            for (int i = 0; i < p.nv; ++i) {
                p.v[i] = {(p.v[i].x - C0.x) * sc, (p.v[i].y - C0.y) * sc};
            }
            p.r *= sc;
            p.finalize();
        }
        compute_union_moments(prims, A0, P0, C0);
        if (std::abs(A0 - 1.0) > 1e-9) {
            throw std::runtime_error("Unit-area normalization failed for " + id + ": A=" + std::to_string(A0));
        }
    }

    Shape2D sh{};
    sh.mode = ShapeMode::PrimitiveUnion;
    set_shape_name(sh, id);
    const int m = static_cast<int>(prims.size());
    sh.n_prims = m;
    sh.area = A0;
    sh.perimeter = P0;
    // Santaló's formula requires convexity, which is known for a single primitive.
    sh.vex_exact = (m == 1) ? 2.0 * A0 + (P0 * P0) / VX_TWO_PI
                            : std::numeric_limits<double>::quiet_NaN();

    bool all_d = true, all_c = true;
    double rmax = 0.0, rcore_max = 0.0, rin = 0.0;
    for (const auto& p : prims) {
        if (p.kind != PrimKind::Disk) all_d = false;
        if (p.kind == PrimKind::Poly) all_c = false;
        rmax = std::max(rmax, p.r_outer);
        rcore_max = std::max(rcore_max, p.r_core);
        rsa_iv::FpuRoundUpGuard guard;
        rin = std::max(rin, p.inscribed_at({0.0, 0.0}));
    }
    sh.r_max = rmax;
    sh.r_core_max = rcore_max;
    sh.geom_guard = vx_roundoff(rmax);
    sh.squared_guard = vx_roundoff(16.0 * rmax * rmax);
    sh.r_in = rin;
    sh.all_disks = all_d ? 1 : 0;
    sh.all_capsules = (!all_d && all_c) ? 1 : 0;
    sh.is_centered_disk = (m == 1 && all_d && prims[0].v[0].x == 0.0 && prims[0].v[0].y == 0.0) ? 1 : 0;

    // Exact rotational symmetry checks (C2 / C4) and strict canonical manual theta_period validation
    sh.is_c2_symmetric = (sh.is_centered_disk || (builtin_symmetry && prims_rotation_matches(prims, {0.0, 0.0}, -1.0, 0.0, 0.0))) ? 1 : 0;
    sh.is_c4_symmetric = (sh.is_centered_disk || (builtin_symmetry && prims_rotation_matches(prims, {0.0, 0.0}, 0.0, 1.0, 0.0))) ? 1 : 0;
    if (requested_period != VX_TWO_PI) {
        if (!std::isfinite(requested_period) || !(requested_period > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for " + id);
        }
        const double order_d = std::round(VX_TWO_PI / requested_period);
        if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
              requested_period == VX_TWO_PI / order_d)) {
            throw std::runtime_error("Invalid non-canonical theta_period for " + id);
        }
        if (sh.is_centered_disk) {
            sh.theta_period = VX_TWO_PI;
        } else if (order_d == 4.0 && sh.is_c4_symmetric) {
            sh.theta_period = VX_HALF_PI;
        } else if (order_d == 2.0 && sh.is_c2_symmetric) {
            sh.theta_period = VX_PI;
        } else {
            throw std::runtime_error("PrimitiveUnion " + id + " lacks verified exact symmetry for requested theta_period");
        }
    } else if (sh.is_centered_disk) {
        sh.theta_period = VX_TWO_PI;
    } else if (sh.is_c4_symmetric) {
        sh.theta_period = VX_HALF_PI;
    } else if (sh.is_c2_symmetric) {
        sh.theta_period = VX_PI;
    } else {
        sh.theta_period = VX_TWO_PI;
    }

    // Build 2-level spatial cluster hierarchy (4-5 primitives/cluster) for m >= 8
    std::vector<int> order;
    order.reserve(m);
    sh.use_clusters = (m >= 8) ? 1 : 0;
    if (!sh.use_clusters) {
        for (int i = 0; i < m; ++i) order.push_back(i);
        sh.n_clusters = 0;
    } else {
        const size_t target_sz = (m <= 16) ? 4 : 5;
        std::vector<uint8_t> used(m, 0);
        int placed_cnt = 0;
        int cl_idx = 0;
        while (placed_cnt < m) {
            if (cl_idx >= MAX_CLUSTERS) throw std::runtime_error("Exceeded MAX_CLUSTERS");
            int seed = -1;
            double best_r2 = -1.0;
            for (int i = 0; i < m; ++i) {
                if (!used[i]) {
                    const double r2 = v2_norm2(prims[i].bc);
                    if (r2 > best_r2) { best_r2 = r2; seed = i; }
                }
            }
            std::vector<std::pair<double, int>> dists;
            for (int i = 0; i < m; ++i) {
                if (!used[i]) dists.push_back({v2_norm2(v2_sub(prims[i].bc, prims[seed].bc)), i});
            }
            std::sort(dists.begin(), dists.end());
            size_t take = std::min(target_sz, dists.size());
            if (dists.size() > target_sz && dists.size() - take == 1) take = dists.size();
            const uint16_t start = static_cast<uint16_t>(order.size());
            Vec2 csum{0.0, 0.0};
            for (size_t t = 0; t < take; ++t) {
                const int idx = dists[t].second;
                used[idx] = 1;
                order.push_back(idx);
                csum.x += prims[idx].bc.x;
                csum.y += prims[idx].bc.y;
                ++placed_cnt;
            }
            const Vec2 clc{csum.x / static_cast<double>(take), csum.y / static_cast<double>(take)};
            double max_R = 0.0;
            for (size_t t = 0; t < take; ++t) {
                const auto& p = prims[order[start + t]];
                rsa_iv::FpuRoundUpGuard guard;
                const Iv dist = rsa_iv::hypot_iv(rsa_iv::sub(Iv(p.bc.x), Iv(clc.x)),
                                                 rsa_iv::sub(Iv(p.bc.y), Iv(clc.y)));
                max_R = std::max(max_R, rsa_iv::add(dist, Iv(p.br)).hi);
            }
            sh.cl_cx[cl_idx] = clc.x;
            sh.cl_cy[cl_idx] = clc.y;
            sh.cl_R[cl_idx] = max_R;
            sh.cl_start[cl_idx] = start;
            sh.cl_count[cl_idx] = static_cast<uint16_t>(take);
            ++cl_idx;
        }
        sh.n_clusters = cl_idx;
    }

    // Pack primitives directly in cluster_order
    int v_cur = 0;
    for (int k = 0; k < m; ++k) {
        const auto& p = prims[order[k]];
        sh.prim_kind[k] = static_cast<uint8_t>(p.kind);
        sh.prim_nv[k] = static_cast<uint16_t>(p.nv);
        sh.prim_r[k] = p.r;
        sh.prim_br[k] = p.br;
        sh.prim_rin[k] = p.r_in_bc;
        sh.prim_rcore[k] = p.r_core;
        sh.prim_bcx[k] = p.bc.x;
        sh.prim_bcy[k] = p.bc.y;
        sh.prim_x0[k] = p.v[0].x;
        sh.prim_y0[k] = p.v[0].y;
        sh.prim_x1[k] = (p.nv >= 2) ? p.v[1].x : p.v[0].x;
        sh.prim_y1[k] = (p.nv >= 2) ? p.v[1].y : p.v[0].y;
        if (p.kind == PrimKind::Poly) {
            if (v_cur + p.nv > MAX_POLY_VERTS_TOTAL) throw std::runtime_error("Exceeded MAX_POLY_VERTS_TOTAL");
            sh.prim_voff[k] = static_cast<uint16_t>(v_cur);
            for (int i = 0; i < p.nv; ++i) {
                sh.poly_vx[v_cur] = p.v[i].x;
                sh.poly_vy[v_cur] = p.v[i].y;
                sh.poly_nx[v_cur] = p.n[i].x;
                sh.poly_ny[v_cur] = p.n[i].y;
                ++v_cur;
            }
        } else {
            sh.prim_voff[k] = 0;
        }
    }
    sh.n_poly_verts = v_cur;
    return sh;
}

} // namespace detail_host

// --- Public Built-in Exact Shape Constructors (Zero Python!) ---

// 1. Exact unit-area Disk (Mode A, is_centered_disk = 1)
inline Shape2D make_disk(const std::string& id = "disk") {
    return detail_host::build_disk_hull_arc_shape(id, {{0.0, 0.0, 1.0 / std::sqrt(VX_PI)}});
}

// 2. Exact Ciesla-Kozubek-Kubala uniform rounded isosceles triangle (H/W=1.40, r/W=0.25, outer conv)
inline Shape2D make_ckk_hw140_r025(const std::string& id = "ckk_hw140_r025") {
    const double W = 2.0, H = 2.8, r = 0.5;
    const double b = W - 2.0 * r; // 1.0
    const double h = H - 2.0 * r; // 1.8
    return detail_host::build_disk_hull_arc_shape(
        id, {{-0.5 * b, 0.0, r}, {0.5 * b, 0.0, r}, {0.0, h, r}}
    );
}

// 3. Exact 6-arc curved-flank bowed-base sharpened-apex triangle w2a_rt0.44_ds0.04_db0.22
inline Shape2D make_w2a_rt044_ds004_db022(const std::string& id = "w2a_rt0.44_ds0.04_db0.22") {
    return detail_host::build_var_curv_triangle(id, 0.271, 0.50, 0.44, 1.87, 0.04, 0.22);
}

// 4. Exact 8-raw-arc (10 compiled arcs) ogive-apex variable-curvature champion vc8_apex_ogive_c28_s58
inline Shape2D make_vc8_apex_ogive_c28_s58(const std::string& id = "vc8_apex_ogive_c28_s58") {
    return detail_host::build_var_curv_triangle(id, 0.271, 0.50, 0.58, 1.87, 0.04, 0.22, 0.45, 0.28);
}

// 5. General spheropolygon / polygon in Mode A (ArcSpline)
inline Shape2D make_spheropolygon_arc(
    const std::string& id,
    const std::vector<Vec2>& verts,
    double radius = 0.0
) {
    std::vector<std::array<double, 3>> disks;
    disks.reserve(verts.size());
    for (const auto& v : verts) disks.push_back({v.x, v.y, std::max(0.0, radius)});
    return detail_host::build_disk_hull_arc_shape(id, disks);
}

// 6. Exact smooth capsule E8 C-ring (R_over_r, q = w_over_t, n_seg <= 160; q <= 0 -> closed ring!)
inline Shape2D make_c_ring(
    const std::string& id,
    double R_over_r,
    double w_over_t,
    int n_seg = 36
) {
    if (n_seg < 3 || n_seg > MAX_PRIMS) throw std::runtime_error("C-ring n_seg out of [3, 160]");
    const double R = R_over_r;
    const double r = 1.0;
    std::vector<detail_host::HostPrim> prims;
    prims.reserve(static_cast<size_t>(n_seg));
    if (w_over_t <= 0.0) {
        std::vector<Vec2> pts(static_cast<size_t>(n_seg));
        for (int k = 0; k < n_seg; ++k) {
            const double ang = VX_TWO_PI * static_cast<double>(k) / static_cast<double>(n_seg);
            pts[k] = {R * std::cos(ang), R * std::sin(ang)};
        }
        for (int k = 0; k < n_seg; ++k) {
            detail_host::HostPrim p;
            p.kind = PrimKind::Capsule;
            p.r = r;
            p.nv = 2;
            p.v[0] = pts[k];
            p.v[1] = pts[(k + 1) % n_seg];
            prims.push_back(p);
        }
    } else {
        const double sin_a = std::min(0.992, (1.0 + w_over_t) / R);
        const double alpha = std::asin(sin_a);
        const double arc_span = 2.0 * (VX_PI - alpha);
        std::vector<Vec2> pts(static_cast<size_t>(n_seg + 1));
        for (int k = 0; k <= n_seg; ++k) {
            const double ang = alpha + arc_span * static_cast<double>(k) / static_cast<double>(n_seg);
            pts[k] = {R * std::cos(ang), R * std::sin(ang)};
        }
        for (int k = 0; k < n_seg; ++k) {
            detail_host::HostPrim p;
            p.kind = PrimKind::Capsule;
            p.r = r;
            p.nv = 2;
            p.v[0] = pts[k];
            p.v[1] = pts[k + 1];
            prims.push_back(p);
        }
    }
    return detail_host::compile_primitive_union(id, std::move(prims), true, VX_TWO_PI);
}

// 7. Exact Unit Square [-1/2, 1/2]^2 (Mode B, 100% exact binary64 dyadic vertices!)
inline Shape2D make_unit_square(const std::string& id = "unit_square") {
    detail_host::HostPrim p;
    p.kind = PrimKind::Poly;
    p.r = 0.0;
    p.nv = 4;
    p.v[0] = {-0.5, -0.5};
    p.v[1] = {0.5, -0.5};
    p.v[2] = {0.5, 0.5};
    p.v[3] = {-0.5, 0.5};
    return detail_host::compile_primitive_union(id, {p}, false, VX_HALF_PI, true);
}

// 8. Exact single capsule (stadium, aspect ratio = L_core / (2*r) + 1)
inline Shape2D make_capsule_stadium(const std::string& id, double ar = 2.0) {
    if (ar < 1.0) ar = 1.0;
    const double r = 1.0;
    const double half_L = (ar - 1.0) * r;
    detail_host::HostPrim p;
    p.kind = (half_L > 1e-12) ? PrimKind::Capsule : PrimKind::Disk;
    p.r = r;
    p.nv = (half_L > 1e-12) ? 2 : 1;
    p.v[0] = {-half_L, 0.0};
    p.v[1] = {half_L, 0.0};
    return detail_host::compile_primitive_union(id, {p}, true, VX_PI, true);
}

// 9. Exact T10 Iso-Hadwiger + Iso-All-Radial-Moments Twin Polygons (Mode B)
//    Pair 1: iso_rad_8_15_D2 vs iso_rad_8_15_C4 (X=16/28, p=8/28, q=15/28; A=1, P=26/7)
//    Pair 2: iso_inertia_D2  vs iso_inertia_C4  (X=35/58, p=24/58, q=32/58; A=1, P=108/29)
inline Shape2D make_t10_iso_radial_8_15(bool c4_variant, const std::string& id = "") {
    const double X = 16.0 / 28.0, p = 8.0 / 28.0, q = 15.0 / 28.0;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    if (!c4_variant) {
        pr.v[0] = {X - p, -X}; pr.v[1] = {X, -(X - q)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - p), X}; pr.v[5] = {-X, X - q}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    } else {
        pr.v[0] = {X - q, -X}; pr.v[1] = {X, -(X - p)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - q), X}; pr.v[5] = {-X, X - p}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    }
    const std::string name = id.empty() ? (c4_variant ? "iso_rad_8_15_C4" : "iso_rad_8_15_D2") : id;
    return detail_host::compile_primitive_union(name, {pr}, false, c4_variant ? VX_HALF_PI : VX_PI, true);
}

inline Shape2D make_t10_iso_inertia(bool c4_variant, const std::string& id = "") {
    const double X = 35.0 / 58.0, p = 24.0 / 58.0, q = 32.0 / 58.0;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    if (!c4_variant) {
        pr.v[0] = {X - p, -X}; pr.v[1] = {X, -(X - q)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - p), X}; pr.v[5] = {-X, X - q}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    } else {
        pr.v[0] = {X - q, -X}; pr.v[1] = {X, -(X - p)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - q), X}; pr.v[5] = {-X, X - p}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    }
    const std::string name = id.empty() ? (c4_variant ? "iso_inertia_C4" : "iso_inertia_D2") : id;
    return detail_host::compile_primitive_union(name, {pr}, false, c4_variant ? VX_HALF_PI : VX_PI, true);
}

// 10. Exact T10 Iso-Hadwiger Octagon K_oct(u) (u > 2; A=1, P=4)
inline Shape2D make_t10_oct_u(double u, const std::string& id = "") {
    if (u <= 2.0) throw std::runtime_error("K_oct(u) requires u > 2");
    const double t = 1.0 / (u * u + 5.0);
    const double X = 0.5 * (1.0 + 2.0 * (u + 1.0) * t);
    const double Y = 0.5 * (1.0 - 2.0 * (u - 1.0) * t);
    const double p = 3.0 * t, q = 4.0 * t;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    pr.v[0] = {X - p, -Y}; pr.v[1] = {X, -(Y - q)}; pr.v[2] = {X, Y - q}; pr.v[3] = {X - p, Y};
    pr.v[4] = {-(X - p), Y}; pr.v[5] = {-X, Y - q}; pr.v[6] = {-X, -(Y - q)}; pr.v[7] = {-(X - p), -Y};
    const std::string name = id.empty() ? ("t10_oct_u" + std::to_string(u)) : id;
    return detail_host::compile_primitive_union(name, {pr}, false, VX_PI, true);
}

// Built-in shape lookup by canonical name (also supports "c_ring:2.8:1.005:36", "capsule:2.0", etc.)
inline Shape2D make_builtin_shape(const std::string& spec) {
    if (spec == "disk") return make_disk();
    if (spec == "unit_square" || spec == "square") return make_unit_square();
    if (spec == "ckk_hw140_r025" || spec == "ckk") return make_ckk_hw140_r025();
    if (spec == "w2a_rt0.44_ds0.04_db0.22" || spec == "w2a") return make_w2a_rt044_ds004_db022();
    if (spec == "vc8_apex_ogive_c28_s58" || spec == "vc8") return make_vc8_apex_ogive_c28_s58();
    if (spec == "iso_rad_8_15_D2") return make_t10_iso_radial_8_15(false);
    if (spec == "iso_rad_8_15_C4") return make_t10_iso_radial_8_15(true);
    if (spec == "iso_inertia_D2") return make_t10_iso_inertia(false);
    if (spec == "iso_inertia_C4") return make_t10_iso_inertia(true);
    if (spec.rfind("c_ring:", 0) == 0) {
        // Format: c_ring:<R_over_r>:<w_over_t>:<n_seg>
        std::vector<std::string> parts;
        std::stringstream ss(spec.substr(7));
        std::string tok;
        while (std::getline(ss, tok, ':')) parts.push_back(tok);
        if (parts.size() < 2) throw std::runtime_error("Bad c_ring spec: " + spec);
        const double Rr = std::stod(parts[0]);
        const double wt = std::stod(parts[1]);
        const int nseg = (parts.size() >= 3) ? std::stoi(parts[2]) : 36;
        return make_c_ring(spec, Rr, wt, nseg);
    }
    if (spec.rfind("capsule:", 0) == 0) {
        return make_capsule_stadium(spec, std::stod(spec.substr(8)));
    }
    if (spec.rfind("t10_oct:", 0) == 0) {
        return make_t10_oct_u(std::stod(spec.substr(8)), spec);
    }
    throw std::runtime_error("Unknown built-in shape spec: " + spec);
}

// ============================================================================
// 9. Minimal Zero-Dependency JSON Loader for Arbitrary Shape2D Definitions
// ============================================================================

namespace json_min {

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    const Value* find(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    const Value& at(const std::string& k) const {
        const Value* p = find(k);
        if (!p) throw std::runtime_error("Missing JSON key: " + k);
        return *p;
    }
    double as_double() const {
        if (kind != Kind::Number) throw std::runtime_error("Expected JSON number");
        return num;
    }
    bool as_bool() const {
        if (kind != Kind::Bool) throw std::runtime_error("Expected JSON bool");
        return b;
    }
    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("Expected JSON string");
        return str;
    }
    const std::vector<Value>& as_array() const {
        if (kind != Kind::Array) throw std::runtime_error("Expected JSON array");
        return arr;
    }
};

struct Parser {
    const std::string& s;
    size_t pos = 0;
    void ws() { while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos; }
    char peek() { ws(); if (pos >= s.size()) throw std::runtime_error("EOF in JSON"); return s[pos]; }
    char get() { const char c = peek(); ++pos; return c; }
    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\' && pos < s.size()) {
                const char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }
    Value parse() {
        const char c = peek();
        if (c == '"') { Value v; v.kind = Value::Kind::String; v.str = parse_str(); return v; }
        if (c == '{') {
            ++pos; Value v; v.kind = Value::Kind::Object;
            if (peek() == '}') { ++pos; return v; }
            while (true) {
                std::string k = parse_str();
                if (get() != ':') throw std::runtime_error("Expected ':'");
                v.obj.emplace(std::move(k), parse());
                const char nxt = get();
                if (nxt == '}') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos; Value v; v.kind = Value::Kind::Array;
            if (peek() == ']') { ++pos; return v; }
            while (true) {
                v.arr.push_back(parse());
                const char nxt = get();
                if (nxt == ']') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0) { pos += 4; Value v; v.kind = Value::Kind::Bool; v.b = true; return v; }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; Value v; v.kind = Value::Kind::Bool; v.b = false; return v; }
        if (c == 'n' && s.compare(pos, 4, "null") == 0) { pos += 4; return Value{}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const size_t st = pos;
            if (s[pos] == '-') ++pos;
            while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                                      s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
                                      s[pos] == '+' || s[pos] == '-')) {
                if ((s[pos] == '+' || s[pos] == '-') && pos > st && s[pos - 1] != 'e' && s[pos - 1] != 'E') break;
                ++pos;
            }
            Value v; v.kind = Value::Kind::Number; v.num = std::stod(s.substr(st, pos - st)); return v;
        }
        throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
    }
};

} // namespace json_min

inline const std::vector<json_min::Value>& polygon_vertices(const json_min::Value& value) {
    const auto& vertices = value.as_array();
    if (vertices.size() < 3 || vertices.size() > MAX_SINGLE_POLY_VERTS)
        throw std::runtime_error("Polygon vertex count out of [3, 64]");
    return vertices;
}

inline Shape2D parse_shape_json_string(const std::string& json_text) {
    json_min::Parser p{json_text, 0};
    const auto j = p.parse();
    const std::string id = j.find("id") ? j.at("id").as_string() : "json_shape";
    const std::string kind = j.at("kind").as_string();
    const double req_per = j.find("theta_period") ? j.at("theta_period").as_double() : VX_TWO_PI;
    const bool norm_area = j.find("normalize_area") ? j.at("normalize_area").as_bool() : true;

    if (kind == "builtin") return make_builtin_shape(j.at("name").as_string());
    if (kind == "disk") {
        if (req_per != VX_TWO_PI) {
            if (!std::isfinite(req_per) || !(req_per > 0.0)) {
                throw std::runtime_error("Invalid theta_period for disk " + id);
            }
            const double order_d = std::round(VX_TWO_PI / req_per);
            if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 && req_per == VX_TWO_PI / order_d)) {
                throw std::runtime_error("Invalid non-canonical theta_period for disk " + id);
            }
        }
        return make_disk(id);
    }
    if (kind == "c_ring") {
        const double Rr = j.at("R_over_r").as_double();
        const double wt = j.at("w_over_t").as_double();
        const int nseg = j.find("n_seg") ? static_cast<int>(j.at("n_seg").as_double()) : 36;
        return make_c_ring(id, Rr, wt, nseg);
    }
    if (kind == "arc_spline") {
        std::vector<detail_host::RawArc> raw;
        for (const auto& ap : j.at("arcs").as_array()) {
            const auto& a = ap.as_array();
            raw.push_back({a.at(0).as_double(), a.at(1).as_double(), a.at(2).as_double(), a.at(3).as_double(), a.at(4).as_double()});
        }
        return detail_host::finalize_arc_body(id, std::move(raw), false, req_per, norm_area);
    }
    if (kind == "disk_hull") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& dp : j.at("disks").as_array()) {
            const auto& a = dp.as_array();
            disks.push_back({a.at(0).as_double(), a.at(1).as_double(), a.at(2).as_double()});
        }
        return detail_host::build_disk_hull_arc_shape(id, disks, req_per);
    }
    if (kind == "spheropolygon" || kind == "polygon") {
        const double r = (kind == "spheropolygon" && j.find("radius")) ? j.at("radius").as_double() : 0.0;
        const bool as_union = j.find("as_union") ? j.at("as_union").as_bool() : (r == 0.0);
        if (!as_union) {
            std::vector<Vec2> verts;
            for (const auto& vp : polygon_vertices(j.at("vertices"))) {
                const auto& a = vp.as_array();
                verts.push_back({a.at(0).as_double(), a.at(1).as_double()});
            }
            if (req_per != VX_TWO_PI) {
                throw std::runtime_error("ArcSpline spheropolygon " + id + " requires theta_period == TWO_PI");
            }
            return make_spheropolygon_arc(id, verts, r);
        }
        detail_host::HostPrim pr;
        pr.kind = PrimKind::Poly;
        pr.r = r;
        const auto& vs = polygon_vertices(j.at("vertices"));
        pr.nv = static_cast<int>(vs.size());
        for (int i = 0; i < pr.nv; ++i) {
            pr.v[i] = {vs[i].as_array().at(0).as_double(), vs[i].as_array().at(1).as_double()};
        }
        return detail_host::compile_primitive_union(id, {pr}, norm_area, req_per);
    }
    if (kind == "union" || kind == "primitives") {
        std::vector<detail_host::HostPrim> prims;
        for (const auto& pj : j.at("primitives").as_array()) {
            const std::string pk = pj.at("kind").as_string();
            detail_host::HostPrim pr;
            if (pk == "disk") {
                pr.kind = PrimKind::Disk; pr.nv = 1;
                pr.v[0] = {pj.at("x").as_double(), pj.at("y").as_double()};
                pr.r = pj.at("r").as_double();
            } else if (pk == "capsule") {
                pr.kind = PrimKind::Capsule; pr.nv = 2;
                pr.v[0] = {pj.at("x0").as_double(), pj.at("y0").as_double()};
                pr.v[1] = {pj.at("x1").as_double(), pj.at("y1").as_double()};
                pr.r = pj.at("r").as_double();
            } else if (pk == "poly" || pk == "spheropolygon") {
                pr.kind = PrimKind::Poly;
                const auto& vs = polygon_vertices(pj.at("vertices"));
                pr.nv = static_cast<int>(vs.size());
                for (int i = 0; i < pr.nv; ++i) {
                    pr.v[i] = {vs[i].as_array().at(0).as_double(), vs[i].as_array().at(1).as_double()};
                }
                pr.r = pj.find("r") ? pj.at("r").as_double() : 0.0;
            } else {
                throw std::runtime_error("Unknown primitive kind in JSON: " + pk);
            }
            prims.push_back(pr);
        }
        return detail_host::compile_primitive_union(id, std::move(prims), norm_area, req_per);
    }
    throw std::runtime_error("Unknown Shape2D JSON kind: " + kind);
}

inline Shape2D load_shape_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open shape JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_shape_json_string(oss.str());
}

#endif // !defined(__CUDA_ARCH__)

} // namespace rsa_voxel
