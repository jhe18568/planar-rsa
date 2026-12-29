#pragma once

#include "../../include/iv_math.cuh"

#include <cstdint>
#include <cstring>

#if !defined(__CUDA_ARCH__)
#include <cmath>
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

VX_HD VX_INLINE double vx_log(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::log(x);
#else
    return std::log(x);
#endif
}

VX_HD VX_INLINE double vx_atan2(double y, double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::atan2(y, x);
#else
    return std::atan2(y, x);
#endif
}

// Evaluate rotations in double precision for the standard path.
// Certificate generation uses interval trigonometry.
VX_HD VX_INLINE void vx_sincos_fp64(double angle, double& c_out, double& s_out) noexcept {
#if defined(__CUDA_ARCH__) && !defined(VOXEL_MOCK_CUDA_SM70)
    ::sincos(angle, &s_out, &c_out);
#else
    c_out = std::cos(angle);
    s_out = std::sin(angle);
#endif
}

VX_HD VX_INLINE int vx_ctz32(uint32_t m) noexcept {
#if defined(__CUDA_ARCH__) && !defined(VOXEL_MOCK_CUDA_SM70)
    return __ffs(static_cast<int>(m)) - 1;
#else
    return __builtin_ctz(m);
#endif
}

enum class ShapeDispatch : int {
    Any = -1,
    Disk = 0,
    ArcSpline = 1,
    PrimUnion = 2,
};

// ============================================================================
// Strict FMA-Based Double-Double (dd_math)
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
// Certified Outward-Rounded sincos_iv (Zero libm Trust, Runs in FE_UPWARD!)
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

} // namespace rsa_voxel
