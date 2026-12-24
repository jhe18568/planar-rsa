#pragma once

// ============================================================================
// Layer 0: Certified IEEE-754 Outward-Rounded FP64 Interval Arithmetic
//          + Certified Elementary Functions + Exact Half-Angle Rotations
//          + 1st-Order Automatic Differentiation / Centered Form (IvGrad<D>)
//
// Dual-target header-only library for:
//   - CPU host: g++ -O3 -frounding-math -fno-fast-math -std=c++20
//   - CUDA GPU: nvcc -arch=native --fmad=false
//
// Zero trust in libm transcendental rounding. All mathematical constants and
// Taylor/alternating-series remainders are rigorously bracketed outward.
// ============================================================================

#include <cstdint>
#include <cstring>

#if !defined(__CUDA_ARCH__)
#include <cfenv>
#include <cmath>
#endif

#if defined(__CUDACC__)
#define IV_HD __host__ __device__
#define IV_INLINE __forceinline__
#define IV_FUNC __noinline__ inline
#else
#define IV_HD
#define IV_INLINE inline
#define IV_FUNC inline
#endif

namespace rsa_iv {

// ============================================================================
// 1. Low-level IEEE-754 bit helpers (portable CPU + CUDA device, zero <limits>)
// ============================================================================

namespace detail {

IV_HD IV_INLINE uint64_t d2u(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

IV_HD IV_INLINE double u2d(uint64_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

IV_HD IV_INLINE double quiet_nan_d() noexcept { return u2d(0x7ff8000000000000ULL); }
IV_HD IV_INLINE double pos_inf_d() noexcept   { return u2d(0x7ff0000000000000ULL); }
IV_HD IV_INLINE double neg_inf_d() noexcept   { return u2d(0xfff0000000000000ULL); }
IV_HD IV_INLINE double dbl_max_d() noexcept   { return u2d(0x7fefffffffffffffULL); }
IV_HD IV_INLINE double dbl_true_min_d() noexcept { return u2d(0x0000000000000001ULL); }

IV_HD IV_INLINE bool isnan_d(double x) noexcept {
    const uint64_t u = d2u(x);
    return ((u & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) &&
           ((u & 0x000fffffffffffffULL) != 0ULL);
}

IV_HD IV_INLINE bool isinf_d(double x) noexcept {
    return (d2u(x) & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL;
}

IV_HD IV_INLINE bool isfinite_d(double x) noexcept {
    return (d2u(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

IV_HD IV_INLINE double abs_d(double x) noexcept {
    return u2d(d2u(x) & 0x7fffffffffffffffULL);
}

IV_HD IV_INLINE bool signbit_d(double x) noexcept {
    return (d2u(x) & 0x8000000000000000ULL) != 0ULL;
}

// NaN-propagating min/max (NEVER silently drops NaN, unlike std::fmin/fmax),
// and IEEE 754-2019 signed-zero ordered (-0.0 < +0.0) so hull() never loses sign bits.
IV_HD IV_INLINE double min_nan(double a, double b) noexcept {
    if (isnan_d(a) || isnan_d(b)) return quiet_nan_d();
    if (a == 0.0 && b == 0.0) return (signbit_d(a) || signbit_d(b)) ? -0.0 : +0.0;
    return (a < b) ? a : b;
}

IV_HD IV_INLINE double max_nan(double a, double b) noexcept {
    if (isnan_d(a) || isnan_d(b)) return quiet_nan_d();
    if (a == 0.0 && b == 0.0) return (!signbit_d(a) || !signbit_d(b)) ? +0.0 : -0.0;
    return (a > b) ? a : b;
}

// Exact previous representable double for finite positive x > 0.
IV_HD IV_INLINE double prev_pos_double(double x) noexcept {
    return u2d(d2u(x) - 1ULL);
}

// Exact power of 2 for -1022 <= k <= 1023 (normal IEEE-754 double, 0 rounding).
IV_HD IV_INLINE double pow2_normal_exact(int k) noexcept {
    const uint64_t exp_bits = static_cast<uint64_t>(k + 1023) << 52;
    return u2d(exp_bits);
}

// ============================================================================
// 2. Host FE_UPWARD compiler barriers & directed-rounding FP64 primitives
// ============================================================================

#if !defined(__CUDA_ARCH__)

// Register-clobber barrier verified under GCC 13+ and Clang with
// `-frounding-math -fno-fast-math` (paired with FpuRoundUpGuard's memory
// barriers and MXCSR FTZ/DAZ clearing on x86/x86-64). Keeps operands opaque in
// FP registers to inhibit compile-time folding across fesetround, algebraic
// cancellation of -((-a)+(-b)), and unintended FMA contraction.
// Note: Host correctness requires compiling with `-frounding-math -fno-fast-math`.
IV_INLINE double fp_barrier(double x) noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("" : "+x"(x));
#elif defined(__aarch64__)
    asm volatile("" : "+w"(x));
#else
    volatile double v = x;
    x = v;
#endif
    return x;
}

#endif // !defined(__CUDA_ARCH__)

IV_HD IV_INLINE double add_ru(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dadd_ru(a, b);
#else
    a = fp_barrier(a);
    b = fp_barrier(b);
    return fp_barrier(a + b);
#endif
}

IV_HD IV_INLINE double add_rd(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dadd_rd(a, b);
#else
    const double na = fp_barrier(-a);
    const double nb = fp_barrier(-b);
    return -fp_barrier(na + nb);
#endif
}

IV_HD IV_INLINE double sub_ru(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsub_ru(a, b);
#else
    a = fp_barrier(a);
    b = fp_barrier(b);
    return fp_barrier(a - b);
#endif
}

IV_HD IV_INLINE double sub_rd(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsub_rd(a, b);
#else
    // Exact identity in FE_UPWARD: RN_down(a - b) = -RN_up(b - a).
    const double pa = fp_barrier(a);
    const double pb = fp_barrier(b);
    return -fp_barrier(pb - pa);
#endif
}

IV_HD IV_INLINE double mul_ru(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dmul_ru(a, b);
#else
    a = fp_barrier(a);
    b = fp_barrier(b);
    return fp_barrier(a * b);
#endif
}

IV_HD IV_INLINE double mul_rd(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __dmul_rd(a, b);
#else
    // Exact identity in FE_UPWARD: RN_down(a * b) = -RN_up((-a) * b).
    const double na = fp_barrier(-a);
    const double pb = fp_barrier(b);
    return -fp_barrier(na * pb);
#endif
}

IV_HD IV_INLINE double div_ru(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __ddiv_ru(a, b);
#else
    a = fp_barrier(a);
    b = fp_barrier(b);
    return fp_barrier(a / b);
#endif
}

IV_HD IV_INLINE double div_rd(double a, double b) noexcept {
#if defined(__CUDA_ARCH__)
    return __ddiv_rd(a, b);
#else
    // Exact identity in FE_UPWARD: RN_down(a / b) = -RN_up((-a) / b).
    const double na = fp_barrier(-a);
    const double pb = fp_barrier(b);
    return -fp_barrier(na / pb);
#endif
}

IV_HD IV_INLINE double fma_ru(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fma_ru(a, b, c);
#elif defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
    double r = a;
    asm volatile("vfmadd213sd %2, %1, %0" : "+x"(r) : "x"(b), "x"(c));
    return r;
#else
    a = fp_barrier(a);
    b = fp_barrier(b);
    c = fp_barrier(c);
    return fp_barrier(::fma(a, b, c));
#endif
}

IV_HD IV_INLINE double fma_rd(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fma_rd(a, b, c);
#elif defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
    double r = -a;
    const double nc = -c;
    asm volatile("vfmadd213sd %2, %1, %0" : "+x"(r) : "x"(b), "x"(nc));
    return -r;
#else
    const double na = fp_barrier(-a);
    const double pb = fp_barrier(b);
    const double nc = fp_barrier(-c);
    return -fp_barrier(::fma(na, pb, nc));
#endif
}

IV_HD IV_INLINE double sqrt_ru(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_ru(x);
#else
    if (isnan_d(x) || x < 0.0) return quiet_nan_d();
    if (x == 0.0) return x; // preserves -0.0 bit-identically with IEEE-754 / CUDA
    if (isinf_d(x)) return pos_inf_d();
    x = fp_barrier(x);
#if defined(__x86_64__) || defined(__i386__)
    double r;
    asm volatile("sqrtsd %1, %0" : "=x"(r) : "x"(x));
    return r;
#else
    return fp_barrier(std::sqrt(x));
#endif
#endif
}

IV_HD IV_INLINE double sqrt_rd(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rd(x);
#else
    if (isnan_d(x) || x < 0.0) return quiet_nan_d();
    if (x == 0.0) return x; // preserves -0.0 bit-identically with IEEE-754 / CUDA
    if (isinf_d(x)) return pos_inf_d();
    // Exact zero-fesetround IEEE-754 theorem in FE_UPWARD mode (with FTZ=0, DAZ=0):
    // Let u = RN_up(sqrt(x)) > 0 (always normal since x >= 2^-1074 => u >= 2^-537).
    // Then u == sqrt(x) iff RN_up(u * u) == x.
    // Otherwise u > sqrt(x) by < 1 ULP, so RN_down(sqrt(x)) == prev_pos_double(u).
    const double u = sqrt_ru(x);
    const double u2_up = mul_ru(u, u);
    return (u2_up == x) ? u : prev_pos_double(u);
#endif
}

} // namespace detail

// ============================================================================
// 3. Scoped RAII Rounding-Mode Guard (FE_UPWARD + FTZ=0/DAZ=0 on CPU; no-op on GPU)
//
// Host contract: Verified with GCC 13+ / Clang under `-frounding-math -fno-fast-math`.
// On x86/x86-64 hosts, saves MXCSR, sets FE_UPWARD, clears both FTZ (bit 15,
// 0x8000) and DAZ (bit 6, 0x0040) so subnormal inputs/outputs are NEVER flushed
// to zero, and restores both rounding mode and MXCSR control bits on scope exit.
// ============================================================================

struct FpuRoundUpGuard {
#if !defined(__CUDA_ARCH__)
    int prev_mode_;
    bool ok_;
#if defined(__SSE__) || defined(__x86_64__)
    uint32_t prev_mxcsr_;
#endif
#endif

    IV_HD IV_INLINE FpuRoundUpGuard() noexcept {
#if !defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");
        prev_mode_ = std::fegetround();
#if defined(__SSE__) || defined(__x86_64__)
        asm volatile("stmxcsr %0" : "=m"(prev_mxcsr_));
#endif
        const int rc = std::fesetround(FE_UPWARD);
#if defined(__SSE__) || defined(__x86_64__)
        uint32_t cur_mxcsr = 0;
        asm volatile("stmxcsr %0" : "=m"(cur_mxcsr));
        // Clear FTZ (0x8000) and DAZ (0x0040) while preserving FE_UPWARD & masks.
        cur_mxcsr &= ~0x8040u;
        asm volatile("ldmxcsr %0" : : "m"(cur_mxcsr));
#endif
        ok_ = (rc == 0);
        asm volatile("" ::: "memory");
#endif
    }

    IV_HD IV_INLINE ~FpuRoundUpGuard() noexcept {
#if !defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");
        std::fesetround(prev_mode_);
#if defined(__SSE__) || defined(__x86_64__)
        uint32_t cur_mxcsr = 0;
        asm volatile("stmxcsr %0" : "=m"(cur_mxcsr));
        // Restore saved MXCSR control bits (RC, FTZ, DAZ, masks) while keeping sticky flags.
        const uint32_t restored = (cur_mxcsr & 0x3Fu) | (prev_mxcsr_ & ~0x3Fu);
        asm volatile("ldmxcsr %0" : : "m"(restored));
#endif
        asm volatile("" ::: "memory");
#endif
    }

    IV_HD IV_INLINE bool ok() const noexcept {
#if defined(__CUDA_ARCH__)
        return true;
#else
        return ok_;
#endif
    }

    FpuRoundUpGuard(const FpuRoundUpGuard&) = delete;
    FpuRoundUpGuard& operator=(const FpuRoundUpGuard&) = delete;
};

// Runtime self-check that CPU directed rounding is actively in FE_UPWARD AND
// that neither DAZ (denormals-are-zero) nor FTZ (flush-to-zero) is enabled.
IV_HD IV_INLINE bool verify_round_up_active() noexcept {
#if defined(__CUDA_ARCH__)
    return true;
#else
    if (std::fegetround() != FE_UPWARD) return false;
    // 1. Rounding-mode & DAZ probe on subnormal addend (1 + 2^-1074).
    const double tmin = detail::dbl_true_min_d();
    const double up = detail::add_ru(1.0, tmin);
    const double dn = detail::add_rd(1.0, tmin);
    if (!(up > 1.0 && dn == 1.0)) return false;

    // 2. Direct DAZ probe on subnormal multiplicand (2^-1074 * 2 == 2^-1073 > 2^-1074).
    if (!(detail::mul_ru(tmin, 2.0) > tmin)) return false;

    // 3. Direct FTZ probe on inexact subnormal product from normal inputs:
    //    2^-1022 * (0.5 + 2^-53) = 2^-1023 + 2^-1075 (strictly between 2^-1023 and 2^-1023 + 2^-1074).
    //    With FTZ=1, both rd and ru flush to 0.0!
    constexpr double dmin = 0x1.0p-1022;
    constexpr double half_p = 0x1.0000000000001p-1; // 0.5 + 2^-53
    constexpr double exact_sub_lo = 0x0.8000000000000p-1022; // 2^-1023
    constexpr double exact_sub_hi = 0x0.8000000000001p-1022; // 2^-1023 + 2^-1074
    const double sub_rd = detail::mul_rd(dmin, half_p);
    const double sub_ru = detail::mul_ru(dmin, half_p);
    return (sub_rd == exact_sub_lo) && (sub_ru == exact_sub_hi);
#endif
}

// ============================================================================
// 4. Core Interval Type: struct Iv { double lo, hi; }
// ============================================================================

struct Iv {
    double lo;
    double hi;

    IV_HD IV_INLINE constexpr Iv() noexcept : lo(0.0), hi(0.0) {}
    IV_HD IV_INLINE constexpr Iv(double x) noexcept : lo(x), hi(x) {}
    IV_HD IV_INLINE constexpr Iv(double l, double h) noexcept : lo(l), hi(h) {}

    IV_HD IV_INLINE static Iv point(double x) noexcept { return Iv(x, x); }
    IV_HD IV_INLINE static Iv entire() noexcept {
        return Iv(detail::neg_inf_d(), detail::pos_inf_d());
    }
    IV_HD IV_INLINE static Iv empty() noexcept {
        return Iv(detail::pos_inf_d(), detail::neg_inf_d());
    }
    IV_HD IV_INLINE static Iv nan() noexcept {
        const double q = detail::quiet_nan_d();
        return Iv(q, q);
    }

    IV_HD IV_INLINE bool is_nan() const noexcept {
        return detail::isnan_d(lo) || detail::isnan_d(hi);
    }
    IV_HD IV_INLINE bool is_empty() const noexcept {
        return !is_nan() && (lo > hi);
    }
    IV_HD IV_INLINE bool is_finite() const noexcept {
        return !is_empty() && detail::isfinite_d(lo) && detail::isfinite_d(hi);
    }
    IV_HD IV_INLINE bool is_zero() const noexcept {
        return !is_nan() && !is_empty() && (lo == 0.0) && (hi == 0.0);
    }
    IV_HD IV_INLINE bool contains(double x) const noexcept {
        return !is_nan() && !is_empty() && !detail::isnan_d(x) && (lo <= x) && (x <= hi);
    }
    IV_HD IV_INLINE bool contains(Iv other) const noexcept {
        if (is_nan() || other.is_nan()) return false;
        if (other.is_empty()) return true;
        if (is_empty()) return false;
        return (lo <= other.lo) && (other.hi <= hi);
    }
    IV_HD IV_INLINE bool subset_of(Iv other) const noexcept {
        return other.contains(*this);
    }
    IV_HD IV_INLINE bool contains_zero() const noexcept {
        return !is_nan() && !is_empty() && (lo <= 0.0) && (hi >= 0.0);
    }
    IV_HD IV_INLINE bool overlaps(Iv other) const noexcept {
        if (is_nan() || other.is_nan() || is_empty() || other.is_empty()) return false;
        return (lo <= other.hi) && (other.lo <= hi);
    }

    // Overflow-safe midpoint guaranteed inside [lo, hi] for finite non-empty intervals.
    IV_HD IV_INLINE double mid() const noexcept {
        if (is_nan() || is_empty()) return detail::quiet_nan_d();
        if (lo == hi) return lo;
        // 0.5*lo + 0.5*hi cannot overflow even near DBL_MAX; clamp to [lo, hi].
        double m = detail::add_rd(detail::mul_rd(0.5, lo), detail::mul_rd(0.5, hi));
        if (m < lo) m = lo;
        if (m > hi) m = hi;
        return m;
    }

    IV_HD IV_INLINE double width() const noexcept {
        if (is_nan() || is_empty()) return detail::quiet_nan_d();
        return detail::sub_ru(hi, lo);
    }

    IV_HD IV_INLINE double radius() const noexcept {
        if (is_nan() || is_empty()) return detail::quiet_nan_d();
        const double m = mid();
        return detail::max_nan(detail::sub_ru(hi, m), detail::sub_ru(m, lo));
    }

    IV_HD IV_INLINE double mag() const noexcept {
        if (is_nan() || is_empty()) return detail::quiet_nan_d();
        return detail::max_nan(detail::abs_d(lo), detail::abs_d(hi));
    }

    IV_HD IV_INLINE double mig() const noexcept {
        if (is_nan() || is_empty()) return detail::quiet_nan_d();
        if (lo <= 0.0 && hi >= 0.0) return 0.0;
        return detail::min_nan(detail::abs_d(lo), detail::abs_d(hi));
    }
};

// ============================================================================
// 5. Certified 300-bit flint.arb Interval Constants (exact 1-ULP hex literals)
// ============================================================================

namespace constants {

constexpr double PI_DN             = 0x1.921fb54442d18p+1;
constexpr double PI_UP             = 0x1.921fb54442d19p+1;
constexpr double HALF_PI_DN        = 0x1.921fb54442d18p+0;
constexpr double HALF_PI_UP        = 0x1.921fb54442d19p+0;
constexpr double QUARTER_PI_DN     = 0x1.921fb54442d18p-1;
constexpr double QUARTER_PI_UP     = 0x1.921fb54442d19p-1;
constexpr double TWO_PI_DN         = 0x1.921fb54442d18p+2;
constexpr double TWO_PI_UP         = 0x1.921fb54442d19p+2;

constexpr double LN2_DN            = 0x1.62e42fefa39efp-1;
constexpr double LN2_UP            = 0x1.62e42fefa39f0p-1;
// Cody-Waite split of ln(2): top 32 significand bits exact so k * LN2_HI is
// 100% exact in IEEE-754 FP64 for all |k| <= 1075 (32 + 11 = 43 <= 53 bits).
constexpr double LN2_HI            = 0x1.62e42fee00000p-1;
constexpr double LN2_LO_DN         = 0x1.a39ef35793c76p-33;
constexpr double LN2_LO_UP         = 0x1.a39ef35793c77p-33;
// Scalar approximation used ONLY to choose integer shift k (never trusted).
constexpr double INV_LN2_APPROX    = 0x1.71547652b82fep+0;

constexpr double SQRT2_DN          = 0x1.6a09e667f3bccp+0;
constexpr double SQRT2_UP          = 0x1.6a09e667f3bcdp+0;
constexpr double SQRT3_DN          = 0x1.bb67ae8584caap+0;
constexpr double SQRT3_UP          = 0x1.bb67ae8584cabp+0;
constexpr double INV_SQRT3_DN      = 0x1.279a74590331cp-1;
constexpr double INV_SQRT3_UP      = 0x1.279a74590331dp-1;
constexpr double TWO_OVER_SQRT3_DN = 0x1.279a74590331cp+0;
constexpr double TWO_OVER_SQRT3_UP = 0x1.279a74590331dp+0;
constexpr double ONE_THIRD_DN      = 0x1.5555555555555p-2;
constexpr double ONE_THIRD_UP      = 0x1.5555555555556p-2;
constexpr double ATAN_3_8_DN       = 0x1.6f61941e4def0p-2;
constexpr double ATAN_3_8_UP       = 0x1.6f61941e4def1p-2;
constexpr double ATAN_3_4_DN       = 0x1.4978fa3269ee1p-1;
constexpr double ATAN_3_4_UP       = 0x1.4978fa3269ee2p-1;

// 1 / n! for n = 0..13 (exp_iv degree-13 unrolled Horner; scalar constants for CUDA 12.6)
constexpr double INV_FACT_0_DN  = 0x1.0000000000000p+0;  constexpr double INV_FACT_0_UP  = 0x1.0000000000000p+0;
constexpr double INV_FACT_1_DN  = 0x1.0000000000000p+0;  constexpr double INV_FACT_1_UP  = 0x1.0000000000000p+0;
constexpr double INV_FACT_2_DN  = 0x1.0000000000000p-1;  constexpr double INV_FACT_2_UP  = 0x1.0000000000000p-1;
constexpr double INV_FACT_3_DN  = 0x1.5555555555555p-3;  constexpr double INV_FACT_3_UP  = 0x1.5555555555556p-3;
constexpr double INV_FACT_4_DN  = 0x1.5555555555555p-5;  constexpr double INV_FACT_4_UP  = 0x1.5555555555556p-5;
constexpr double INV_FACT_5_DN  = 0x1.1111111111111p-7;  constexpr double INV_FACT_5_UP  = 0x1.1111111111112p-7;
constexpr double INV_FACT_6_DN  = 0x1.6c16c16c16c16p-10; constexpr double INV_FACT_6_UP  = 0x1.6c16c16c16c17p-10;
constexpr double INV_FACT_7_DN  = 0x1.a01a01a01a01ap-13; constexpr double INV_FACT_7_UP  = 0x1.a01a01a01a01bp-13;
constexpr double INV_FACT_8_DN  = 0x1.a01a01a01a01ap-16; constexpr double INV_FACT_8_UP  = 0x1.a01a01a01a01bp-16;
constexpr double INV_FACT_9_DN  = 0x1.71de3a556c733p-19; constexpr double INV_FACT_9_UP  = 0x1.71de3a556c734p-19;
constexpr double INV_FACT_10_DN = 0x1.27e4fb7789f5cp-22; constexpr double INV_FACT_10_UP = 0x1.27e4fb7789f5dp-22;
constexpr double INV_FACT_11_DN = 0x1.ae64567f544e3p-26; constexpr double INV_FACT_11_UP = 0x1.ae64567f544e4p-26;
constexpr double INV_FACT_12_DN = 0x1.1eed8eff8d897p-29; constexpr double INV_FACT_12_UP = 0x1.1eed8eff8d898p-29;
constexpr double INV_FACT_13_DN = 0x1.6124613a86d09p-33; constexpr double INV_FACT_13_UP = 0x1.6124613a86d0ap-33;
// Upper bound on 2 / 14! (since e^r <= 1/(1-r) <= 2 for r <= 0.5).
constexpr double EXP_REM_COEFF_UP = 0x1.93974a8c07c9ep-36;

// 1 / (2n + 1) for n = 0..12 (atan_iv degree-25 unrolled Horner; scalar constants for CUDA 12.6)
constexpr double INV_ODD_1_DN  = 0x1.0000000000000p+0; constexpr double INV_ODD_1_UP  = 0x1.0000000000000p+0;
constexpr double INV_ODD_3_DN  = 0x1.5555555555555p-2; constexpr double INV_ODD_3_UP  = 0x1.5555555555556p-2;
constexpr double INV_ODD_5_DN  = 0x1.9999999999999p-3; constexpr double INV_ODD_5_UP  = 0x1.999999999999ap-3;
constexpr double INV_ODD_7_DN  = 0x1.2492492492492p-3; constexpr double INV_ODD_7_UP  = 0x1.2492492492493p-3;
constexpr double INV_ODD_9_DN  = 0x1.c71c71c71c71cp-4; constexpr double INV_ODD_9_UP  = 0x1.c71c71c71c71dp-4;
constexpr double INV_ODD_11_DN = 0x1.745d1745d1745p-4; constexpr double INV_ODD_11_UP = 0x1.745d1745d1746p-4;
constexpr double INV_ODD_13_DN = 0x1.3b13b13b13b13p-4; constexpr double INV_ODD_13_UP = 0x1.3b13b13b13b14p-4;
constexpr double INV_ODD_15_DN = 0x1.1111111111111p-4; constexpr double INV_ODD_15_UP = 0x1.1111111111112p-4;
constexpr double INV_ODD_17_DN = 0x1.e1e1e1e1e1e1ep-5; constexpr double INV_ODD_17_UP = 0x1.e1e1e1e1e1e1fp-5;
constexpr double INV_ODD_19_DN = 0x1.af286bca1af28p-5; constexpr double INV_ODD_19_UP = 0x1.af286bca1af29p-5;
constexpr double INV_ODD_21_DN = 0x1.8618618618618p-5; constexpr double INV_ODD_21_UP = 0x1.8618618618619p-5;
constexpr double INV_ODD_23_DN = 0x1.642c8590b2164p-5; constexpr double INV_ODD_23_UP = 0x1.642c8590b2165p-5;
constexpr double INV_ODD_25_DN = 0x1.47ae147ae147ap-5; constexpr double INV_ODD_25_UP = 0x1.47ae147ae147bp-5;
constexpr double INV_ODD_27_UP = 0x1.2f684bda12f69p-5; // 1/27 upper bound

// Exact binomial-integral lens-area series coefficients (scalar constants for CUDA 12.6):
//   phi(w) = (16/3) * w * sqrt(w) * (1 - sum_{k=1}^{19} b_k * w^k - R_19(w)),
// where w = sin^2(alpha/2) = (1 - cos(alpha))/2 in [0, 0.205],
//   b_k = (3 / (2k + 3)) * (2k - 2)! / (2^(2k - 1) * k! * (k - 1)!) > 0,
// and 0 <= R_19(w) <= b_20 * w^20 / (1 - w) < 3e-18 (0.03 ULP) for w <= 0.20.
constexpr double LENS_B_1_DN  = 0x1.3333333333333p-2;  constexpr double LENS_B_1_UP  = 0x1.3333333333334p-2;
constexpr double LENS_B_2_DN  = 0x1.b6db6db6db6dbp-5;  constexpr double LENS_B_2_UP  = 0x1.b6db6db6db6dcp-5;
constexpr double LENS_B_3_DN  = 0x1.5555555555555p-6;  constexpr double LENS_B_3_UP  = 0x1.5555555555556p-6;
constexpr double LENS_B_4_DN  = 0x1.5d1745d1745d1p-7;  constexpr double LENS_B_4_UP  = 0x1.5d1745d1745d2p-7;
constexpr double LENS_B_5_DN  = 0x1.9d89d89d89d89p-8;  constexpr double LENS_B_5_UP  = 0x1.9d89d89d89d8ap-8;
constexpr double LENS_B_6_DN  = 0x1.0ccccccccccccp-8;  constexpr double LENS_B_6_UP  = 0x1.0cccccccccccdp-8;
constexpr double LENS_B_7_DN  = 0x1.74b4b4b4b4b4bp-9;  constexpr double LENS_B_7_UP  = 0x1.74b4b4b4b4b4cp-9;
constexpr double LENS_B_8_DN  = 0x1.0ef286bca1af2p-9;  constexpr double LENS_B_8_UP  = 0x1.0ef286bca1af3p-9;
constexpr double LENS_B_9_DN  = 0x1.9892492492492p-10; constexpr double LENS_B_9_UP  = 0x1.9892492492493p-10;
constexpr double LENS_B_10_DN = 0x1.3d1642c8590b2p-10; constexpr double LENS_B_10_UP = 0x1.3d1642c8590b3p-10;
constexpr double LENS_B_11_DN = 0x1.f7e147ae147aep-11; constexpr double LENS_B_11_UP = 0x1.f7e147ae147afp-11;
constexpr double LENS_B_12_DN = 0x1.983c71c71c71cp-11; constexpr double LENS_B_12_UP = 0x1.983c71c71c71dp-11;
constexpr double LENS_B_13_DN = 0x1.5039ee58469eep-11; constexpr double LENS_B_13_UP = 0x1.5039ee58469efp-11;
constexpr double LENS_B_14_DN = 0x1.18d58c6318c63p-11; constexpr double LENS_B_14_UP = 0x1.18d58c6318c64p-11;
constexpr double LENS_B_15_DN = 0x1.dadd745d1745dp-12; constexpr double LENS_B_15_UP = 0x1.dadd745d1745ep-12;
constexpr double LENS_B_16_DN = 0x1.95c156db6db6dp-12; constexpr double LENS_B_16_UP = 0x1.95c156db6db6ep-12;
constexpr double LENS_B_17_DN = 0x1.5df4b0dd67c8ap-12; constexpr double LENS_B_17_UP = 0x1.5df4b0dd67c8bp-12;
constexpr double LENS_B_18_DN = 0x1.3057884ec4ec4p-12; constexpr double LENS_B_18_UP = 0x1.3057884ec4ec5p-12;
constexpr double LENS_B_19_DN = 0x1.0aa41a95da895p-12; constexpr double LENS_B_19_UP = 0x1.0aa41a95da896p-12;
constexpr double LENS_B20_UP  = 0x1.d657a5f711dc5p-13; // b_20 upper bound
constexpr double SIXTEEN_OVER_3_DN   = 0x1.5555555555555p+2; // 16/3
constexpr double SIXTEEN_OVER_3_UP   = 0x1.5555555555556p+2;
constexpr double THIRTYTWO_OVER_3_DN = 0x1.5555555555555p+3; // 32/3
constexpr double THIRTYTWO_OVER_3_UP = 0x1.5555555555556p+3;
constexpr double THIRTYTWO_OVER_9_DN = 0x1.c71c71c71c71cp+1; // 32/9
constexpr double THIRTYTWO_OVER_9_UP = 0x1.c71c71c71c71dp+1;

} // namespace constants

IV_HD IV_INLINE Iv PI_IV() noexcept             { return Iv(constants::PI_DN, constants::PI_UP); }
IV_HD IV_INLINE Iv HALF_PI_IV() noexcept        { return Iv(constants::HALF_PI_DN, constants::HALF_PI_UP); }
IV_HD IV_INLINE Iv QUARTER_PI_IV() noexcept     { return Iv(constants::QUARTER_PI_DN, constants::QUARTER_PI_UP); }
IV_HD IV_INLINE Iv TWO_PI_IV() noexcept         { return Iv(constants::TWO_PI_DN, constants::TWO_PI_UP); }
IV_HD IV_INLINE Iv LN2_IV() noexcept            { return Iv(constants::LN2_DN, constants::LN2_UP); }
IV_HD IV_INLINE Iv SQRT2_IV() noexcept          { return Iv(constants::SQRT2_DN, constants::SQRT2_UP); }
IV_HD IV_INLINE Iv SQRT3_IV() noexcept          { return Iv(constants::SQRT3_DN, constants::SQRT3_UP); }
IV_HD IV_INLINE Iv INV_SQRT3_IV() noexcept      { return Iv(constants::INV_SQRT3_DN, constants::INV_SQRT3_UP); }
IV_HD IV_INLINE Iv TWO_OVER_SQRT3_IV() noexcept { return Iv(constants::TWO_OVER_SQRT3_DN, constants::TWO_OVER_SQRT3_UP); }
IV_HD IV_INLINE Iv ONE_THIRD_IV() noexcept      { return Iv(constants::ONE_THIRD_DN, constants::ONE_THIRD_UP); }

// ============================================================================
// 6. Basic Outward-Rounded Interval Arithmetic Operations
// ============================================================================

IV_HD IV_INLINE Iv neg(Iv a) noexcept {
    if (a.is_nan()) return Iv::nan();
    return Iv(-a.hi, -a.lo);
}

IV_HD IV_INLINE Iv add(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    return Iv(detail::add_rd(a.lo, b.lo), detail::add_ru(a.hi, b.hi));
}

IV_HD IV_INLINE Iv sub(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    return Iv(detail::sub_rd(a.lo, b.hi), detail::sub_ru(a.hi, b.lo));
}

IV_HD IV_INLINE Iv mul(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();

    // Conservative 0 * inf handling: [0,0] * finite = [0,0]; [0,0] * inf = entire.
    const bool a_zero = (a.lo == 0.0 && a.hi == 0.0);
    const bool b_zero = (b.lo == 0.0 && b.hi == 0.0);
    if (a_zero || b_zero) {
        if (!a.is_finite() || !b.is_finite()) return Iv::entire();
        // IEEE product signs are the XOR of the operand signs, including signed zeros.
        const bool neg_a = detail::signbit_d(a.lo), pos_a = !detail::signbit_d(a.hi);
        const bool neg_b = detail::signbit_d(b.lo), pos_b = !detail::signbit_d(b.hi);
        const bool negative = (neg_a && pos_b) || (pos_a && neg_b);
        const bool positive = (pos_a && pos_b) || (neg_a && neg_b);
        return Iv(negative ? -0.0 : +0.0, positive ? +0.0 : -0.0);
    }

    // 9-case sign classification (faster and avoids spurious 0 * inf = NaN
    // on non-degenerate intervals like [0, 1] * [1, +inf]).
    if (a.lo >= 0.0) {
        // a.hi > 0
        if (b.lo >= 0.0) {
            // b.hi > 0
            const bool undefined = (a.lo == 0.0 && detail::isinf_d(b.lo)) ||
                                   (b.lo == 0.0 && detail::isinf_d(a.lo));
            const double lo = undefined ? detail::neg_inf_d() : detail::mul_rd(a.lo, b.lo);
            return Iv(lo, detail::mul_ru(a.hi, b.hi));
        } else if (b.hi <= 0.0) {
            // b.lo < 0
            const bool undefined = (a.lo == 0.0 && detail::isinf_d(b.hi)) ||
                                   (b.hi == 0.0 && detail::isinf_d(a.lo));
            const double hi = undefined ? detail::pos_inf_d() : detail::mul_ru(a.lo, b.hi);
            return Iv(detail::mul_rd(a.hi, b.lo), hi);
        } else {
            // b straddles 0 strictly: b.lo < 0 < b.hi
            return Iv(detail::mul_rd(a.hi, b.lo), detail::mul_ru(a.hi, b.hi));
        }
    } else if (a.hi <= 0.0) {
        // a.lo < 0
        if (b.lo >= 0.0) {
            // b.hi > 0
            const bool undefined = (a.hi == 0.0 && detail::isinf_d(b.lo)) ||
                                   (b.lo == 0.0 && detail::isinf_d(a.hi));
            const double hi = undefined ? detail::pos_inf_d() : detail::mul_ru(a.hi, b.lo);
            return Iv(detail::mul_rd(a.lo, b.hi), hi);
        } else if (b.hi <= 0.0) {
            // b.lo < 0
            const bool undefined = (a.hi == 0.0 && detail::isinf_d(b.hi)) ||
                                   (b.hi == 0.0 && detail::isinf_d(a.hi));
            const double lo = undefined ? detail::neg_inf_d() : detail::mul_rd(a.hi, b.hi);
            return Iv(lo, detail::mul_ru(a.lo, b.lo));
        } else {
            // b straddles 0 strictly
            return Iv(detail::mul_rd(a.lo, b.hi), detail::mul_ru(a.lo, b.lo));
        }
    } else {
        // a straddles 0 strictly: a.lo < 0 < a.hi
        if (b.lo >= 0.0) {
            return Iv(detail::mul_rd(a.lo, b.hi), detail::mul_ru(a.hi, b.hi));
        } else if (b.hi <= 0.0) {
            return Iv(detail::mul_rd(a.hi, b.lo), detail::mul_ru(a.lo, b.lo));
        } else {
            // Both straddle 0 strictly (all 4 endpoints nonzero).
            const double lo = detail::min_nan(detail::mul_rd(a.lo, b.hi),
                                              detail::mul_rd(a.hi, b.lo));
            const double hi = detail::max_nan(detail::mul_ru(a.lo, b.lo),
                                              detail::mul_ru(a.hi, b.hi));
            return Iv(lo, hi);
        }
    }
}

IV_HD IV_INLINE Iv div(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();

    // Handle 0 in denominator cleanly (including signed -0.0).
    if (b.lo <= 0.0 && b.hi >= 0.0) {
        if ((b.lo == 0.0 && b.hi == 0.0) || (b.lo < 0.0 && b.hi > 0.0)) {
            return Iv::entire();
        }
        // One endpoint is 0 and the other is strictly nonzero.
        if (a.contains_zero()) return Iv::entire();
        if (b.lo == 0.0) {
            // b = [0, b.hi] with b.hi > 0
            if (a.lo > 0.0) {
                const double lo = detail::isinf_d(b.hi) ? 0.0 : detail::div_rd(a.lo, b.hi);
                return Iv(lo, detail::pos_inf_d());
            } else {
                // a.hi < 0
                const double hi = detail::isinf_d(b.hi) ? 0.0 : detail::div_ru(a.hi, b.hi);
                return Iv(detail::neg_inf_d(), hi);
            }
        } else {
            // b = [b.lo, 0] with b.lo < 0
            if (a.lo > 0.0) {
                const double hi = detail::isinf_d(b.lo) ? 0.0 : detail::div_ru(a.lo, b.lo);
                return Iv(detail::neg_inf_d(), hi);
            } else {
                // a.hi < 0
                const double lo = detail::isinf_d(b.lo) ? 0.0 : detail::div_rd(a.hi, b.lo);
                return Iv(lo, detail::pos_inf_d());
            }
        }
    }

    // Now 0 is strictly outside b. Guard degenerate [±inf, ±inf] denominator.
    if (detail::isinf_d(b.lo) && detail::isinf_d(b.hi)) {
        return a.is_finite() ? Iv(0.0, 0.0) : Iv::entire();
    }

    if (b.lo > 0.0) {
        if (a.lo >= 0.0) {
            const double lo = (a.lo == 0.0) ? 0.0
                            : (detail::isinf_d(b.hi) && detail::isinf_d(a.lo)) ? 0.0
                            : detail::div_rd(a.lo, b.hi);
            const double hi = (a.hi == 0.0) ? 0.0 : detail::div_ru(a.hi, b.lo);
            return Iv(lo, hi);
        } else if (a.hi <= 0.0) {
            const double lo = detail::div_rd(a.lo, b.lo);
            const double hi = (a.hi == 0.0) ? 0.0
                            : (detail::isinf_d(b.hi) && detail::isinf_d(a.hi)) ? 0.0
                            : detail::div_ru(a.hi, b.hi);
            return Iv(lo, hi);
        } else {
            return Iv(detail::div_rd(a.lo, b.lo), detail::div_ru(a.hi, b.lo));
        }
    } else {
        // b.hi < 0
        if (a.lo >= 0.0) {
            const double lo = (a.hi == 0.0) ? 0.0 : detail::div_rd(a.hi, b.hi);
            const double hi = (a.lo == 0.0) ? 0.0
                            : (detail::isinf_d(b.lo) && detail::isinf_d(a.lo)) ? 0.0
                            : detail::div_ru(a.lo, b.lo);
            return Iv(lo, hi);
        } else if (a.hi <= 0.0) {
            const double lo = (a.hi == 0.0) ? 0.0
                            : (detail::isinf_d(b.lo) && detail::isinf_d(a.hi)) ? 0.0
                            : detail::div_rd(a.hi, b.lo);
            const double hi = detail::div_ru(a.lo, b.hi);
            return Iv(lo, hi);
        } else {
            return Iv(detail::div_rd(a.hi, b.hi), detail::div_ru(a.lo, b.hi));
        }
    }
}

IV_HD IV_INLINE Iv div_guarded(Iv a, Iv b, bool& ok) noexcept {
    ok = !a.is_nan() && !b.is_nan() && !b.contains_zero();
    return div(a, b);
}

// Operator overloads for ergonomic expressions.
IV_HD IV_INLINE Iv operator-(Iv a) noexcept         { return neg(a); }
IV_HD IV_INLINE Iv operator+(Iv a, Iv b) noexcept   { return add(a, b); }
IV_HD IV_INLINE Iv operator-(Iv a, Iv b) noexcept   { return sub(a, b); }
IV_HD IV_INLINE Iv operator*(Iv a, Iv b) noexcept   { return mul(a, b); }
IV_HD IV_INLINE Iv operator/(Iv a, Iv b) noexcept   { return div(a, b); }
IV_HD IV_INLINE Iv operator+(Iv a, double b) noexcept { return add(a, Iv(b)); }
IV_HD IV_INLINE Iv operator+(double a, Iv b) noexcept { return add(Iv(a), b); }
IV_HD IV_INLINE Iv operator-(Iv a, double b) noexcept { return sub(a, Iv(b)); }
IV_HD IV_INLINE Iv operator-(double a, Iv b) noexcept { return sub(Iv(a), b); }
IV_HD IV_INLINE Iv operator*(Iv a, double b) noexcept { return mul(a, Iv(b)); }
IV_HD IV_INLINE Iv operator*(double a, Iv b) noexcept { return mul(Iv(a), b); }
IV_HD IV_INLINE Iv operator/(Iv a, double b) noexcept { return div(a, Iv(b)); }
IV_HD IV_INLINE Iv operator/(double a, Iv b) noexcept { return div(Iv(a), b); }

// Tight non-negative square.
IV_HD IV_INLINE Iv sqr(Iv a) noexcept {
    if (a.is_nan()) return Iv::nan();
    if (a.is_empty()) return Iv::empty();
    if (a.lo >= 0.0) {
        return Iv(detail::mul_rd(a.lo, a.lo), detail::mul_ru(a.hi, a.hi));
    }
    if (a.hi <= 0.0) {
        return Iv(detail::mul_rd(a.hi, a.hi), detail::mul_ru(a.lo, a.lo));
    }
    const double m = (-a.lo > a.hi) ? -a.lo : a.hi;
    return Iv(0.0, detail::mul_ru(m, m));
}

// Domain-intersecting IEEE-1788 sqrt: returns NaN if hi < 0, clamps lo < 0 to 0.
IV_HD IV_INLINE Iv sqrt_iv(Iv a) noexcept {
    if (a.is_nan()) return Iv::nan();
    if (a.is_empty()) return Iv::empty();
    if (a.hi < 0.0) return Iv::nan();
    const double lo = (a.lo < 0.0) ? -0.0 : detail::sqrt_rd(a.lo);
    const double hi = detail::sqrt_ru(a.hi);
    return Iv(lo, hi);
}

IV_HD IV_INLINE Iv abs_iv(Iv a) noexcept {
    if (a.is_nan()) return Iv::nan();
    if (a.is_empty()) return Iv::empty();
    if (a.lo >= 0.0) return a;
    if (a.hi <= 0.0) return Iv(-a.hi, -a.lo);
    return Iv(0.0, (-a.lo > a.hi) ? -a.lo : a.hi);
}

IV_HD IV_INLINE Iv min_iv(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    if (a.is_empty() || b.is_empty()) return Iv::empty();
    return Iv(detail::min_nan(a.lo, b.lo), detail::min_nan(a.hi, b.hi));
}

IV_HD IV_INLINE Iv max_iv(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    if (a.is_empty() || b.is_empty()) return Iv::empty();
    return Iv(detail::max_nan(a.lo, b.lo), detail::max_nan(a.hi, b.hi));
}

IV_HD IV_INLINE Iv hull(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    if (a.is_empty()) return b;
    if (b.is_empty()) return a;
    return Iv(detail::min_nan(a.lo, b.lo), detail::max_nan(a.hi, b.hi));
}

IV_HD IV_INLINE Iv intersect(Iv a, Iv b) noexcept {
    if (a.is_nan() || b.is_nan()) return Iv::nan();
    if (a.is_empty() || b.is_empty()) return Iv::empty();
    const double lo = detail::max_nan(a.lo, b.lo);
    const double hi = detail::min_nan(a.hi, b.hi);
    return (lo > hi) ? Iv::empty() : Iv(lo, hi);
}

IV_HD IV_INLINE bool try_intersect(Iv a, Iv b, Iv& out) noexcept {
    out = intersect(a, b);
    return !out.is_nan() && !out.is_empty();
}

// Overflow/underflow-safe outward-rounded hypot(x, y) = sqrt(x^2 + y^2).
namespace detail {

IV_HD IV_INLINE double hypot_nonneg_rd(double u, double v) noexcept {
    if (u < v) { double tmp = u; u = v; v = tmp; }
    if (u == 0.0) return 0.0;
    if (isinf_d(u)) return pos_inf_d();
    if (v == 0.0) return u;
    if (u > 1e150) {
        const double s_down = pow2_normal_exact(-600);
        const double s_up   = pow2_normal_exact(600);
        const double us = u * s_down; // exact
        const double vs = mul_rd(v, s_down);
        const double r = sqrt_rd(add_rd(mul_rd(us, us), mul_rd(vs, vs)));
        return mul_rd(r, s_up);
    }
    if (u < 1e-150) {
        const double s_up   = pow2_normal_exact(600);
        const double s_down = pow2_normal_exact(-600);
        const double us = mul_rd(u, s_up);
        const double vs = mul_rd(v, s_up);
        const double r = sqrt_rd(add_rd(mul_rd(us, us), mul_rd(vs, vs)));
        return mul_rd(r, s_down);
    }
    return sqrt_rd(add_rd(mul_rd(u, u), mul_rd(v, v)));
}

IV_HD IV_INLINE double hypot_nonneg_ru(double u, double v) noexcept {
    if (u < v) { double tmp = u; u = v; v = tmp; }
    if (u == 0.0) return 0.0;
    if (isinf_d(u)) return pos_inf_d();
    if (v == 0.0) return u;
    if (u > 1e150) {
        const double s_down = pow2_normal_exact(-600);
        const double s_up   = pow2_normal_exact(600);
        const double us = u * s_down; // exact
        const double vs = mul_ru(v, s_down);
        const double r = sqrt_ru(add_ru(mul_ru(us, us), mul_ru(vs, vs)));
        return mul_ru(r, s_up);
    }
    if (u < 1e-150) {
        const double s_up   = pow2_normal_exact(600);
        const double s_down = pow2_normal_exact(-600);
        const double us = mul_ru(u, s_up);
        const double vs = mul_ru(v, s_up);
        const double r = sqrt_ru(add_ru(mul_ru(us, us), mul_ru(vs, vs)));
        return mul_ru(r, s_down);
    }
    return sqrt_ru(add_ru(mul_ru(u, u), mul_ru(v, v)));
}

} // namespace detail

IV_HD IV_INLINE Iv hypot_iv(Iv x, Iv y) noexcept {
    if (x.is_nan() || y.is_nan()) return Iv::nan();
    if (x.is_empty() || y.is_empty()) return Iv::empty();
    const Iv ax = abs_iv(x);
    const Iv ay = abs_iv(y);
    return Iv(detail::hypot_nonneg_rd(ax.lo, ay.lo),
              detail::hypot_nonneg_ru(ax.hi, ay.hi));
}

// ============================================================================
// 7. Certified Outward-Rounded Elementary Functions (Zero libm Trust!)
// ============================================================================

namespace detail {

// Scale interval x >= 0 by exact 2^k for any k in [-1076, 1025] using
// exact normal power-of-2 factors (no libm ldexp).
IV_HD IV_INLINE Iv scale_pow2_nonneg(Iv x, int k) noexcept {
    if (k == 0) return x;
    if (k >= -1022 && k <= 1023) {
        const double s = pow2_normal_exact(k);
        return Iv(mul_rd(x.lo, s), mul_ru(x.hi, s));
    }
    if (k > 1023) {
        if (k > 2046) return Iv(dbl_max_d(), pos_inf_d());
        const double s1 = pow2_normal_exact(512);
        const double s2 = pow2_normal_exact(k - 512);
        const Iv t(mul_rd(x.lo, s1), mul_ru(x.hi, s1));
        return Iv(mul_rd(t.lo, s2), mul_ru(t.hi, s2));
    }
    // k < -1022
    if (k < -1076) {
        return Iv(0.0, dbl_true_min_d());
    }
    const double s1 = pow2_normal_exact(-512);
    const double s2 = pow2_normal_exact(k + 512);
    const Iv t(mul_rd(x.lo, s1), mul_ru(x.hi, s1));
    return Iv(mul_rd(t.lo, s2), mul_ru(t.hi, s2));
}

// Certified scalar-argument exp(x): returns tight [lo, hi] enclosing e^x.
// Proof:
//   x = k * ln(2) + r, where ln(2) in LN2_HI + [LN2_LO_DN, LN2_LO_UP],
//   |k| <= 1075 so k * LN2_HI is exact in FP64, and |r| <= 0.35 < 0.5.
//   Taylor polynomial P_13(r) = sum_{n=0}^{13} r^n / n! evaluated via Horner
//   in interval arithmetic using certified 1/n! enclosures.
//   Lagrange remainder: |e^r - P_13(r)| = e^xi * |r|^14 / 14! with xi <= |r| <= 0.5.
//   Since e^xi <= 1/(1 - xi) <= 2 for xi <= 0.5, |rem| <= (2/14!) * R^14.
IV_HD IV_FUNC Iv exp_point_iv(double x) noexcept {
    if (isnan_d(x)) return Iv::nan();
    if (x == 0.0) return Iv(1.0, 1.0);
    if (x == pos_inf_d()) return Iv(pos_inf_d(), pos_inf_d());
    if (x == neg_inf_d()) return Iv(0.0, 0.0);

    // ln(DBL_MAX) = 709.78271289338397... < 710.0
    if (x > 710.0) return Iv(dbl_max_d(), pos_inf_d());
    // ln(2^-1074) = -744.44007192138122... > -745.0
    if (x < -745.0) return Iv(0.0, dbl_true_min_d());

    // Choose integer k closest to x / ln(2).
    const double z = x * constants::INV_LN2_APPROX;
    const int k = (z >= 0.0) ? static_cast<int>(z + 0.5)
                             : static_cast<int>(z - 0.5);

    // Exact Cody-Waite range reduction: r in x - k * (LN2_HI + LN2_LO_IV).
    const double kd = static_cast<double>(k);
    const Iv k_ln2_hi = mul(Iv(kd), Iv(constants::LN2_HI));
    const Iv k_ln2_lo = mul(Iv(kd), Iv(constants::LN2_LO_DN, constants::LN2_LO_UP));
    const Iv r = sub(sub(Iv(x), k_ln2_hi), k_ln2_lo);

    // Degree-13 Horner in interval arithmetic (fully unrolled; zero constexpr array indexing).
    Iv p(constants::INV_FACT_13_DN, constants::INV_FACT_13_UP);
    p = add(Iv(constants::INV_FACT_12_DN, constants::INV_FACT_12_UP), mul(p, r));
    p = add(Iv(constants::INV_FACT_11_DN, constants::INV_FACT_11_UP), mul(p, r));
    p = add(Iv(constants::INV_FACT_10_DN, constants::INV_FACT_10_UP), mul(p, r));
    p = add(Iv(constants::INV_FACT_9_DN,  constants::INV_FACT_9_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_8_DN,  constants::INV_FACT_8_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_7_DN,  constants::INV_FACT_7_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_6_DN,  constants::INV_FACT_6_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_5_DN,  constants::INV_FACT_5_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_4_DN,  constants::INV_FACT_4_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_3_DN,  constants::INV_FACT_3_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_2_DN,  constants::INV_FACT_2_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_1_DN,  constants::INV_FACT_1_UP),  mul(p, r));
    p = add(Iv(constants::INV_FACT_0_DN,  constants::INV_FACT_0_UP),  mul(p, r));

    // Rigorous Lagrange remainder bound: (2 / 14!) * R^14 for R = max(|r.lo|, |r.hi|) <= 0.5.
    const double R = r.mag();
    double rem;
    if (R <= 0.5) {
        const double R2  = mul_ru(R, R);
        const double R4  = mul_ru(R2, R2);
        const double R6  = mul_ru(R4, R2);
        const double R14 = mul_ru(mul_ru(R6, R6), R2);
        rem = mul_ru(constants::EXP_REM_COEFF_UP, R14);
    } else {
        // Defensive fallback (never hit for |x| <= 745): e^R <= 1 / (1 - R) if R < 1.
        const double R2  = mul_ru(R, R);
        const double R4  = mul_ru(R2, R2);
        const double R6  = mul_ru(R4, R2);
        const double R14 = mul_ru(mul_ru(R6, R6), R2);
        // For |r| <= 1, e^1 < 3 -> 3/14! < 2 * (2/14!).
        rem = mul_ru(mul_ru(2.0, constants::EXP_REM_COEFF_UP), R14);
    }

    double er_lo = sub_rd(p.lo, rem);
    if (er_lo < 0.0) er_lo = 0.0;
    const double er_hi = add_ru(p.hi, rem);

    return scale_pow2_nonneg(Iv(er_lo, er_hi), k);
}

IV_HD IV_INLINE void atan_horner_step(double u_lo, double u_hi,
                                      double c_dn, double c_up,
                                      double& q_lo, double& q_hi) noexcept {
    const double next_lo = fma_rd(-u_hi, q_hi, c_dn);
    const double next_hi = fma_ru(-u_lo, q_lo, c_up);
    q_lo = next_lo;
    q_hi = next_hi;
}

// Certified atan(t) for scalar |t| <= 0.25.
// Proof: For u = t^2 in [0, 1/16], write S_12(u) via nested positive Horner:
//   q_12 = 1/25,  q_n = 1/(2n+1) - u * q_{n+1} > 0 for all n = 11..0,
//   atan(t)/t = q_0 + T(u),  where -u^13 / 27 <= T(u) <= 0.
// Zero branching, 24 hardware FMAs, fully unrolled (zero constexpr array indexing)!
IV_HD IV_FUNC Iv atan_small_scalar_iv(double x) noexcept {
    if (x == 0.0) return Iv(0.0, 0.0);
    const double ax = abs_d(x);
    // Exact 1-ULP path for tiny |x| <= 2^-28:
    // For 0 < ax <= 2^-28, prev(ax) < ax - ax^3/3 < atan(ax) < ax.
    if (ax <= 0x1.0p-28) {
        const double p = prev_pos_double(ax);
        return (x > 0.0) ? Iv(p, ax) : Iv(-ax, -p);
    }

    const double u_lo = mul_rd(ax, ax);
    const double u_hi = mul_ru(ax, ax);
    double q_lo = constants::INV_ODD_25_DN;
    double q_hi = constants::INV_ODD_25_UP;
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_23_DN, constants::INV_ODD_23_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_21_DN, constants::INV_ODD_21_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_19_DN, constants::INV_ODD_19_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_17_DN, constants::INV_ODD_17_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_15_DN, constants::INV_ODD_15_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_13_DN, constants::INV_ODD_13_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_11_DN, constants::INV_ODD_11_UP, q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_9_DN,  constants::INV_ODD_9_UP,  q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_7_DN,  constants::INV_ODD_7_UP,  q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_5_DN,  constants::INV_ODD_5_UP,  q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_3_DN,  constants::INV_ODD_3_UP,  q_lo, q_hi);
    atan_horner_step(u_lo, u_hi, constants::INV_ODD_1_DN,  constants::INV_ODD_1_UP,  q_lo, q_hi);
    // Tail -u_hi^13 / 27 <= T(u) <= 0.
    const double u2  = mul_ru(u_hi, u_hi);
    const double u4  = mul_ru(u2, u2);
    const double u13 = mul_ru(mul_ru(mul_ru(u4, u4), u4), u_hi);
    q_lo = sub_rd(q_lo, mul_ru(u13, constants::INV_ODD_27_UP));
    const Iv pos_res(mul_rd(ax, q_lo), mul_ru(ax, q_hi));
    return (x > 0.0) ? pos_res : neg(pos_res);
}

// Certified atan(t) for interval t with |t| <= 0.25, exploiting strict monotonicity!
IV_HD IV_INLINE Iv atan_small_iv(Iv t) noexcept {
    if (t.lo == t.hi) return atan_small_scalar_iv(t.lo);
    return Iv(atan_small_scalar_iv(t.lo).lo, atan_small_scalar_iv(t.hi).hi);
}

// Certified atan(x) for scalar 0 <= x <= 1 using 4 exact binary anchors
// {0, 3/8, 3/4, 1} so reduced argument satisfies |t| <= 0.25 (<= 0.155 on
// anchored regions) with Sterbenz-exact (x - a) and single-FMA (1 + a*x).
IV_HD IV_FUNC Iv atan_point_01_iv(double x) noexcept {
    if (x == 0.0) return Iv(0.0, 0.0);
    if (x == 1.0) return QUARTER_PI_IV();

    if (x <= 0.25) {
        return atan_small_scalar_iv(x);
    }
    if (x <= 0.5625) { // anchor a = 3/8 = 0.375 exact; |t| <= 0.155
        const Iv num = sub(Iv(x), Iv(0.375));
        const Iv den(fma_rd(0.375, x, 1.0), fma_ru(0.375, x, 1.0));
        const Iv t = div(num, den);
        return add(Iv(constants::ATAN_3_8_DN, constants::ATAN_3_8_UP),
                   atan_small_iv(t));
    }
    if (x <= 0.875) { // anchor a = 3/4 = 0.75 exact; |t| <= 0.132
        const Iv num = sub(Iv(x), Iv(0.75));
        const Iv den(fma_rd(0.75, x, 1.0), fma_ru(0.75, x, 1.0));
        const Iv t = div(num, den);
        return add(Iv(constants::ATAN_3_4_DN, constants::ATAN_3_4_UP),
                   atan_small_iv(t));
    }
    // 0.875 < x < 1.0, anchor a = 1.0: t = (x - 1) / (1 + x) in (-0.067, 0).
    const Iv num = sub(Iv(x), Iv(1.0)); // exact by Sterbenz!
    const Iv den = add(Iv(1.0), Iv(x));
    const Iv t = div(num, den);
    return add(QUARTER_PI_IV(), atan_small_iv(t));
}

// Certified atan(x) for scalar x >= 0 (including +inf).
IV_HD IV_FUNC Iv atan_point_nonneg_iv(double x) noexcept {
    if (x <= 1.0) return atan_point_01_iv(x);
    if (isinf_d(x)) return HALF_PI_IV();
    // x > 1: atan(x) = pi/2 - atan(1/x), where 1/x in [y_lo, y_hi] subset (0, 1).
    const double y_lo = div_rd(1.0, x);
    const double y_hi = div_ru(1.0, x);
    const double at_lo = atan_point_01_iv(y_lo).lo;
    const double at_hi = (y_lo == y_hi) ? atan_point_01_iv(y_lo).hi
                                        : atan_point_01_iv(y_hi).hi;
    return Iv(sub_rd(constants::HALF_PI_DN, at_hi),
              sub_ru(constants::HALF_PI_UP, at_lo));
}

IV_HD IV_INLINE Iv atan_point_iv(double x) noexcept {
    if (isnan_d(x)) return Iv::nan();
    if (x >= 0.0) return atan_point_nonneg_iv(x);
    return neg(atan_point_nonneg_iv(-x));
}

// Certified acos(x) for scalar x in [0, 1] (non-recursive helper for always_inline / CUDA).
// Uses acos(x) = 2 * atan(sqrt((1 - x)/(1 + x))) (1 - x is exact by Sterbenz near 1^-).
IV_HD IV_FUNC Iv acos_nonneg_point_iv(double x) noexcept {
    if (x == 1.0) return Iv(0.0, 0.0);
    if (x == 0.0) return HALF_PI_IV();
    const Iv num = sub(Iv(1.0), Iv(x));
    const Iv den = add(Iv(1.0), Iv(x));
    const Iv r = sqrt_iv(div(num, den));
    if (r.lo == r.hi) {
        const Iv at = atan_point_nonneg_iv(r.lo);
        return Iv(mul_rd(2.0, at.lo), mul_ru(2.0, at.hi));
    }
    const double lo = mul_rd(2.0, atan_point_nonneg_iv(r.lo).lo);
    const double hi = mul_ru(2.0, atan_point_nonneg_iv(r.hi).hi);
    return Iv(lo, hi);
}

// Certified acos(x) for scalar x in [-1, 1] (zero recursion).
IV_HD IV_FUNC Iv acos_point_iv(double x) noexcept {
    if (isnan_d(x) || x < -1.0 || x > 1.0) return Iv::nan();
    if (x == -1.0) return PI_IV();
    if (x >= 0.0) return acos_nonneg_point_iv(x);
    const Iv a_pos = acos_nonneg_point_iv(-x);
    return Iv(sub_rd(constants::PI_DN, a_pos.hi),
              sub_ru(constants::PI_UP, a_pos.lo));
}

// Certified asin(x) for scalar x in [-1, 1] (zero recursion).
IV_HD IV_FUNC Iv asin_point_iv(double x) noexcept {
    if (isnan_d(x) || x < -1.0 || x > 1.0) return Iv::nan();
    if (x == 0.0)  return Iv(0.0, 0.0);
    if (x == 1.0)  return HALF_PI_IV();
    if (x == -1.0) return neg(HALF_PI_IV());
    const double ax = abs_d(x);
    Iv res;
    if (ax <= 0.75) {
        // asin(ax) = atan(ax / sqrt((1 - ax)*(1 + ax))), zero cancellation near 0.
        const Iv one_m_x2 = mul(sub(Iv(1.0), Iv(ax)), add(Iv(1.0), Iv(ax)));
        const Iv t = div(Iv(ax), sqrt_iv(one_m_x2));
        res = Iv(atan_point_nonneg_iv(t.lo).lo, atan_point_nonneg_iv(t.hi).hi);
    } else {
        // Near +/-1: asin(ax) = pi/2 - acos(ax), zero cancellation because acos(ax) is small.
        const Iv ac = acos_nonneg_point_iv(ax);
        res = Iv(sub_rd(constants::HALF_PI_DN, ac.hi),
                 sub_ru(constants::HALF_PI_UP, ac.lo));
    }
    return (x > 0.0) ? res : neg(res);
}

IV_HD IV_INLINE void lens_b_horner_step(double w, double c_dn, double c_up,
                                        double& s_lo, double& s_hi) noexcept {
    s_lo = fma_rd(s_lo, w, c_dn);
    s_hi = fma_ru(s_hi, w, c_up);
}

// Certified zero-transcendental helper for phi(w) = alpha - 0.5*sin(2*alpha)
// where w = sin^2(alpha/2) = (1 - cos(alpha))/2 in [0, 0.205] (alpha <= 0.938).
// Proof:
//   phi(w) = (16/3) * w * sqrt(w) * (1 - sum_{k=1}^{19} b_k * w^k - R_19(w)),
// with all b_k > 0 strictly decreasing and 0 <= R_19(w) <= b_20 * w^20 / (1 - w).
// Fully unrolled scalar FP64 Horner (zero constexpr array indexing, no atan!).
IV_HD IV_FUNC Iv lens_phi_from_w_small_scalar_iv(double w) noexcept {
    if (w <= 0.0) return Iv(0.0, 0.0);
    double s_lo = constants::LENS_B_19_DN;
    double s_hi = constants::LENS_B_19_UP;
    lens_b_horner_step(w, constants::LENS_B_18_DN, constants::LENS_B_18_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_17_DN, constants::LENS_B_17_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_16_DN, constants::LENS_B_16_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_15_DN, constants::LENS_B_15_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_14_DN, constants::LENS_B_14_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_13_DN, constants::LENS_B_13_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_12_DN, constants::LENS_B_12_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_11_DN, constants::LENS_B_11_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_10_DN, constants::LENS_B_10_UP, s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_9_DN,  constants::LENS_B_9_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_8_DN,  constants::LENS_B_8_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_7_DN,  constants::LENS_B_7_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_6_DN,  constants::LENS_B_6_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_5_DN,  constants::LENS_B_5_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_4_DN,  constants::LENS_B_4_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_3_DN,  constants::LENS_B_3_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_2_DN,  constants::LENS_B_2_UP,  s_lo, s_hi);
    lens_b_horner_step(w, constants::LENS_B_1_DN,  constants::LENS_B_1_UP,  s_lo, s_hi);
    s_lo = mul_rd(s_lo, w);
    s_hi = mul_ru(s_hi, w);

    // Rigorous geometric tail bound: 0 <= R_19(w) <= b_20 * w^20 / (1 - w).
    const double w2  = mul_ru(w, w);
    const double w4  = mul_ru(w2, w2);
    const double w8  = mul_ru(w4, w4);
    const double w20 = mul_ru(mul_ru(w8, w8), w4);
    const double tail_hi = div_ru(mul_ru(constants::LENS_B20_UP, w20),
                                  sub_rd(1.0, w));
    s_hi = add_ru(s_hi, tail_hi);

    double one_m_s_lo = sub_rd(1.0, s_hi);
    if (one_m_s_lo < 0.0) one_m_s_lo = 0.0;
    const double one_m_s_hi = sub_ru(1.0, s_lo);

    const double w32_lo = mul_rd(w, sqrt_rd(w));
    const double w32_hi = mul_ru(w, sqrt_ru(w));
    const double p_lo = mul_rd(w32_lo, one_m_s_lo);
    const double p_hi = mul_ru(w32_hi, one_m_s_hi);
    return Iv(mul_rd(constants::SIXTEEN_OVER_3_DN, p_lo),
              mul_ru(constants::SIXTEEN_OVER_3_UP, p_hi));
}

// Monotonic interval wrapper for w subset [0, 0.205].
IV_HD IV_INLINE Iv lens_phi_from_w_small_iv(Iv w) noexcept {
    if (w.hi <= 0.0) return Iv(0.0, 0.0);
    const double wlo = (w.lo < 0.0) ? 0.0 : w.lo;
    if (wlo == w.hi) return lens_phi_from_w_small_scalar_iv(wlo);
    return Iv(lens_phi_from_w_small_scalar_iv(wlo).lo,
              lens_phi_from_w_small_scalar_iv(w.hi).hi);
}

// Certified phi(2 * atan(t)) for scalar t in (0.5, 1] where 2*atan(t) - sin(2*atan(t))/2
// has zero cancellation (ratio <= 2.07).
IV_HD IV_FUNC Iv lens_phi_from_t_large_scalar(double t) noexcept {
    if (t >= 1.0) return HALF_PI_IV();
    const Iv t_iv(t);
    const Iv t2 = sqr(t_iv);
    const Iv one_m_t2 = mul(sub(Iv(1.0), t_iv), add(Iv(1.0), t_iv));
    const Iv one_p_t2 = add(Iv(1.0), t2);
    const Iv half_sin2a = div(mul(mul(Iv(2.0), t_iv), one_m_t2), sqr(one_p_t2));
    const Iv two_a = mul(Iv(2.0), atan_point_01_iv(t));
    Iv out = sub(two_a, half_sin2a);
    if (out.lo < 0.0) out.lo = 0.0;
    return out;
}

// Non-recursive helper for 0 < num <= den (alpha <= pi/2).
IV_HD IV_FUNC Iv lens_phi_from_nd_le1_scalar(double num, double den) noexcept {
    // w = sin^2(alpha/2) = num / (num + den).
    // For num <= 0.25 * den: w <= 0.20 => zero-transcendental series!
    if (num <= mul_rd(0.25, den)) {
        const Iv w = div(Iv(num), add(Iv(num), Iv(den)));
        return lens_phi_from_w_small_iv(w);
    }
    const Iv t = sqrt_iv(div(Iv(num), Iv(den)));
    const double lo = lens_phi_from_t_large_scalar(t.lo).lo;
    const double hi = (t.lo == t.hi) ? lens_phi_from_t_large_scalar(t.lo).hi
                                     : lens_phi_from_t_large_scalar(t.hi).hi;
    return Iv(lo, hi);
}

// Certified phi(2 * atan(sqrt(num / den))) for scalar num >= 0, den >= 0 (zero recursion).
IV_HD IV_FUNC Iv lens_phi_from_nd_scalar(double num, double den) noexcept {
    if (num <= 0.0) return Iv(0.0, 0.0);
    if (den <= 0.0) return PI_IV();
    if (num <= den) return lens_phi_from_nd_le1_scalar(num, den);
    // num > den => alpha > pi/2: phi(pi - beta) = pi - phi(beta) with beta = 2*atan(sqrt(den/num)).
    const Iv phi_comp = lens_phi_from_nd_le1_scalar(den, num);
    return Iv(sub_rd(constants::PI_DN, phi_comp.hi),
              sub_ru(constants::PI_UP, phi_comp.lo));
}

// Certified phi(2 * atan(sqrt(num / den))) for interval num >= 0, den >= 0.
// Exploits strict monotonicity in num/den.
IV_HD IV_FUNC Iv lens_phi_from_ratio_iv(Iv num, Iv den) noexcept {
    if (num.is_nan() || den.is_nan()) return Iv::nan();
    if (num.hi <= 0.0) return Iv(0.0, 0.0);
    if (den.hi <= 0.0) return PI_IV();
    // Min at (num.lo, den.hi), max at (num.hi, den.lo).
    const double lo = (num.lo <= 0.0) ? 0.0
                    : lens_phi_from_nd_scalar(num.lo, den.hi).lo;
    const double hi = (den.lo <= 0.0) ? constants::PI_UP
                    : lens_phi_from_nd_scalar(num.hi, den.lo).hi;
    return Iv(lo, hi);
}

// Certified alpha = 2 * atan(sqrt(num / den)) in [0, pi] for interval num >= 0, den >= 0.
IV_HD IV_FUNC Iv alpha_from_ratio_iv(Iv num, Iv den) noexcept {
    if (num.is_nan() || den.is_nan()) return Iv::nan();
    if (num.hi <= 0.0 && den.hi <= 0.0) return Iv(0.0, constants::PI_UP);
    if (num.hi <= 0.0) return Iv(0.0, 0.0);
    if (den.hi <= 0.0) return PI_IV();
    double lo;
    if (num.lo <= 0.0) {
        lo = 0.0;
    } else {
        const Iv t_lo = sqrt_iv(div(Iv(num.lo), Iv(den.hi)));
        lo = mul_rd(2.0, atan_point_nonneg_iv(t_lo.lo).lo);
    }
    double hi;
    if (den.lo <= 0.0) {
        hi = constants::PI_UP;
    } else {
        const Iv t_hi = sqrt_iv(div(Iv(num.hi), Iv(den.lo)));
        hi = mul_ru(2.0, atan_point_nonneg_iv(t_hi.hi).hi);
        if (hi > constants::PI_UP) hi = constants::PI_UP;
    }
    return Iv(lo, hi);
}

// Certified scalar unit-disk lens area |B_1(0) cap B_1(d e_1)| for d >= 0.
// Equals 2 * arccos(d/2) - d * sqrt(1 - d^2/4) for 0 <= d <= 2, 0 for d >= 2.
IV_HD IV_FUNC Iv unit_disk_lens_area_point_iv(double d) noexcept {
    if (isnan_d(d) || d < 0.0) return Iv::nan();
    if (d == 0.0) return PI_IV();
    if (d >= 2.0) return Iv(0.0, 0.0);

    if (d <= 1.2) {
        // c = d / 2 is exact (normal exponent decrement), ratio < 2 on [0, 1.2].
        const Iv c(mul_rd(0.5, d), mul_ru(0.5, d));
        const Iv ac = (c.lo == c.hi)
                    ? acos_point_iv(c.lo)
                    : Iv(acos_point_iv(c.hi).lo, acos_point_iv(c.lo).hi);
        const Iv one_m_c2 = mul(sub(Iv(1.0), c), add(Iv(1.0), c));
        const Iv term2 = mul(Iv(d), sqrt_iv(one_m_c2));
        Iv out = sub(mul(Iv(2.0), ac), term2);
        if (out.lo < 0.0) out.lo = 0.0;
        if (out.hi > constants::PI_UP) out.hi = constants::PI_UP;
        return out;
    }

    // 1.2 < d < 2.0: w = (2 - d) / 4 in (0, 0.20] is 100% BIT-FOR-BIT EXACT in FP64!
    // Zero transcendentals: A_lens(d) = 2 * phi(w) = (32/3) * w^(3/2) * (1 - sum b_k w^k).
    const double w = mul_rd(0.25, sub_rd(2.0, d)); // exact!
    const Iv phi = lens_phi_from_w_small_scalar_iv(w);
    return Iv(mul_rd(2.0, phi.lo), mul_ru(2.0, phi.hi));
}

// Non-recursive core for scalar disk lens area |B_{r1}(0) cap B_{r2}(d e_1)|
// assuming 0 <= r1 <= r2 and max(d, r2) in [1e-140, 1e140] (no overflow/underflow).
IV_HD IV_FUNC Iv disk_lens_area_point_normal_iv(double d, double r1, double r2) noexcept {
    if (r1 == 0.0 || r2 == 0.0) return Iv(0.0, 0.0);
    if (r1 > r2) { double tmp = r1; r1 = r2; r2 = tmp; }

    // Fast exact zero-cancellation equal-radii path:
    //   When d > 1.2*r1: 2*r1 and 4*r1 are exact shifts and 2*r1 - d is exact by Sterbenz!
    //   w = (2*r1 - d) / (4*r1) in (0, 0.20] => zero-transcendental series!
    if (r1 == r2) {
        const double two_r = 2.0 * r1;
        if (d >= two_r) return Iv(0.0, 0.0);
        if (d == 0.0) return mul(PI_IV(), sqr(Iv(r1)));
        if (d <= 1.2 * r1) {
            const Iv u = div(Iv(d), Iv(r1));
            const Iv unit_area(unit_disk_lens_area_point_iv(u.hi).lo,
                               unit_disk_lens_area_point_iv(u.lo).hi);
            return mul(sqr(Iv(r1)), unit_area);
        }
        const Iv w = div(sub(Iv(two_r), Iv(d)), Iv(4.0 * r1));
        return mul(mul(Iv(2.0), sqr(Iv(r1))), lens_phi_from_w_small_iv(w));
    }

    const Iv d_iv(d), r1_iv(r1), r2_iv(r2);
    const Iv sum_r = add(r1_iv, r2_iv);
    const Iv diff_r = sub(r2_iv, r1_iv); // >= 0 since r2 > r1

    if (d >= sum_r.hi) return Iv(0.0, 0.0);
    if (d <= diff_r.lo) return mul(PI_IV(), sqr(r1_iv));

    // Tightest Heron factors via intersection of all 3 exact algebraic rewritings.
    Iv a = intersect(sub(sum_r, d_iv),
                     intersect(add(sub(r2_iv, d_iv), r1_iv),
                               add(sub(r1_iv, d_iv), r2_iv)));
    Iv b = intersect(sub(add(d_iv, r1_iv), r2_iv),
                     intersect(sub(d_iv, diff_r),
                               add(sub(d_iv, r2_iv), r1_iv)));
    const Iv c = add(d_iv, diff_r);
    const Iv p = add(d_iv, sum_r);

    if (a.hi <= 0.0) return Iv(0.0, 0.0);
    if (b.hi <= 0.0) return mul(PI_IV(), sqr(r1_iv));
    if (a.lo < 0.0) a.lo = 0.0;
    if (b.lo < 0.0) b.lo = 0.0;

    // Exact area decomposition:
    //   A = r1^2 * phi(alpha1) + r2^2 * phi(alpha2),
    //   tan^2(alpha1/2) = (a*c)/(b*p),  tan^2(alpha2/2) = (a*b)/(c*p).
    const Iv phi1 = lens_phi_from_ratio_iv(mul(a, c), mul(b, p));
    const Iv phi2 = lens_phi_from_ratio_iv(mul(a, b), mul(c, p));

    const Iv area = add(mul(sqr(r1_iv), phi1), mul(sqr(r2_iv), phi2));
    const Iv cap(0.0, mul_ru(constants::PI_UP, mul_ru(r1, r1)));
    return intersect(area, cap);
}

// Certified scalar general disk lens area |B_{r1}(0) cap B_{r2}(d e_1)|
// for scalar d >= 0, r1 >= 0, r2 >= 0 (iterative scaling; zero recursion!).
IV_HD IV_FUNC Iv disk_lens_area_point_iv(double d, double r1, double r2) noexcept {
    if (isnan_d(d) || isnan_d(r1) || isnan_d(r2) || d < 0.0 || r1 < 0.0 || r2 < 0.0) {
        return Iv::nan();
    }
    if (r1 == 0.0 || r2 == 0.0) return Iv(0.0, 0.0);

    // Ensure r1 <= r2 (symmetric in r1, r2).
    if (r1 > r2) { double tmp = r1; r1 = r2; r2 = tmp; }

    if (isinf_d(d)) return Iv(0.0, 0.0);
    if (isinf_d(r1)) return Iv(pos_inf_d(), pos_inf_d());
    if (isinf_d(r2)) return mul(PI_IV(), sqr(Iv(r1)));

    // Quick exact disjoint / containment checks before any rescaling.
    if (d >= add_ru(r1, r2)) return Iv(0.0, 0.0);
    if (d <= sub_rd(r2, r1)) return mul(PI_IV(), sqr(Iv(r1)));

    const double m0 = max_nan(d, r2);
    if (m0 <= 1e140 && m0 >= 1e-140) {
        return disk_lens_area_point_normal_iv(d, r1, r2);
    }

    // Iterative exact power-of-2 rescaling (at most 2-3 steps cover full FP64 range).
    Iv dv(d), r1v(r1), r2v(r2);
    int scale_steps = 0; // +1 per factor of 2^-500 applied to lengths
    const double sd = pow2_normal_exact(-500);
    const double su = pow2_normal_exact(500);
    while (max_nan(dv.hi, r2v.hi) > 1e140 && scale_steps < 3) {
        dv  = Iv(mul_rd(dv.lo, sd),  mul_ru(dv.hi, sd));
        r1v = Iv(mul_rd(r1v.lo, sd), mul_ru(r1v.hi, sd));
        r2v = Iv(mul_rd(r2v.lo, sd), mul_ru(r2v.hi, sd));
        ++scale_steps;
    }
    while (max_nan(dv.hi, r2v.hi) < 1e-140 && max_nan(dv.hi, r2v.hi) > 0.0 && scale_steps > -3) {
        dv  = Iv(mul_rd(dv.lo, su),  mul_ru(dv.hi, su));
        r1v = Iv(mul_rd(r1v.lo, su), mul_ru(r1v.hi, su));
        r2v = Iv(mul_rd(r2v.lo, su), mul_ru(r2v.hi, su));
        --scale_steps;
    }

    Iv area_s = (dv.lo == dv.hi && r1v.lo == r1v.hi && r2v.lo == r2v.hi)
              ? disk_lens_area_point_normal_iv(dv.lo, r1v.lo, r2v.lo)
              : Iv(disk_lens_area_point_normal_iv(dv.hi, r1v.lo, r2v.lo).lo,
                   disk_lens_area_point_normal_iv(dv.lo, r1v.hi, r2v.hi).hi);

    // Undo length scaling on area (area scales by 2^(1000 * scale_steps)).
    while (scale_steps > 0) {
        area_s = mul(mul(area_s, Iv(su)), Iv(su));
        --scale_steps;
    }
    while (scale_steps < 0) {
        area_s = mul(mul(area_s, Iv(sd)), Iv(sd));
        ++scale_steps;
    }
    return area_s;
}

// Certified scalar Jung-radius disk lens area (a = 1/sqrt(3)) for d >= 0.
// Equals (1/3) * A_lens(sqrt(3)*d) for d <= 2/sqrt(3), 0 for d >= 2/sqrt(3).
// For 0.85 < d <= 1.2, computes exact TwoProd 4 - 3*d^2 via hardware FMA and
// w = (4 - 3*d^2) / (4 * (2 + sqrt(3)*d)) in [0, 0.132], then evaluates the
// zero-transcendental series (2/3) * phi(w) all the way to the last bit < 2/sqrt(3)!
IV_HD IV_FUNC Iv jung_disk_lens_area_point_iv(double d) noexcept {
    if (isnan_d(d) || d < 0.0) return Iv::nan();
    if (d == 0.0) return mul(ONE_THIRD_IV(), PI_IV());
    if (d > 1.2) return Iv(0.0, 0.0);

    if (d <= 0.70) {
        const double s_hi = mul_ru(constants::SQRT3_UP, d);
        const double s_lo = mul_rd(constants::SQRT3_DN, d);
        const double lo = mul_rd(constants::ONE_THIRD_DN,
                                 unit_disk_lens_area_point_iv(s_hi).lo);
        const double hi = mul_ru(constants::ONE_THIRD_UP,
                                 unit_disk_lens_area_point_iv(s_lo).hi);
        return Iv(lo, hi);
    }

    // Exact TwoProd d^2 = p + e via hardware FMA, and 4 - 3*d^2 = (4 - 3*p) - 3*e.
    const double p = mul_ru(d, d);
    const Iv e(fma_rd(d, d, -p), fma_ru(d, d, -p));
    const Iv four_m_3p(fma_rd(-3.0, p, 4.0), fma_ru(-3.0, p, 4.0));
    Iv four_m_3d2 = sub(four_m_3p, mul(Iv(3.0), e));
    if (four_m_3d2.hi <= 0.0) return Iv(0.0, 0.0);
    if (four_m_3d2.lo < 0.0) four_m_3d2.lo = 0.0;

    // w = (2 - sqrt(3)*d) / 4 = (4 - 3*d^2) / (4 * (2 + sqrt(3)*d)) <= 0.197 < 0.205.
    const Iv den = mul(Iv(4.0), add(Iv(2.0), mul(SQRT3_IV(), Iv(d))));
    const Iv w = div(four_m_3d2, den);
    const Iv two_thirds(mul_rd(2.0, constants::ONE_THIRD_DN),
                        mul_ru(2.0, constants::ONE_THIRD_UP));
    return mul(two_thirds, lens_phi_from_w_small_iv(w));
}

} // namespace detail

// --- Public certified elementary functions ---

IV_HD IV_INLINE Iv exp_iv(Iv x) noexcept {
    if (x.is_nan()) return Iv::nan();
    if (x.is_empty()) return Iv::empty();
    if (x.lo == x.hi) return detail::exp_point_iv(x.lo);
    return Iv(detail::exp_point_iv(x.lo).lo, detail::exp_point_iv(x.hi).hi);
}

IV_HD IV_INLINE Iv atan_iv(Iv x) noexcept {
    if (x.is_nan()) return Iv::nan();
    if (x.is_empty()) return Iv::empty();
    if (x.lo == x.hi) return detail::atan_point_iv(x.lo);
    return Iv(detail::atan_point_iv(x.lo).lo, detail::atan_point_iv(x.hi).hi);
}

// Certified atan2(y, x) following the IEEE-754 / C99 / CUDA signed-zero branch-cut contract:
//   - For exact bit-distinguishable point inputs (d2u(lo) == d2u(hi) for both y and x):
//       atan2(+0.0, -x) -> +PI_IV,  atan2(-0.0, -x) -> -PI_IV  (for x > 0 or x == -0.0),
//       atan2(+-0.0, +x) -> +-0.0   (for x > 0 or x == +0.0).
//   - For any non-point interval (or mixed-sign-zero interval such as hull(-0.0, +0.0))
//     touching the negative real axis (x.lo < 0.0 or signbit(x.lo)) while y spans zero,
//     returns the conservative branch-covering enclosure [-PI_UP, +PI_UP].
IV_HD IV_FUNC Iv atan2_iv(Iv y, Iv x) noexcept {
    if (x.is_nan() || y.is_nan()) return Iv::nan();
    if (x.is_empty() || y.is_empty()) return Iv::empty();

    // Exact bit-distinguishable point special cases on axes/origin (respects IEEE signbit).
    const bool y_pt_exact = (detail::d2u(y.lo) == detail::d2u(y.hi));
    const bool x_pt_exact = (detail::d2u(x.lo) == detail::d2u(x.hi));
    if (y_pt_exact && x_pt_exact) {
        if (y.lo == 0.0) {
            const bool y_neg = detail::signbit_d(y.lo);
            const bool x_neg = detail::signbit_d(x.lo);
            if (!x_neg) return y_neg ? Iv(-0.0, -0.0) : Iv(0.0, 0.0);
            return y_neg ? neg(PI_IV()) : PI_IV();
        }
        if (x.lo == 0.0) {
            return (y.lo > 0.0) ? HALF_PI_IV() : neg(HALF_PI_IV());
        }
    }

    // Case 1: Strictly right half-plane (x > 0): atan2(y, x) = atan(y / x).
    if (x.lo > 0.0) {
        if (y.lo >= 0.0) {
            return Iv(atan_iv(div(Iv(y.lo), Iv(x.hi))).lo,
                      atan_iv(div(Iv(y.hi), Iv(x.lo))).hi);
        }
        if (y.hi <= 0.0) {
            return Iv(atan_iv(div(Iv(y.lo), Iv(x.lo))).lo,
                      atan_iv(div(Iv(y.hi), Iv(x.hi))).hi);
        }
        // y straddles 0: most negative at (y.lo, x.lo), most positive at (y.hi, x.lo).
        return Iv(atan_iv(div(Iv(y.lo), Iv(x.lo))).lo,
                  atan_iv(div(Iv(y.hi), Iv(x.lo))).hi);
    }

    // Case 2: Strictly upper half-plane (y > 0, x.lo <= 0):
    //   atan2(y, x) = pi/2 - atan(x / y) in (0, pi).
    if (y.lo > 0.0) {
        double lo;
        if (x.hi >= 0.0) {
            // Minimum angle at largest positive x / y = x.hi / y.lo.
            const Iv q = div(Iv(x.hi), Iv(y.lo));
            lo = detail::sub_rd(constants::HALF_PI_DN, atan_iv(q).hi);
            if (lo < 0.0) lo = 0.0;
        } else {
            // Strictly Q2 (x.hi < 0): atan2(y, x) = pi - atan(y / (-x)).
            // Minimum angle at (x.hi, y.hi).
            const Iv q = div(Iv(y.hi), Iv(-x.hi));
            lo = detail::sub_rd(constants::PI_DN, atan_iv(q).hi);
        }

        double hi;
        if (x.lo == 0.0) {
            hi = constants::HALF_PI_UP;
        } else {
            // Maximum angle at (x.lo, y.lo) with x.lo < 0, y.lo > 0: pi - atan(y.lo / (-x.lo)).
            const Iv q = div(Iv(y.lo), Iv(-x.lo));
            hi = detail::sub_ru(constants::PI_UP, atan_iv(q).lo);
            if (hi > constants::PI_UP) hi = constants::PI_UP;
        }
        return Iv(lo, hi);
    }

    // Case 3: Strictly lower half-plane (y < 0, x.lo <= 0):
    //   atan2(y, x) = -pi/2 + atan(x / (-y)) in (-pi, 0).
    if (y.hi < 0.0) {
        double lo;
        if (x.lo == 0.0) {
            lo = -constants::HALF_PI_UP;
        } else {
            // Minimum (most negative) angle at (x.lo, y.hi): -pi + atan((-y.hi) / (-x.lo)).
            const Iv q = div(Iv(-y.hi), Iv(-x.lo));
            lo = detail::add_rd(-constants::PI_UP, atan_iv(q).lo);
            if (lo < -constants::PI_UP) lo = -constants::PI_UP;
        }

        double hi;
        if (x.hi >= 0.0) {
            // Maximum angle at (x.hi, y.hi): -pi/2 + atan(x.hi / (-y.hi)).
            const Iv q = div(Iv(x.hi), Iv(-y.hi));
            hi = detail::add_ru(-constants::HALF_PI_DN, atan_iv(q).hi);
            if (hi > 0.0) hi = 0.0;
        } else {
            // Strictly Q3 (x.hi < 0): max angle at (x.hi, y.lo): -pi + atan((-y.lo)/(-x.hi)).
            const Iv q = div(Iv(-y.lo), Iv(-x.hi));
            hi = detail::add_ru(-constants::PI_DN, atan_iv(q).hi);
        }
        return Iv(lo, hi);
    }

    // Case 4: Any non-point / mixed-zero interval touching the negative real axis
    // (x.lo < 0.0 or x.lo is -0.0) while y contains zero -> conservative branch cut [-pi, +pi].
    if (x.lo < 0.0 || detail::signbit_d(x.lo)) {
        return Iv(-constants::PI_UP, constants::PI_UP);
    }

    // Case 5: Strictly non-negative x (x.lo == +0.0, no -0.0) with 0 in y.
    if (y.lo == 0.0 && !detail::signbit_d(y.lo)) {
        if (y.hi == 0.0) return Iv(0.0, 0.0);
        return Iv(0.0, constants::HALF_PI_UP);
    }
    if (y.hi == 0.0 && detail::signbit_d(y.hi)) {
        return Iv(-constants::HALF_PI_UP, 0.0);
    }
    return Iv(-constants::HALF_PI_UP, constants::HALF_PI_UP);
}

IV_HD IV_INLINE Iv acos_iv(Iv x) noexcept {
    if (x.is_nan()) return Iv::nan();
    if (x.is_empty()) return Iv::empty();
    if (x.hi < -1.0 || x.lo > 1.0) return Iv::nan();
    const double a = (x.lo < -1.0) ? -1.0 : x.lo;
    const double b = (x.hi >  1.0) ?  1.0 : x.hi;
    if (a == b) return detail::acos_point_iv(a);
    // Strictly decreasing on [-1, 1].
    return Iv(detail::acos_point_iv(b).lo, detail::acos_point_iv(a).hi);
}

IV_HD IV_INLINE Iv asin_iv(Iv x) noexcept {
    if (x.is_nan()) return Iv::nan();
    if (x.is_empty()) return Iv::empty();
    if (x.hi < -1.0 || x.lo > 1.0) return Iv::nan();
    const double a = (x.lo < -1.0) ? -1.0 : x.lo;
    const double b = (x.hi >  1.0) ?  1.0 : x.hi;
    if (a == b) return detail::asin_point_iv(a);
    // Strictly increasing on [-1, 1].
    return Iv(detail::asin_point_iv(a).lo, detail::asin_point_iv(b).hi);
}

// Unit-radius disk lens area: |B_1(0) cap B_1(d e_1)| (monotonically non-increasing in d >= 0).
IV_HD IV_INLINE Iv unit_disk_lens_area_iv(Iv d) noexcept {
    if (d.is_nan()) return Iv::nan();
    if (d.is_empty()) return Iv::empty();
    if (d.hi < 0.0) return Iv::nan();
    const double a = (d.lo < 0.0) ? 0.0 : d.lo;
    const double b = d.hi;
    if (a == b) return detail::unit_disk_lens_area_point_iv(a);
    return Iv(detail::unit_disk_lens_area_point_iv(b).lo,
              detail::unit_disk_lens_area_point_iv(a).hi);
}

// Unit-diameter hard-disk lens area (r1 = r2 = 1/2): |B_{1/2}(0) cap B_{1/2}(d e_1)|.
IV_HD IV_INLINE Iv half_disk_lens_area_iv(Iv d) noexcept {
    if (d.is_nan()) return Iv::nan();
    if (d.is_empty()) return Iv::empty();
    if (d.hi < 0.0) return Iv::nan();
    const double a = (d.lo < 0.0) ? 0.0 : d.lo;
    const double b = d.hi;
    const Iv two_d(detail::mul_rd(2.0, a), detail::mul_ru(2.0, b));
    const Iv area = unit_disk_lens_area_iv(two_d);
    return Iv(detail::mul_rd(0.25, area.lo), detail::mul_ru(0.25, area.hi));
}

// Jung-radius disk lens area (a = 1/sqrt(3)): |B_a(0) cap B_a(d e_1)| = (1/3) * A_lens(sqrt(3)*d).
IV_HD IV_INLINE Iv jung_disk_lens_area_iv(Iv d) noexcept {
    if (d.is_nan()) return Iv::nan();
    if (d.is_empty()) return Iv::empty();
    if (d.hi < 0.0) return Iv::nan();
    const double a = (d.lo < 0.0) ? 0.0 : d.lo;
    const double b = d.hi;
    if (a == b) return detail::jung_disk_lens_area_point_iv(a);
    if (b <= 0.70) {
        const double s_hi = detail::mul_ru(constants::SQRT3_UP, b);
        const double s_lo = detail::mul_rd(constants::SQRT3_DN, a);
        return Iv(detail::mul_rd(constants::ONE_THIRD_DN,
                                 detail::unit_disk_lens_area_point_iv(s_hi).lo),
                  detail::mul_ru(constants::ONE_THIRD_UP,
                                 detail::unit_disk_lens_area_point_iv(s_lo).hi));
    }
    return Iv(detail::jung_disk_lens_area_point_iv(b).lo,
              detail::jung_disk_lens_area_point_iv(a).hi);
}

// Equal-radius disk lens area: |B_r(0) cap B_r(d e_1)| (non-increasing in d, non-decreasing in r).
IV_HD IV_INLINE Iv equal_disk_lens_area_iv(Iv d, Iv r) noexcept {
    if (d.is_nan() || r.is_nan()) return Iv::nan();
    if (d.is_empty() || r.is_empty()) return Iv::empty();
    if (d.hi < 0.0 || r.hi < 0.0) return Iv::nan();
    const double d_lo = (d.lo < 0.0) ? 0.0 : d.lo;
    const double r_lo = (r.lo < 0.0) ? 0.0 : r.lo;
    const double lo = detail::disk_lens_area_point_iv(d.hi, r_lo, r_lo).lo;
    const double hi = detail::disk_lens_area_point_iv(d_lo, r.hi, r.hi).hi;
    return Iv(lo, hi);
}

// General disk lens area: |B_{r1}(0) cap B_{r2}(d e_1)|.
// Exploits exact monotonicity: dA/dd <= 0, dA/dr1 >= 0, dA/dr2 >= 0 => ZERO wrapping!
IV_HD IV_INLINE Iv disk_lens_area_iv(Iv d, Iv r1, Iv r2) noexcept {
    if (d.is_nan() || r1.is_nan() || r2.is_nan()) return Iv::nan();
    if (d.is_empty() || r1.is_empty() || r2.is_empty()) return Iv::empty();
    if (d.hi < 0.0 || r1.hi < 0.0 || r2.hi < 0.0) return Iv::nan();
    const double d_lo  = (d.lo  < 0.0) ? 0.0 : d.lo;
    const double r1_lo = (r1.lo < 0.0) ? 0.0 : r1.lo;
    const double r2_lo = (r2.lo < 0.0) ? 0.0 : r2.lo;
    if (d_lo == d.hi && r1_lo == r1.hi && r2_lo == r2.hi) {
        return detail::disk_lens_area_point_iv(d_lo, r1_lo, r2_lo);
    }
    const double lo = detail::disk_lens_area_point_iv(d.hi, r1_lo, r2_lo).lo;
    const double hi = detail::disk_lens_area_point_iv(d_lo, r1.hi, r2.hi).hi;
    return Iv(lo, hi);
}

// ============================================================================
// 8. Exact Rational Half-Angle Rotation (Zero Transcendentals!)
// ============================================================================

struct IvSinCos {
    Iv c;
    Iv s;
};

struct IvVec2 {
    Iv x;
    Iv y;
};

namespace detail {

// Scalar rational cos: (1 - u^2) / (1 + u^2) for u >= 0 (strictly decreasing on [0, +inf)).
IV_HD IV_INLINE Iv half_angle_cos_point_nonneg(double u) noexcept {
    if (isnan_d(u)) return Iv::nan();
    if (u == 0.0) return Iv(1.0, 1.0);
    if (u == 1.0) return Iv(0.0, 0.0);
    if (isinf_d(u)) return Iv(-1.0, -1.0);
    if (u > 1e150) {
        // -1 < (1 - u^2)/(1 + u^2) = -1 + 2/(1 + u^2) < -1 + 2/u^2 < -1 + 2e-300.
        // Next double above -1.0 is -1.0 + 2^-53 > -1 + 2e-300.
        return Iv(-1.0, -prev_pos_double(1.0));
    }
    const Iv u_iv(u);
    const Iv num = mul(sub(Iv(1.0), u_iv), add(Iv(1.0), u_iv)); // exact (1-u) near 1!
    const Iv den = add(Iv(1.0), sqr(u_iv));
    return intersect(div(num, den), Iv(-1.0, 1.0));
}

// Scalar rational sin: (2*t) / (1 + t^2) (strictly increasing on [-1, 1]).
IV_HD IV_INLINE Iv half_angle_sin_point(double t) noexcept {
    if (isnan_d(t)) return Iv::nan();
    if (t == 0.0) return Iv(0.0, 0.0);
    if (t == 1.0) return Iv(1.0, 1.0);
    if (t == -1.0) return Iv(-1.0, -1.0);
    if (isinf_d(t)) return Iv(0.0, 0.0);
    const double at = abs_d(t);
    if (at > 1e150) {
        // |2t/(1+t^2)| = (2/|t|)/(1 + t^-2) in [prev(div_rd(2,|t|)), div_ru(2,|t|)].
        const double hi = div_ru(2.0, at);
        const double lo_raw = div_rd(2.0, at);
        const double lo = (lo_raw > 0.0) ? prev_pos_double(lo_raw) : 0.0;
        return (t > 0.0) ? Iv(lo, hi) : Iv(-hi, -lo);
    }
    const Iv t_iv(t);
    const Iv num = mul(Iv(2.0), t_iv);
    const Iv den = add(Iv(1.0), sqr(t_iv));
    return intersect(div(num, den), Iv(-1.0, 1.0));
}

} // namespace detail

// Exact rational half-angle (cos theta, sin theta) for t in [-1, 1] (or any real interval)
// and chart_sign in {+1, -1}:
//   cos(theta) = chart_sign * (1 - t^2) / (1 + t^2)
//   sin(theta) = chart_sign * (2 * t)   / (1 + t^2)
// Zero dependency overestimation via exact monotonicity!
IV_HD IV_INLINE IvSinCos half_angle_sincos(Iv t, int chart_sign = +1) noexcept {
    if (t.is_nan()) return IvSinCos{Iv::nan(), Iv::nan()};
    if (t.is_empty()) return IvSinCos{Iv::empty(), Iv::empty()};

    // cos(theta): even in t, strictly decreasing in u = |t| >= 0.
    const Iv u = abs_iv(t);
    Iv c = (u.lo == u.hi)
         ? detail::half_angle_cos_point_nonneg(u.lo)
         : Iv(detail::half_angle_cos_point_nonneg(u.hi).lo,
              detail::half_angle_cos_point_nonneg(u.lo).hi);

    // sin(theta): strictly increasing on [-1, 1], extrema at t = +/-1.
    Iv s;
    if (t.lo >= -1.0 && t.hi <= 1.0) {
        s = (t.lo == t.hi)
          ? detail::half_angle_sin_point(t.lo)
          : Iv(detail::half_angle_sin_point(t.lo).lo,
               detail::half_angle_sin_point(t.hi).hi);
    } else {
        const Iv s_lo = detail::half_angle_sin_point(t.lo);
        const Iv s_hi = detail::half_angle_sin_point(t.hi);
        s = hull(s_lo, s_hi);
        if (t.contains(1.0))  s.hi = 1.0;
        if (t.contains(-1.0)) s.lo = -1.0;
    }

    if (chart_sign < 0) {
        c = neg(c);
        s = neg(s);
    }
    return IvSinCos{c, s};
}

// Direct rigid rotation of (x, y) by interval (c, s).
IV_HD IV_INLINE IvVec2 rotate_point_iv(Iv x, Iv y, Iv c, Iv s) noexcept {
    return IvVec2{sub(mul(c, x), mul(s, y)),
                  add(mul(s, x), mul(c, y))};
}

// Exact derivative of rotated point R(t)*(x, y) w.r.t. half-angle parameter t:
//   d/dt [R(t) * (x, y)] = (2 / (1 + t^2)) * (-r_y, +r_x).
IV_HD IV_INLINE IvVec2 rotate_point_half_angle_deriv_t(Iv x, Iv y, Iv t, int chart_sign = +1) noexcept {
    const IvSinCos cs = half_angle_sincos(t, chart_sign);
    const IvVec2 r = rotate_point_iv(x, y, cs.c, cs.s);
    // dtheta/dt = 2 / (1 + t^2), strictly decreasing in |t|.
    const Iv u2 = sqr(t);
    const Iv dtheta_dt = div(Iv(2.0), add(Iv(1.0), u2));
    return IvVec2{mul(dtheta_dt, neg(r.y)),
                  mul(dtheta_dt, r.x)};
}

// Exact centered-form rigid rotation of (x, y) by half-angle t (intersected with
// direct natural interval extension): eliminates O(w) correlation wrapping!
IV_HD IV_INLINE IvVec2 rotate_point_half_angle_iv(Iv x, Iv y, Iv t, int chart_sign = +1) noexcept {
    const IvSinCos cs = half_angle_sincos(t, chart_sign);
    const IvVec2 direct = rotate_point_iv(x, y, cs.c, cs.s);
    if (!x.is_finite() || !y.is_finite() || !t.is_finite()) return direct;
    if (x.lo == x.hi && y.lo == y.hi && t.lo == t.hi) return direct;

    // Midpoint evaluation.
    const double xm = x.mid();
    const double ym = y.mid();
    const double tm = t.mid();
    const IvSinCos csm = half_angle_sincos(Iv(tm), chart_sign);
    const IvVec2 r0 = rotate_point_iv(Iv(xm), Iv(ym), csm.c, csm.s);

    // Mean-value derivative bounds over the box (x, y, t):
    //   dr_x = c * dx - s * dy + (2/(1+t^2)) * (-r_y) * dt
    //   dr_y = s * dx + c * dy + (2/(1+t^2)) * (+r_x) * dt
    const Iv dtheta_dt = div(Iv(2.0), add(Iv(1.0), sqr(t)));
    const Iv drx_dt = mul(dtheta_dt, neg(direct.y));
    const Iv dry_dt = mul(dtheta_dt, direct.x);

    const Iv dx = sub(x, Iv(xm));
    const Iv dy = sub(y, Iv(ym));
    const Iv dt = sub(t, Iv(tm));

    const Iv rx_cf = add(r0.x, add(sub(mul(cs.c, dx), mul(cs.s, dy)), mul(drx_dt, dt)));
    const Iv ry_cf = add(r0.y, add(add(mul(cs.s, dx), mul(cs.c, dy)), mul(dry_dt, dt)));

    return IvVec2{intersect(direct.x, rx_cf), intersect(direct.y, ry_cf)};
}

// ============================================================================
// 9. 1st-Order Automatic Differentiation / Centered-Form Engine: IvGrad<D>
// ============================================================================

template <int D>
struct IvBox {
    Iv x[D];
};

template <int D>
struct IvGrad {
    Iv val;
    Iv d[D];
    // Soundness flag: true ONLY when every subexpression along the AD tape stayed
    // strictly inside its total differentiable domain (no domain clamping/intersection,
    // no division by zero, and no non-smooth kink/boundary such as d=0, d=|r1-r2|,
    // d=r1+r2, sqrt(0), or acos(+-1)). Centered-form tightening and coordinate-face
    // monotonicity reduction are ONLY applied when domain_total == true!
    bool domain_total = true;

    IV_HD IV_INLINE IvGrad() noexcept : val(0.0), domain_total(true) {
        for (int i = 0; i < D; ++i) d[i] = Iv(0.0);
    }

    IV_HD IV_INLINE static IvGrad constant(Iv c) noexcept {
        IvGrad r;
        r.val = c;
        r.domain_total = !c.is_nan() && !c.is_empty();
        for (int i = 0; i < D; ++i) r.d[i] = Iv(0.0);
        return r;
    }

    IV_HD IV_INLINE static IvGrad constant(double c) noexcept {
        return constant(Iv(c));
    }

    IV_HD IV_INLINE static IvGrad variable(int idx, Iv box_i) noexcept {
        IvGrad r;
        r.val = box_i;
        r.domain_total = !box_i.is_nan() && !box_i.is_empty();
        for (int i = 0; i < D; ++i) r.d[i] = (i == idx) ? Iv(1.0) : Iv(0.0);
        return r;
    }
};

using IvDual = IvGrad<1>;

// --- Arithmetic on IvGrad<D> ---

template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = neg(a.val);
    r.domain_total = a.domain_total && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) r.d[i] = neg(a.d[i]);
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> operator+(const IvGrad<D>& a, const IvGrad<D>& b) noexcept {
    IvGrad<D> r;
    r.val = add(a.val, b.val);
    r.domain_total = a.domain_total && b.domain_total && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) r.d[i] = add(a.d[i], b.d[i]);
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(const IvGrad<D>& a, const IvGrad<D>& b) noexcept {
    IvGrad<D> r;
    r.val = sub(a.val, b.val);
    r.domain_total = a.domain_total && b.domain_total && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) r.d[i] = sub(a.d[i], b.d[i]);
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> operator*(const IvGrad<D>& a, const IvGrad<D>& b) noexcept {
    IvGrad<D> r;
    r.val = mul(a.val, b.val);
    r.domain_total = a.domain_total && b.domain_total && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) {
        const Iv t1 = a.d[i].is_zero() && !b.val.is_nan() ? Iv(0.0) : mul(a.d[i], b.val);
        const Iv t2 = b.d[i].is_zero() && !a.val.is_nan() ? Iv(0.0) : mul(a.val, b.d[i]);
        r.d[i] = add(t1, t2);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> operator/(const IvGrad<D>& a, const IvGrad<D>& b) noexcept {
    IvGrad<D> r;
    r.val = div(a.val, b.val);
    if (a.val.is_nan() || b.val.is_nan() || a.val.is_empty() || b.val.is_empty()) {
        r.domain_total = false;
        const Iv fill = (a.val.is_nan() || b.val.is_nan()) ? Iv::nan() : Iv::empty();
        r.val = fill;
        for (int i = 0; i < D; ++i) r.d[i] = fill;
        return r;
    }
    if (b.val.contains_zero()) {
        r.domain_total = false;
        for (int i = 0; i < D; ++i) {
            r.d[i] = (a.d[i].is_zero() && b.d[i].is_zero()) ? Iv(0.0) : Iv::entire();
        }
        return r;
    }
    r.domain_total = a.domain_total && b.domain_total && !r.val.is_nan() && !r.val.is_empty();
    const Iv inv_b2 = div(Iv(1.0), sqr(b.val));
    for (int i = 0; i < D; ++i) {
        if (a.d[i].is_zero() && b.d[i].is_zero()) {
            r.d[i] = Iv(0.0);
        } else {
            const Iv num = sub(mul(a.d[i], b.val), mul(a.val, b.d[i]));
            r.d[i] = mul(num, inv_b2);
        }
    }
    return r;
}

// Scalar / Iv mixed operators with IvGrad<D>.
template <int D>
IV_HD IV_INLINE IvGrad<D> operator+(const IvGrad<D>& a, Iv c) noexcept {
    IvGrad<D> r = a;
    r.val = add(a.val, c);
    r.domain_total = a.domain_total && !c.is_nan() && !c.is_empty() &&
                     !r.val.is_nan() && !r.val.is_empty();
    return r;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator+(Iv c, const IvGrad<D>& a) noexcept { return a + c; }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator+(const IvGrad<D>& a, double c) noexcept { return a + Iv(c); }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator+(double c, const IvGrad<D>& a) noexcept { return a + Iv(c); }

template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(const IvGrad<D>& a, Iv c) noexcept {
    IvGrad<D> r = a;
    r.val = sub(a.val, c);
    r.domain_total = a.domain_total && !c.is_nan() && !c.is_empty() &&
                     !r.val.is_nan() && !r.val.is_empty();
    return r;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(Iv c, const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = sub(c, a.val);
    r.domain_total = a.domain_total && !c.is_nan() && !c.is_empty() &&
                     !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) r.d[i] = neg(a.d[i]);
    return r;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(const IvGrad<D>& a, double c) noexcept { return a - Iv(c); }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator-(double c, const IvGrad<D>& a) noexcept { return Iv(c) - a; }

template <int D>
IV_HD IV_INLINE IvGrad<D> operator*(const IvGrad<D>& a, Iv c) noexcept {
    IvGrad<D> r;
    r.val = mul(a.val, c);
    r.domain_total = a.domain_total && !c.is_nan() && !c.is_empty() &&
                     !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) {
        r.d[i] = (a.d[i].is_zero() && !c.is_nan()) ? Iv(0.0) : mul(a.d[i], c);
    }
    return r;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator*(Iv c, const IvGrad<D>& a) noexcept { return a * c; }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator*(const IvGrad<D>& a, double c) noexcept { return a * Iv(c); }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator*(double c, const IvGrad<D>& a) noexcept { return a * Iv(c); }

template <int D>
IV_HD IV_INLINE IvGrad<D> operator/(const IvGrad<D>& a, Iv c) noexcept {
    IvGrad<D> r;
    r.val = div(a.val, c);
    const bool c_valid = !c.is_nan() && !c.is_empty() && !c.contains_zero();
    r.domain_total = a.domain_total && c_valid && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) {
        r.d[i] = (a.d[i].is_zero() && c_valid) ? Iv(0.0) : div(a.d[i], c);
    }
    return r;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator/(const IvGrad<D>& a, double c) noexcept { return a / Iv(c); }
template <int D>
IV_HD IV_INLINE IvGrad<D> operator/(Iv c, const IvGrad<D>& a) noexcept {
    return IvGrad<D>::constant(c) / a;
}
template <int D>
IV_HD IV_INLINE IvGrad<D> operator/(double c, const IvGrad<D>& a) noexcept {
    return IvGrad<D>::constant(c) / a;
}

// --- Elementary & Geometry Functions on IvGrad<D> ---

template <int D>
IV_HD IV_INLINE IvGrad<D> sqr(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = sqr(a.val);
    r.domain_total = a.domain_total && !r.val.is_nan() && !r.val.is_empty();
    const Iv two_a = mul(Iv(2.0), a.val);
    for (int i = 0; i < D; ++i) {
        r.d[i] = (a.d[i].is_zero() && !a.val.is_nan()) ? Iv(0.0) : mul(two_a, a.d[i]);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> sqrt_iv(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = sqrt_iv(a.val);
    if (r.val.is_nan() || r.val.is_empty()) {
        r.domain_total = false;
        for (int i = 0; i < D; ++i) r.d[i] = r.val;
        return r;
    }
    // Domain is [0, +inf), C^1 strictly on (0, +inf).
    r.domain_total = a.domain_total && (a.val.lo > 0.0);
    Iv df;
    if (r.val.lo > 0.0) {
        df = Iv(detail::div_rd(0.5, r.val.hi), detail::div_ru(0.5, r.val.lo));
    } else if (r.val.hi > 0.0) {
        df = Iv(detail::div_rd(0.5, r.val.hi), detail::pos_inf_d());
    } else {
        df = Iv(0.0, detail::pos_inf_d());
    }
    for (int i = 0; i < D; ++i) {
        r.d[i] = a.d[i].is_zero() ? Iv(0.0) : mul(df, a.d[i]);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> exp_iv(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = exp_iv(a.val);
    r.domain_total = a.domain_total && !r.val.is_nan() && !r.val.is_empty();
    for (int i = 0; i < D; ++i) {
        r.d[i] = (a.d[i].is_zero() && !r.val.is_nan()) ? Iv(0.0) : mul(r.val, a.d[i]);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> atan_iv(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = atan_iv(a.val);
    r.domain_total = a.domain_total && !r.val.is_nan() && !r.val.is_empty();
    const Iv df = div(Iv(1.0), add(Iv(1.0), sqr(a.val)));
    for (int i = 0; i < D; ++i) {
        r.d[i] = (a.d[i].is_zero() && !r.val.is_nan()) ? Iv(0.0) : mul(df, a.d[i]);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> acos_iv(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = acos_iv(a.val);
    if (r.val.is_nan() || r.val.is_empty()) {
        r.domain_total = false;
        for (int i = 0; i < D; ++i) r.d[i] = r.val;
        return r;
    }
    // Domain is [-1, 1], C^1 strictly on (-1, 1).
    r.domain_total = a.domain_total && (a.val.lo > -1.0) && (a.val.hi < 1.0);
    const Iv u(detail::max_nan(-1.0, a.val.lo), detail::min_nan(1.0, a.val.hi));
    const Iv one_m_u2 = intersect(sub(Iv(1.0), sqr(u)),
                                  mul(sub(Iv(1.0), u), add(Iv(1.0), u)));
    const Iv s = sqrt_iv(one_m_u2);
    Iv df;
    if (s.lo > 0.0) {
        df = Iv(detail::div_rd(-1.0, s.lo), detail::div_ru(-1.0, s.hi));
    } else if (s.hi > 0.0) {
        df = Iv(detail::neg_inf_d(), detail::div_ru(-1.0, s.hi));
    } else {
        df = Iv(detail::neg_inf_d(), 0.0);
    }
    for (int i = 0; i < D; ++i) {
        r.d[i] = a.d[i].is_zero() ? Iv(0.0) : mul(df, a.d[i]);
    }
    return r;
}

template <int D>
IV_HD IV_INLINE IvGrad<D> asin_iv(const IvGrad<D>& a) noexcept {
    IvGrad<D> r;
    r.val = asin_iv(a.val);
    if (r.val.is_nan() || r.val.is_empty()) {
        r.domain_total = false;
        for (int i = 0; i < D; ++i) r.d[i] = r.val;
        return r;
    }
    r.domain_total = a.domain_total && (a.val.lo > -1.0) && (a.val.hi < 1.0);
    const Iv u(detail::max_nan(-1.0, a.val.lo), detail::min_nan(1.0, a.val.hi));
    const Iv one_m_u2 = intersect(sub(Iv(1.0), sqr(u)),
                                  mul(sub(Iv(1.0), u), add(Iv(1.0), u)));
    const Iv s = sqrt_iv(one_m_u2);
    Iv df;
    if (s.lo > 0.0) {
        df = Iv(detail::div_rd(1.0, s.hi), detail::div_ru(1.0, s.lo));
    } else if (s.hi > 0.0) {
        df = Iv(detail::div_rd(1.0, s.hi), detail::pos_inf_d());
    } else {
        df = Iv(0.0, detail::pos_inf_d());
    }
    for (int i = 0; i < D; ++i) {
        r.d[i] = a.d[i].is_zero() ? Iv(0.0) : mul(df, a.d[i]);
    }
    return r;
}

// Unit-disk lens area on IvGrad<D>:
//   A'(d) = -sqrt(4 - d^2) for 0 <= d <= 2, 0 for d >= 2.
//   Domain is d >= 0; smooth interior requires d > 0 and not straddling contact d = 2.
template <int D>
IV_HD IV_INLINE IvGrad<D> unit_disk_lens_area_iv(const IvGrad<D>& d) noexcept {
    IvGrad<D> r;
    r.val = unit_disk_lens_area_iv(d.val);
    if (r.val.is_nan() || r.val.is_empty()) {
        r.domain_total = false;
        for (int i = 0; i < D; ++i) r.d[i] = r.val;
        return r;
    }
    // Partial/clamped domain (d.lo < 0), concentric kink (d.lo == 0), or grazing contact (2 in d)
    // sets domain_total = false so centered form / monotonicity reduction stay sound!
    r.domain_total = d.domain_total && (d.val.lo > 0.0) && !d.val.contains(2.0);
    const double d_lo = (d.val.lo < 0.0) ? 0.0 : d.val.lo;
    const double d_hi = d.val.hi;
    // -sqrt((2 - d)*(2 + d)) is strictly increasing on [0, 2].
    double df_lo = 0.0;
    if (d_lo < 2.0) {
        const double arg_up = detail::mul_ru(detail::sub_ru(2.0, d_lo),
                                             detail::add_ru(2.0, d_lo));
        df_lo = -detail::sqrt_ru(arg_up);
    }
    double df_hi = 0.0;
    if (d_hi < 2.0) {
        const double arg_dn = detail::mul_rd(detail::sub_rd(2.0, d_hi),
                                             detail::add_rd(2.0, d_hi));
        df_hi = (arg_dn <= 0.0) ? 0.0 : -detail::sqrt_rd(arg_dn);
    }
    const Iv df(df_lo, df_hi);
    for (int i = 0; i < D; ++i) {
        r.d[i] = d.d[i].is_zero() ? Iv(0.0) : mul(df, d.d[i]);
    }
    return r;
}

// Half-disk lens area (r1 = r2 = 1/2) on IvGrad<D>:
//   A_{1/2}(d) = (1/4) * A_lens(2*d),  A'_{1/2}(d) = (1/2) * A'_lens(2*d).
template <int D>
IV_HD IV_INLINE IvGrad<D> half_disk_lens_area_iv(const IvGrad<D>& d) noexcept {
    return unit_disk_lens_area_iv(d * 2.0) * 0.25;
}

// Jung-radius disk lens area (a = 1/sqrt(3)) on IvGrad<D>:
//   ell(d) = (1/3) * A_lens(sqrt(3)*d).
template <int D>
IV_HD IV_INLINE IvGrad<D> jung_disk_lens_area_iv(const IvGrad<D>& d) noexcept {
    return unit_disk_lens_area_iv(d * SQRT3_IV()) * ONE_THIRD_IV();
}

// General disk lens area |B_{r1}(0) cap B_{r2}(d e_1)| on IvGrad<D>.
// Exact partial derivatives (and Clarke subdifferential at kinks):
//   dA/dd  = -2h = -sqrt(a*b*c*p) / d  (bounded in [-2*min(r1,r2), 0]; at concentric equal
//            radii r1 = r2, d = 0, covers the exact one-sided slope [-2*r, 0]!)
//   dA/dr1 =  2 * r1 * alpha1,  tan^2(alpha1/2) = (a*c)/(b*p)
//   dA/dr2 =  2 * r2 * alpha2,  tan^2(alpha2/2) = (a*b)/(c*p)
template <int D>
IV_HD IV_FUNC IvGrad<D> disk_lens_area_iv(const IvGrad<D>& d,
                                            const IvGrad<D>& r1,
                                            const IvGrad<D>& r2) noexcept {
    IvGrad<D> out;
    out.val = disk_lens_area_iv(d.val, r1.val, r2.val);
    if (out.val.is_nan() || out.val.is_empty()) {
        out.domain_total = false;
        for (int i = 0; i < D; ++i) out.d[i] = out.val;
        return out;
    }

    const Iv dv(detail::max_nan(0.0, d.val.lo), d.val.hi);
    const Iv r1v(detail::max_nan(0.0, r1.val.lo), r1.val.hi);
    const Iv r2v(detail::max_nan(0.0, r2.val.lo), r2.val.hi);

    // Smooth interior prerequisite: all inputs strictly positive and previously domain-total.
    const bool base_smooth = d.domain_total && r1.domain_total && r2.domain_total &&
                             (d.val.lo > 0.0) && (r1.val.lo > 0.0) && (r2.val.lo > 0.0);

    Iv dA_dd(0.0), dA_dr1(0.0), dA_dr2(0.0);

    const double sum_r_hi   = detail::add_ru(r1v.hi, r2v.hi);
    const double r2_m_r1_lo = detail::sub_rd(r2v.lo, r1v.hi);
    const double r1_m_r2_lo = detail::sub_rd(r1v.lo, r2v.hi);

    if (dv.lo >= sum_r_hi) {
        // Disjoint (or external tangency if dv.lo == sum_r_hi).
        out.domain_total = base_smooth && (dv.lo > sum_r_hi);
    } else if (r2_m_r1_lo > 0.0 && dv.hi <= r2_m_r1_lo) {
        // Strictly r1 < r2 and disk 1 inside disk 2: A = pi * r1^2.
        // Note: guard r2_m_r1_lo > 0.0 ensures concentric equal radii (d=0, r1=r2)
        // NEVER enters this branch!
        dA_dr1 = mul(TWO_PI_IV(), r1v);
        out.domain_total = base_smooth && (dv.hi < r2_m_r1_lo);
    } else if (r1_m_r2_lo > 0.0 && dv.hi <= r1_m_r2_lo) {
        // Strictly r2 < r1 and disk 2 inside disk 1: A = pi * r2^2.
        dA_dr2 = mul(TWO_PI_IV(), r2v);
        out.domain_total = base_smooth && (dv.hi < r1_m_r2_lo);
    } else {
        // Overlap, regime-straddling, or concentric equal-radius (d.lo == 0, r1 overlaps r2).
        const Iv a_raw = sub(add(r1v, r2v), dv);
        const Iv b_raw = sub(add(dv, r1v), r2v);
        const Iv c_raw = sub(add(dv, r2v), r1v);
        const Iv p_pos = add(dv, add(r1v, r2v));

        const bool strictly_overlap = (a_raw.lo > 0.0) && (b_raw.lo > 0.0) && (c_raw.lo > 0.0);
        out.domain_total = base_smooth && strictly_overlap;

        const Iv a_pos(detail::max_nan(0.0, a_raw.lo), detail::max_nan(0.0, a_raw.hi));
        const Iv b_pos(detail::max_nan(0.0, b_raw.lo), detail::max_nan(0.0, b_raw.hi));
        const Iv c_pos(detail::max_nan(0.0, c_raw.lo), detail::max_nan(0.0, c_raw.hi));

        // dA/dd = -2h in [-2*min(r1.hi, r2.hi), 0].
        // At concentric equal radii (dv.lo == 0, r1 overlaps r2), two_h = [0, 2*r_max],
        // so dA_dd = [-2*r_max, 0], covering the exact right-derivative -2*r!
        const double max_2h = detail::mul_ru(2.0, detail::min_nan(r1v.hi, r2v.hi));
        Iv two_h(0.0, max_2h);
        if (dv.lo > 0.0) {
            const Iv prod = mul(mul(a_pos, b_pos), mul(c_pos, p_pos));
            const Iv raw_2h = div(sqrt_iv(prod), dv);
            two_h = intersect(raw_2h, two_h);
        }
        dA_dd = neg(two_h);

        // dA/dr1 = 2 * r1 * alpha1,  dA/dr2 = 2 * r2 * alpha2.
        const Iv alpha1 = detail::alpha_from_ratio_iv(mul(a_pos, c_pos), mul(b_pos, p_pos));
        const Iv alpha2 = detail::alpha_from_ratio_iv(mul(a_pos, b_pos), mul(c_pos, p_pos));
        dA_dr1 = mul(mul(Iv(2.0), r1v), alpha1);
        dA_dr2 = mul(mul(Iv(2.0), r2v), alpha2);
    }

    for (int i = 0; i < D; ++i) {
        Iv acc(0.0);
        if (!d.d[i].is_zero())  acc = add(acc, mul(dA_dd, d.d[i]));
        if (!r1.d[i].is_zero()) acc = add(acc, mul(dA_dr1, r1.d[i]));
        if (!r2.d[i].is_zero()) acc = add(acc, mul(dA_dr2, r2.d[i]));
        out.d[i] = acc;
    }
    return out;
}

// Exact rational half-angle (cos, sin) on IvGrad<D> (aliasing-safe even if out_c/out_s aliases t):
//   val uses exact monotonic half_angle_sincos (zero wrapping),
//   dc/dt = -s * (2 / (1 + t^2)),  ds/dt = +c * (2 / (1 + t^2)).
template <int D>
IV_HD IV_INLINE void half_angle_sincos_grad(const IvGrad<D>& t,
                                            int chart_sign,
                                            IvGrad<D>& out_c,
                                            IvGrad<D>& out_s) noexcept {
    IvGrad<D> res_c, res_s;
    const IvSinCos cs = half_angle_sincos(t.val, chart_sign);
    res_c.val = cs.c;
    res_s.val = cs.s;
    const bool tot = t.domain_total && !t.val.is_nan() && !t.val.is_empty();
    res_c.domain_total = tot;
    res_s.domain_total = tot;
    const Iv dtheta_dt = div(Iv(2.0), add(Iv(1.0), sqr(t.val)));
    const Iv dc_dt = mul(neg(cs.s), dtheta_dt);
    const Iv ds_dt = mul(cs.c, dtheta_dt);
    for (int i = 0; i < D; ++i) {
        if (t.d[i].is_zero() && !t.val.is_nan() && !t.val.is_empty()) {
            res_c.d[i] = Iv(0.0);
            res_s.d[i] = Iv(0.0);
        } else {
            res_c.d[i] = mul(dc_dt, t.d[i]);
            res_s.d[i] = mul(ds_dt, t.d[i]);
        }
    }
    out_c = res_c;
    out_s = res_s;
}

// Aliasing-safe rigid rotation on IvGrad<D> (safe even if out_rx/out_ry aliases x, y, or t).
template <int D>
IV_HD IV_INLINE void rotate_point_half_angle_grad(const IvGrad<D>& x,
                                                  const IvGrad<D>& y,
                                                  const IvGrad<D>& t,
                                                  int chart_sign,
                                                  IvGrad<D>& out_rx,
                                                  IvGrad<D>& out_ry) noexcept {
    IvGrad<D> c, s;
    half_angle_sincos_grad(t, chart_sign, c, s);
    IvGrad<D> rx = c * x - s * y;
    IvGrad<D> ry = s * x + c * y;
    // Also tighten val via centered-form half-angle rotation (read inputs BEFORE writing outputs!).
    const IvVec2 tight = rotate_point_half_angle_iv(x.val, y.val, t.val, chart_sign);
    rx.val = intersect(rx.val, tight.x);
    ry.val = intersect(ry.val, tight.y);
    out_rx = rx;
    out_ry = ry;
}

// --- Centered-Form & Monotonicity Reduction Utilities ---

// Mean-Value Centered Form enclosure:
//   f(x) in (f(mid) + sum_{i=0}^{D-1} df/dx_i(box) * (box_i - mid_i)) cap f_box.val.
// Soundness guard: ONLY tightens when f_box.domain_total == true (total differentiable
// domain on the entire box); otherwise conservatively returns f_box.val!
template <int D>
IV_HD IV_INLINE Iv centered_form_enclosure(Iv f_mid,
                                           const IvGrad<D>& f_box,
                                           const IvBox<D>& box,
                                           const double mid[D]) noexcept {
    if (f_box.val.is_nan()) return Iv::nan();
    if (f_box.val.is_empty()) return Iv::empty();
    if (!f_box.domain_total || f_mid.is_nan() || f_mid.is_empty()) {
        return f_box.val;
    }
    Iv acc = f_mid;
    for (int i = 0; i < D; ++i) {
        if (!box.x[i].is_finite() || !box.x[i].contains(mid[i]) ||
            f_box.d[i].is_nan() || f_box.d[i].is_empty()) {
            return f_box.val;
        }
        const Iv delta = sub(box.x[i], Iv(mid[i]));
        if (!delta.is_zero()) {
            acc = add(acc, mul(f_box.d[i], delta));
        }
    }
    return intersect(f_box.val, acc);
}

// Monotonicity sign of a standalone derivative enclosure (0 if NaN, empty, or straddles 0).
IV_HD IV_INLINE int monotonicity_sign(Iv deriv) noexcept {
    if (deriv.is_nan() || deriv.is_empty()) return 0;
    if (deriv.lo >= 0.0) return +1;
    if (deriv.hi <= 0.0) return -1;
    return 0;
}

// Monotonicity sign of coordinate `coord` on `f_box`:
//   +1 if df/dx_coord >= 0 everywhere on box AND f_box.domain_total == true,
//   -1 if df/dx_coord <= 0 everywhere on box AND f_box.domain_total == true,
//    0 otherwise (including partial/clamped domains, empty, or NaN).
template <int D>
IV_HD IV_INLINE int monotonicity_sign(const IvGrad<D>& f_box, int coord) noexcept {
    if (!f_box.domain_total || f_box.val.is_nan() || f_box.val.is_empty()) return 0;
    return monotonicity_sign(f_box.d[coord]);
}

// Shrink any monotone coordinate to the boundary face achieving the global minimum on `box`.
// Refuses reduction (returns `box` unchanged) whenever `!f_box.domain_total` or empty/NaN.
template <int D>
IV_HD IV_INLINE IvBox<D> monotonicity_reduce_min_box(const IvGrad<D>& f_box,
                                                     const IvBox<D>& box) noexcept {
    IvBox<D> out = box;
    if (!f_box.domain_total || f_box.val.is_nan() || f_box.val.is_empty()) return out;
    for (int i = 0; i < D; ++i) {
        const int sgn = monotonicity_sign(f_box, i);
        if (sgn > 0) out.x[i] = Iv(box.x[i].lo);
        else if (sgn < 0) out.x[i] = Iv(box.x[i].hi);
    }
    return out;
}

// Shrink any monotone coordinate to the boundary face achieving the global maximum on `box`.
// Refuses reduction (returns `box` unchanged) whenever `!f_box.domain_total` or empty/NaN.
template <int D>
IV_HD IV_INLINE IvBox<D> monotonicity_reduce_max_box(const IvGrad<D>& f_box,
                                                     const IvBox<D>& box) noexcept {
    IvBox<D> out = box;
    if (!f_box.domain_total || f_box.val.is_nan() || f_box.val.is_empty()) return out;
    for (int i = 0; i < D; ++i) {
        const int sgn = monotonicity_sign(f_box, i);
        if (sgn > 0) out.x[i] = Iv(box.x[i].hi);
        else if (sgn < 0) out.x[i] = Iv(box.x[i].lo);
    }
    return out;
}

// Convenience wrapper: evaluates a generic callable `f(const T x[D])` on both
// the full box (`IvGrad<D>`) and midpoint (`Iv`), returning the mean-value
// centered-form enclosure when `f_box.domain_total` holds (or `f_box.val` safely otherwise).
template <int D, typename Func>
IV_HD IV_INLINE Iv centered_form_eval(Func&& f,
                                      const IvBox<D>& box,
                                      IvGrad<D>* out_grad = nullptr) noexcept {
    IvGrad<D> vars[D];
    Iv mid_vars[D];
    double mid[D];
    for (int i = 0; i < D; ++i) {
        vars[i] = IvGrad<D>::variable(i, box.x[i]);
        mid[i] = box.x[i].mid();
        mid_vars[i] = Iv(mid[i]);
    }
    const IvGrad<D> f_box = f(vars);
    if (out_grad != nullptr) *out_grad = f_box;
    if (!f_box.domain_total || f_box.val.is_nan() || f_box.val.is_empty()) {
        return f_box.val;
    }
    const Iv f_mid = f(mid_vars);
    return centered_form_enclosure(f_mid, f_box, box, mid);
}

} // namespace rsa_iv
