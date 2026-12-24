// ============================================================================
// Layer 0 Host Verification Harness, Batch Evaluator & CPU Benchmark
//
// Compile:
//   g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -Wall -Wextra -Werror -I../include test_iv_math_host.cpp -o test_iv_math_host
//
// Also supports mock CUDA device-path compile & verification:
//   g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -Wall -Wextra -Werror -DIV_TEST_MOCK_CUDA_ARCH -I../include test_iv_math_host.cpp -o test_iv_math_cuda_mock
// ============================================================================

#if defined(IV_TEST_MOCK_CUDA_ARCH)
// Mock CUDA sm_70 directed-rounding intrinsics using exact hardware fesetround
// so the entire #if defined(__CUDA_ARCH__) code path can be compile-checked
// and numerically verified against 60-digit flint.arb on CPU!
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>

#define __CUDACC__ 1
#define __CUDA_ARCH__ 700
#define __host__
#define __device__
#define __forceinline__ __attribute__((always_inline)) inline
#define __noinline__ __attribute__((noinline))

namespace mock_cuda {
inline double barrier_m(double x) noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("" : "+x"(x));
#else
    volatile double v = x; x = v;
#endif
    return x;
}
template <int Mode, typename Fn>
inline double with_mode(Fn fn) noexcept {
    asm volatile("" ::: "memory");
    const int prev = std::fegetround();
    std::fesetround(Mode);
    asm volatile("" ::: "memory");
    double r = barrier_m(fn());
    asm volatile("" ::: "memory");
    std::fesetround(prev);
    asm volatile("" ::: "memory");
    return r;
}
} // namespace mock_cuda

inline long long __double_as_longlong(double x) noexcept {
    long long r; std::memcpy(&r, &x, sizeof(r)); return r;
}
inline double __longlong_as_double(long long x) noexcept {
    double r; std::memcpy(&r, &x, sizeof(r)); return r;
}
inline double __dadd_rd(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return mock_cuda::barrier_m(a) + mock_cuda::barrier_m(b); });
}
inline double __dadd_ru(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return mock_cuda::barrier_m(a) + mock_cuda::barrier_m(b); });
}
inline double __dsub_rd(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return mock_cuda::barrier_m(a) - mock_cuda::barrier_m(b); });
}
inline double __dsub_ru(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return mock_cuda::barrier_m(a) - mock_cuda::barrier_m(b); });
}
inline double __dmul_rd(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return mock_cuda::barrier_m(a) * mock_cuda::barrier_m(b); });
}
inline double __dmul_ru(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return mock_cuda::barrier_m(a) * mock_cuda::barrier_m(b); });
}
inline double __ddiv_rd(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return mock_cuda::barrier_m(a) / mock_cuda::barrier_m(b); });
}
inline double __ddiv_ru(double a, double b) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return mock_cuda::barrier_m(a) / mock_cuda::barrier_m(b); });
}
inline double __dsqrt_rd(double a) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return std::sqrt(mock_cuda::barrier_m(a)); });
}
inline double __dsqrt_ru(double a) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return std::sqrt(mock_cuda::barrier_m(a)); });
}
inline double __fma_rd(double a, double b, double c) noexcept {
    return mock_cuda::with_mode<FE_DOWNWARD>([&]{ return ::fma(mock_cuda::barrier_m(a), mock_cuda::barrier_m(b), mock_cuda::barrier_m(c)); });
}
inline double __fma_ru(double a, double b, double c) noexcept {
    return mock_cuda::with_mode<FE_UPWARD>([&]{ return ::fma(mock_cuda::barrier_m(a), mock_cuda::barrier_m(b), mock_cuda::barrier_m(c)); });
}
#endif // IV_TEST_MOCK_CUDA_ARCH

#include "iv_math.cuh"
#if defined(IV_TEST_MOCK_CUDA_ARCH)
#undef __noinline__
#endif

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace rsa_iv;

namespace {

static uint64_t f64_bits(double x) noexcept {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static bool bit_eq(double a, double b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f64_bits(a) == f64_bits(b);
}

static double ref_op_mode(int mode, double a, double b, double c, int op) noexcept {
    asm volatile("" ::: "memory");
    const int prev = std::fegetround();
    std::fesetround(mode);
    asm volatile("" ::: "memory");
    volatile double va = a, vb = b, vc = c;
    double r = 0.0;
    switch (op) {
        case 0: r = va + vb; break;
        case 1: r = va - vb; break;
        case 2: r = va * vb; break;
        case 3: r = va / vb; break;
        case 4: r = std::sqrt(static_cast<double>(va)); break;
        case 5: r = ::fma(static_cast<double>(va), static_cast<double>(vb), static_cast<double>(vc)); break;
    }
    asm volatile("" ::: "memory");
    std::fesetround(prev);
    asm volatile("" ::: "memory");
    return r;
}

// ============================================================================
// Test 1: Bit-exact GCC 13 -O3 directed-rounding & compiler-barrier audit
// ============================================================================

static bool test_directed_rounding_bit_exact() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf  = std::numeric_limits<double>::infinity();
    const double dmax = std::numeric_limits<double>::max();
    const double dmin = std::numeric_limits<double>::min();
    const double tmin = std::numeric_limits<double>::denorm_min();

    std::vector<double> vals = {
        0.0, -0.0, tmin, -tmin, 2.0 * tmin, -2.0 * tmin, 3.0 * tmin,
        dmin, -dmin, std::nextafter(dmin, 0.0),
        1e-300, -1e-300, 1e-154, 1e-15, -1e-15, 1e-7, -1e-7,
        0.1, -0.1, 0.3, -0.3, 0.5, -0.5, 1.0, -1.0,
        std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0),
        std::nextafter(-1.0, 0.0), std::nextafter(-1.0, -2.0),
        1.5, 2.0, 3.0, 4.0, 7.0, 9.0, 10.0, -10.0, 100.0, -100.0,
        1e15, -1e15, 1e154, 1e300, -1e300,
        dmax, -dmax, std::nextafter(dmax, 0.0),
        inf, -inf, qnan
    };

    std::mt19937_64 rng(0x20261130ULL);
    std::uniform_int_distribution<uint64_t> udist;
    for (int i = 0; i < 400; ++i) {
        double x;
        uint64_t bits = udist(rng);
        std::memcpy(&x, &bits, sizeof(x));
        if (!std::isnan(x)) vals.push_back(x);
    }

    // Verify FpuRoundUpGuard actively switches mode and restores it cleanly.
    const int mode_before = std::fegetround();
    {
        FpuRoundUpGuard guard;
        if (!verify_round_up_active()) {
            std::cerr << "[FAIL] verify_round_up_active() returned false!\n";
            return false;
        }
        // Compile-time constants test: GCC -O3 must NOT fold 1.0 + tmin!
        const double up_const = detail::add_ru(1.0, tmin);
        const double dn_const = detail::add_rd(1.0, tmin);
        if (!(up_const > 1.0 && dn_const == 1.0)) {
            std::cerr << "[FAIL] GCC -O3 constant-folded 1.0 + tmin!\n";
            return false;
        }
        const double sub_up = detail::sub_ru(1.0, tmin);
        const double sub_dn = detail::sub_rd(1.0, tmin);
        if (!(sub_up == 1.0 && sub_dn < 1.0)) {
            std::cerr << "[FAIL] GCC -O3 folded 1.0 - tmin!\n";
            return false;
        }
        const double mul_up = detail::mul_ru(1.0 / 3.0, 3.0);
        const double mul_dn = detail::mul_rd(1.0 / 3.0, 3.0);
        if (!(mul_dn <= mul_up)) {
            std::cerr << "[FAIL] mul_rd > mul_ru!\n";
            return false;
        }
    }
    if (std::fegetround() != mode_before) {
        std::cerr << "[FAIL] FpuRoundUpGuard did not restore rounding mode!\n";
        return false;
    }

    // Exhaustive pairwise bit-exact check for add, sub, mul, div, sqrt, fma.
    uint64_t checks = 0;
    uint64_t fails = 0;

    // First precompute all reference values outside FpuRoundUpGuard, OR compute inside
    // separate comparison loops so mode switches never interfere.
    std::vector<double> sqrt_ref_rd(vals.size()), sqrt_ref_ru(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        sqrt_ref_rd[i] = ref_op_mode(FE_DOWNWARD, vals[i], 0.0, 0.0, 4);
        sqrt_ref_ru[i] = ref_op_mode(FE_UPWARD,   vals[i], 0.0, 0.0, 4);
    }

    {
        FpuRoundUpGuard guard;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double rd = detail::sqrt_rd(vals[i]);
            const double ru = detail::sqrt_ru(vals[i]);
            ++checks;
            if (!bit_eq(rd, sqrt_ref_rd[i]) || !bit_eq(ru, sqrt_ref_ru[i])) {
                if (fails < 10) {
                    std::cerr << "[FAIL] sqrt mismatch for x=" << std::hexfloat << vals[i]
                              << " got=[" << rd << ", " << ru << "] ref=["
                              << sqrt_ref_rd[i] << ", " << sqrt_ref_ru[i] << "]\n";
                }
                ++fails;
            }
        }
    }

    // Test 25,000 adversarial pairs across add/sub/mul/div and 10,000 triples for fma.
    const size_t n_adv = std::min<size_t>(vals.size(), 160);
    for (size_t i = 0; i < n_adv; ++i) {
        for (size_t j = 0; j < n_adv; ++j) {
            const double a = vals[i];
            const double b = vals[j];
            double ref_rd[4], ref_ru[4];
            for (int op = 0; op < 4; ++op) {
                ref_rd[op] = ref_op_mode(FE_DOWNWARD, a, b, 0.0, op);
                ref_ru[op] = ref_op_mode(FE_UPWARD,   a, b, 0.0, op);
            }
            double got_rd[4], got_ru[4];
            {
                FpuRoundUpGuard guard;
                got_rd[0] = detail::add_rd(a, b); got_ru[0] = detail::add_ru(a, b);
                got_rd[1] = detail::sub_rd(a, b); got_ru[1] = detail::sub_ru(a, b);
                got_rd[2] = detail::mul_rd(a, b); got_ru[2] = detail::mul_ru(a, b);
                got_rd[3] = detail::div_rd(a, b); got_ru[3] = detail::div_ru(a, b);
            }
            for (int op = 0; op < 4; ++op) {
                ++checks;
                if (!bit_eq(got_rd[op], ref_rd[op]) || !bit_eq(got_ru[op], ref_ru[op])) {
                    if (fails < 10) {
                        std::cerr << "[FAIL] op=" << op << " a=" << std::hexfloat << a
                                  << " b=" << b << " got=[" << got_rd[op] << "," << got_ru[op]
                                  << "] ref=[" << ref_rd[op] << "," << ref_ru[op] << "]\n";
                    }
                    ++fails;
                }
            }
        }
    }

    for (int t = 0; t < 10000; ++t) {
        const double a = vals[t % vals.size()];
        const double b = vals[(t * 7 + 3) % vals.size()];
        const double c = vals[(t * 13 + 5) % vals.size()];
        const double r_rd = ref_op_mode(FE_DOWNWARD, a, b, c, 5);
        const double r_ru = ref_op_mode(FE_UPWARD,   a, b, c, 5);
        double g_rd, g_ru;
        {
            FpuRoundUpGuard guard;
            g_rd = detail::fma_rd(a, b, c);
            g_ru = detail::fma_ru(a, b, c);
        }
        ++checks;
        if (!bit_eq(g_rd, r_rd) || !bit_eq(g_ru, r_ru)) {
            if (fails < 10) {
                std::cerr << "[FAIL] fma mismatch got=[" << std::hexfloat << g_rd << ","
                          << g_ru << "] ref=[" << r_rd << "," << r_ru << "]\n";
            }
            ++fails;
        }
    }

    std::cout << "[SelfTest 1] Bit-exact directed rounding (add/sub/mul/div/sqrt/fma): "
              << checks << " checks, " << fails << " failures.\n";
    return fails == 0;
}

// ============================================================================
// Test 2: Conservative NaN / +/-inf / signed-zero / domain / IvGrad<D> checks
// ============================================================================

static bool test_special_values_and_grad_dims() {
    FpuRoundUpGuard guard;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf  = std::numeric_limits<double>::infinity();
    const double dmax = std::numeric_limits<double>::max();
    uint64_t fails = 0;

    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            ++fails;
        }
    };

    // NaN propagation (never silently dropped!).
    const Iv n = Iv::nan();
    const Iv one(1.0, 2.0);
    expect(add(n, one).is_nan(), "add NaN propagation");
    expect(sub(one, n).is_nan(), "sub NaN propagation");
    expect(mul(n, Iv(0.0)).is_nan(), "mul NaN*0 propagation");
    expect(div(one, n).is_nan(), "div NaN propagation");
    expect(sqr(n).is_nan(), "sqr NaN propagation");
    expect(sqrt_iv(n).is_nan(), "sqrt NaN propagation");
    expect(min_iv(n, one).is_nan(), "min NaN propagation");
    expect(max_iv(one, n).is_nan(), "max NaN propagation");
    expect(hull(n, one).is_nan(), "hull NaN propagation");
    expect(intersect(n, one).is_nan(), "intersect NaN propagation");
    expect(hypot_iv(n, one).is_nan(), "hypot NaN propagation");
    expect(exp_iv(n).is_nan(), "exp NaN propagation");
    expect(atan_iv(n).is_nan(), "atan NaN propagation");
    expect(atan2_iv(n, one).is_nan(), "atan2 NaN propagation");
    expect(acos_iv(n).is_nan(), "acos NaN propagation");
    expect(unit_disk_lens_area_iv(n).is_nan(), "unit_disk_lens NaN propagation");
    expect(disk_lens_area_iv(n, one, one).is_nan(), "disk_lens NaN propagation");
    expect(half_angle_sincos(n, +1).c.is_nan(), "half_angle NaN propagation");
    expect(Iv(qnan, 1.0).is_nan(), "half-NaN detected");

    // Signed-zero and 0-in-denominator division.
    const Iv d_zero = div(Iv(1.0, 2.0), Iv(-1.0, 1.0));
    expect(d_zero.lo == -inf && d_zero.hi == inf, "div by [-1, 1] -> entire");
    const Iv d_negzero = div(Iv(1.0, 2.0), Iv(-0.0, 2.0));
    expect(d_negzero.lo == 0.5 && d_negzero.hi == inf, "div by [-0.0, 2] -> [0.5, +inf]");
    const Iv d_poszero = div(Iv(1.0, 2.0), Iv(-2.0, -0.0));
    expect(d_poszero.lo == -inf && d_poszero.hi == -0.5, "div by [-2, -0.0] -> [-inf, -0.5]");
    const Iv d_00 = div(Iv(0.0, 0.0), Iv(0.0, 0.0));
    expect(d_00.lo == -inf && d_00.hi == inf, "0/0 -> entire");
    bool ok = true;
    (void)div_guarded(Iv(1.0), Iv(-0.1, 0.1), ok);
    expect(!ok, "div_guarded reports ok=false when 0 in denom");

    // Overflow conservatism.
    const Iv ov_mul = mul(Iv(dmax, dmax), Iv(2.0, 2.0));
    expect(ov_mul.lo == dmax && ov_mul.hi == inf, "dmax * 2 -> [dmax, +inf]");
    const Iv ov_exp = exp_iv(Iv(710.0, 710.0));
    expect(ov_exp.lo == dmax && ov_exp.hi == inf, "exp(710) -> [dmax, +inf]");
    const Iv uf_exp = exp_iv(Iv(-800.0, -800.0));
    expect(uf_exp.lo == 0.0 && uf_exp.hi == std::numeric_limits<double>::denorm_min(),
           "exp(-800) -> [0, denorm_min]");

    // [0, 1] * [1, +inf] must NOT become NaN!
    const Iv m_inf = mul(Iv(0.0, 1.0), Iv(1.0, inf));
    expect(!m_inf.is_nan() && m_inf.lo == 0.0 && m_inf.hi == inf, "[0,1]*[1,+inf] = [0,+inf]");
    const Iv m_0inf = mul(Iv(0.0, 0.0), Iv(1.0, inf));
    expect(!m_0inf.is_nan() && m_0inf.lo == -inf && m_0inf.hi == inf, "[0,0]*[1,+inf] conservative entire");

    // Domain checks.
    expect(sqrt_iv(Iv(-2.0, -1.0)).is_nan(), "sqrt([-2,-1]) -> NaN");
    const Iv sq_clamp = sqrt_iv(Iv(-1e-16, 4.0));
    expect(sq_clamp.lo == 0.0 && sq_clamp.hi == 2.0, "sqrt([-1e-16, 4]) -> [0, 2]");
    expect(acos_iv(Iv(1.1, 2.0)).is_nan(), "acos([1.1, 2]) -> NaN");
    expect(acos_iv(Iv(-2.0, -1.1)).is_nan(), "acos([-2, -1.1]) -> NaN");
    const Iv ac_clamp = acos_iv(Iv(std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0)));
    expect(!ac_clamp.is_nan() && ac_clamp.lo == 0.0 && ac_clamp.hi > 0.0, "acos near 1 clamp");

    // Instantiate IvGrad<D> for D = 1 (IvDual), 3, 5, 7 and test monotonicity + centered form!
    {
        IvBox<3> b3{{Iv(0.5, 0.6), Iv(0.2, 0.3), Iv(0.1, 0.2)}};
        auto fn3 = [](const auto x[3]) {
            auto r = sqrt_iv(sqr(x[0]) + sqr(x[1]));
            return exp_iv(-unit_disk_lens_area_iv(r)) + acos_iv(x[2]);
        };
        IvGrad<3> g3;
        const Iv cf3 = centered_form_eval<3>(fn3, b3, &g3);
        expect(!cf3.is_nan() && cf3.width() <= g3.val.width(), "IvGrad<3> centered form tighter");
        // x[2] appears only via +acos(x[2]), which is strictly decreasing => sign == -1!
        expect(monotonicity_sign(g3, 2) == -1, "IvGrad<3> monotonicity_sign coord 2 == -1");
        const IvBox<3> min_b = monotonicity_reduce_min_box(g3, b3);
        expect(min_b.x[2].lo == 0.2 && min_b.x[2].hi == 0.2, "monotonicity_reduce_min_box");
    }
    {
        IvBox<5> b5{{Iv(0.3, 0.35), Iv(-0.1, 0.1), Iv(0.4, 0.45), Iv(0.5, 0.55), Iv(0.8, 0.9)}};
        auto fn5 = [](const auto x[5]) {
            auto d = sqrt_iv(sqr(x[0] - x[2]) + sqr(x[1] - x[3]));
            return jung_disk_lens_area_iv(d) + half_disk_lens_area_iv(x[4]);
        };
        IvGrad<5> g5;
        const Iv cf5 = centered_form_eval<5>(fn5, b5, &g5);
        expect(!cf5.is_nan() && cf5.width() <= g5.val.width(), "IvGrad<5> centered form");
    }
    {
        IvBox<7> b7{{Iv(0.2, 0.25), Iv(0.3, 0.35), Iv(-0.2, -0.15), Iv(0.5, 0.55),
                     Iv(0.6, 0.65), Iv(0.7, 0.75), Iv(0.1, 0.15)}};
        auto fn7 = [](const auto x[7]) {
            auto d = sqrt_iv(sqr(x[0]) + sqr(x[1]) + sqr(x[2]));
            return disk_lens_area_iv(d, x[3], x[4]) * exp_iv(-x[5]) + atan_iv(x[6]);
        };
        IvGrad<7> g7;
        const Iv cf7 = centered_form_eval<7>(fn7, b7, &g7);
        expect(!cf7.is_nan() && cf7.width() <= g7.val.width(), "IvGrad<7> centered form");
    }

    // Correlated centered-form tightness check: f(x) = x - x^2 on [0.4, 0.6]
    // True range: [0.24, 0.25] (width 0.01). Naive Iv: [0.4,0.6] - [0.16,0.36] = [0.04, 0.44] (width 0.40!).
    // Centered form at mid=0.5: f(0.5)=0.25, f'([0.4,0.6]) = 1 - 2*[0.4,0.6] = [-0.2, 0.2],
    // cf = 0.25 + [-0.2, 0.2]*[-0.1, 0.1] = [0.23, 0.27] (width 0.04, 10x tighter!).
    {
        IvBox<1> b1{{Iv(0.4, 0.6)}};
        auto fn1 = [](const auto x[1]) { return x[0] - sqr(x[0]); };
        IvGrad<1> g1;
        const Iv cf1 = centered_form_eval<1>(fn1, b1, &g1);
        expect(cf1.contains(0.24) && cf1.contains(0.25), "IvDual centered form contains true range");
        expect(cf1.width() < 0.05 && g1.val.width() > 0.39, "IvDual centered form 10x tighter");
    }

    std::cout << "[SelfTest 2] Special values, NaN/Inf/0-div, IvGrad<1/3/5/7>: "
              << fails << " failures.\n";
    return fails == 0;
}

// ============================================================================
// Test 2b: Interval arithmetic edge cases
// ============================================================================

static bool test_interval_edge_cases() {
    uint64_t fails = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "[FAIL Regression] " << msg << "\n";
            ++fails;
        }
    };

    // ------------------------------------------------------------------------
    // Regression 1 [CRITICAL]: x86 MXCSR FTZ=1 / DAZ=1 hazard
    // ------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) && (defined(__SSE__) || defined(__x86_64__))
    {
        uint32_t orig_mxcsr = 0;
        asm volatile("stmxcsr %0" : "=m"(orig_mxcsr));

        // Enable FTZ=1 (0x8000), DAZ=0, AND set FE_UPWARD manually:
        // verify_round_up_active() MUST detect FTZ=1 and return false!
        const int orig_round = std::fegetround();
        std::fesetround(FE_UPWARD);
        uint32_t ftz_mxcsr = 0;
        asm volatile("stmxcsr %0" : "=m"(ftz_mxcsr));
        ftz_mxcsr = (ftz_mxcsr | 0x8000u) & ~0x0040u;
        asm volatile("ldmxcsr %0" : : "m"(ftz_mxcsr));
        asm volatile("" ::: "memory");

        expect(!verify_round_up_active(), "verify_round_up_active must reject MXCSR.FTZ=1");

        // Now enter FpuRoundUpGuard with FTZ=1 active on entry:
        // guard MUST clear FTZ/DAZ so subnormal product is NOT flushed to [0, 0]!
        {
            FpuRoundUpGuard guard;
            expect(guard.ok(), "FpuRoundUpGuard.ok() must be true");
            expect(verify_round_up_active(), "verify_round_up_active must pass inside guard");
            const Iv prod = mul(Iv(0x1.0p-1022), Iv(0x1.0000000000001p-1));
            expect(prod.lo == 0x0.8000000000000p-1022, "FTZ regression: mul lo == 2^-1023");
            expect(prod.hi == 0x0.8000000000001p-1022, "FTZ regression: mul hi == 2^-1023 + 2^-1074");
            expect(prod.hi > 0x0.8000000000000p-1022, "FTZ regression: hi strictly > 2^-1023");
        }
        // Verify guard restored caller's FTZ=1 bit cleanly.
        uint32_t after_mxcsr = 0;
        asm volatile("stmxcsr %0" : "=m"(after_mxcsr));
        expect((after_mxcsr & 0x8000u) != 0u, "FpuRoundUpGuard restores caller FTZ bit");

        // Also test DAZ=1 + FTZ=1 both set before entering FpuRoundUpGuard.
        uint32_t daz_ftz = (orig_mxcsr | 0x8040u);
        asm volatile("ldmxcsr %0" : : "m"(daz_ftz));
        asm volatile("" ::: "memory");
        {
            FpuRoundUpGuard guard;
            expect(verify_round_up_active(), "DAZ+FTZ cleared inside FpuRoundUpGuard");
            const Iv s = add(Iv(1.0), Iv(detail::dbl_true_min_d()));
            expect(s.lo == 1.0 && s.hi > 1.0, "DAZ regression: 1 + DBL_TRUE_MIN > 1");
        }

        // Restore process MXCSR and rounding mode cleanly.
        std::fesetround(orig_round);
        asm volatile("ldmxcsr %0" : : "m"(orig_mxcsr));
        asm volatile("" ::: "memory");
    }
#endif

    FpuRoundUpGuard guard;
    expect(guard.ok() && verify_round_up_active(), "guard active for remaining regressions");

    // ------------------------------------------------------------------------
    // Regression 3 [HIGH]: In-place aliasing in half_angle_sincos_grad &
    //                      rotate_point_half_angle_grad
    // ------------------------------------------------------------------------
    {
        IvGrad<3> x = IvGrad<3>::variable(0, Iv(1.0));
        IvGrad<3> y = IvGrad<3>::variable(1, Iv(0.0));
        IvGrad<3> t = IvGrad<3>::variable(2, Iv(1.0)); // 90 deg: (1,0) -> (0,1)
        IvGrad<3> ref_rx, ref_ry;
        rotate_point_half_angle_grad(x, y, t, +1, ref_rx, ref_ry);

        // In-place aliasing: outputs alias inputs (x, y)!
        IvGrad<3> ax = x, ay = y;
        rotate_point_half_angle_grad(ax, ay, t, +1, ax, ay);
        expect(ax.val.contains(0.0) && ay.val.contains(1.0),
               "in-place rotate_point_half_angle_grad(x,y,t,+1,x,y) encloses (0,1)");
        for (int i = 0; i < 3; ++i) {
            expect(ax.d[i].lo == ref_rx.d[i].lo && ax.d[i].hi == ref_rx.d[i].hi,
                   "in-place rotate rx derivative matches non-aliased");
            expect(ay.d[i].lo == ref_ry.d[i].lo && ay.d[i].hi == ref_ry.d[i].hi,
                   "in-place rotate ry derivative matches non-aliased");
        }

        // Swapped aliasing: outputs alias (y, x)!
        IvGrad<3> sx = x, sy = y;
        rotate_point_half_angle_grad(sx, sy, t, +1, sy, sx);
        expect(sy.val.contains(0.0) && sx.val.contains(1.0),
               "swapped-alias rotate_point_half_angle_grad encloses (0,1)");

        // half_angle_sincos_grad(t, +1, t, s): first output aliases t!
        IvGrad<1> ht = IvGrad<1>::variable(0, Iv(0.0));
        IvGrad<1> hs;
        half_angle_sincos_grad(ht, +1, ht, hs);
        expect(ht.val.contains(1.0) && hs.val.contains(0.0),
               "in-place half_angle_sincos_grad(t,+1,t,s) values (1,0)");
        expect(ht.d[0].contains(0.0) && hs.d[0].contains(2.0),
               "in-place half_angle_sincos_grad(t,+1,t,s) s' encloses 2");

        // half_angle_sincos_grad(t, +1, c, t): second output aliases t!
        IvGrad<1> ht2 = IvGrad<1>::variable(0, Iv(0.0));
        IvGrad<1> hc2;
        half_angle_sincos_grad(ht2, +1, hc2, ht2);
        expect(hc2.val.contains(1.0) && ht2.val.contains(0.0) && ht2.d[0].contains(2.0),
               "in-place half_angle_sincos_grad(t,+1,c,t) s' encloses 2");
    }

    // ------------------------------------------------------------------------
    // Regression 4 [HIGH]: domain-boundary monotonicity & centered-form
    //   F(x,y) = x/4 + y^2 + A_1(x + y - 1)/16 on B = [0,1] x [-1,1].
    //   Feasible witness (7/8, 1/8) has x+y-1 = 0, F = 15/64 + pi/16 ~ 0.4307.
    // ------------------------------------------------------------------------
    {
        IvBox<2> B{{Iv(0.0, 1.0), Iv(-1.0, 1.0)}};
        auto F_fn = [](const auto v[2]) {
            return v[0] * 0.25 + sqr(v[1]) + unit_disk_lens_area_iv(v[0] + v[1] - 1.0) * 0.0625;
        };
        IvGrad<2> g;
        const Iv cf = centered_form_eval<2>(F_fn, B, &g);
        expect(!g.domain_total, "F domain_total MUST be false on partial domain");
        expect(monotonicity_sign(g, 0) == 0, "monotonicity_sign refuses partial domain");
        const IvBox<2> red = monotonicity_reduce_min_box(g, B);
        expect(red.x[0].contains(0.875) && red.x[1].contains(0.125),
               "monotonicity_reduce_min_box MUST NOT drop feasible witness (7/8, 1/8)");
        // Exact witness value at (7/8, 1/8): (7/8)/4 + (1/8)^2 + pi/16 = 15/64 + pi/16
        const Iv f_witness = add(Iv(15.0 / 64.0), mul(PI_IV(), Iv(0.0625)));
        expect(cf.contains(f_witness), "centered_form_eval encloses witness (7/8, 1/8)");

        // Contrast: on smooth interior box [0.6, 0.9] x [0.5, 0.8] (d in [0.1, 0.7] subset (0,2)),
        // domain_total MUST be true and monotonicity reduction MUST fire!
        IvBox<2> B_int{{Iv(0.6, 0.9), Iv(0.5, 0.8)}};
        IvGrad<2> g_int;
        const Iv cf_int = centered_form_eval<2>(F_fn, B_int, &g_int);
        expect(g_int.domain_total, "Interior smooth box has domain_total == true");
        expect(monotonicity_sign(g_int, 0) == +1, "Interior box x-derivative strictly positive");
        expect(cf_int.width() <= g_int.val.width(), "Interior box centered form tightens");
    }

    // ------------------------------------------------------------------------
    // Regression 5 [HIGH]: IEEE atan2_iv signed-zero branch cut & hull signs
    // ------------------------------------------------------------------------
    {
        const double neg_zero = -0.0;
        const double pos_zero = +0.0;

        const Iv product = mul(Iv(neg_zero), Iv(1.0));
        expect(bit_eq(product.lo, neg_zero) && bit_eq(product.hi, neg_zero),
               "mul(-0,1) preserves both endpoint signs");
        const Iv composed = atan2_iv(product, Iv(-1.0));
        expect(composed.lo <= -constants::PI_UP && composed.hi >= -constants::PI_DN,
               "atan2_iv(mul(-0,1),-1) encloses -pi");
        const Iv root = sqrt_iv(Iv(neg_zero));
        expect(bit_eq(root.lo, neg_zero) && bit_eq(root.hi, neg_zero),
               "sqrt_iv(-0) has two negative zero endpoints");
        const Iv mixed = mul(Iv(-0.0, +0.0), Iv(-1.0));
        expect(bit_eq(mixed.lo, neg_zero) && bit_eq(mixed.hi, pos_zero),
               "mixed zero product preserves both branches");
        const Iv a_m0_m1 = atan2_iv(Iv(neg_zero), Iv(-1.0));
        expect(a_m0_m1.lo <= -constants::PI_UP && a_m0_m1.hi >= -constants::PI_DN && a_m0_m1.hi < 0.0,
               "atan2_iv(-0.0, -1.0) encloses -pi");

        const Iv a_p0_m1 = atan2_iv(Iv(pos_zero), Iv(-1.0));
        expect(a_p0_m1.lo <= constants::PI_DN && a_p0_m1.hi >= constants::PI_UP && a_p0_m1.lo > 0.0,
               "atan2_iv(+0.0, -1.0) encloses +pi");

        const Iv a_p0_m0 = atan2_iv(Iv(pos_zero), Iv(neg_zero));
        expect(a_p0_m0.lo <= constants::PI_DN && a_p0_m0.hi >= constants::PI_UP && a_p0_m0.lo > 0.0,
               "atan2_iv(+0.0, -0.0) encloses +pi");

        const Iv a_m0_m0 = atan2_iv(Iv(neg_zero), Iv(neg_zero));
        expect(a_m0_m0.lo <= -constants::PI_UP && a_m0_m0.hi >= -constants::PI_DN && a_m0_m0.hi < 0.0,
               "atan2_iv(-0.0, -0.0) encloses -pi");

        const Iv a_p0_p0 = atan2_iv(Iv(pos_zero), Iv(pos_zero));
        expect(a_p0_p0.contains(0.0) && a_p0_p0.width() == 0.0,
               "atan2_iv(+0.0, +0.0) == [0, 0]");

        // hull preserves signed zeros (-0.0 < +0.0)!
        const Iv h1 = hull(Iv(neg_zero), Iv(pos_zero));
        const Iv h2 = hull(Iv(pos_zero), Iv(neg_zero));
        expect(detail::signbit_d(h1.lo) && !detail::signbit_d(h1.hi),
               "hull(-0.0, +0.0) preserves [-0.0, +0.0]");
        expect(detail::signbit_d(h2.lo) && !detail::signbit_d(h2.hi),
               "hull(+0.0, -0.0) preserves [-0.0, +0.0]");

        // Mixed-zero / interval touching negative real axis MUST cover [-pi, +pi]!
        const Iv a_hull_m1 = atan2_iv(h1, Iv(-1.0));
        expect(a_hull_m1.contains(PI_IV()) && a_hull_m1.contains(neg(PI_IV())),
               "atan2_iv(hull(-0,+0), -1) covers [-pi, +pi]");
        const Iv a_touch = atan2_iv(Iv(0.0, 1.0), Iv(-2.0, -1.0));
        expect(a_touch.contains(PI_IV()) && a_touch.contains(neg(PI_IV())),
               "atan2_iv([0, 1], [-2, -1]) conservatively covers [-pi, +pi]");
        const Iv a_x_m0 = atan2_iv(Iv(pos_zero), h1);
        expect(a_x_m0.contains(0.0) && a_x_m0.contains(PI_IV()),
               "atan2_iv(+0, hull(-0,+0)) covers both 0 and +pi");
    }

    // ------------------------------------------------------------------------
    // Regression 6 [MEDIUM]: Concentric equal-radius disk-lens derivative
    // ------------------------------------------------------------------------
    {
        const IvGrad<1> d  = IvGrad<1>::variable(0, Iv(0.0));
        const IvGrad<1> r1 = IvGrad<1>::constant(1.0);
        const IvGrad<1> r2 = IvGrad<1>::constant(1.0);
        const IvGrad<1> area = disk_lens_area_iv(d, r1, r2);
        expect(area.val.contains(PI_IV()), "concentric equal-radius area encloses pi");
        expect(area.d[0].contains(-2.0), "concentric r1=r2=1, d=0, d'=1 MUST enclose -2.0");
        expect(!area.domain_total, "concentric kink sets domain_total = false");

        // Also check dA/dr1 at concentric equal radii r1=r2=1, d=0 covers [0, 2*pi].
        const IvGrad<1> d0  = IvGrad<1>::constant(0.0);
        const IvGrad<1> r1v = IvGrad<1>::variable(0, Iv(1.0));
        const IvGrad<1> area_r = disk_lens_area_iv(d0, r1v, r2);
        expect(area_r.d[0].contains(0.0) && area_r.d[0].contains(TWO_PI_IV()),
               "concentric r1=r2=1 dA/dr1 encloses Clarke subdifferential [0, 2*pi]");
    }

    // ------------------------------------------------------------------------
    // Regression 7 [MEDIUM & LOW]: Empty-interval predicates & sqrt(-0.0)
    // ------------------------------------------------------------------------
    {
        const Iv emp = Iv::empty();
        const Iv ent = Iv::entire();
        expect(!emp.overlaps(ent), "Iv::empty().overlaps(Iv::entire()) == false");
        expect(!ent.overlaps(emp), "Iv::entire().overlaps(Iv::empty()) == false");
        expect(!emp.overlaps(emp), "Iv::empty().overlaps(Iv::empty()) == false");
        expect(!emp.contains(Iv(1.0, 2.0)), "empty.contains([1,2]) == false");
        expect(Iv(1.0, 2.0).contains(emp), "[1,2].contains(empty) == true");
        expect(emp.subset_of(Iv(1.0, 2.0)), "empty.subset_of([1,2]) == true");
        expect(!emp.contains_zero(), "empty.contains_zero() == false");
        expect(monotonicity_sign(emp) == 0, "monotonicity_sign(Iv::empty()) == 0");

        IvGrad<1> g_emp = IvGrad<1>::constant(1.0);
        g_emp.d[0] = emp;
        expect(monotonicity_sign(g_emp, 0) == 0, "monotonicity_sign(g_with_empty_d, 0) == 0");

        const double sq_rd_m0 = detail::sqrt_rd(-0.0);
        const double sq_ru_m0 = detail::sqrt_ru(-0.0);
        expect(sq_rd_m0 == 0.0 && std::signbit(sq_rd_m0), "sqrt_rd(-0.0) preserves -0.0");
        expect(sq_ru_m0 == 0.0 && std::signbit(sq_ru_m0), "sqrt_ru(-0.0) preserves -0.0");
        const double sq_rd_p0 = detail::sqrt_rd(+0.0);
        const double sq_ru_p0 = detail::sqrt_ru(+0.0);
        expect(sq_rd_p0 == 0.0 && !std::signbit(sq_rd_p0), "sqrt_rd(+0.0) preserves +0.0");
        expect(sq_ru_p0 == 0.0 && !std::signbit(sq_ru_p0), "sqrt_ru(+0.0) preserves +0.0");
    }

    std::cout << "[SelfTest 3] interval edge cases: "
              << fails << " failures.\n";
    return fails == 0;
}

// ============================================================================
// Test 3: Batch Binary Evaluator for 60-digit flint.arb Verification
// ============================================================================

// Composite 3D RSA test function for IvGrad<3>:
// Given (x0, x1, t) in 3D box:
//   Rotate fixed point (1.1, -0.3) by half-angle t (chart_sign = +1),
//   measure distance d = hypot(rx - x0, ry - x1),
//   compute A = disk_lens_area(d, 0.5 + 0.1*x0, 0.6 + 0.1*x1),
//   return exp(-A) + 0.25 * acos(0.5 * t) + 0.1 * atan(x0 + x1).
static Iv composite_iv(const Iv v[3]) noexcept {
    const IvVec2 rot = rotate_point_half_angle_iv(Iv(1.1), Iv(-0.3), v[2], +1);
    const Iv dx = sub(rot.x, v[0]);
    const Iv dy = sub(rot.y, v[1]);
    const Iv d = sqrt_iv(add(sqr(dx), sqr(dy)));
    const Iv r1 = add(Iv(0.5), mul(Iv(0.1), v[0]));
    const Iv r2 = add(Iv(0.6), mul(Iv(0.1), v[1]));
    const Iv area = disk_lens_area_iv(d, r1, r2);
    return add(add(exp_iv(neg(area)),
                   mul(Iv(0.25), acos_iv(mul(Iv(0.5), v[2])))),
               mul(Iv(0.1), atan_iv(add(v[0], v[1]))));
}

static IvGrad<3> composite_grad(const IvGrad<3> v[3]) noexcept {
    IvGrad<3> rx, ry;
    rotate_point_half_angle_grad(IvGrad<3>::constant(1.1),
                                 IvGrad<3>::constant(-0.3),
                                 v[2], +1, rx, ry);
    const IvGrad<3> dx = rx - v[0];
    const IvGrad<3> dy = ry - v[1];
    const IvGrad<3> d = sqrt_iv(sqr(dx) + sqr(dy));
    const IvGrad<3> r1 = 0.5 + 0.1 * v[0];
    const IvGrad<3> r2 = 0.6 + 0.1 * v[1];
    const IvGrad<3> area = disk_lens_area_iv(d, r1, r2);
    return exp_iv(-area) + 0.25 * acos_iv(0.5 * v[2]) + 0.1 * atan_iv(v[0] + v[1]);
}

static int run_batch_eval(const std::string& op,
                          const std::string& in_path,
                          const std::string& out_path) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Cannot open input file: " << in_path << "\n";
        return 1;
    }
    const std::streamsize bytes = fin.tellg();
    fin.seekg(0, std::ios::beg);
    if (bytes % static_cast<std::streamsize>(sizeof(double)) != 0) {
        std::cerr << "Input byte size not multiple of 8\n";
        return 1;
    }
    const size_t n_doubles = static_cast<size_t>(bytes) / sizeof(double);
    std::vector<double> in(n_doubles);
    if (!fin.read(reinterpret_cast<char*>(in.data()), bytes)) {
        std::cerr << "Failed to read input file\n";
        return 1;
    }

    std::vector<double> out;
    {
        FpuRoundUpGuard guard;
        if (op == "add" || op == "sub" || op == "mul" || op == "div" ||
            op == "hypot" || op == "atan2") {
            // Input: 4 doubles per case (a.lo, a.hi, b.lo, b.hi)
            // Output: 2 doubles per case (r.lo, r.hi)
            const size_t n = n_doubles / 4;
            out.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const Iv a(in[4 * i + 0], in[4 * i + 1]);
                const Iv b(in[4 * i + 2], in[4 * i + 3]);
                Iv r;
                if      (op == "add")   r = add(a, b);
                else if (op == "sub")   r = sub(a, b);
                else if (op == "mul")   r = mul(a, b);
                else if (op == "div")   r = div(a, b);
                else if (op == "hypot") r = hypot_iv(a, b);
                else                    r = atan2_iv(a, b); // (y=a, x=b)
                out[2 * i + 0] = r.lo;
                out[2 * i + 1] = r.hi;
            }
        } else if (op == "sqr" || op == "sqrt" || op == "exp" || op == "atan" ||
                   op == "acos" || op == "asin" || op == "unit_lens" ||
                   op == "half_lens" || op == "jung_lens") {
            // Input: 2 doubles per case (a.lo, a.hi)
            // Output: 2 doubles per case (r.lo, r.hi)
            const size_t n = n_doubles / 2;
            out.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const Iv a(in[2 * i + 0], in[2 * i + 1]);
                Iv r;
                if      (op == "sqr")       r = sqr(a);
                else if (op == "sqrt")      r = sqrt_iv(a);
                else if (op == "exp")       r = exp_iv(a);
                else if (op == "atan")      r = atan_iv(a);
                else if (op == "acos")      r = acos_iv(a);
                else if (op == "asin")      r = asin_iv(a);
                else if (op == "unit_lens") r = unit_disk_lens_area_iv(a);
                else if (op == "half_lens") r = half_disk_lens_area_iv(a);
                else                        r = jung_disk_lens_area_iv(a);
                out[2 * i + 0] = r.lo;
                out[2 * i + 1] = r.hi;
            }
        } else if (op == "disk_lens") {
            // Input: 6 doubles per case (d.lo, d.hi, r1.lo, r1.hi, r2.lo, r2.hi)
            // Output: 2 doubles per case (r.lo, r.hi)
            const size_t n = n_doubles / 6;
            out.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const Iv d (in[6 * i + 0], in[6 * i + 1]);
                const Iv r1(in[6 * i + 2], in[6 * i + 3]);
                const Iv r2(in[6 * i + 4], in[6 * i + 5]);
                const Iv r = disk_lens_area_iv(d, r1, r2);
                out[2 * i + 0] = r.lo;
                out[2 * i + 1] = r.hi;
            }
        } else if (op == "half_angle") {
            // Input: 3 doubles per case (t.lo, t.hi, chart_sign)
            // Output: 4 doubles per case (c.lo, c.hi, s.lo, s.hi)
            const size_t n = n_doubles / 3;
            out.resize(n * 4);
            for (size_t i = 0; i < n; ++i) {
                const Iv t(in[3 * i + 0], in[3 * i + 1]);
                const int sgn = (in[3 * i + 2] >= 0.0) ? +1 : -1;
                const IvSinCos cs = half_angle_sincos(t, sgn);
                out[4 * i + 0] = cs.c.lo;
                out[4 * i + 1] = cs.c.hi;
                out[4 * i + 2] = cs.s.lo;
                out[4 * i + 3] = cs.s.hi;
            }
        } else if (op == "rotate_half_angle") {
            // Input: 7 doubles per case (x.lo, x.hi, y.lo, y.hi, t.lo, t.hi, chart_sign)
            // Output: 4 doubles per case (rx.lo, rx.hi, ry.lo, ry.hi)
            const size_t n = n_doubles / 7;
            out.resize(n * 4);
            for (size_t i = 0; i < n; ++i) {
                const Iv x(in[7 * i + 0], in[7 * i + 1]);
                const Iv y(in[7 * i + 2], in[7 * i + 3]);
                const Iv t(in[7 * i + 4], in[7 * i + 5]);
                const int sgn = (in[7 * i + 6] >= 0.0) ? +1 : -1;
                const IvVec2 r = rotate_point_half_angle_iv(x, y, t, sgn);
                out[4 * i + 0] = r.x.lo;
                out[4 * i + 1] = r.x.hi;
                out[4 * i + 2] = r.y.lo;
                out[4 * i + 3] = r.y.hi;
            }
        } else if (op == "grad3_composite") {
            // Input: 6 doubles per case (x0.lo, x0.hi, x1.lo, x1.hi, t.lo, t.hi)
            // Output: 10 doubles per case:
            //   (cf.lo, cf.hi, val.lo, val.hi, d0.lo, d0.hi, d1.lo, d1.hi, d2.lo, d2.hi)
            const size_t n = n_doubles / 6;
            out.resize(n * 10);
            for (size_t i = 0; i < n; ++i) {
                IvBox<3> box{{
                    Iv(in[6 * i + 0], in[6 * i + 1]),
                    Iv(in[6 * i + 2], in[6 * i + 3]),
                    Iv(in[6 * i + 4], in[6 * i + 5])
                }};
                IvGrad<3> vars[3];
                Iv mid_vars[3];
                double mid[3];
                for (int k = 0; k < 3; ++k) {
                    vars[k] = IvGrad<3>::variable(k, box.x[k]);
                    mid[k] = box.x[k].mid();
                    mid_vars[k] = Iv(mid[k]);
                }
                const IvGrad<3> g = composite_grad(vars);
                const Iv f_mid = composite_iv(mid_vars);
                const Iv cf = centered_form_enclosure(f_mid, g, box, mid);
                out[10 * i + 0] = cf.lo;
                out[10 * i + 1] = cf.hi;
                out[10 * i + 2] = g.val.lo;
                out[10 * i + 3] = g.val.hi;
                out[10 * i + 4] = g.d[0].lo;
                out[10 * i + 5] = g.d[0].hi;
                out[10 * i + 6] = g.d[1].lo;
                out[10 * i + 7] = g.d[1].hi;
                out[10 * i + 8] = g.d[2].lo;
                out[10 * i + 9] = g.d[2].hi;
            }
        } else {
            std::cerr << "Unknown op: " << op << "\n";
            return 1;
        }
    }

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) {
        std::cerr << "Cannot open output file: " << out_path << "\n";
        return 1;
    }
    fout.write(reinterpret_cast<const char*>(out.data()),
               static_cast<std::streamsize>(out.size() * sizeof(double)));
    return fout.good() ? 0 : 1;
}

// ============================================================================
// Test 4: Single-Thread CPU Throughput Benchmark (Baseline for Ryzen 9 9950X)
// ============================================================================

static void run_benchmark() {
    constexpr int N = 1 << 14; // 16384 inputs in L1/L2 cache
    std::vector<Iv> a(N), b(N), c(N);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u01(0.05, 0.95);
    std::uniform_real_distribution<double> u19(0.05, 1.95);
    std::uniform_real_distribution<double> um11(-0.95, 0.95);

    for (int i = 0; i < N; ++i) {
        const double x = u01(rng);
        const double y = u19(rng);
        const double z = um11(rng);
        a[i] = Iv(x, x + 1e-4);
        b[i] = Iv(y, y + 1e-4);
        c[i] = Iv(z, z + 1e-4);
    }

    auto bench = [&](const char* name, int reps, auto fn) {
        FpuRoundUpGuard guard;
        double sink = 0.0;
        // Warmup
        for (int i = 0; i < N; ++i) sink += fn(i);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            for (int i = 0; i < N; ++i) sink += fn(i);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        const double total_ops = static_cast<double>(reps) * static_cast<double>(N);
        const double ns_per_op = ns / total_ops;
        const double mops = 1000.0 / ns_per_op;
        volatile double prevent_opt = sink;
        (void)prevent_opt;
        std::cout << "  " << std::left << std::setw(30) << name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << ns_per_op << " ns/op  ("
                  << std::setw(8) << mops << " Mops/s)\n";
    };

    std::cout << "\n[CPU Single-Thread Throughput Benchmark]\n";
    bench("Iv add", 2000, [&](int i) { Iv r = add(a[i], b[i]); return r.lo + r.hi; });
    bench("Iv mul", 2000, [&](int i) { Iv r = mul(a[i], c[i]); return r.lo + r.hi; });
    bench("Iv div", 1000, [&](int i) { Iv r = div(a[i], b[i]); return r.lo + r.hi; });
    bench("Iv sqrt_iv", 1000, [&](int i) { Iv r = sqrt_iv(b[i]); return r.lo + r.hi; });
    bench("Iv exp_iv", 200, [&](int i) { Iv r = exp_iv(c[i]); return r.lo + r.hi; });
    bench("Iv atan_iv", 200, [&](int i) { Iv r = atan_iv(c[i]); return r.lo + r.hi; });
    bench("Iv atan2_iv", 150, [&](int i) { Iv r = atan2_iv(c[i], a[i]); return r.lo + r.hi; });
    bench("Iv acos_iv", 150, [&](int i) { Iv r = acos_iv(c[i]); return r.lo + r.hi; });
    bench("Iv unit_disk_lens_area_iv", 150, [&](int i) { Iv r = unit_disk_lens_area_iv(b[i]); return r.lo + r.hi; });
    bench("Iv jung_disk_lens_area_iv", 150, [&](int i) { Iv r = jung_disk_lens_area_iv(a[i]); return r.lo + r.hi; });
    bench("Iv disk_lens_area_iv (gen)", 100, [&](int i) { Iv r = disk_lens_area_iv(b[i], a[i], Iv(0.8, 0.801)); return r.lo + r.hi; });
    bench("Iv half_angle_sincos", 500, [&](int i) { IvSinCos r = half_angle_sincos(c[i], +1); return r.c.lo + r.s.hi; });
    bench("Iv rotate_point_half_angle", 250, [&](int i) { IvVec2 r = rotate_point_half_angle_iv(a[i], b[i], c[i], +1); return r.x.lo + r.y.hi; });
    bench("IvGrad<3> composite CF", 40, [&](int i) {
        IvBox<3> box{{a[i], Iv(0.2, 0.201), c[i]}};
        IvGrad<3> vars[3];
        Iv mid_vars[3];
        double mid[3];
        for (int k = 0; k < 3; ++k) {
            vars[k] = IvGrad<3>::variable(k, box.x[k]);
            mid[k] = box.x[k].mid();
            mid_vars[k] = Iv(mid[k]);
        }
        const IvGrad<3> g = composite_grad(vars);
        const Iv fm = composite_iv(mid_vars);
        const Iv cf = centered_form_enclosure(fm, g, box, mid);
        return cf.lo + cf.hi;
    });
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "--eval") {
        return run_batch_eval(argv[2], argv[3], argv[4]);
    }
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        run_benchmark();
        return 0;
    }

#if defined(IV_TEST_MOCK_CUDA_ARCH)
    std::cout << "=== Layer 0 iv_math.cuh Host Self-Tests [MOCK __CUDA_ARCH__=700] ===\n";
#else
    std::cout << "=== Layer 0 iv_math.cuh Host Self-Tests [Native CPU FE_UPWARD] ===\n";
#endif
    bool ok = true;
    ok &= test_directed_rounding_bit_exact();
    ok &= test_special_values_and_grad_dims();
    ok &= test_interval_edge_cases();
    if (!ok) {
        std::cerr << "SELF-TESTS FAILED!\n";
        return 1;
    }
    const bool self_test_only = (argc == 2 && std::string(argv[1]) == "--self-test");
    if (!self_test_only) {
        run_benchmark();
    }
    std::cout << "\nALL HOST SELF-TESTS PASSED.\n";
    return 0;
}
