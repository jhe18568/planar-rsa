#pragma once

// Interval statistics and outward decimal endpoints for disk moat samples.

#include "../include/iv_math.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace moat_stats {

// ============================================================================
// 1. Certified Outward-Rounded log_iv(Iv) Verified Directly Against exp_iv
// ============================================================================

namespace detail {

// Certified scalar ln(y) for finite positive y > 0.
// Proof of containment:
//   Uses libm std::log(y) ONLY as an untrusted initial guess g, then steps
//   outward in IEEE-754 ULPs until:
//     rsa_iv::exp_iv(Iv(lo)).hi <= y   AND   rsa_iv::exp_iv(Iv(hi)).lo >= y.
//   Since exp is strictly increasing and rsa_iv::exp_iv is certified outward-
//   rounded against 300-bit FLINT constants, this guarantees lo <= ln(y) <= hi
//   with ZERO trust in libm std::log!
// Caller MUST hold an active rsa_iv::FpuRoundUpGuard on host CPU.
inline rsa_iv::Iv log_point_iv(double y) noexcept {
    using namespace rsa_iv;
    if (rsa_iv::detail::isnan_d(y) || y <= 0.0) return Iv::nan();
    if (y == 1.0) return Iv(0.0, 0.0);
    if (rsa_iv::detail::isinf_d(y)) {
        return Iv(rsa_iv::detail::pos_inf_d(), rsa_iv::detail::pos_inf_d());
    }

    // Untrusted initial guess (evaluated cleanly via standard libm).
    const double g = std::log(y);
    double lo = g;
    double hi = g;

    // Step lo downward until exp_iv(lo).hi <= y (at most a few ULPs).
    auto step_down = [](double x) noexcept -> double {
        if (x == 0.0) return -rsa_iv::detail::dbl_true_min_d();
        uint64_t u = rsa_iv::detail::d2u(x);
        if (x > 0.0) return rsa_iv::detail::u2d(u - 1ULL);
        return rsa_iv::detail::u2d(u + 1ULL);
    };
    auto step_up = [](double x) noexcept -> double {
        if (x == 0.0) return rsa_iv::detail::dbl_true_min_d();
        uint64_t u = rsa_iv::detail::d2u(x);
        if (x > 0.0) return rsa_iv::detail::u2d(u + 1ULL);
        return rsa_iv::detail::u2d(u - 1ULL);
    };

    // Guard against coarse guess (expand exponentially if > 16 ULPs away, then binary refine).
    for (int it = 0; it < 32; ++it) {
        if (exp_iv(Iv(lo)).hi <= y) break;
        lo = step_down(lo);
    }
    if (exp_iv(Iv(lo)).hi > y) {
        double delta = rsa_iv::detail::max_nan(1e-12, rsa_iv::detail::abs_d(lo) * 1e-12);
        while (exp_iv(Iv(lo)).hi > y && lo > -745.0) {
            lo = rsa_iv::detail::sub_rd(lo, delta);
            delta = rsa_iv::detail::mul_ru(delta, 2.0);
        }
    }

    for (int it = 0; it < 32; ++it) {
        if (exp_iv(Iv(hi)).lo >= y) break;
        hi = step_up(hi);
    }
    if (exp_iv(Iv(hi)).lo < y) {
        double delta = rsa_iv::detail::max_nan(1e-12, rsa_iv::detail::abs_d(hi) * 1e-12);
        while (exp_iv(Iv(hi)).lo < y && hi < 710.0) {
            hi = rsa_iv::detail::add_ru(hi, delta);
            delta = rsa_iv::detail::mul_ru(delta, 2.0);
        }
    }

    // Tighten if wider than 8 ULPs via quick bisection.
    for (int it = 0; it < 64; ++it) {
        const double m = Iv(lo, hi).mid();
        if (m == lo || m == hi) break;
        const Iv em = exp_iv(Iv(m));
        if (em.hi <= y) {
            lo = m;
        } else if (em.lo >= y) {
            hi = m;
        } else {
            break;
        }
    }
    return Iv(lo, hi);
}

inline rsa_iv::Iv log_iv(rsa_iv::Iv x) noexcept {
    using namespace rsa_iv;
    if (x.is_nan() || x.lo <= 0.0) return Iv::nan();
    if (x.lo == x.hi) return log_point_iv(x.lo);
    return Iv(log_point_iv(x.lo).lo, log_point_iv(x.hi).hi);
}

// Certified outward-rounded ln(n!) for any integer n >= 0.
//   - For n <= 20: exact 64-bit factorial (<= 2.43e18, <= 62 bits; split if > 2^53)
//     Actually exact FP64 integer up to 18! = 6402373705728000 < 2^53 = 9007199254740992!
//     So for n <= 18, n! is 100% EXACT in IEEE-754 double!
//   - For n >= 19: exact alternating Stirling asymptotic series (Whittaker-Watson / Binet):
//       ln(n!) = (n + 1/2)*ln(n) - n + (1/2)*ln(2*pi)
//                + 1/(12n) - 1/(360 n^3) + 1/(1260 n^5) - 1/(1680 n^7) + R_7(n),
//     where 0 < R_7(n) < 1 / (1188 * n^9).
//     For n >= 19, 1/(1188 * 19^9) < 2.62e-15!
inline rsa_iv::Iv log_factorial_iv(uint64_t n) noexcept {
    using namespace rsa_iv;
    static constexpr double kExactFact[19] = {
        1.0,
        1.0,
        2.0,
        6.0,
        24.0,
        120.0,
        720.0,
        5040.0,
        40320.0,
        362880.0,
        3628800.0,
        39916800.0,
        479001600.0,
        6227020800.0,
        87178291200.0,
        1307674368000.0,
        20922789888000.0,
        355687428096000.0,
        6402373705728000.0
    };
    if (n <= 18ULL) {
        return log_point_iv(kExactFact[n]);
    }

    const Iv nv(static_cast<double>(n));
    const Iv ln_n = log_point_iv(static_cast<double>(n));
    const Iv half_ln_2pi = mul(Iv(0.5), log_iv(TWO_PI_IV()));

    // (n + 0.5)*ln(n) - n + 0.5*ln(2*pi)
    Iv acc = add(sub(mul(add(nv, Iv(0.5)), ln_n), nv), half_ln_2pi);

    const Iv inv_n = div(Iv(1.0), nv);
    const Iv inv_n2 = sqr(inv_n);
    const Iv inv_n3 = mul(inv_n, inv_n2);
    const Iv inv_n5 = mul(inv_n3, inv_n2);
    const Iv inv_n7 = mul(inv_n5, inv_n2);
    const Iv inv_n9 = mul(inv_n7, inv_n2);

    acc = add(acc, div(inv_n, Iv(12.0)));
    acc = sub(acc, div(inv_n3, Iv(360.0)));
    acc = add(acc, div(inv_n5, Iv(1260.0)));
    acc = sub(acc, div(inv_n7, Iv(1680.0)));
    // Rigorous alternating remainder: 0 < R_7(n) < 1 / (1188 * n^9).
    const Iv rem_hi = div(inv_n9, Iv(1188.0));
    acc = add(acc, Iv(0.0, rem_hi.hi));
    return acc;
}

// Certified outward-rounded binomial lower tail P(Bin(n, p) <= k) for 0 <= k < n,
// valid for any p in (0, 1) with p >= k / n (the regime of Clopper-Pearson UB!).
// Proof:
//   Let T_j = C(n, j) p^j (1 - p)^(n - j). When k < (n + 1)*p, the ratio
//   r_j = T_{j-1} / T_j = (j * (1 - p)) / ((n - j + 1) * p) satisfies
//   0 <= r_{j-1} < r_j < 1 for all 1 <= j <= k.
//   Hence after summing T_k, T_{k-1}, ..., T_m in outward-rounded Iv, the
//   unsummed tail sum_{i=0}^{m-1} T_i is strictly bounded in [0, T_m * r_m / (1 - r_m)]!
inline rsa_iv::Iv binomial_cdf_upper_p_iv(uint64_t k, uint64_t n, double p) noexcept {
    using namespace rsa_iv;
    if (p <= 0.0) return Iv(1.0, 1.0);
    if (p >= 1.0) return Iv(0.0, 0.0);
    if (k >= n) return Iv(1.0, 1.0);

    const Iv p_iv(p);
    const Iv q_iv = sub(Iv(1.0), p_iv); // 1 - p

    // Exact interval for T_k = exp(ln(n!) - ln(k!) - ln((n-k)!) + k*ln(p) + (n-k)*ln(1-p))
    const Iv log_comb = sub(sub(log_factorial_iv(n), log_factorial_iv(k)),
                            log_factorial_iv(n - k));
    const Iv log_pk = mul(Iv(static_cast<double>(k)), log_iv(p_iv));
    const Iv log_qnk = mul(Iv(static_cast<double>(n - k)), log_iv(q_iv));
    const Iv log_tk = add(log_comb, add(log_pk, log_qnk));

    Iv term = exp_iv(log_tk);
    Iv sum = term;

    if (k == 0ULL) {
        return intersect(sum, Iv(0.0, 1.0));
    }

    const Iv q_over_p = div(q_iv, p_iv);
    // Sum downward from j = k to 1, terminating early once rigorous geometric tail <= 1e-16 * sum.lo.
    for (uint64_t j = k; j >= 1ULL; --j) {
        const Iv num(static_cast<double>(j));
        const Iv den(static_cast<double>(n - j + 1ULL));
        const Iv ratio = mul(div(num, den), q_over_p);
        term = mul(term, ratio);
        sum = add(sum, term);

        if (j > 1ULL && ratio.hi < 0.999999) {
            const Iv one_m_r = sub(Iv(1.0), Iv(ratio.hi));
            if (one_m_r.lo > 0.0) {
                const double tail_ub = rsa_iv::detail::div_ru(
                    rsa_iv::detail::mul_ru(term.hi, ratio.hi),
                    one_m_r.lo
                );
                if (tail_ub <= rsa_iv::detail::mul_rd(1e-16, sum.lo) || tail_ub <= 1e-300) {
                    sum = add(sum, Iv(0.0, tail_ub));
                    break;
                }
            }
        }
        if (j == 1ULL) break;
    }

    return intersect(sum, Iv(0.0, 1.0));
}

} // namespace detail

// ============================================================================
// 2. Certified Outward-Rounded Clopper-Pearson, Hoeffding, Empirical Bernstein
// ============================================================================

// Certified one-sided (1 - alpha) Clopper-Pearson UPPER bound on binomial p given k/n.
// Guaranteed >= exact mathematical Clopper-Pearson UB (even at finite FP64 precision!).
inline double clopper_pearson_one_sided_ub(uint64_t k, uint64_t n, double alpha) noexcept {
    if (n == 0ULL || k >= n) return 1.0;
    if (alpha <= 0.0) return 1.0;
    if (alpha >= 1.0) return 0.0;

    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;

    // Exact analytic closed form when k == 0: (1 - p)^n = alpha => p = 1 - alpha^(1/n) = 1 - exp(ln(alpha)/n).
    if (k == 0ULL) {
        const Iv ln_a = detail::log_point_iv(alpha);
        const Iv q = exp_iv(div(ln_a, Iv(static_cast<double>(n))));
        const double ub = sub(Iv(1.0), q).hi;
        return (ub > 1.0) ? 1.0 : ((ub < 0.0) ? 0.0 : ub);
    }

    // Bisect p in [k/n, 1.0] maintaining invariant: F_iv(hi).hi <= alpha.
    double lo = rsa_iv::detail::div_rd(static_cast<double>(k), static_cast<double>(n));
    double hi = 1.0;
    for (int it = 0; it < 64; ++it) {
        const double mid = Iv(lo, hi).mid();
        if (mid <= lo || mid >= hi) break;
        const Iv cdf = detail::binomial_cdf_upper_p_iv(k, n, mid);
        if (cdf.hi <= alpha) {
            hi = mid;
        } else {
            lo = mid;
        }
        if (rsa_iv::detail::sub_ru(hi, lo) <= 1e-14) break;
    }
    return (hi > 1.0) ? 1.0 : hi;
}

// Certified upward-rounded one-sided Hoeffding margin for i.i.d. X_i in [a, b] with range R = b - a:
//   eps_H = R * sqrt(ln(1 / alpha) / (2 * n)).
inline double hoeffding_one_sided_eps_ub(uint64_t n, double alpha, double range = 1.0) noexcept {
    if (n == 0ULL || alpha <= 0.0) return range;
    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;
    const Iv inv_alpha = div(Iv(1.0), Iv(alpha));
    const Iv ln_inv_a = detail::log_iv(inv_alpha);
    const Iv denom = mul(Iv(2.0), Iv(static_cast<double>(n)));
    const Iv eps = mul(Iv(range), sqrt_iv(div(ln_inv_a, denom)));
    return eps.hi;
}

// Certified upward-rounded one-sided Maurer & Pontil (2009, Theorem 4) Empirical Bernstein margin
// for i.i.d. X_i in [a, b] with range R = b - a and unbiased sample variance V_n (denom n - 1):
//   eps_EB = sqrt(2 * V_n * ln(2 / alpha) / n) + 7 * R * ln(2 / alpha) / (3 * (n - 1)).
inline double empirical_bernstein_one_sided_eps_ub(
    double sample_var_ub,
    uint64_t n,
    double alpha,
    double range = 1.0
) noexcept {
    if (n <= 1ULL || alpha <= 0.0) return range;
    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;
    const double v_hi = (sample_var_ub < 0.0) ? 0.0 : sample_var_ub;
    const Iv L = detail::log_iv(div(Iv(2.0), Iv(alpha)));
    const Iv term1 = sqrt_iv(div(mul(mul(Iv(2.0), Iv(v_hi)), L), Iv(static_cast<double>(n))));
    const Iv term2 = div(mul(mul(Iv(7.0), Iv(range)), L),
                         mul(Iv(3.0), Iv(static_cast<double>(n - 1ULL))));
    return add(term1, term2).hi;
}

// ============================================================================
// 3. Outward-Rounded Sample Mean, Variance, Disk Ensemble Aggregation
// ============================================================================

struct MeanVarIv {
    rsa_iv::Iv mean{0.0, 0.0};
    rsa_iv::Iv var{0.0, 0.0};
    rsa_iv::Iv sd{0.0, 0.0};
};

// Certified outward-rounded mean and unbiased sample variance V_n = sum (x_i - m)^2 / (n - 1).
inline MeanVarIv compute_mean_var_iv(const std::vector<double>& vals) noexcept {
    MeanVarIv out{};
    const size_t n = vals.size();
    if (n == 0) return out;

    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;

    Iv sum(0.0, 0.0);
    for (double x : vals) {
        sum = add(sum, Iv(x));
    }
    const Iv n_iv(static_cast<double>(n));
    out.mean = div(sum, n_iv);

    if (n <= 1) {
        out.var = Iv(0.0, 0.0);
        out.sd = Iv(0.0, 0.0);
        return out;
    }

    Iv ss(0.0, 0.0);
    for (double x : vals) {
        const Iv d = sub(Iv(x), out.mean);
        ss = add(ss, sqr(d));
    }
    out.var = div(ss, Iv(static_cast<double>(n - 1)));
    if (out.var.lo < 0.0) out.var.lo = 0.0;
    out.sd = sqrt_iv(out.var);
    return out;
}

struct MoatSampleRecord {
    uint64_t seed_id = 0;
    double lb = 0.0;
    double ub_geom = 1.0;
    double ub_triv = 1.0;
    double center_theta = 0.0;
    uint64_t n_proposals = 0;
    uint64_t n_acc_phase1 = 0;
    uint64_t n_unc_phase1 = 0;
    uint64_t n_acc_finisher = 0;
    uint32_t f_in_cells = 0;
    uint8_t sealed = 0;
    uint8_t target_empty = 0;
    uint8_t u_in_target = 0;
    uint8_t sealed_coarse = 0;
    uint8_t hit_min_side = 0;
    uint8_t hit_boundary_ambig = 0;
    uint8_t hit_cell_cap = 0;
    uint8_t acc_overflow = 0;
    uint8_t unc_overflow = 0;
    uint8_t acc_slot_collision = 0;
    uint8_t flags = 0; // Internal GPU dispatch. Zero in serialized records.
    uint8_t rng_overflow = 0;
};

struct MoatEnsembleStats {
    uint64_t n = 0;
    uint64_t n_sealed = 0;
    uint64_t n_unsealed = 0;
    uint64_t n_target_empty = 0;
    uint64_t n_u_in_target = 0;
    uint64_t n_sealed_coarse = 0;
    uint64_t n_undecided_samples = 0;
    uint64_t n_boundary_ambig_samples = 0;
    uint64_t n_acc_overflow_samples = 0;
    uint64_t n_unc_overflow_samples = 0;
    uint64_t n_acc_slot_collisions = 0;
    uint64_t n_rng_overflow_samples = 0;

    uint64_t total_proposals = 0;
    uint64_t total_accepted = 0;

    double p_seal = 0.0;
    double delta_emp = 0.0;
    double delta_cp95_ub = 1.0;
    double delta_cp999_ub = 1.0;

    rsa_iv::Iv mean_lb{0.0, 0.0};
    rsa_iv::Iv var_lb{0.0, 0.0};
    rsa_iv::Iv sd_lb{0.0, 0.0};

    rsa_iv::Iv mean_ub_geom{0.0, 1.0};
    rsa_iv::Iv var_ub_geom{0.0, 0.0};
    rsa_iv::Iv sd_ub_geom{0.0, 0.0};

    rsa_iv::Iv mean_ub_triv{0.0, 1.0};
    rsa_iv::Iv var_ub_triv{0.0, 0.0};
    rsa_iv::Iv sd_ub_triv{0.0, 0.0};

    double mean_center_theta_sealed = 0.0;
    double mean_gap_sealed = 0.0;
    double max_gap_sealed = 0.0;
    double mean_gap_geom = 0.0;
    double mean_gap_triv = 0.0;

    // 99.9% Joint Confidence Intervals (alpha_side = 0.0005 per endpoint, union bound >= 99.9%)
    double hoeffding_999_triv_lb = 0.0;
    double hoeffding_999_triv_ub = 1.0;
    double hoeffding_999_geom_lb = 0.0;
    double hoeffding_999_geom_ub = 1.0;

    double eb_999_triv_lb = 0.0;
    double eb_999_triv_ub = 1.0;
    double eb_999_geom_lb = 0.0;
    double eb_999_geom_ub = 1.0;
};

inline MoatEnsembleStats aggregate_moat_stats(
    const std::vector<MoatSampleRecord>& recs,
    double alpha_joint = 0.001
) {
    MoatEnsembleStats st{};
    const size_t n = recs.size();
    st.n = static_cast<uint64_t>(n);
    if (n == 0) return st;

    std::vector<double> lbs(n), ubs_g(n), ubs_t(n);
    long double sum_gap_sealed = 0.0L;
    long double sum_gap_geom = 0.0L;
    long double sum_gap_triv = 0.0L;
    long double sum_center_sealed = 0.0L;
    double max_gap_s = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const auto& r = recs[i];
        const bool bad_rng = (r.rng_overflow != 0);
        const double r_lb = bad_rng ? 0.0 : r.lb;
        const double r_ub_g = bad_rng ? 1.0 : r.ub_geom;
        const double r_ub_t = bad_rng ? 1.0 : r.ub_triv;
        const bool r_sealed = (!bad_rng) && (r.sealed != 0);

        lbs[i] = r_lb;
        ubs_g[i] = r_ub_g;
        ubs_t[i] = r_ub_t;

        st.total_proposals += r.n_proposals;
        st.total_accepted += (r.n_acc_phase1 + r.n_acc_finisher);

        const double gg = r_ub_g - r_lb;
        const double gt = r_ub_t - r_lb;
        sum_gap_geom += static_cast<long double>(gg);
        sum_gap_triv += static_cast<long double>(gt);

        if (r_sealed) {
            ++st.n_sealed;
            sum_gap_sealed += static_cast<long double>(gg);
            if (gg > max_gap_s) max_gap_s = gg;
            sum_center_sealed += static_cast<long double>(r.center_theta);
        } else {
            ++st.n_unsealed;
        }
        if (r.target_empty) ++st.n_target_empty;
        if (r.u_in_target) ++st.n_u_in_target;
        if (r.sealed_coarse) ++st.n_sealed_coarse;
        if (r.hit_min_side || r.hit_cell_cap) ++st.n_undecided_samples;
        if (r.hit_boundary_ambig) ++st.n_boundary_ambig_samples;
        if (r.acc_overflow) ++st.n_acc_overflow_samples;
        if (r.unc_overflow) ++st.n_unc_overflow_samples;
        if (r.acc_slot_collision) ++st.n_acc_slot_collisions;
        if (bad_rng) ++st.n_rng_overflow_samples;
    }

    st.p_seal = static_cast<double>(st.n_sealed) / static_cast<double>(n);
    st.delta_emp = static_cast<double>(st.n_unsealed) / static_cast<double>(n);
    st.delta_cp95_ub = clopper_pearson_one_sided_ub(st.n_unsealed, st.n, 0.05);
    st.delta_cp999_ub = clopper_pearson_one_sided_ub(st.n_unsealed, st.n, 0.001);

    const MeanVarIv mv_lb = compute_mean_var_iv(lbs);
    const MeanVarIv mv_ug = compute_mean_var_iv(ubs_g);
    const MeanVarIv mv_ut = compute_mean_var_iv(ubs_t);

    st.mean_lb = mv_lb.mean;
    st.var_lb = mv_lb.var;
    st.sd_lb = mv_lb.sd;

    st.mean_ub_geom = mv_ug.mean;
    st.var_ub_geom = mv_ug.var;
    st.sd_ub_geom = mv_ug.sd;

    st.mean_ub_triv = mv_ut.mean;
    st.var_ub_triv = mv_ut.var;
    st.sd_ub_triv = mv_ut.sd;

    st.mean_center_theta_sealed = (st.n_sealed > 0)
        ? static_cast<double>(sum_center_sealed / static_cast<long double>(st.n_sealed))
        : 0.0;
    st.mean_gap_sealed = (st.n_sealed > 0)
        ? static_cast<double>(sum_gap_sealed / static_cast<long double>(st.n_sealed))
        : 0.0;
    st.max_gap_sealed = max_gap_s;
    st.mean_gap_geom = static_cast<double>(sum_gap_geom / static_cast<long double>(n));
    st.mean_gap_triv = static_cast<double>(sum_gap_triv / static_cast<long double>(n));

    const double alpha_side = 0.5 * alpha_joint;
    const double eps_h = hoeffding_one_sided_eps_ub(st.n, alpha_side, 1.0);
    const double eps_eb_lb = empirical_bernstein_one_sided_eps_ub(st.var_lb.hi, st.n, alpha_side, 1.0);
    const double eps_eb_ug = empirical_bernstein_one_sided_eps_ub(st.var_ub_geom.hi, st.n, alpha_side, 1.0);
    const double eps_eb_ut = empirical_bernstein_one_sided_eps_ub(st.var_ub_triv.hi, st.n, alpha_side, 1.0);

    rsa_iv::FpuRoundUpGuard guard;
    st.hoeffding_999_triv_lb = std::max(0.0, rsa_iv::detail::sub_rd(st.mean_lb.lo, eps_h));
    st.hoeffding_999_triv_ub = std::min(1.0, rsa_iv::detail::add_ru(st.mean_ub_triv.hi, eps_h));
    st.hoeffding_999_geom_lb = std::max(0.0, rsa_iv::detail::sub_rd(st.mean_lb.lo, eps_h));
    st.hoeffding_999_geom_ub = std::min(1.0, rsa_iv::detail::add_ru(st.mean_ub_geom.hi, eps_h));

    st.eb_999_triv_lb = std::max(0.0, rsa_iv::detail::sub_rd(st.mean_lb.lo, eps_eb_lb));
    st.eb_999_triv_ub = std::min(1.0, rsa_iv::detail::add_ru(st.mean_ub_triv.hi, eps_eb_ut));
    st.eb_999_geom_lb = std::max(0.0, rsa_iv::detail::sub_rd(st.mean_lb.lo, eps_eb_lb));
    st.eb_999_geom_ub = std::min(1.0, rsa_iv::detail::add_ru(st.mean_ub_geom.hi, eps_eb_ug));

    return st;
}

// ============================================================================
// 4. Strict Outward-Rounded Decimal Formatting (Floor for LB, Ceil for UB)
// ============================================================================

inline std::string format_outward_decimal(double x, int decimals, bool round_up) {
    if (!std::isfinite(x)) return "null";
    decimals = std::clamp(decimals, 1, 9);
    int64_t scale = 1;
    for (int i = 0; i < decimals; ++i) scale *= 10;

    // Multiply using directed rounding so floor/ceil is NEVER violated by FP64 representation!
    int64_t scaled = 0;
    {
        rsa_iv::FpuRoundUpGuard guard;
        const double s = static_cast<double>(scale);
        if (round_up) {
            const double prod = rsa_iv::detail::mul_ru(x, s);
            scaled = static_cast<int64_t>(std::ceil(prod));
            // Verify: scaled / scale >= x using directed downward division
            while (rsa_iv::detail::div_rd(static_cast<double>(scaled), s) < x) {
                ++scaled;
            }
        } else {
            const double prod = rsa_iv::detail::mul_rd(x, s);
            scaled = static_cast<int64_t>(std::floor(prod));
            // Verify: scaled / scale <= x using directed upward division
            while (rsa_iv::detail::div_ru(static_cast<double>(scaled), s) > x) {
                --scaled;
            }
        }
    }

    const bool neg = (scaled < 0);
    const uint64_t mag = neg ? static_cast<uint64_t>(-scaled) : static_cast<uint64_t>(scaled);
    const uint64_t ipart = mag / static_cast<uint64_t>(scale);
    const uint64_t fpart = mag % static_cast<uint64_t>(scale);

    std::ostringstream oss;
    if (neg) oss << '-';
    oss << ipart << '.' << std::setw(decimals) << std::setfill('0') << fpart;
    return oss.str();
}

inline std::string format_lb_outward(double x, int decimals = 6) {
    return format_outward_decimal(x, decimals, false);
}

inline std::string format_ub_outward(double x, int decimals = 6) {
    return format_outward_decimal(x, decimals, true);
}

} // namespace moat_stats

static_assert(sizeof(moat_stats::MoatSampleRecord) == 88);
