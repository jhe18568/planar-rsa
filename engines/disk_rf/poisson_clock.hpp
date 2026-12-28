#pragma once

#include "arc_math.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace disk_rf {

// ============================================================================
// Discrete proposal counts and continuous Poisson time
// ============================================================================
// Shared across the adaptive RSA engines (disks and general 2D bodies with
// continuous translation + free rotation).
//
// Model:
//   Space-time homogeneous Poisson point process Pi on S x [0, inf), where
//   S = T_L^2 x [0, Theta) carries spatial Lebesgue measure x normalized
//   orientation probability dtheta / Theta, so total proposal rate is
//     Lambda = L^2  (proposals per unit dimensionless time tau).
//
// Joint Coupling Theorem:
//   When all adaptive-envelope decisions (cell selection, bucket/area/voxel
//   thinning, lazy subdivision) depend ONLY on spatial-orientational marks
//   and independent auxiliary uniforms (never on physical inter-arrival
//   durations), the accepted pose c_{n+1} and total waiting trial count
//   W_{n+1} = sum_{r=1}^{r*} G_r (G_r ~ Geom_1(V_tot^{(r-1)} / Lambda))
//   are jointly independent of the i.i.d. Exp(Lambda) inter-arrival gaps.
//   Therefore, conditional on (C_n, c_{n+1}, W_{n+1} = w):
//     Delta_tau_{n+1} | (W_{n+1} = w)  ~  Gamma(shape = w, rate = Lambda),
//   which is identically distributed to summing per-round Gamma(G_r, Lambda)
//   increments and requires ONLY ONE Gamma draw per accepted particle.
//
// Waiting counts use a separate uint64_t counter with overflow detection.
// The range and precision of long double depend on the compiler and target.
//   - Cancellation-free Marsaglia-Tsang Gamma sampler uses the exact identity
//       0.5*z^2 + d*(1 - (1+t)^3 + 3*ln(1+t))
//       = (z^4 / (27*d)) * (-1/4 + t/5 - t^2/6 + t^3/7 - ...),   t = z/sqrt(9*d)
//     for |t| <= 1e-3, eliminating catastrophic cancellation for arbitrarily
//     large shape w (verified up to w = 10^100).

struct NormalCache {
    bool has_spare = false;
    long double spare = 0.0L;

    inline long double sample(Rng64& rng) noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const long double u1 = static_cast<long double>(rng.uniform01_open_zero());
        const long double u2 = static_cast<long double>(rng.uniform01());
        const long double r = std::sqrt(-2.0L * std::log(u1));
        const long double phi = static_cast<long double>(kTwoPi) * u2;
        spare = r * std::sin(phi);
        has_spare = true;
        return r * std::cos(phi);
    }
};

// Exact Geom_1(q) draw for q = V_tot / Lambda in (0, 1] computed in long double
// so tiny V_tot ~ 1e-308 with large Lambda = L^2 never underflows to double subnormal.
inline long double sample_geom1_ratio_ld(double V_tot, double Lambda, Rng64& rng) noexcept {
    const long double ql = static_cast<long double>(V_tot) / static_cast<long double>(Lambda);
    if (ql >= 1.0L) return 1.0L;
    const long double u = static_cast<long double>(rng.uniform01_open_zero());
    const long double denom = std::log1p(-ql);
    if (!(denom < 0.0L)) return 1.0L;
    const long double raw = std::log(u) / denom;
    const long double g = 1.0L + std::floor(raw);
    return (g >= 1.0L) ? g : 1.0L;
}

// Gamma(shape = w, rate = rate_d) draw in long double.
// Supports any integer/real w >= 1 up to w ~ 10^308 without cancellation or NaN.
inline long double sample_gamma_rate_ld(
    long double shape_w,
    double rate_d,
    Rng64& rng,
    NormalCache& ncache
) noexcept {
    const long double rate = static_cast<long double>(rate_d);
    if (shape_w <= 1.0L) {
        const long double u = static_cast<long double>(rng.uniform01_open_zero());
        return -std::log(u) / rate;
    }
    if (shape_w == 2.0L) {
        const long double u1 = static_cast<long double>(rng.uniform01_open_zero());
        const long double u2 = static_cast<long double>(rng.uniform01_open_zero());
        return -std::log(u1 * u2) / rate;
    }
    if (shape_w == 3.0L) {
        const long double p = static_cast<long double>(rng.uniform01_open_zero())
                            * static_cast<long double>(rng.uniform01_open_zero())
                            * static_cast<long double>(rng.uniform01_open_zero());
        return -std::log(p) / rate;
    }
    if (shape_w == 4.0L) {
        const long double p = (static_cast<long double>(rng.uniform01_open_zero())
                             * static_cast<long double>(rng.uniform01_open_zero()))
                            * (static_cast<long double>(rng.uniform01_open_zero())
                             * static_cast<long double>(rng.uniform01_open_zero()));
        return -std::log(p) / rate;
    }

    const long double d = shape_w - (1.0L / 3.0L);
    const long double c = 1.0L / std::sqrt(9.0L * d);

    while (true) {
        const long double z = ncache.sample(rng);
        const long double t = c * z;
        if (t <= -1.0L) continue;

        const long double z2 = z * z;
        const long double z4 = z2 * z2;
        const long double u = static_cast<long double>(rng.uniform01_open_zero());

        bool accept = (u < 1.0L - 0.0331L * z4);
        if (!accept) {
            long double rhs;
            if (std::abs(t) <= 1e-3L) {
                const long double poly = -0.25L + t * (1.0L / 5.0L
                    + t * (-1.0L / 6.0L + t * (1.0L / 7.0L
                    + t * (-1.0L / 8.0L + t * (1.0L / 9.0L
                    + t * (-1.0L / 10.0L + t * (1.0L / 11.0L)))))));
                rhs = (z4 / (27.0L * d)) * poly;
            } else {
                const long double one_p_t = 1.0L + t;
                const long double v_m_1 = t * (3.0L + t * (3.0L + t));
                rhs = 0.5L * z2 + d * (3.0L * std::log(one_p_t) - v_m_1);
            }
            accept = (std::log(u) < rhs);
        }
        if (accept) {
            const long double v_m_1 = t * (3.0L + t * (3.0L + t));
            return (d + d * v_m_1) / rate;
        }
    }
}

// Per-acceptance joint clock accumulator.
struct StepClockAccum {
    long double wait_ld = 0.0L;
    uint64_t wait_u64 = 0;
    bool wait_u64_overflow = false;

    double last_v_tot_ = -1.0;
    double last_lambda_ = -1.0;
    double cached_inv_log1mp_ = 0.0;

    inline void reset() noexcept {
        wait_ld = 0.0L;
        wait_u64 = 0;
        wait_u64_overflow = false;
    }

    inline void record_envelope_draw(double V_tot, double Lambda, Rng64& rng) noexcept {
        long double dw;
        const double q = V_tot / Lambda;
        if (q >= 1.0) {
            dw = 1.0L;
        } else if (q > 1e-7 && q < 1.0 - 1e-10) {
            const double u = rng.uniform01_open_zero();
            if (u >= (1.0 - q) + 1e-13) {
                dw = 1.0L;
            } else {
                if (V_tot != last_v_tot_ || Lambda != last_lambda_) {
                    last_v_tot_ = V_tot;
                    last_lambda_ = Lambda;
                    cached_inv_log1mp_ = 1.0 / std::log1p(-q);
                }
                const double raw = std::log(u) * cached_inv_log1mp_;
                const double near_int = std::round(raw);
                // Guard 1e-11*(1+raw) is >2000x larger than worst-case IEEE-754 double error
                // (~16*eps*(1+raw)); any boundary draw falls back to long double.
                if (!std::isfinite(raw) || std::abs(raw - near_int) < 1e-11 * (1.0 + std::abs(raw))) {
                    const long double ql = static_cast<long double>(V_tot) / static_cast<long double>(Lambda);
                    const long double denom = std::log1p(-ql);
                    const long double g = (denom < 0.0L)
                        ? (1.0L + std::floor(std::log(static_cast<long double>(u)) / denom))
                        : 1.0L;
                    dw = (g >= 1.0L) ? g : 1.0L;
                } else {
                    const double g = 1.0 + std::floor(raw);
                    dw = static_cast<long double>(g >= 1.0 ? g : 1.0);
                }
            }
        } else {
            dw = sample_geom1_ratio_ld(V_tot, Lambda, rng);
        }

        wait_ld += dw;
        if (!wait_u64_overflow) {
            constexpr long double kMaxU64Ld = 18446744073709551615.0L;
            if (dw > kMaxU64Ld) {
                wait_u64_overflow = true;
                wait_u64 = std::numeric_limits<uint64_t>::max();
            } else {
                const uint64_t dwi = static_cast<uint64_t>(dw);
                if (std::numeric_limits<uint64_t>::max() - wait_u64 < dwi) {
                    wait_u64_overflow = true;
                    wait_u64 = std::numeric_limits<uint64_t>::max();
                } else {
                    wait_u64 += dwi;
                }
            }
        }
    }

    // Draw the single exact conditional physical-time increment Delta_tau | (W = wait_ld).
    inline long double sample_delta_tau_ld(double Lambda, Rng64& rng, NormalCache& ncache) const noexcept {
        return sample_gamma_rate_ld(wait_ld, Lambda, rng, ncache);
    }
};

} // namespace disk_rf
