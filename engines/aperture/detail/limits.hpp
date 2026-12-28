#pragma once

#include <algorithm>
#include <limits>
#include <numbers>

namespace keyhole_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 6;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
static constexpr double FP_GUARD = 128.0 * std::numeric_limits<double>::epsilon();

inline double roundoff(double scale) noexcept {
    return FP_GUARD * scale + 64.0 * std::numeric_limits<double>::denorm_min();
}

inline int clamp_workers(int requested) noexcept {
    if (requested <= 0) return MAX_WORKERS_HARD_CAP;
    return std::min(MAX_WORKERS_HARD_CAP, std::max(1, requested));
}

// Conservative upper bound on 2 * sin(ht / 2) for ht >= 0
inline double chord_upper(double ht) noexcept {
    const double x = 0.5 * ht;
    if (x >= HALF_PI) return 2.0;
    const double x2 = x * x;
    // Truncated Taylor series ending at +x^9/9! is a strict upper bound on sin(x) on [0, pi/2]
    double c = 2.0 * x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 / 362880.0))));
    c += roundoff(c);
    return std::min(2.0, c);
}

} // namespace keyhole_rsa
