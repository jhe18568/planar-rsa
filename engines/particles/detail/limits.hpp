#pragma once

#include <algorithm>
#include <numbers>

namespace sphero_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 8;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
static constexpr double VOXEL_SAFE_EPS = 1e-11;

inline int clamp_workers(int requested) noexcept {
    if (requested <= 0) return MAX_WORKERS_HARD_CAP;
    return std::min(MAX_WORKERS_HARD_CAP, std::max(1, requested));
}

} // namespace sphero_rsa
