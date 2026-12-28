#pragma once

#include <algorithm>
#include <limits>
#include <numbers>

namespace nonconvex_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 256;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
// Let S bound each local vertex radius. A candidate translation has length
// at most 2S. With u=2^-53, the two translated coordinate differences cost
// <= 8uS per axis. A two-product support dot costs <= 4uS for a unit axis;
// selecting extrema does not accumulate the vertex count. A clamped segment
// interpolation is a convex combination even when its parameter is inaccurate:
// the projection residual changes by O(uS) (interior projection |t| <= 1).
// The 256uS guard includes these errors, norm/normal construction and rotated
// vertex perturbations. The disk filter uses 256u*(16S²) for squared lengths.
// Divisions by poorly resolved GJK edges and uncertain signs use exact dyadics.
static constexpr double FP_GUARD = 128 * std::numeric_limits<double>::epsilon();
inline double roundoff(double scale) noexcept {
    return FP_GUARD * scale + 64 * std::numeric_limits<double>::denorm_min();
}
static constexpr int MAX_POLY_VERTS = 64;

inline int clamp_workers(int requested) noexcept {
    if (requested <= 0) return MAX_WORKERS_HARD_CAP;
    return std::min(MAX_WORKERS_HARD_CAP, std::max(1, requested));
}

} // namespace nonconvex_rsa
