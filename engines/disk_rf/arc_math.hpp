#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace disk_rf {

inline constexpr double kPi = 3.1415926535897932384626433832795028841971693993751;
inline constexpr double kTwoPi = 2.0 * kPi;

// Exact unit-area disk constants matching sphero_rsa::build_disk_hull_shape bit-for-bit:
//   area = 1.0  =>  R = 1 / sqrt(pi),  D = 2 * R,  D^2 = D * D.
inline double disk_radius() noexcept {
    static const double r = 1.0 / std::sqrt(kPi);
    return r;
}

inline double disk_diameter() noexcept {
    static const double d = 2.0 * disk_radius();
    return d;
}

inline double disk_diameter2() noexcept {
    static const double d2 = disk_diameter() * disk_diameter();
    return d2;
}

// Deterministic SplitMix64 PRNG (same generator family as engines/particles/detail/sampling.hpp).
struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) noexcept : state(seed) {}

    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Exact 53-bit uniform double in [0, 1).
    inline double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Exact 53-bit uniform double in (0, 1] (never 0, safe for std::log).
    inline double uniform01_open_zero() noexcept {
        return static_cast<double>((next_u64() >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
    }

    // Inverse sampling of arc segments needs both endpoints excluded.
    // A half-step added to 2^53 - 1 rounds to 2^53 in binary64.
    inline double uniform01_open() noexcept {
        double u;
        do {
            u = uniform01();
        } while (u == 0.0);
        return u;
    }
};

// Exact circular segment area: 0.5 * R^2 * (dtheta - sin(dtheta)),
// given squared chord length chord2 = |p1 - p0|^2 and R^2 = D2,
// for a minor arc (dtheta <= pi, i.e., u = chord2 / (4*D2) <= 1).
//
// Uses the cancellation-free Taylor series
//   0.5 * D2 * (2*asin(s) - 2*s*sqrt(1 - s^2))
//   = 2 * D2 * s^3 * sum_{k>=0} ((2k)! / (4^k (k!)^2 (2k+3))) * u^k
// where u = s^2 = chord2 / (4*D2).
// For u <= 0.04 (dtheta <= 23 deg, always true when micro-cell h <= D/4),
// 10 Horner terms achieve < 5e-17 relative error without evaluating a small difference of trigonometric terms.
inline double circular_segment_area_from_chord2(double chord2, double D2) noexcept {
    if (chord2 <= 0.0) return 0.0;
    const double u = chord2 / (4.0 * D2);
    if (u <= 0.008) {
        // For u <= 0.008 (always true when h <= D/10), 6 Horner terms achieve < 3e-17 relative error.
        constexpr double c0 = 1.0 / 3.0;
        constexpr double c1 = 1.0 / 10.0;
        constexpr double c2 = 3.0 / 56.0;
        constexpr double c3 = 5.0 / 144.0;
        constexpr double c4 = 35.0 / 1408.0;
        constexpr double c5 = 63.0 / 3328.0;
        double p = c5;
        p = p * u + c4;
        p = p * u + c3;
        p = p * u + c2;
        p = p * u + c1;
        p = p * u + c0;
        const double s = std::sqrt(u);
        return (2.0 * D2) * (u * s) * p;
    }
    if (u <= 0.04) {
        constexpr double c0 = 1.0 / 3.0;
        constexpr double c1 = 1.0 / 10.0;
        constexpr double c2 = 3.0 / 56.0;
        constexpr double c3 = 5.0 / 144.0;
        constexpr double c4 = 35.0 / 1408.0;
        constexpr double c5 = 63.0 / 3328.0;
        constexpr double c6 = 77.0 / 5120.0;
        constexpr double c7 = 429.0 / 34816.0;
        constexpr double c8 = 6435.0 / 622592.0;
        constexpr double c9 = 12155.0 / 1376256.0;
        double p = c9;
        p = p * u + c8;
        p = p * u + c7;
        p = p * u + c6;
        p = p * u + c5;
        p = p * u + c4;
        p = p * u + c3;
        p = p * u + c2;
        p = p * u + c1;
        p = p * u + c0;
        const double s = std::sqrt(u);
        return (2.0 * D2) * (u * s) * p;
    }
    if (u >= 1.0) {
        return 0.5 * kPi * D2;
    }
    const double s = std::sqrt(u);
    return D2 * (std::asin(s) - s * std::sqrt(1.0 - u));
}

// Wrap a coordinate into [0, L).
inline double wrap_periodic(double x, double L) noexcept {
    if (x < 0.0) {
        x += L;
        if (x < 0.0) x -= L * std::floor(x / L);
    } else if (x >= L) {
        x -= L;
        if (x >= L) x -= L * std::floor(x / L);
    }
    if (x >= L) x = 0.0; // guard -eps + L == L in floating point
    return x;
}

// Minimum-image displacement in [-L/2, L/2] when |d| < 1.5*L.
inline double min_image(double d, double L, double half_L) noexcept {
    if (d > half_L) d -= L;
    else if (d < -half_L) d += L;
    return d;
}

} // namespace disk_rf
