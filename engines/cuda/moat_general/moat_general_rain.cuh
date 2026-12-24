#pragma once

// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// File 2: Immutable Zero-Overlap Tile/Slab Philox-4x32-10 Rain Engine
//
// Proposal generation:
//   - Fixed 64-bit Philox key + globally unique 64-bit pair_id
//   - Explicit packed 64-bit counter:
//       tile:14 | time_slab:8 | purpose:4 | object:22 | block:16
//   - Strict per-field overflow check (ZERO silent wraparound!)
//   - Invariant ZigZag tile bijection (tx, ty) -> tile_id in [0, 16383]
//     (expanding R_out NEVER alters tile_id of any existing tile!)
//   - Exact rejection Haar half-angle sampling:
//       chart s in {-1,+1} prob 1/2, t ~ U[-1,1], v ~ U[0,1],
//       accept iff v*(1 + t^2) < 1 (exact 192-bit integer arithmetic, ZERO trig!)
//   - Exact rational half-angle arm shift delta_half in Iv (ZERO trig!)
//
// NOTE: All FP64 Poisson / coordinate rain generation MUST run in FE_TONEAREST
//       (outside FpuRoundUpGuard on CPU) for bit-exact CPU == CUDA parity!
// ============================================================================

#include "../include/iv_math.cuh"
#include "../include/philox.cuh"
#include "moat_general_types.cuh"

#include <cmath>
#include <cstdint>

namespace moat_gen {

// ============================================================================
// 1. Purpose Tags & Strict Packed 64-Bit Counter Address
// ============================================================================

constexpr uint32_t PURPOSE_POISSON_COUNT = 0u; // Poisson count N_{tile, slab} (object = 0)
constexpr uint32_t PURPOSE_ARRIVAL_XYT   = 1u; // Arrival (x, y, t) for object = k
constexpr uint32_t PURPOSE_ARRIVAL_HAAR  = 2u; // Exact Haar half-angle (s, t_half) for object = k
constexpr uint32_t PURPOSE_FINISHER_RAIN = 3u; // Exact Haar-thinned future rain inside isolated C

constexpr uint32_t FIELD_TILE_MAX    = (1u << 14) - 1u; // 16383
constexpr uint32_t FIELD_SLAB_MAX    = (1u << 8)  - 1u; // 255
constexpr uint32_t FIELD_PURPOSE_MAX = (1u << 4)  - 1u; // 15
constexpr uint32_t FIELD_OBJECT_MAX  = (1u << 22) - 1u; // 4194303
constexpr uint32_t FIELD_BLOCK_MAX   = (1u << 16) - 1u; // 65535

// Invariant ZigZag bijection [-64, 63]^2 -> [0, 16383] (never depends on R_out!)
MG_HD MG_INLINE bool tile_coords_to_id(int32_t tx, int32_t ty, uint32_t& out_id) noexcept {
    if (tx < -64 || tx > 63 || ty < -64 || ty > 63) {
        out_id = 0u;
        return false;
    }
    const uint32_t ux = (tx >= 0) ? static_cast<uint32_t>(2 * tx)
                                  : static_cast<uint32_t>(-2 * tx - 1);
    const uint32_t uy = (ty >= 0) ? static_cast<uint32_t>(2 * ty)
                                  : static_cast<uint32_t>(-2 * ty - 1);
    out_id = (uy << 7) | ux;
    return true;
}

// Pack: tile:14 | time_slab:8 | purpose:4 | object:22 | block:16
MG_HD MG_INLINE bool pack_counter64(
    uint32_t tile_id, uint32_t time_slab, uint32_t purpose,
    uint32_t object_id, uint32_t block_id, uint64_t& out_addr
) noexcept {
    if (tile_id > FIELD_TILE_MAX || time_slab > FIELD_SLAB_MAX ||
        purpose > FIELD_PURPOSE_MAX || object_id > FIELD_OBJECT_MAX ||
        block_id > FIELD_BLOCK_MAX) {
        out_addr = 0ULL;
        return false;
    }
    out_addr = (static_cast<uint64_t>(tile_id)   << 50) |
               (static_cast<uint64_t>(time_slab) << 42) |
               (static_cast<uint64_t>(purpose)   << 38) |
               (static_cast<uint64_t>(object_id) << 16) |
               static_cast<uint64_t>(block_id);
    return true;
}

// ============================================================================
// 2. Canonical Philox-4x32-10 Bijection & Strict Overflow-Checked Stream
// ============================================================================

struct ScopedPhilox {
    uint32_t k0 = 0u, k1 = 0u;
    uint32_t c2 = 0u, c3 = 0u; // 64-bit pair_id
    uint64_t base_addr = 0ULL; // Packed upper 48 bits (block = 0)
    uint32_t block_id = 0u;
    uint32_t word_idx = 4u;    // 0..3 inside current Philox block; 4 = need next block
    uint32_t buf[4] = {0u, 0u, 0u, 0u};
    bool     block_exhausted = false;
    bool     overflow = false;

    MG_HD MG_INLINE ScopedPhilox(
        uint64_t seed_base, uint64_t pair_id,
        uint32_t tile_id, uint32_t time_slab, uint32_t purpose, uint32_t object_id
    ) noexcept
        : k0(static_cast<uint32_t>(seed_base)),
          k1(static_cast<uint32_t>(seed_base >> 32)),
          c2(static_cast<uint32_t>(pair_id)),
          c3(static_cast<uint32_t>(pair_id >> 32)),
          base_addr(0ULL),
          block_id(0u),
          word_idx(4u),
          block_exhausted(false),
          overflow(false) {
        if (!pack_counter64(tile_id, time_slab, purpose, object_id, 0u, base_addr)) {
            overflow = true;
        }
    }

    MG_HD MG_INLINE void refill() noexcept {
        if (overflow || block_exhausted) {
            overflow = true;
            return;
        }
        const uint64_t addr = base_addr | static_cast<uint64_t>(block_id);
        const uint32_t c0 = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
        const uint32_t c1 = static_cast<uint32_t>(addr >> 32);
        rsa::philox4x32_10(c0, c1, c2, c3, k0, k1, buf);
        word_idx = 0u;
        if (block_id == FIELD_BLOCK_MAX) {
            block_exhausted = true;
        } else {
            ++block_id;
        }
    }

    MG_HD MG_INLINE uint32_t next_u32() noexcept {
        if (overflow) return 0u;
        if (word_idx >= 4u) {
            refill();
            if (overflow) return 0u;
        }
        return buf[word_idx++];
    }

    MG_HD MG_INLINE uint64_t next_u64() noexcept {
        if (overflow) return 0ULL;
        // Align to 2-word boundary inside block so every u64 comes from (out[0],out[1]) or (out[2],out[3])
        if (word_idx == 1u || word_idx == 3u) ++word_idx;
        if (word_idx >= 4u) {
            refill();
            if (overflow) return 0ULL;
        }
        const uint64_t lo = static_cast<uint64_t>(buf[word_idx]);
        const uint64_t hi = static_cast<uint64_t>(buf[word_idx + 1u]);
        word_idx += 2u;
        return (hi << 32) | lo;
    }

    // Exact 53-bit dyadic uniform in [0, 1): m * 2^-53 (zero rounding in any mode!)
    MG_HD MG_INLINE double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }
};

// ============================================================================
// 3. Exact 192-bit Integer Haar Acceptance Test: v * (1 + t^2) < 1
//    For |t| <= 1 and 0 <= v < 1 (53-bit dyadic), exact strict inequality
//    v * t^2 < 1 - v with ZERO floating-point rounding dependence!
// ============================================================================

MG_HD MG_INLINE uint64_t mg_mulhi64(uint64_t a, uint64_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// Strict inequality v * (1 + t^2) < 1 for |t| <= 1, 0 <= v < 1.
MG_HD MG_INLINE bool haar_accept_strict(double t, double v) noexcept {
    if (v <= 0.0) return true;
    if (v >= 1.0) return false;
    if (t == 0.0) return true; // v * 1 < 1 holds since v < 1
    const double at = rsa_iv::detail::abs_d(t);
    if (at >= 1.0) {
        // |t| == 1 => v * 2 < 1 iff v < 0.5
        return (at == 1.0) && (v < 0.5);
    }
    if (v < 0.5) return true; // Since t^2 < 1, v*(1+t^2) < 0.5*2 = 1
    // Now 0.5 <= v < 1 and 0 < |t| < 1:
    // Write v = m * 2^-53 (2^52 <= m < 2^53), |t| = k * 2^(e - 52) (2^52 <= k < 2^53, e <= -1).
    // Need: m * k^2 * 2^(2e - 104) < (2^53 - m)  <==>  m * k^2 < (2^53 - m) << (104 - 2e).
    constexpr uint64_t hidden = uint64_t{1} << 52;
    const uint64_t tbits = rsa_iv::detail::d2u(at);
    const int e = static_cast<int>(tbits >> 52) - 1023; // <= -1
    if (e < -27) return true; // v*t^2 < 2^-54 < 2^-53 <= 1 - v
    const uint64_t vbits = rsa_iv::detail::d2u(v);
    const int ev = static_cast<int>(vbits >> 52) - 1023; // == -1 since 0.5 <= v < 1
    if (ev != -1) return (ev < -1);
    const uint64_t m = hidden | (vbits & (hidden - 1ULL)); // v = m * 2^-53
    const uint64_t k = hidden | (tbits & (hidden - 1ULL)); // |t| = k * 2^(e - 52)

    const uint64_t lo2 = k * k;
    const uint64_t hi2 = mg_mulhi64(k, k);
    const uint64_t carry = mg_mulhi64(lo2, m);
    const uint64_t mid = hi2 * m + carry;
    const uint64_t high = mg_mulhi64(hi2, m) + (mid < carry ? 1ULL : 0ULL);

    const uint64_t gap = (2ULL * hidden) - m; // 2^53 - m >= 1
    const int shift = 104 - 2 * e;            // >= 106
    uint64_t r_high = 0ULL, r_mid = 0ULL;
    if (shift >= 128) {
        const int s2 = shift - 128;
        if (s2 >= 64 || gap > (~uint64_t{0} >> s2)) return true;
        r_high = gap << s2;
    } else {
        r_high = gap >> (128 - shift);
        r_mid  = gap << (shift - 64);
    }
    if (high != r_high) return high < r_high;
    if (mid  != r_mid)  return mid  < r_mid;
    return false; // right_low == 0 and low >= 0 => lhs >= rhs (not strictly <)
}

// Draw exact Haar half-angle (chart_sign in {+1,-1}, t_half in [-1, 1]) via rejection:
//   1. Chart sign s in {+1, -1} with probability 1/2 (1 bit)
//   2. Repeat: t ~ U[-1, 1] (exact 53-bit dyadic), v ~ U[0, 1], accept iff v*(1 + t^2) < 1
// Expected draws = 4/pi ~= 1.273!
MG_HD MG_INLINE bool sample_haar_half_angle(
    ScopedPhilox& rng, int8_t& out_chart_sign, double& out_t_half
) noexcept {
    const uint64_t w_sign = rng.next_u64();
    if (rng.overflow) return false;
    out_chart_sign = (w_sign & 1ULL) ? int8_t(-1) : int8_t(+1);
    while (!rng.overflow) {
        // Exact dyadic in [-1, 1): 2 * u - 1 where u = m * 2^-53 => (2m - 2^53) * 2^-53
        // Note: 2.0 * u - 1.0 is 100% exact in IEEE-754 binary64 (Sterbenz / power-of-2 shift)!
        const uint64_t wt = rng.next_u64();
        const uint64_t wv = rng.next_u64();
        if (rng.overflow) return false;
        const double u = static_cast<double>(wt >> 11) * 0x1.0p-53;
        const double t = (2.0 * u) - 1.0; // exact in [-1, 1)
        const double v = static_cast<double>(wv >> 11) * 0x1.0p-53;
        if (haar_accept_strict(t, v)) {
            out_t_half = t;
            return true;
        }
    }
    return false;
}

// ============================================================================
// 4. Portable FP64 Poisson Sampler (Knuth + Hormann PTRS, runs in FE_TONEAREST)
// ============================================================================

namespace rain_math {

MG_HD MG_INLINE double exp_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::exp(x);
#else
    return std::exp(x);
#endif
}

MG_HD MG_INLINE double log_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::log(x);
#else
    return std::log(x);
#endif
}

MG_HD MG_INLINE double sqrt_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

MG_HD MG_INLINE double floor_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::floor(x);
#else
    return std::floor(x);
#endif
}

MG_HD MG_INLINE double ceil_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::ceil(x);
#else
    return std::ceil(x);
#endif
}

MG_HD MG_INLINE double log_factorial_fp64(uint64_t k) noexcept {
    switch (k) {
        case 0ULL:  return 0.0;
        case 1ULL:  return 0.0;
        case 2ULL:  return 0.69314718055994530942;
        case 3ULL:  return 1.79175946922805500081;
        case 4ULL:  return 3.17805383034794561965;
        case 5ULL:  return 4.78749174278204599425;
        case 6ULL:  return 6.57925121201010099506;
        case 7ULL:  return 8.52516136106541430017;
        case 8ULL:  return 10.6046029027452502284;
        case 9ULL:  return 12.8018274800814696112;
        case 10ULL: return 15.1044125730755152952;
        case 11ULL: return 17.5023078458738858393;
        case 12ULL: return 19.9872144956618861495;
        case 13ULL: return 22.5521638531234228856;
        case 14ULL: return 25.1912211827386815001;
        case 15ULL: return 27.8992713838408915661;
        case 16ULL: return 30.6718601060806728038;
        case 17ULL: return 33.5050734501368888840;
        case 18ULL: return 36.3954452080330535762;
        case 19ULL: return 39.3398841871994940362;
        case 20ULL: return 42.3356164607534850297;
        default: break;
    }
    const double n = static_cast<double>(k);
    const double inv = 1.0 / n;
    const double inv2 = inv * inv;
    return (n + 0.5) * log_d(n) - n + 0.91893853320467274178
         + inv * ((1.0 / 12.0)
         + inv2 * ((-1.0 / 360.0)
         + inv2 * ((1.0 / 1260.0)
         + inv2 * ((-1.0 / 1680.0)
         + inv2 * (1.0 / 1188.0)))));
}

MG_HD MG_INLINE double poisson_log_pmf_fp64(uint64_t k, double lambda) noexcept {
    const double kf = static_cast<double>(k);
    if (k <= 20ULL) {
        return (k == 0ULL) ? -lambda : (-lambda + kf * log_d(lambda) - log_factorial_fp64(k));
    }
    const double d = kf - lambda;
    const double r = d / lambda;
    double dev;
    if (rsa_iv::detail::abs_d(r) <= 0.125) {
        const double phi = r * r * (
            (1.0 / 2.0) - r * (
            (1.0 / 6.0) - r * (
            (1.0 / 12.0) - r * (
            (1.0 / 20.0) - r * (
            (1.0 / 30.0) - r * (
            (1.0 / 42.0) - r * (
            (1.0 / 56.0) - r * (
            (1.0 / 72.0) - r * (
            (1.0 / 90.0) - r * (
            (1.0 / 110.0) - r * (
            (1.0 / 132.0) - r * (
            (1.0 / 156.0) - r * (
            (1.0 / 182.0) - r * (
            (1.0 / 210.0) - r * (
            (1.0 / 240.0) - r * (1.0 / 272.0))))))))))))))));
        dev = lambda * phi;
    } else {
        dev = kf * log_d(kf / lambda) - d;
    }
    const double inv = 1.0 / kf;
    const double inv2 = inv * inv;
    const double stirling_tail = inv * ((1.0 / 12.0)
        + inv2 * ((-1.0 / 360.0)
        + inv2 * ((1.0 / 1260.0)
        + inv2 * ((-1.0 / 1680.0)
        + inv2 * (1.0 / 1188.0)))));
    return -dev - 0.5 * log_d(kf) - 0.91893853320467274178 - stirling_tail;
}

} // namespace rain_math

MG_HD MG_INLINE uint64_t sample_poisson_fp64(ScopedPhilox& rng, double lambda) noexcept {
    if (lambda <= 0.0 || rng.overflow) return 0ULL;
    if (lambda < 10.0) {
        const double L = rain_math::exp_d(-lambda);
        uint64_t k = 0ULL;
        double p = 1.0;
        do {
            ++k;
            p *= rng.uniform01();
            if (rng.overflow) return 0ULL;
        } while (p > L);
        return k - 1ULL;
    }
    const double slam = rain_math::sqrt_d(lambda);
    const double b = 0.931 + 2.53 * slam;
    const double a = -0.059 + 0.02483 * b;
    const double invalpha = 1.1239 + 1.1328 / (b - 3.4);
    const double vr = 0.9277 - 3.6224 / (b - 2.0);
    while (!rng.overflow) {
        const double U = rng.uniform01() - 0.5;
        const double V = rng.uniform01();
        if (rng.overflow) return 0ULL;
        const double us = 0.5 - rsa_iv::detail::abs_d(U);
        if (us <= 0.0) continue;
        const double kf = rain_math::floor_d((2.0 * a / us + b) * U + lambda + 0.43);
        if (!(kf >= 0.0 && kf < 0x1p64)) continue;
        const uint64_t k = static_cast<uint64_t>(kf);
        if (us >= 0.07 && V <= vr) return k;
        if (us < 0.013 && V > us) continue;
        if (V <= 0.0) return k;
        const double lhs = rain_math::log_d(V * invalpha / (a / (us * us) + b));
        const double rhs = rain_math::poisson_log_pmf_fp64(k, lambda);
        if (lhs <= rhs) return k;
    }
    return 0ULL;
}

// ============================================================================
// 5. Certified Exact Rational Arm Rotation Shift (delta_half) in Iv
//    Given rain half-angle (t, chart_sign) and fixed arm shift delta_half,
//    computes outward-rounded Iv enclosure of R_{phi + delta} = R_delta * R_phi!
//    MUST be called inside FpuRoundUpGuard on CPU (PTX directed rounding on GPU).
// ============================================================================

MG_HD MG_INLINE rsa_iv::IvSinCos arm_sincos_iv(
    double t_half, int chart_sign, double delta_half
) noexcept {
    const rsa_iv::IvSinCos base = rsa_iv::half_angle_sincos(rsa_iv::Iv(t_half), chart_sign);
    if (delta_half == 0.0) return base;
    const rsa_iv::IvSinCos dcs = rsa_iv::half_angle_sincos(rsa_iv::Iv(delta_half), +1);
    const rsa_iv::Iv c = rsa_iv::intersect(
        rsa_iv::sub(rsa_iv::mul(base.c, dcs.c), rsa_iv::mul(base.s, dcs.s)),
        rsa_iv::Iv(-1.0, 1.0));
    const rsa_iv::Iv s = rsa_iv::intersect(
        rsa_iv::add(rsa_iv::mul(base.s, dcs.c), rsa_iv::mul(base.c, dcs.s)),
        rsa_iv::Iv(-1.0, 1.0));
    return rsa_iv::IvSinCos{c, s};
}

// ============================================================================
// 6. Exact Dyadic Disk-Inclusion Test (x^2 + y^2 <= R^2, ZERO Rounding Error!)
//    100% exact for ALL finite IEEE-754 binary64 (x, y, R) in any rounding mode!
//    Prevents (prev(5), prev(12), prev(13)) prefix drop counterexample!
// ============================================================================

MG_HD MG_INLINE void decompose_pos_f64(double v, uint64_t& m, int& e) noexcept {
    const uint64_t bits = rsa_iv::detail::d2u(v);
    const uint32_t eb = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
    const uint64_t frac = bits & ((uint64_t{1} << 52) - 1ULL);
    if (eb == 0u) {
        m = frac;
        e = -1074;
        while ((m & (uint64_t{1} << 52)) == 0ULL) { m <<= 1; --e; }
    } else {
        m = (uint64_t{1} << 52) | frac;
        e = static_cast<int>(eb) - 1075;
    }
}

MG_HD MG_INLINE void u256_add_shifted_u128(
    uint64_t acc[4], uint64_t lo, uint64_t hi, int shift_left, bool& sticky
) noexcept {
    uint64_t w[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    if (shift_left >= 0) {
        const int ws = shift_left >> 6;
        const int bs = shift_left & 63;
        if (bs == 0) {
            if (ws < 4) w[ws] = lo;
            if (ws + 1 < 4) w[ws + 1] = hi;
        } else {
            if (ws < 4) w[ws] = lo << bs;
            if (ws + 1 < 4) w[ws + 1] = (hi << bs) | (lo >> (64 - bs));
            if (ws + 2 < 4) w[ws + 2] = hi >> (64 - bs);
        }
    } else {
        const int sr = -shift_left;
        if (sr >= 128) {
            if (lo != 0ULL || hi != 0ULL) sticky = true;
            return;
        } else if (sr >= 64) {
            const int b = sr - 64;
            if (lo != 0ULL) sticky = true;
            if (b > 0 && (hi & ((uint64_t{1} << b) - 1ULL)) != 0ULL) sticky = true;
            w[0] = hi >> b;
        } else {
            if ((lo & ((uint64_t{1} << sr) - 1ULL)) != 0ULL) sticky = true;
            w[0] = (lo >> sr) | (hi << (64 - sr));
            w[1] = hi >> sr;
        }
    }
    uint64_t carry = 0ULL;
    for (int i = 0; i < 4; ++i) {
        const uint64_t s1 = acc[i] + w[i];
        const uint64_t c1 = (s1 < acc[i]) ? 1ULL : 0ULL;
        const uint64_t s2 = s1 + carry;
        const uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        acc[i] = s2;
        carry = c1 + c2;
    }
}

MG_HD MG_INLINE bool point_in_closed_disk_exact(double x, double y, double R) noexcept {
    if (R < 0.0) return false;
    const double ax = rsa_iv::detail::abs_d(x);
    const double ay = rsa_iv::detail::abs_d(y);
    if (ax > R || ay > R) return false;
    if (ax == 0.0 || ay == 0.0) return true;
    // Fast certified guard for normal-range values (valid in ANY IEEE-754 rounding mode!)
    if (R >= 1e-100 && R <= 1e100) {
        const double s = ax * ax + ay * ay;
        const double r2 = R * R;
        if (s < r2 * (1.0 - 1e-12)) return true;
        if (s > r2 * (1.0 + 1e-12)) return false;
    }
    uint64_t mx = 0ULL, my = 0ULL, mr = 0ULL;
    int ex = 0, ey = 0, er = 0;
    decompose_pos_f64(ax, mx, ex);
    decompose_pos_f64(ay, my, ey);
    decompose_pos_f64(R,  mr, er);
    const int dx = 2 * (er - ex); // >= 0 since ax <= R
    const int dy = 2 * (er - ey); // >= 0 since ay <= R
    if (dx > 120 && dy > 120) return true; // x^2 + y^2 < 2^-117 * R^2 < R^2

    const uint64_t mx2_lo = mx * mx, mx2_hi = mg_mulhi64(mx, mx);
    const uint64_t my2_lo = my * my, my2_hi = mg_mulhi64(my, my);
    const uint64_t mr2_lo = mr * mr, mr2_hi = mg_mulhi64(mr, mr);

    // Compare scaled by 2^(128 - 2*er): rhs = mr^2 * 2^128 fits exactly in 234 < 256 bits!
    uint64_t lhs[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    const uint64_t rhs[4] = {0ULL, 0ULL, mr2_lo, mr2_hi};
    bool sticky = false;
    u256_add_shifted_u128(lhs, mx2_lo, mx2_hi, 128 - dx, sticky);
    u256_add_shifted_u128(lhs, my2_lo, my2_hi, 128 - dy, sticky);

    for (int i = 3; i >= 0; --i) {
        if (lhs[i] != rhs[i]) return lhs[i] < rhs[i];
    }
    // lhs == rhs as truncated integers; exact x^2 + y^2 <= R^2 iff NO non-zero fractional tail!
    return !sticky;
}

// ============================================================================
// 7. Immutable Slab Rain Generator + Deterministic In-Place Heapsort
//    Runs in FE_TONEAREST! Zero recursion, zero heap allocation!
//    Fixed-Philox 53-bit dyadic machine-pose rain model.
// ============================================================================

MG_HD MG_INLINE bool arrival_less(const RainArrival& a, const RainArrival& b) noexcept {
    if (a.time != b.time) return a.time < b.time;
    if (a.tile_id != b.tile_id) return a.tile_id < b.tile_id;
    return a.slab_obj < b.slab_obj;
}

MG_HD MG_INLINE void sort_arrivals_heapsort(RainArrival* arr, int n) noexcept {
    if (n <= 1) return;
    auto sift_down = [&](int root, int end) noexcept {
        while (true) {
            const int left = 2 * root + 1;
            if (left >= end) break;
            int largest = root;
            if (arrival_less(arr[largest], arr[left])) largest = left;
            const int right = left + 1;
            if (right < end && arrival_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const RainArrival tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    };
    for (int i = n / 2 - 1; i >= 0; --i) sift_down(i, n);
    for (int end = n - 1; end > 0; --end) {
        const RainArrival tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        sift_down(0, end);
    }
}

// Generate and time-sort ALL immutable rain arrivals in D = B_{R_out}(0) for one time slab
// [slab_idx * slab_dt, min((slab_idx+1) * slab_dt, T_1)).
// Sets error flags if any counter field or arrival buffer overflows.
MG_HD MG_NOINLINE int generate_slab_rain(
    uint64_t pair_id,
    uint32_t slab_idx,
    const MoatGenParams& params,
    RainArrival* out_arr,
    int max_arr,
    uint32_t& io_flags
) noexcept {
    if (slab_idx > FIELD_SLAB_MAX) {
        io_flags |= FLAG_SLAB_OVERFLOW;
        return 0;
    }
    const double S = params.tile_size;
    const double dt = params.slab_dt;
    const double t0 = static_cast<double>(slab_idx) * dt;
    const double lambda = S * S * dt;
    const double R_out = params.R_out;

    // Conservative tile index range guaranteed to cover closed B_{R_out}(0) even with FP division rounding
    const int32_t t_min = static_cast<int32_t>(rain_math::floor_d(-R_out / S)) - 1;
    const int32_t t_max = static_cast<int32_t>(rain_math::floor_d( R_out / S)) + 1;

    int count = 0;
    for (int32_t ty = t_min; ty <= t_max; ++ty) {
        const double y0 = static_cast<double>(ty) * S;
        const double y1 = y0 + S;
        const double dy_near = (y0 <= 0.0 && y1 >= 0.0) ? 0.0
                             : ((y1 < 0.0) ? -y1 : y0);
        if (dy_near > R_out) continue;

        for (int32_t tx = t_min; tx <= t_max; ++tx) {
            const double x0 = static_cast<double>(tx) * S;
            const double x1 = x0 + S;
            const double dx_near = (x0 <= 0.0 && x1 >= 0.0) ? 0.0
                                 : ((x1 < 0.0) ? -x1 : x0);
            // Exact dyadic tile-disk intersection test: NEVER drop any tile meeting closed B_{R_out}(0)!
            if (!point_in_closed_disk_exact(dx_near, dy_near, R_out)) continue;

            uint32_t tile_id = 0u;
            if (!tile_coords_to_id(tx, ty, tile_id)) {
                io_flags |= FLAG_TILE_OVERFLOW;
                return 0;
            }

            // 1. Draw Poisson count for (tile_id, slab_idx) with PURPOSE_POISSON_COUNT, object = 0
            ScopedPhilox rng_cnt(params.seed_base, pair_id, tile_id, slab_idx, PURPOSE_POISSON_COUNT, 0u);
            const uint64_t n_tile = sample_poisson_fp64(rng_cnt, lambda);
            if (rng_cnt.overflow) {
                io_flags |= FLAG_RNG_OVERFLOW;
                return 0;
            }
            if (n_tile > FIELD_OBJECT_MAX) {
                io_flags |= FLAG_RNG_OVERFLOW;
                return 0;
            }

            // 2. For each arrival k in [0, n_tile), draw (x, y, t) and Haar (s, t_half)
            //    from distinct zero-overlap addresses!
            for (uint32_t k = 0u; k < static_cast<uint32_t>(n_tile); ++k) {
                ScopedPhilox rng_xyt(params.seed_base, pair_id, tile_id, slab_idx, PURPOSE_ARRIVAL_XYT, k);
                const double ux = rng_xyt.uniform01();
                const double uy = rng_xyt.uniform01();
                const double ut = rng_xyt.uniform01();
                if (rng_xyt.overflow) {
                    io_flags |= FLAG_RNG_OVERFLOW;
                    return 0;
                }
                const double px = x0 + ux * S;
                const double py = y0 + uy * S;
                const double pt = t0 + ut * dt;

                // Restrict strictly to closed D = B_{R_out}(0) and t < T_1 using exact dyadic disk test!
                if (pt >= params.T_1) continue;
                if (!point_in_closed_disk_exact(px, py, R_out)) continue;

                // Draw Haar half-angle from its own zero-overlap PURPOSE_ARRIVAL_HAAR stream!
                ScopedPhilox rng_ang(params.seed_base, pair_id, tile_id, slab_idx, PURPOSE_ARRIVAL_HAAR, k);
                int8_t csgn = +1;
                double th = 0.0;
                if (!sample_haar_half_angle(rng_ang, csgn, th)) {
                    io_flags |= FLAG_RNG_OVERFLOW;
                    return 0;
                }

                if (count >= max_arr) {
                    io_flags |= FLAG_SLAB_ARRIVAL_CAP;
                    return 0;
                }
                RainArrival& a = out_arr[count++];
                a.time       = pt;
                a.x          = px;
                a.y          = py;
                a.t_half     = th;
                a.tile_id    = tile_id;
                a.slab_obj   = (slab_idx << 24) | (k & 0x00FFFFFFu);
                a.chart_sign = csgn;
            }
        }
    }

    sort_arrivals_heapsort(out_arr, count);
    return count;
}

} // namespace moat_gen
