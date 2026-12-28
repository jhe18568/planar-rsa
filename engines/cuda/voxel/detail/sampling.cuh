#pragma once

#include "geometry_math.cuh"
#include "../../include/philox.cuh"

#include <cstdint>

namespace rsa_voxel {

// ============================================================================
// Counter-Based Proposal Streams (SplitMix64 default + Philox-4x32-10)
// ============================================================================

enum class RngKind : uint8_t {
    SplitMix64 = 0,
    Philox4x32_10 = 1,
};

inline const char* rng_kind_name(RngKind kind) noexcept {
    return (kind == RngKind::Philox4x32_10) ? "philox" : "splitmix";
}

VX_HD VX_INLINE uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 128-bit collision-free Philox-4x32-10 counter bijection aligned with moat/moat_general:
//   key     = (lo32(seed), hi32(seed))
//   counter = (lo32(proposal_idx), hi32(proposal_idx), lo32(block_idx), hi32(block_idx))
// Returns two independent 64-bit words packed little-endian (w0 for even stream_id, w1 for odd).
VX_HD VX_INLINE void philox_u64_pair(
    uint64_t seed, uint64_t proposal_idx, uint64_t block_idx,
    uint64_t& w0, uint64_t& w1
) noexcept {
    uint32_t out[4];
    rsa::philox4x32_10(
        static_cast<uint32_t>(proposal_idx),
        static_cast<uint32_t>(proposal_idx >> 32),
        static_cast<uint32_t>(block_idx),
        static_cast<uint32_t>(block_idx >> 32),
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        out);
    w0 = (static_cast<uint64_t>(out[1]) << 32) | static_cast<uint64_t>(out[0]);
    w1 = (static_cast<uint64_t>(out[3]) << 32) | static_cast<uint64_t>(out[2]);
}

VX_HD VX_INLINE uint64_t cbrng_u64(
    uint64_t seed, uint64_t proposal_idx, uint64_t stream_id,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    if (rng == RngKind::Philox4x32_10) {
        uint64_t w0 = 0ULL, w1 = 0ULL;
        philox_u64_pair(seed, proposal_idx, stream_id >> 1, w0, w1);
        return (stream_id & 1ULL) ? w1 : w0;
    }
    const uint64_t key = seed ^
                         (proposal_idx * 0x9e3779b97f4a7c15ULL) ^
                         (stream_id * 0xbf58476d1ce4e5b9ULL);
    return splitmix64_mix(key);
}

// Exact dyadic uniform double in [0, 1) with 53-bit precision: m * 2^-53
VX_HD VX_INLINE double u64_to_unit_double(uint64_t u) noexcept {
    return static_cast<double>(u >> 11) * (1.0 / 9007199254740992.0);
}

VX_HD VX_INLINE uint64_t mul_high_u64(uint64_t a, uint64_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// For |t| <= 1 and 0 <= u <= 1, compare u*t^2 <= 1-u exactly.
// For 1/2 < u < 1 write u=m/2^53 and |t|=k*2^(e-52).
// Both sides are then nonnegative integers with at most three product limbs.
VX_HD VX_INLINE bool haar_accept(double t, double u) noexcept {
    if (u <= 0.5 || t == 0.0) return true;
    if (u == 1.0) return false;
    constexpr uint64_t hidden = uint64_t{1} << 52;
    const uint64_t tbits = rsa_iv::detail::d2u(t) & 0x7fffffffffffffffULL;
    const int e = static_cast<int>(tbits >> 52) - 1023;
    if (e < -27) return true; // u*t^2 < 2^-54 <= 1-u
    const uint64_t m = hidden | (rsa_iv::detail::d2u(u) & (hidden-1));
    const uint64_t k = hidden | (tbits & (hidden-1));
    const uint64_t lo2 = k*k, hi2 = mul_high_u64(k, k);
    const uint64_t low = lo2*m, carry = mul_high_u64(lo2, m);
    const uint64_t mid = hi2*m + carry;
    const uint64_t high = mul_high_u64(hi2, m) + (mid < carry);

    // Right side = (2^53-m) << (104-2*e). Overflow beyond 192 bits
    // means it exceeds the product. Its low 64-bit limb is always zero.
    const uint64_t gap = 2*hidden - m;
    const int shift = 104 - 2*e;
    uint64_t right_high, right_mid = 0;
    if (shift >= 128) {
        if (gap > (~uint64_t{0} >> (shift-128))) return true;
        right_high = gap << (shift-128);
    } else {
        right_high = gap >> (128-shift);
        right_mid = gap << (shift-64);
    }
    if (high != right_high) return high < right_high;
    if (mid != right_mid) return mid < right_mid;
    return low == 0;
}

// Unbiased fast index in [0, bound) using counter-based stream
VX_HD VX_INLINE uint64_t cbrng_index(
    uint64_t seed, uint64_t proposal_idx, uint64_t stream_id, uint64_t bound,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    if (bound <= 1ULL) return 0ULL;
    // Multiply-high with rejection of the incomplete residue range.
    const uint64_t threshold = (0ULL - bound) % bound;
    uint64_t salt = 0ULL;
    while (true) {
        const uint64_t x = cbrng_u64(seed, proposal_idx, stream_id + salt * 13ULL, rng);
        const uint64_t lo = x * bound;
        const uint64_t hi = mul_high_u64(x, bound);
        if (lo >= threshold) return hi;
        ++salt;
    }
}

} // namespace rsa_voxel
