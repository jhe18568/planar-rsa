#pragma once

#include <cstdint>

namespace nonconvex_rsa {

// ============================================================================
// Deterministic Per-Task SplitMix64 + xoshiro256** PRNG (Bitwise 1T == 4T)
// ============================================================================

struct Rng64 {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng64(uint64_t seed) noexcept {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(const uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline uint64_t uniform_u64(uint64_t bound) noexcept {
        // Lemire unbiased multiplication
        __uint128_t m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(bound);
        uint64_t l = static_cast<uint64_t>(m);
        if (l < bound) {
            uint64_t t = -bound % bound;
            while (l < t) {
                m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(bound);
                l = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }
};

} // namespace nonconvex_rsa
