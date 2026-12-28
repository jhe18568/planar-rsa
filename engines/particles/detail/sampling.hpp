#pragma once

#include <cstdint>

namespace sphero_rsa {

// ============================================================================
// Deterministic SplitMix64 PRNG
// ============================================================================

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) noexcept : state(seed) {}
    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline uint64_t uniform_u64(uint64_t bound) noexcept {
        if (bound <= 1) return 0;
        // Lemire / rejection-free-enough fast unbiased mod via rejection
        uint64_t limit = UINT64_MAX - (UINT64_MAX % bound);
        uint64_t r;
        do { r = next_u64(); } while (r >= limit);
        return r % bound;
    }
};

} // namespace sphero_rsa
