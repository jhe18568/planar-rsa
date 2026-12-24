#pragma once

#include <cstdint>

// Counter permutation shared by the two production moat samplers. Counter
// assignment, word order and exhaustion remain the responsibility of each
// stream. The independent certificate checker keeps its own implementation.
namespace rsa {

#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
std::uint32_t mulhi32(std::uint32_t a, std::uint32_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * b) >> 32);
#endif
}

// Salmon et al. (SC'11), Philox-4x32-10.
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void philox4x32_10(std::uint32_t c0, std::uint32_t c1,
                   std::uint32_t c2, std::uint32_t c3,
                   std::uint32_t k0, std::uint32_t k1,
                   std::uint32_t out[4]) noexcept {
    constexpr std::uint32_t m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
    for (int round = 0; round < 10; ++round) {
        const auto hi0 = mulhi32(m0, c0);
        const auto hi1 = mulhi32(m1, c2);
        const std::uint32_t lo0 = m0 * c0;
        const std::uint32_t lo1 = m1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

} // namespace rsa
