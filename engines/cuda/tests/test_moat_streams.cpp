// Check both counter layouts. Published Philox test vectors are in test_moat_r2.
#include "../moat/moat_r2_kernels.cuh"
#include "../moat_general/moat_general_rain.cuh"
#include "../orchestrator/multi_gpu.hpp"

#include <cstdio>
#include <stdexcept>

static void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

// Reproduce the 2 MiB reference fixture without storing a binary blob.
// A 32-bit draw is zero-extended to 64 bits, then both results use little-endian order.
static void check_stream_digest() {
    rsa_devices::Sha256 digest;
    auto add = [&](uint64_t word) {
        uint8_t bytes[8];
        for (unsigned k = 0; k < 8; ++k) bytes[k] = static_cast<uint8_t>(word >> (8 * k));
        digest.update(bytes, sizeof(bytes));
    };
    for (uint64_t i = 0; i < 4096; ++i) {
        const auto seed = 0xef261e83204ab6f1ULL * i;
        const auto id = 0x9e3779b97f4a7c15ULL * i;
        moat_r2::MoatRng disk(seed, id, 0xf576b911u * static_cast<uint32_t>(i));
        moat_gen::ScopedPhilox tile(seed, id, 3 * i, i & 255, i & 15, i * 1024);
        for (int k = 0; k < 32; ++k) {
            add(disk.next_u64());
            add(k % 3 == 0 ? tile.next_u32() : tile.next_u64());
        }
        require(!disk.overflow && !tile.overflow, "unexpected stream exhaustion");
    }
    require(digest.hex_digest() == "888426f95880b5e565ff39f05f3a49216169cc8dbb01aa4de62e26bb499e0473",
            "reference stream digest changed");
}

int main() {
    check_stream_digest();
    constexpr uint64_t seed = 0x12345678abcdef01ULL;
    constexpr uint64_t id = 0xfedcba9876543210ULL;
    constexpr uint64_t disk_words[] = {
        0x312f4b0654113fabULL, 0x98d2d04b348caccbULL, 0x43633e7cf98fc010ULL,
        0xdf8a5a52e40517faULL, 0x1e848fa34e5b5fc1ULL};
    constexpr uint64_t tile_words[] = {
        0xa0c5199f8ed2885fULL, 0x80039b5b7b59819eULL, 0x176088f7e891e6e0ULL,
        0xb041e75972b424e8ULL, 0x4c523f13eab91665ULL};
    moat_r2::MoatRng disk(seed, id, 0x4321);
    moat_gen::ScopedPhilox tile(seed, id, 13001, 13, 7, 418127);
    auto mixed = tile;
    for (auto word : disk_words) require(disk.next_u64() == word, "disk stream changed");
    for (auto word : tile_words) require(tile.next_u64() == word, "tile stream changed");
    require(mixed.next_u32() == 0x8ed2885fu, "wrong half-word order");
    require(mixed.next_u64() == tile_words[1], "unaligned word pair");
    require(mixed.next_u64() == tile_words[2], "refill after mixed draws");

    // Both streams can yield the two words of their last block exactly once.
    moat_r2::MoatRng last(seed, id, 0);
    last.c0 = UINT32_MAX;
    moat_gen::ScopedPhilox end(seed, id, 0, 0, 0, 0);
    end.block_id = moat_gen::FIELD_BLOCK_MAX;
    for (int i = 0; i < 2; ++i) {
        last.next_u64();
        end.next_u64();
        require(!last.overflow && !end.overflow, "premature exhaustion");
    }
    require(last.next_u64() == 0 && last.overflow, "disk counter wrapped");
    require(end.next_u64() == 0 && end.overflow, "tile counter wrapped");
    std::puts("[PASS] Philox disk and tile streams, alignment and final blocks");
}
