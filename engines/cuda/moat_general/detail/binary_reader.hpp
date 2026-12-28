#pragma once

#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <sstream>
#include <string>

namespace {

// ============================================================================
// Standalone FIPS 180-4 SHA-256 & Binary Reader
// ============================================================================

std::string sha256_hex(Bytes data) {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    std::array<uint32_t, 8> st{
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto compress = [&](const uint8_t* blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(blk[4*i]) << 24) | (uint32_t(blk[4*i+1]) << 16) |
                   (uint32_t(blk[4*i+2]) << 8) | uint32_t(blk[4*i+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (std::rotr(x,7)^std::rotr(x,18)^(x>>3)) + w[i-7] + (std::rotr(y,17)^std::rotr(y,19)^(y>>10));
        }
        auto [a,b,c,d,e,f,g,h] = st;
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = h + (std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25)) + ((e&f)^(~e&g)) + K[i] + w[i];
            uint32_t t2 = (std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22)) + ((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
    };
    const size_t full = data.size() / 64, rem = data.size() % 64;
    for (size_t i = 0; i < full; ++i) compress(data.data() + 64 * i);
    std::array<uint8_t, 128> tail{};
    std::copy(data.begin() + 64 * full, data.end(), tail.begin());
    tail[rem] = 0x80u;
    const size_t last = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8ULL;
    for (int i = 0; i < 8; ++i) tail[last - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    compress(tail.data());
    if (last == 128) compress(tail.data() + 64);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t v : st) oss << std::setw(8) << v;
    return oss.str();
}

struct BinReader {
    Bytes buf;
    size_t pos = 0;
    Bytes take(size_t n) {
        require(pos + n <= buf.size(), "unexpected EOF in MGCRT001");
        Bytes s = buf.subspan(pos, n);
        pos += n;
        return s;
    }
    uint8_t  u8()  { return take(1)[0]; }
    uint16_t u16() { auto s = take(2); return uint16_t(s[0]) | (uint16_t(s[1]) << 8); }
    uint32_t u32() {
        auto s = take(4);
        return uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16) | (uint32_t(s[3]) << 24);
    }
    int32_t  i32() { return static_cast<int32_t>(u32()); }
    uint64_t u64() { uint64_t lo = u32(); uint64_t hi = u32(); return lo | (hi << 32); }
    double   f64() { return std::bit_cast<double>(u64()); }
    std::string cstr64() {
        auto s = take(64);
        size_t len = 0;
        while (len < 64 && s[len] != 0) ++len;
        return std::string(reinterpret_cast<const char*>(s.data()), len);
    }
};

uint32_t u32at(Bytes b, size_t j) {
    return uint32_t(b[j]) | (uint32_t(b[j+1]) << 8) | (uint32_t(b[j+2]) << 16) | (uint32_t(b[j+3]) << 24);
}
uint64_t u64at(Bytes b, size_t j) { return u32at(b, j) | (uint64_t(u32at(b, j+4)) << 32); }
double   f64at(Bytes b, size_t j) { return std::bit_cast<double>(u64at(b, j)); }

} // namespace
