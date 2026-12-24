// ============================================================================
// Independent Zero-Shared-Code FLINT 3.3.1 Arb Cold Verifier
//           for General-Shape Infinite-Plane Moat Receipts ("MGCRT001")
//
// ZERO headers shared with moat_general/ or cuda/!
// Independently verifies in FLINT 3.3.1 (arb_t + fmpq_t, 128->256->512-bit):
//   1. SHA-256 footer integrity of the binary MGCRT001 receipt file
//   2. Frozen shape identity, bit-exact arc/capsule tables, Arb r_max/r_in,
//      asymmetry (2-chart necessity), and Arb actual area enclosure [A_lo, A_hi]
//   3. Immutable zero-overlap tile/slab Philox-4x32-10 rain regeneration,
//      exact 192-bit integer Haar rejection, exact rational delta_half rotation
//   4. Soundness of 3-state {R, A, U} causal prefix (including tight M(p)+R_*<=R_out)
//   5. DIRECT_STRICT: exact non-periodic dyadic trie partition completeness over
//      [-B_root, B_root]^2 x S^1 + Arb verification of every OutOfWindow,
//      SingleOwner, and FourCornerConvex leaf (fixed (pa,pb) for C-ring!)
//   6. ISOLATED_ACTIVE / FINISHED_STRICT: exact 4-condition Isolation Theorem
//      in Arb (tile partition completeness, window coverage, exterior safety,
//      U-disjointness, surviving-voxel disjointness, moat-leaf witnesses) +
//      step-by-step bit-exact finisher replay (SPLIT/ELIM/CLEAR/DRAW) in Arb!
//   7. Exact integer L_int, U_int and density interval [X_lo, X_hi] soundness.
//
// Build:
//   make cold-verifier
// ============================================================================

#include <flint/arb.h>
#include <flint/arf.h>
#include <flint/fmpq.h>
#include <flint/fmpz.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
using Bytes = std::span<const uint8_t>;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// ============================================================================
// 1. FLINT Exact Rational (Q) & Adaptive-Precision Arb Ball (B) Wrappers
// ============================================================================

struct Q {
    fmpq_t v;
    Q() { fmpq_init(v); }
    explicit Q(double d) : Q() {
        require(std::isfinite(d), "nonfinite rational input");
        arf_t a; arf_init(a);
        arf_set_d(a, d);
        arf_get_fmpq(v, a);
        arf_clear(a);
    }
    Q(const Q& o) : Q() { fmpq_set(v, o.v); }
    Q(Q&& o) noexcept : Q() { fmpq_swap(v, o.v); }
    Q& operator=(Q o) noexcept { fmpq_swap(v, o.v); return *this; }
    ~Q() { fmpq_clear(v); }
};
Q operator+(const Q& a, const Q& b) { Q r; fmpq_add(r.v, a.v, b.v); return r; }
Q operator-(const Q& a, const Q& b) { Q r; fmpq_sub(r.v, a.v, b.v); return r; }
Q operator*(const Q& a, const Q& b) { Q r; fmpq_mul(r.v, a.v, b.v); return r; }
Q operator/(const Q& a, const Q& b) { require(!fmpq_is_zero(b.v), "zero Q divisor"); Q r; fmpq_div(r.v, a.v, b.v); return r; }
Q operator-(const Q& a) { Q r; fmpq_neg(r.v, a.v); return r; }
bool operator<(const Q& a, const Q& b)  { return fmpq_cmp(a.v, b.v) < 0; }
bool operator>=(const Q& a, const Q& b) { return !(a < b); }
bool operator==(const Q& a, const Q& b) { return fmpq_equal(a.v, b.v); }

thread_local slong g_prec = 128;

struct B {
    arb_t v;
    B() { arb_init(v); }
    explicit B(double d) : B() { arb_set_d(v, d); }
    B(const Q& q, slong p) : B() { arb_set_fmpq(v, q.v, p); }
    B(const B& o) : B() { arb_set(v, o.v); }
    B(B&& o) noexcept : B() { arb_swap(v, o.v); }
    B& operator=(B o) noexcept { arb_swap(v, o.v); return *this; }
    ~B() { arb_clear(v); }
};
B operator+(const B& a, const B& b) { B r; arb_add(r.v, a.v, b.v, g_prec); return r; }
B operator-(const B& a, const B& b) { B r; arb_sub(r.v, a.v, b.v, g_prec); return r; }
B operator*(const B& a, const B& b) { B r; arb_mul(r.v, a.v, b.v, g_prec); return r; }
B operator/(const B& a, const B& b) { B r; arb_div(r.v, a.v, b.v, g_prec); return r; }
B operator-(const B& a) { B r; arb_neg(r.v, a.v); return r; }
B sqrt_b(const B& a) { B r; arb_sqrt(r.v, a.v, g_prec); return r; }
B hypot_b(const B& a, const B& b) { B r; arb_hypot(r.v, a.v, b.v, g_prec); return r; }
B abs_b(const B& a)  { B r; arb_abs(r.v, a.v); return r; }
B max_b(const B& a, const B& b) { B r; arb_max(r.v, a.v, b.v, g_prec); return r; }
B min_b(const B& a, const B& b) { B r; arb_min(r.v, a.v, b.v, g_prec); return r; }
B pi_b() { B r; arb_const_pi(r.v, g_prec); return r; }
bool operator<(const B& a, const B& b)  { return arb_lt(a.v, b.v); }
bool operator>(const B& a, const B& b)  { return arb_gt(a.v, b.v); }
bool operator<=(const B& a, const B& b) { return arb_le(a.v, b.v); }
bool operator>=(const B& a, const B& b) { return arb_ge(a.v, b.v); }

double arb_directed(const B& v, bool upper) {
    arf_t bnd; arf_init(bnd);
    if (upper) arb_get_ubound_arf(bnd, v.v, g_prec);
    else       arb_get_lbound_arf(bnd, v.v, g_prec);
    const double d = arf_get_d(bnd, upper ? ARF_RND_CEIL : ARF_RND_FLOOR);
    arf_clear(bnd);
    return d;
}

double arb_mid_d(const B& v) {
    return arf_get_d(arb_midref(v.v), ARF_RND_NEAR);
}

template <class T> struct V2 { T x, y; };
template <class T> V2<T> operator+(const V2<T>& a, const V2<T>& b) { return {a.x + b.x, a.y + b.y}; }
template <class T> V2<T> operator-(const V2<T>& a, const V2<T>& b) { return {a.x - b.x, a.y - b.y}; }
template <class T> V2<T> operator-(const V2<T>& a) { return {-a.x, -a.y}; }
template <class T> T dot(const V2<T>& a, const V2<T>& b) { return a.x * b.x + a.y * b.y; }
template <class T> T cross(const V2<T>& a, const V2<T>& b) { return a.x * b.y - a.y * b.x; }
template <class T> T norm2(const V2<T>& a) { return dot(a, a); }
B norm_b(const V2<B>& a) { return hypot_b(a.x, a.y); }
template <class T> V2<T> rot(const V2<T>& p, const V2<T>& cs) {
    return {cs.x * p.x - cs.y * p.y, cs.y * p.x + cs.x * p.y};
}
template <class T> V2<T> half_angle_rot(const T& t, int chart) {
    T tt = t * t, den = T(1) + tt;
    V2<T> cs{(T(1) - tt) / den, (t + t) / den};
    return (chart == 1) ? cs : -cs;
}
template <class T> V2<T> compose_rot(const V2<T>& a, const V2<T>& b) {
    return {a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y};
}
template <class T> V2<T> arm_rot(const T& t, int chart, const T& delta_half) {
    const V2<T> base = half_angle_rot(t, chart);
    if constexpr (std::is_same_v<T, Q>) {
        if (fmpq_is_zero(delta_half.v)) return base;
    }
    return compose_rot(base, half_angle_rot(delta_half, +1));
}

// ============================================================================
// 2. Standalone FIPS 180-4 SHA-256 & Binary Reader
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

// ============================================================================
// 3. Independent Frozen Shape Whitelist & FLINT Arb Geometry/Area Proofs
// ============================================================================

struct FrozenPiece { double x, y, r, start; };
struct Capsule { V2<double> a, b; double r; };
struct Arc { double x, y, r, lo, hi; };

constexpr double FROZEN_FINAL_ANGLE = 0x1.921fb54442d18p+2;

static constexpr FrozenPiece DISK_PIECES[5] = {
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0.0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.e28c731eb6950p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+2},
};

static constexpr FrozenPiece CKK_PIECES[7] = {
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0.0},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.15731754a1821p-2},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.921fb54442d18p+0},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.6f715259aea14p+1},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.e5507120096dcp+1},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.2d97c7f3321d2p+2},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.5fdbbe9bba775p+2},
};

static constexpr FrozenPiece VC8_PIECES[10] = {
    {0x1.cbe924d335668p-3, -0x1.5e2f24811aa73p-2, 0x1.07fa6d903d25ap-2, 0.0},
    {-0x1.684bb3b65112ep+3, -0x1.857f6337498aap+1, 0x1.81c2312541165p+3, 0x1.d916872b020c2p-3},
    {-0x1.139249f234082p-4, 0x1.1be5d286d00b3p-1, 0x1.3236f9f93cb0cp-2, 0x1.3e76c8b439581p-2},
    {0x1.07fa6d903d25ap-54, 0x1.63350ff0baf87p-1, 0x1.27a7d6defcce0p-3, 0x1.1eec82110f9e5p+0},
    {0x1.139249f234088p-4, 0x1.1be5d286d00b3p-1, 0x1.3236f9f93cb0cp-2, 0x1.02a9743bbb026p+1},
    {0x1.684bb3b65112fp+3, -0x1.857f6337498acp+1, 0x1.81c2312541165p+3, 0x1.6a50dc2dbba68p+1},
    {-0x1.cbe924d33566ap-3, -0x1.5e2f24811aa84p-2, 0x1.07fa6d903d25ap-2, 0x1.748e4cd192b0cp+1},
    {-0x1.cbe924d33566ap-3, -0x1.5e2f24811aa84p-2, 0x1.07fa6d903d25ap-2, 0x1.d9ca737ab3c77p+1},
    {0x1.49f908f44c6f0p-51, 0x1.53132051e8c33p-1, 0x1.496d671b5c17bp+0, 0x1.1f834d11ea6f1p+2},
    {0x1.cbe924d335668p-3, -0x1.5e2f24811aa73p-2, 0x1.07fa6d903d25ap-2, 0x1.3bac42d479cb3p+2},
};

static constexpr FrozenPiece F6_KS_PIECES[25] = {
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x0p+0},
    {0x1.af56eb3ff11e4p-3, -0x1.50cc4840459d7p-3, 0x1.0671ddc32598p-2, 0x1.6872b020c49ep-7},
    {-0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607ap+0, 0x1.d7e23d1924f0bp+2, 0x1.d916872b020c5p-3},
    {0x1.1b10d81f22747p-5, 0x1.816448c01ce25p-2, 0x1.1fecc411be5ebp-2, 0x1.3e76c8b439581p-2},
    {-0x1.ce77dff9598fbp+0, -0x1.68df7ac8641f4p-1, 0x1.3547780d2fc03p+1, 0x1.0fdf3b645a1cbp-1},
    {-0x1.058930268980ep-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.6ec2067324a6bp-5, 0x1.128cafa9dcfd4p-1, 0x1.0ae75faa80546p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.12276f88e3913p-8, 0x1.3d918c2e30e83p-1, 0x1.56b5000786d6ap-3, 0x1.1eec82110f9e5p+0},
    {0x1.082c80a017a83p-54, 0x1.4bbd7a6dde559p-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {0x1.12276f88e39d8p-8, 0x1.3d918c2e30e84p-1, 0x1.56b5000786d6ap-3, 0x1.b8861baaa937fp+0},
    {0x1.6ec2067324a83p-5, 0x1.128cafa9dcfd5p-1, 0x1.0ae75faa80546p-2, 0x1.02a9743bbb026p+1},
    {0x1.0589302689816p-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.ce77dff9598fdp+0, -0x1.68df7ac8641f2p-1, 0x1.3547780d2fc03p+1, 0x1.43ea75c755402p+1},
    {-0x1.1b10d81f2274ep-5, 0x1.816448c01ce23p-2, 0x1.1fecc411be5ebp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607dp+0, 0x1.d7e23d1924f0bp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.af56eb3ff11dep-3, -0x1.50cc4840459f9p-3, 0x1.0671ddc32598p-2, 0x1.748e4cd192b0cp+1},
    {0x1.eab73a775b2d1p+0, -0x1.80ba45f8fce27p-3, 0x1.31237f6d36ecbp+1, 0x1.90b74294220cep+1},
    {-0x1.b47c7e5ba8c8ap-3, -0x1.5719742e6ee16p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.edf0ea0b209edp-4, -0x1.6333e3fd06dd6p-3, 0x1.bd81a90ad7ec2p-2, 0x1.0c5019deb73bep+2},
    {0x1.e7afa121624bep-7, 0x1.bac3426c72b83p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.082c80a017a83p-54, 0x1.f9557a071658p-3, 0x1.bd3e457d1c265p-1, 0x1.28790fa14698p+2},
    {-0x1.e7afa1216247bp-7, 0x1.bac3426c72b85p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.32b680451da24p+2},
    {0x1.edf0ea0b209e9p-4, -0x1.6333e3fd06ddap-3, 0x1.bd81a90ad7ec2p-2, 0x1.3bac42d479cb3p+2},
    {0x1.b47c7e5ba8c84p-3, -0x1.5719742e6ee1ap-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece F6_KC_PIECES[25] = {
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x0p+0},
    {0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709ep-2, 0x1.6872b020c49ep-7},
    {-0x1.f2dc86e947831p+1, -0x1.385df11c56509p+0, 0x1.215f741fc865p+2, 0x1.d916872b020c5p-3},
    {0x1.3ad0dbafc000ep-3, 0x1.4fb01a9f4d60ep-4, 0x1.10a306af62b44p-2, 0x1.3e76c8b439581p-2},
    {-0x1.57a5c62e3ffa7p+2, -0x1.94afb6895b813p+1, 0x1.aaf8ffbb6a19cp+2, 0x1.0fdf3b645a1cbp-1},
    {-0x1.21c98ea16818cp-3, 0x1.000fa88317543p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.14c2dc79e9911p-3, 0x1.038e8bb2e553dp-1, 0x1.1e038c6572e96p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.c5c6980003dfp-4, 0x1.1d5e43357e14p-1, 0x1.c95e0c693654bp-3, 0x1.1eec82110f9e5p+0},
    {-0x1.925f331659328p-4, 0x1.47e20df4865cp-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {-0x1.8ca90b6e29cap-4, 0x1.4328be89f7379p-1, 0x1.307ca691a1acbp-3, 0x1.b8861baaa937fp+0},
    {-0x1.28e9ea7a5a86fp-4, 0x1.295907075e776p-1, 0x1.a325b2f3512abp-3, 0x1.02a9743bbb026p+1},
    {-0x1.f38b1d9ba7f7p-7, 0x1.09e30a59207b1p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.219c06d8dcafdp-1, 0x1.cc99a5c170ep-4, 0x1.fee52ba7e3bc2p-1, 0x1.43ea75c755402p+1},
    {-0x1.89992f8afbd05p-5, 0x1.e43228e0a8981p-2, 0x1.25055887dcecdp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.003197f30bc9ep+2, -0x1.a898d11c42014p-1, 0x1.22a5993d50088p+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.3abe5237a40ecp-3, 0x1.2fd7cf1a9e5a9p-3, 0x1.15bb9b2581426p-2, 0x1.748e4cd192b0cp+1},
    {0x1.8ea39f55c5dc1p+2, 0x1.401babe0f1243p-4, 0x1.a9db9f41936aap+2, 0x1.90b74294220cep+1},
    {-0x1.4a2f0b8acb0fp-3, -0x1.742e089d95079p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.0b03086e183bep-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d0ap-2, 0x1.0c5019deb73bep+2},
    {-0x1.922a4a4c6b0bep-5, 0x1.b9a322e9e09fbp-5, 0x1.5de3f080ac11ap-1, 0x1.1f834d11ea6f1p+2},
    {-0x1.bace42648891dp-5, -0x1.0523ae0cce04bp-7, 0x1.3e1b2981dc0abp-1, 0x1.28790fa14698p+2},
    {-0x1.9448fd9ec9245p-4, 0x1.19103965281a6p-1, 0x1.2e15143b96246p+0, 0x1.32b680451da24p+2},
    {-0x1.1d6047a338cc5p-6, 0x1.7bd10d1445d47p-3, 0x1.9d757e7e4c1f7p-1, 0x1.3bac42d479cb3p+2},
    {0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece F6_KCM_PIECES[25] = {
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x0p+0},
    {0x1.3abe5237a40e9p-3, 0x1.2fd7cf1a9e5a6p-3, 0x1.15bb9b2581425p-2, 0x1.6872b020c4ap-7},
    {-0x1.003197f30bc9dp+2, -0x1.a898d11c42013p-1, 0x1.22a5993d50087p+2, 0x1.d916872b020cp-3},
    {0x1.89992f8afbcfbp-5, 0x1.e43228e0a897ep-2, 0x1.25055887dceccp-2, 0x1.3e76c8b43958p-2},
    {-0x1.219c06d8dcafdp-1, 0x1.cc99a5c170dfbp-4, 0x1.fee52ba7e3bcp-1, 0x1.0fdf3b645a1c8p-1},
    {0x1.f38b1d9ba7f4cp-7, 0x1.09e30a59207bp-1, 0x1.2791a2c2ec33dp-2, 0x1.38d4fdf3b6458p-1},
    {0x1.28e9ea7a5a86ap-4, 0x1.295907075e775p-1, 0x1.a325b2f3512aap-3, 0x1.a43f6a8885a3p-1},
    {0x1.8ca90b6e29c9bp-4, 0x1.4328be89f7377p-1, 0x1.307ca691a1acap-3, 0x1.1eec82110f9e4p+0},
    {0x1.925f331659323p-4, 0x1.47e20df4865bep-1, 0x1.1d6079d6af17ap-3, 0x1.6bb94edddc6b1p+0},
    {0x1.c5c6980003deap-4, 0x1.1d5e43357e13fp-1, 0x1.c95e0c6936549p-3, 0x1.b8861baaa937ep+0},
    {0x1.14c2dc79e990ep-3, 0x1.038e8bb2e553cp-1, 0x1.1e038c6572e95p-2, 0x1.02a9743bbb026p+1},
    {0x1.21c98ea168189p-3, 0x1.000fa88317542p-1, 0x1.2791a2c2ec33dp-2, 0x1.290fdaa22168cp+1},
    {0x1.57a5c62e3ffa5p+2, -0x1.94afb6895b812p+1, 0x1.aaf8ffbb6a19bp+2, 0x1.43ea75c755402p+1},
    {-0x1.3ad0dbafc000fp-3, 0x1.4fb01a9f4d609p-4, 0x1.10a306af62b43p-2, 0x1.4e27e66b2c4a5p+1},
    {0x1.f2dc86e94782fp+1, -0x1.385df11c56508p+0, 0x1.215f741fc864fp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709dp-2, 0x1.748e4cd192b0cp+1},
    {0x1.cc99042779df1p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1271p-1, 0x1.90b74294220cep+1},
    {-0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef858p-3, 0x1.9af4b337f9172p+1},
    {0x1.1d6047a338cb2p-6, 0x1.7bd10d1445d43p-3, 0x1.9d757e7e4c1f6p-1, 0x1.0c5019deb73bep+2},
    {0x1.9448fd9ec924p-4, 0x1.19103965281a5p-1, 0x1.2e15143b96245p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.bace426488913p-5, -0x1.0523ae0cce062p-7, 0x1.3e1b2981dc0aap-1, 0x1.28790fa14698p+2},
    {0x1.922a4a4c6b0b4p-5, 0x1.b9a322e9e09f4p-5, 0x1.5de3f080ac118p-1, 0x1.32b680451da24p+2},
    {0x1.0b03086e183bbp-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d09p-2, 0x1.3bac42d479cb3p+2},
    {0x1.4a2f0b8acb0ecp-3, -0x1.742e089d95078p-2, 0x1.fd99fe23ef858p-3, 0x1.4edf7607acfe6p+2},
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x1.8db5364a67aebp+2},
};

static constexpr double Q1000_RADIUS = 0x1.79bdbd9c8e5e5p-3;
static constexpr Capsule Q1000_CAPSULES[36] = {
    {{0x1.da298aa9479c6p-2, 0x1.79bdbd9c8e5e6p-2}, {0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, Q1000_RADIUS},
    {{0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, {0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, Q1000_RADIUS},
    {{0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, {0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, Q1000_RADIUS},
    {{0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, {0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, Q1000_RADIUS},
    {{0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, {0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, Q1000_RADIUS},
    {{0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, {0x1.da298aa9479c4p-2, -0x1.79bdbd9c8e5e5p-2}, Q1000_RADIUS},
    {{0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, {0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, Q1000_RADIUS},
    {{0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, {0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, Q1000_RADIUS},
    {{0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, {0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, Q1000_RADIUS},
    {{0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, {0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, Q1000_RADIUS},
    {{0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, {0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, Q1000_RADIUS},
    {{0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, {0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, Q1000_RADIUS},
    {{0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, {-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, Q1000_RADIUS},
    {{-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, {-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, Q1000_RADIUS},
    {{-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, {-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, Q1000_RADIUS},
    {{0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, {0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, Q1000_RADIUS},
    {{0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, {0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, Q1000_RADIUS},
    {{-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, {0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, Q1000_RADIUS},
    {{-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, {-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, Q1000_RADIUS},
    {{-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, {-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, Q1000_RADIUS},
    {{-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, {-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, Q1000_RADIUS},
    {{-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, {-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, Q1000_RADIUS},
    {{-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, {-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, Q1000_RADIUS},
    {{-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, {-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, Q1000_RADIUS},
    {{-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, {-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, Q1000_RADIUS},
    {{-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, {-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, Q1000_RADIUS},
    {{-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, {-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, Q1000_RADIUS},
    {{-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, {-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, Q1000_RADIUS},
    {{-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, {-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, Q1000_RADIUS},
    {{-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, {-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, Q1000_RADIUS},
    {{-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, {-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, Q1000_RADIUS},
    {{-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, {-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, Q1000_RADIUS},
    {{-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, {-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, Q1000_RADIUS},
    {{-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, {-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, Q1000_RADIUS},
    {{-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, {-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, Q1000_RADIUS},
    {{-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, {-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, Q1000_RADIUS},
};

static constexpr double Q1005_RADIUS = 0x1.79ecb9b18798ap-3;
static constexpr Capsule Q1005_CAPSULES[36] = {
    {{0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, {0x1.d9fda19e56393p-2, -0x1.7ade98e0b1897p-2}, Q1005_RADIUS},
    {{0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, {0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, Q1005_RADIUS},
    {{0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, {0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, Q1005_RADIUS},
    {{0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, {0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, Q1005_RADIUS},
    {{0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, {0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, Q1005_RADIUS},
    {{0x1.d9fda19e56399p-2, 0x1.7ade98e0b188ep-2}, {0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, Q1005_RADIUS},
    {{0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, {0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, Q1005_RADIUS},
    {{0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, {0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, Q1005_RADIUS},
    {{0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, {0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, Q1005_RADIUS},
    {{0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, {0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, Q1005_RADIUS},
    {{0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, {0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, Q1005_RADIUS},
    {{0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, {0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, Q1005_RADIUS},
    {{-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, {0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, Q1005_RADIUS},
    {{-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, {-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, Q1005_RADIUS},
    {{-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, {-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, Q1005_RADIUS},
    {{0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, {0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, Q1005_RADIUS},
    {{0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, {0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, Q1005_RADIUS},
    {{0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, {-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, Q1005_RADIUS},
    {{-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, {-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, Q1005_RADIUS},
    {{-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, {-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, Q1005_RADIUS},
    {{-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, {-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, Q1005_RADIUS},
    {{-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, {-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, Q1005_RADIUS},
    {{-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, {-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, Q1005_RADIUS},
    {{-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, {-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, Q1005_RADIUS},
    {{-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, {-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, Q1005_RADIUS},
    {{-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, {-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, Q1005_RADIUS},
    {{-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, {-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, Q1005_RADIUS},
    {{-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, {-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, Q1005_RADIUS},
    {{-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, {-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, Q1005_RADIUS},
    {{-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, {-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, Q1005_RADIUS},
    {{-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, {-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, Q1005_RADIUS},
    {{-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, {-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, Q1005_RADIUS},
    {{-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, {-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, Q1005_RADIUS},
    {{-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, {-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, Q1005_RADIUS},
    {{-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, {-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, Q1005_RADIUS},
    {{-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, {-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, Q1005_RADIUS},
};

struct VerifiedShape {
    std::string name;
    bool is_disk = false;
    int  charts  = 2;
    std::vector<Arc> arcs;
    std::vector<Capsule> capsules;
    double r_max_arb = 0.0;
    double r_in_arb  = 0.0;
    double area_lo_arb = 0.0;
    double area_hi_arb = 0.0;
    // Engine-reported certified meta (checked to enclose Arb bounds!)
    double meta_area_lo = 0.0;
    double meta_area_hi = 0.0;
    double meta_r_max   = 0.0;
    double meta_r_in    = 0.0;
};

V2<B> unit_b(const B& ang) {
    V2<B> u;
    arb_sin_cos(u.y.v, u.x.v, ang.v, g_prec);
    return u;
}

bool outside_cone_b(const V2<B>& a, const V2<B>& b, const V2<B>& dir) {
    return arb_is_negative(cross(a, dir).v) || arb_is_negative(cross(dir, b).v);
}

// Verify frozen Shape2D record (26400 bytes) + ShapeCertMeta against whitelist & prove
// r_max, r_in, asymmetry, and actual area enclosure [area_lo_arb, area_hi_arb] in 128-bit Arb!
VerifiedShape verify_frozen_shape(Bytes shape_bytes, Bytes meta_bytes) {
    require(shape_bytes.size() == 26400, "unexpected Shape2D byte size");
    require(meta_bytes.size() >= 32, "meta record too small");

    // Extract Shape2D::name at byte offset 104 (64 bytes)
    std::string name;
    for (size_t i = 0; i < 64 && shape_bytes[104 + i] != 0; ++i) {
        name.push_back(static_cast<char>(shape_bytes[104 + i]));
    }

    VerifiedShape s{};
    s.name = name;
    s.meta_area_lo = f64at(meta_bytes, 0);
    s.meta_area_hi = f64at(meta_bytes, 8);
    s.meta_r_max   = f64at(meta_bytes, 16);
    s.meta_r_in    = f64at(meta_bytes, 24);

    std::span<const FrozenPiece> pieces;
    std::span<const Capsule> ring;
    if (name == "disk") { pieces = DISK_PIECES; s.is_disk = true; s.charts = 1; }
    else if (name == "ckk_hw140_r025") { pieces = CKK_PIECES; s.charts = 2; }
    else if (name == "vc8_apex_ogive_c28_s58") { pieces = VC8_PIECES; s.charts = 2; }
    else if (name == "f6_ks_w25_e30") { pieces = F6_KS_PIECES; s.charts = 2; }
    else if (name == "f6_kc_w25_e30") { pieces = F6_KC_PIECES; s.charts = 2; }
    else if (name == "f6_kc_mirror_w25_e30") { pieces = F6_KCM_PIECES; s.charts = 2; }
    else if (name == "c_ring:2.8:1.000:36") { ring = Q1000_CAPSULES; s.charts = 2; }
    else if (name == "c_ring:2.8:1.005:36") { ring = Q1005_CAPSULES; s.charts = 2; }
    else {
        throw std::runtime_error("shape not in cold-verifier frozen whitelist: " + name);
    }

    auto check_f64 = [&](size_t off, double expected) {
        require(std::bit_cast<uint64_t>(f64at(shape_bytes, off)) == std::bit_cast<uint64_t>(expected),
                "frozen geometry bit mismatch at Shape2D offset " + std::to_string(off));
    };

    g_prec = 128;
    if (!ring.empty()) {
        require(shape_bytes[0] == 1 && shape_bytes[1] == 0 && shape_bytes[2] == 1 &&
                shape_bytes[3] == 0 && u32at(shape_bytes, 8) == 0 && u32at(shape_bytes, 12) == 36,
                "invalid 36-capsule PrimitiveUnion header / is_centered_disk");
        double rmax_hi = 0.0;
        for (size_t i = 0; i < 36; ++i) {
            require(shape_bytes[3264 + i] == 1, "expected Capsule primitive");
            const Capsule& c = ring[i];
            check_f64(11744 + 8 * i, c.a.x);
            check_f64(13024 + 8 * i, c.a.y);
            check_f64(14304 + 8 * i, c.b.x);
            check_f64(15584 + 8 * i, c.b.y);
            check_f64(4064  + 8 * i, c.r);

            const V2<B> pa{B(c.a.x), B(c.a.y)}, pb{B(c.b.x), B(c.b.y)};
            const B r(c.r), len = sqrt_b(norm2(pb - pa));
            require(r > B(0) && len > B(0), "degenerate ring capsule");
            rmax_hi = std::max({rmax_hi, arb_directed(sqrt_b(norm2(pa)) + r, true),
                                arb_directed(sqrt_b(norm2(pb)) + r, true)});
            // Prove origin strictly outside every capsule -> r_in = 0!
            require(sqrt_b(norm2(pa)) > len + r, "failed to prove C-ring central opening (r_in=0)");
        }
        s.capsules.assign(ring.begin(), ring.end());
        s.r_max_arb = rmax_hi;
        s.r_in_arb  = 0.0;

        // 100% EXACT Analytic Per-Joint Voronoi-Wedge Area Proof for 36-Capsule C-Ring in 128-bit Arb!
        // Zero average-turn-angle heuristic and zero eps_vtx perturbation approximation!
        auto pt_bit_eq = [](V2<double> p, V2<double> q) {
            return std::bit_cast<uint64_t>(p.x) == std::bit_cast<uint64_t>(q.x) &&
                   std::bit_cast<uint64_t>(p.y) == std::bit_cast<uint64_t>(q.y);
        };
        const double r0_d = s.capsules[0].r;
        for (const auto& c : s.capsules) {
            require(std::bit_cast<uint64_t>(c.r) == std::bit_cast<uint64_t>(r0_d),
                    "C-ring capsules do not share identical exact radius");
        }
        // Build bit-exact contiguous polyline v_0, v_1, ..., v_36
        std::vector<V2<double>> verts;
        std::vector<bool> used(36, false);
        int start_seg = -1; bool flip_start = false;
        for (int i = 0; i < 36; ++i) {
            int deg_a = 0, deg_b = 0;
            for (int j = 0; j < 36; ++j) {
                if (i == j) continue;
                if (pt_bit_eq(s.capsules[i].a, s.capsules[j].a) || pt_bit_eq(s.capsules[i].a, s.capsules[j].b)) ++deg_a;
                if (pt_bit_eq(s.capsules[i].b, s.capsules[j].a) || pt_bit_eq(s.capsules[i].b, s.capsules[j].b)) ++deg_b;
            }
            if (deg_a == 0 && s.capsules[i].a.y > 0.0) { start_seg = i; flip_start = false; break; }
            if (deg_b == 0 && s.capsules[i].b.y > 0.0) { start_seg = i; flip_start = true; break; }
        }
        require(start_seg >= 0, "could not find bit-exact C-ring start endpoint");
        used[start_seg] = true;
        verts.push_back(flip_start ? s.capsules[start_seg].b : s.capsules[start_seg].a);
        verts.push_back(flip_start ? s.capsules[start_seg].a : s.capsules[start_seg].b);
        for (int step = 1; step < 36; ++step) {
            int nxt = -1; bool flip = false;
            for (int j = 0; j < 36; ++j) {
                if (used[j]) continue;
                if (pt_bit_eq(verts.back(), s.capsules[j].a)) { nxt = j; flip = false; break; }
                if (pt_bit_eq(verts.back(), s.capsules[j].b)) { nxt = j; flip = true; break; }
            }
            require(nxt >= 0, "C-ring polyline not bit-exact contiguous");
            used[nxt] = true;
            verts.push_back(flip ? s.capsules[nxt].a : s.capsules[nxt].b);
        }

        // Convert to 128-bit Arb vertices, edges, lengths, inward unit normals, and exact 35 turning angles!
        const B r_cap(r0_d);
        std::vector<V2<B>> V(37);
        for (size_t k = 0; k < 37; ++k) V[k] = {B(verts[k].x), B(verts[k].y)};
        std::vector<V2<B>> E(36), uE(36), nIn(36);
        std::vector<B> L(36);
        for (size_t k = 0; k < 36; ++k) {
            E[k] = V[k + 1] - V[k];
            L[k] = norm_b(E[k]);
            require(L[k] > B(0), "degenerate C-ring segment");
            uE[k]  = {E[k].x / L[k], E[k].y / L[k]};
            nIn[k] = {-uE[k].y, uE[k].x}; // CCW inward unit normal
        }
        // Check strictly CCW convex turns alpha_k in (0, pi/2) at all 35 interior vertices
        std::vector<B> alphas(35), w_bis(37);
        w_bis[0] = B(0);
        w_bis[36] = B(0);
        B sum_alpha(0);
        const B half_pi = pi_b() * B(0.5);
        for (size_t k = 1; k < 36; ++k) {
            const B cr = cross(E[k - 1], E[k]);
            const B dt = dot(E[k - 1], E[k]);
            B a; arb_atan2(a.v, cr.v, dt.v, g_prec);
            require(a > B(0) && a < half_pi, "C-ring interior turn angle not strictly in (0, pi/2)");
            alphas[k - 1] = a;
            sum_alpha = sum_alpha + a;
            B half_a = a * B(0.5), tan_ha;
            arb_tan(tan_ha.v, half_a.v, g_prec);
            w_bis[k] = r_cap * tan_ha;
        }
        require(sum_alpha < B(2) * pi_b(), "C-ring total turning angle >= 2*pi");
        // Certify non-overlapping inner Voronoi bisectors along EVERY segment: w_k + w_{k+1} < L_k
        for (size_t k = 0; k < 36; ++k) {
            require(w_bis[k] + w_bis[k + 1] < L[k], "C-ring inner Voronoi bisectors overlap on segment");
        }
        // Certify strict inner polar convexity around circumcenter O_c of (V[0], V[18], V[36]):
        //   Every inner offset vertex q_k = V[k] + r*(n_{k-1}+n_k)/(1 + n_{k-1}.n_k) lies strictly
        //   outside O_c on its positive side, with strictly CCW polar advance & total polar span < 2*pi!
        const B ax = V[0].x, ay = V[0].y, bx = V[18].x, by = V[18].y, cx = V[36].x, cy = V[36].y;
        const B D = B(2) * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
        const B a2 = ax*ax + ay*ay, b2 = bx*bx + by*by, c2 = cx*cx + cy*cy;
        const V2<B> Oc{(a2*(by - cy) + b2*(cy - ay) + c2*(ay - by)) / D,
                       (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax)) / D};
        std::vector<V2<B>> Q_in(37);
        Q_in[0]  = V[0]  + V2<B>{r_cap * nIn[0].x,  r_cap * nIn[0].y};
        Q_in[36] = V[36] + V2<B>{r_cap * nIn[35].x, r_cap * nIn[35].y};
        for (size_t k = 1; k < 36; ++k) {
            const B denom = B(1) + dot(nIn[k - 1], nIn[k]);
            require(denom > B(0), "C-ring inner offset denominator <= 0");
            const B scale = r_cap / denom;
            Q_in[k] = V[k] + V2<B>{scale * (nIn[k - 1].x + nIn[k].x), scale * (nIn[k - 1].y + nIn[k].y)};
        }
        B sum_polar(0);
        for (size_t k = 0; k < 36; ++k) {
            // O_c must lie strictly on the inward side of inner offset edge [Q_in[k], Q_in[k+1]]
            require(dot(Oc - Q_in[k], nIn[k]) > B(0), "C-ring inner offset edge fails convexity around Oc");
            const B p_cr = cross(Q_in[k] - Oc, Q_in[k + 1] - Oc);
            const B p_dt = dot(Q_in[k] - Oc, Q_in[k + 1] - Oc);
            B dphi; arb_atan2(dphi.v, p_cr.v, p_dt.v, g_prec);
            require(dphi > B(0), "C-ring inner offset polyline not strictly CCW around Oc");
            sum_polar = sum_polar + dphi;
        }
        require(sum_polar < B(2) * pi_b(), "C-ring inner polar span >= 2*pi");

        // Certify end-cap non-overlap & strict continuum containment on BOTH ends (v_0 and v_36):
        //   Let H_end = {z : (z - v_end) . e_end <= 0} be the outward half-plane at end v_end,
        //   and D_end = B_r(v_end) cap H_end the end semicircle of the Voronoi tube decomposition.
        //   For every non-end segment S_j (j != skip_seg), we certify in 128-bit Arb EITHER:
        //     (a) dist(v_end, S_j) > 2*r (line 680): then B_r(S_j) cap B_r(v_end) = empty, so
        //         B_r(S_j) is strictly disjoint from the end semicircle D_end; OR
        //     (b) both endpoints of S_j lie strictly in {(z - v_end) . e_end > 0} AND
        //         dist(c_+/-, S_j) >= r for both end-chord corners c_+/- = v_end +/- r*n_end,
        //         proving every ball B_r(y) (y in S_j) that crosses partial H_end satisfies
        //         B_r(y) cap H_end subseteq D_end!
        require(norm_b(V[36] - V[0]) > B(2) * r_cap, "C-ring end caps overlap");
        auto pt_seg_dist2_ge = [](const V2<B>& p, const V2<B>& sa, const V2<B>& sb, const B& thresh2) -> bool {
            const V2<B> e = sb - sa;
            const B ee = norm2(e);
            const B da = norm2(p - sa), db = norm2(p - sb);
            const B pa = dot(p - sa, e);
            if (pa <= B(0)) return da >= thresh2;
            const B pb = dot(p - sb, e);
            if (pb >= B(0)) return db >= thresh2;
            const B cr = cross(e, p - sa);
            return (cr * cr >= thresh2 * ee) && (da >= thresh2) && (db >= thresh2);
        };
        const B r2 = r_cap * r_cap;
        const B two_r2 = B(4) * r2;
        for (int end_idx = 0; end_idx < 2; ++end_idx) {
            const V2<B> vend = (end_idx == 0) ? V[0] : V[36];
            const V2<B> eend = (end_idx == 0) ? uE[0] : (-uE[35]);
            const V2<B> nend = (end_idx == 0) ? nIn[0] : nIn[35];
            const V2<B> c_plus  = vend + V2<B>{r_cap * nend.x, r_cap * nend.y};
            const V2<B> c_minus = vend - V2<B>{r_cap * nend.x, r_cap * nend.y};
            const size_t skip_seg = (end_idx == 0) ? 0 : 35;
            for (size_t j = 0; j < 36; ++j) {
                if (j == skip_seg) continue;
                // Either whole segment S_j is > 2r from vend, OR both endpoints lie strictly in +eend
                // half-plane AND whole segment S_j is at distance >= r from BOTH c_plus and c_minus!
                if (pt_seg_dist2_ge(vend, V[j], V[j + 1], two_r2)) continue;
                require(dot(V[j] - vend, eend) > B(0) && dot(V[j + 1] - vend, eend) > B(0),
                        "C-ring non-end segment intrudes into end-cap half-plane within 2r");
                require(pt_seg_dist2_ge(c_plus,  V[j], V[j + 1], r2) &&
                        pt_seg_dist2_ge(c_minus, V[j], V[j + 1], r2),
                        "C-ring non-end segment capsule protrudes outside end semicircle");
            }
        }

        // Exact analytic area of the pairwise-interior-disjoint Voronoi decomposition!
        B exact_area = pi_b() * r2;
        for (size_t k = 0; k < 36; ++k) {
            exact_area = exact_area + B(2) * r_cap * L[k];
        }
        for (size_t k = 0; k < 35; ++k) {
            B half_a = alphas[k] * B(0.5), tan_ha;
            arb_tan(tan_ha.v, half_a.v, g_prec);
            exact_area = exact_area + r2 * (half_a - tan_ha);
        }
        s.area_lo_arb = arb_directed(exact_area, false);
        s.area_hi_arb = arb_directed(exact_area, true);
    } else {
        const uint8_t exp_disk_byte = s.is_disk ? 1u : 0u;
        require(shape_bytes[0] == 0 && shape_bytes[1] == 0 && shape_bytes[2] == 0 &&
                shape_bytes[3] == exp_disk_byte && u32at(shape_bytes, 8) == pieces.size() &&
                u32at(shape_bytes, 12) == 0,
                "invalid ArcSpline header / is_centered_disk / arc count");
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& p = pieces[i];
            check_f64(168 + 8 * i, p.x);
            check_f64(168 + 8 * (64 + i), p.y);
            check_f64(168 + 8 * (128 + i), p.r);
            check_f64(168 + 8 * (192 + i), p.start);
            const double end = (i + 1 == pieces.size()) ? FROZEN_FINAL_ANGLE : pieces[i + 1].start;
            s.arcs.push_back({p.x, p.y, p.r, p.start, end});
        }
        check_f64(168 + 8 * (192 + pieces.size()), FROZEN_FINAL_ANGLE);

        if (s.is_disk) {
            const double rad = pieces[0].r;
            for (const auto& p : pieces) require(p.x == 0 && p.y == 0 && p.r == rad, "disk not centered");
            const B r(rad);
            const B a = pi_b() * r * r;
            s.r_max_arb = rad;
            s.r_in_arb  = rad;
            s.area_lo_arb = arb_directed(a, false);
            s.area_hi_arb = arb_directed(a, true);
        } else {
            // Independently prove r_max, r_in, and exact area enclosure in 128-bit Arb!
            const B turn = B(2) * pi_b();
            double rmax_hi = 0.0, rin_lo = 1e300;
            B area_inner(0), perim_b(0), max_junc_err(0);
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ar = s.arcs[i];
                const auto& nx = s.arcs[(i + 1) % s.arcs.size()];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> c{B(ar.x), B(ar.y)}, nc{B(nx.x), B(nx.y)};
                const B R(ar.r), nR(nx.r);
                const B a0(ar.lo), a1 = last ? turn : B(ar.hi);
                const V2<B> u0 = unit_b(a0);
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(a1);
                const V2<B> nu0 = unit_b(B(nx.lo));

                const V2<B> p0 = c + V2<B>{R * u0.x, R * u0.y};
                const V2<B> p1 = c + V2<B>{R * u1.x, R * u1.y};
                const V2<B> q0 = nc + V2<B>{nR * nu0.x, nR * nu0.y};

                rmax_hi = std::max({rmax_hi, arb_directed(norm_b(p0), true),
                                    arb_directed(norm_b(p1), true)});
                if (!outside_cone_b(u0, u1, c)) {
                    rmax_hi = std::max(rmax_hi, arb_directed(norm_b(c) + R, true));
                }
                const B raw_r = last ? (R - R * (turn - B(ar.hi)) * (turn - B(ar.hi)) * B(0.5)) : R;
                rin_lo = std::min({rin_lo, arb_directed(raw_r + dot(c, u0), false),
                                   arb_directed(raw_r + dot(c, u1), false)});
                if (!outside_cone_b(u0, u1, -c)) {
                    rin_lo = std::min(rin_lo, arb_directed(raw_r - norm_b(c), false));
                }

                const B dt = a1 - a0;
                B sin_dt; arb_sin(sin_dt.v, dt.v, g_prec);
                const B cap = B(0.5) * R * R * (dt - sin_dt);
                area_inner = area_inner + B(0.5) * (cross(p0, p1) + cross(p1, q0)) + cap;

                // Decompose (q0 - p1) into normal u1 & CCW tangent t1 = (-u1.y, u1.x):
                //   ds >= 0 is an exact flat boundary edge of conv(arcs); only |dn| & max(0,-ds) are error!
                const V2<B> dv = q0 - p1;
                const B dn = abs_b(dot(dv, u1));
                const B ds = cross(u1, dv);
                const B neg_ds = max_b(B(0), -ds);
                max_junc_err = max_b(max_junc_err, dn + neg_ds);
                perim_b = perim_b + R * dt + norm_b(dv);
            }
            // O(M^2) independent Arb support-excess bound: max_{i,j} max_{u in sector i} (h_{A_j}(u) - h_{A_i}(u))
            // For j != i and u in sector i, h_{A_j}(u) = max(p0_j . u, p1_j . u)!
            std::vector<V2<B>> arc_p0, arc_p1;
            arc_p0.reserve(s.arcs.size());
            arc_p1.reserve(s.arcs.size());
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ai = s.arcs[i];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> ci{B(ai.x), B(ai.y)};
                const B Ri(ai.r);
                const V2<B> u0 = unit_b(B(ai.lo));
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(B(ai.hi));
                arc_p0.push_back(ci + V2<B>{Ri * u0.x, Ri * u0.y});
                arc_p1.push_back(ci + V2<B>{Ri * u1.x, Ri * u1.y});
            }
            B max_sup_excess(0);
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ai = s.arcs[i];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> ci{B(ai.x), B(ai.y)};
                const B Ri(ai.r);
                const V2<B> u0 = unit_b(B(ai.lo));
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(B(ai.hi));
                auto check_pt = [&](const V2<B>& q) {
                    const V2<B> w = q - ci;
                    B ex = max_b(dot(w, u0) - Ri, dot(w, u1) - Ri);
                    if (!outside_cone_b(u0, u1, w)) {
                        ex = max_b(ex, norm_b(w) - Ri);
                    }
                    max_sup_excess = max_b(max_sup_excess, ex);
                };
                for (size_t j = 0; j < s.arcs.size(); ++j) {
                    if (j == i) continue;
                    check_pt(arc_p0[j]);
                    check_pt(arc_p1[j]);
                }
            }
            const B eps = max_junc_err + max_sup_excess;
            const B pad = perim_b * eps + pi_b() * eps * eps;
            s.r_max_arb   = rmax_hi;
            s.r_in_arb    = rin_lo;
            s.area_lo_arb = arb_directed(area_inner - pad, false);
            s.area_hi_arb = arb_directed(area_inner + pad, true);
        }
    }

    // Verify engine's certified meta encloses FLINT Arb's independent certified bounds!
    require(s.meta_r_max >= s.r_max_arb, "engine meta.r_max_cert < Arb r_max for " + name);
    require(s.meta_r_in  <= s.r_in_arb,  "engine meta.r_in_cert > Arb r_in for " + name);
    require(s.meta_area_lo <= s.area_lo_arb, "engine meta.area_lo > Arb area_lo for " + name);
    require(s.meta_area_hi >= s.area_hi_arb, "engine meta.area_hi < Arb area_hi for " + name);
    return s;
}

// ============================================================================
// 4. Independent Philox-4x32-10 Tile/Slab Rain Regeneration (Zero Shared Code!)
// ============================================================================

struct Params {
    uint64_t seed_base;
    double R_W, R_out, T_1, tile_size, slab_dt, B_root, delta_half_a, delta_half_b;
    uint32_t max_cover_leaves;
    uint8_t max_cover_depth, iso_lxy_coarse, iso_lt_coarse, iso_lxy_fine, iso_lt_fine;
    uint8_t iso_tile_shift, enable_stage3, enable_finisher;
    uint32_t fin_max_steps;
    uint8_t fin_max_depth, fin_refine_rej, fin_ang_shift;
};

struct RainPt {
    double time, x, y, t_half;
    uint32_t tile_id, slab_obj;
    int8_t chart;
};

struct IndPhilox {
    uint32_t k0, k1, c2, c3;
    uint64_t base_addr;
    uint32_t block_id = 0, widx = 4, buf[4] = {};
    bool exhausted = false;

    static void biject(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                       uint32_t k0, uint32_t k1, uint32_t out[4]) {
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = uint64_t(0xD2511F53u) * c0;
            const uint64_t p1 = uint64_t(0xCD9E8D57u) * c2;
            const uint32_t nc0 = uint32_t(p1 >> 32) ^ c1 ^ k0;
            const uint32_t nc1 = uint32_t(p1);
            const uint32_t nc2 = uint32_t(p0 >> 32) ^ c3 ^ k1;
            const uint32_t nc3 = uint32_t(p0);
            c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
    }

    IndPhilox(uint64_t seed_base, uint64_t pair_id, uint32_t tile, uint32_t slab, uint32_t purp, uint32_t obj)
        : k0(uint32_t(seed_base)), k1(uint32_t(seed_base >> 32)),
          c2(uint32_t(pair_id)), c3(uint32_t(pair_id >> 32)) {
        require(tile <= 16383u && slab <= 255u && purp <= 15u && obj <= 4194303u,
                "Philox counter field overflow during cold verification");
        base_addr = (uint64_t(tile) << 50) | (uint64_t(slab) << 42) |
                    (uint64_t(purp) << 38) | (uint64_t(obj) << 16);
    }

    uint64_t next_u64() {
        if (widx == 1 || widx == 3) ++widx;
        if (widx >= 4) {
            require(!exhausted, "Philox 16-bit block counter exhausted");
            const uint64_t a = base_addr | block_id;
            biject(uint32_t(a), uint32_t(a >> 32), c2, c3, k0, k1, buf);
            widx = 0;
            if (block_id == 65535u) exhausted = true;
            else ++block_id;
        }
        const uint64_t res = uint64_t(buf[widx]) | (uint64_t(buf[widx + 1]) << 32);
        widx += 2;
        return res;
    }

    double uniform01() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }
};

bool ind_haar_accept_exact(double t, double v) {
    // Exact rational comparison v*(1 + t^2) < 1 using FLINT fmpq!
    const Q qt(t), qv(v);
    return qv * (Q(1) + qt * qt) < Q(1);
}

double ind_log_fact(uint64_t k) {
    static constexpr double T[21] = {
        0.0, 0.0, 0.69314718055994530942, 1.79175946922805500081, 3.17805383034794561965,
        4.78749174278204599425, 6.57925121201010099506, 8.52516136106541430017,
        10.6046029027452502284, 12.8018274800814696112, 15.1044125730755152952,
        17.5023078458738858393, 19.9872144956618861495, 22.5521638531234228856,
        25.1912211827386815001, 27.8992713838408915661, 30.6718601060806728038,
        33.5050734501368888840, 36.3954452080330535762, 39.3398841871994940362,
        42.3356164607534850297
    };
    if (k <= 20) return T[k];
    const double n = double(k), inv = 1.0 / n, inv2 = inv * inv;
    return (n + 0.5) * std::log(n) - n + 0.91893853320467274178
         + inv * ((1.0/12.0) + inv2 * ((-1.0/360.0) + inv2 * ((1.0/1260.0) + inv2 * ((-1.0/1680.0) + inv2 * (1.0/1188.0)))));
}

double ind_poisson_log_pmf(uint64_t k, double lam) {
    const double kf = double(k);
    if (k <= 20) return (k == 0) ? -lam : (-lam + kf * std::log(lam) - ind_log_fact(k));
    const double d = kf - lam, r = d / lam;
    double dev;
    if (std::abs(r) <= 0.125) {
        const double phi = r*r*((1.0/2.0)-r*((1.0/6.0)-r*((1.0/12.0)-r*((1.0/20.0)-r*((1.0/30.0)-r*((1.0/42.0)-r*((1.0/56.0)-r*((1.0/72.0)-r*((1.0/90.0)-r*((1.0/110.0)-r*((1.0/132.0)-r*((1.0/156.0)-r*((1.0/182.0)-r*((1.0/210.0)-r*((1.0/240.0)-r*(1.0/272.0))))))))))))))));
        dev = lam * phi;
    } else dev = kf * std::log(kf / lam) - d;
    const double inv = 1.0 / kf, inv2 = inv * inv;
    const double st = inv*((1.0/12.0)+inv2*((-1.0/360.0)+inv2*((1.0/1260.0)+inv2*((-1.0/1680.0)+inv2*(1.0/1188.0)))));
    return -dev - 0.5 * std::log(kf) - 0.91893853320467274178 - st;
}

uint64_t ind_sample_poisson(IndPhilox& rng, double lam) {
    if (lam <= 0.0) return 0;
    if (lam < 10.0) {
        const double L = std::exp(-lam);
        uint64_t k = 0; double p = 1.0;
        do { ++k; p *= rng.uniform01(); } while (p > L);
        return k - 1;
    }
    const double sl = std::sqrt(lam), b = 0.931 + 2.53 * sl, a = -0.059 + 0.02483 * b;
    const double ia = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2.0);
    while (true) {
        const double U = rng.uniform01() - 0.5, V = rng.uniform01();
        const double us = 0.5 - std::abs(U);
        if (us <= 0.0) continue;
        const double kf = std::floor((2.0 * a / us + b) * U + lam + 0.43);
        if (!(kf >= 0.0 && kf < 0x1p64)) continue;
        const uint64_t k = static_cast<uint64_t>(kf);
        if (us >= 0.07 && V <= vr) return k;
        if (us < 0.013 && V > us) continue;
        if (V <= 0.0) return k;
        if (std::log(V * ia / (a / (us * us) + b)) <= ind_poisson_log_pmf(k, lam)) return k;
    }
}

// Exact FLINT fmpq disk-inclusion test (x^2 + y^2 <= R^2, ZERO rounding error!)
bool ind_point_in_closed_disk_exact(double x, double y, double R) {
    if (R < 0.0) return false;
    const double ax = std::abs(x), ay = std::abs(y);
    if (ax > R || ay > R) return false;
    if (ax == 0.0 || ay == 0.0) return true;
    if (R >= 1e-100 && R <= 1e100) {
        const double s = ax * ax + ay * ay;
        const double r2 = R * R;
        if (s < r2 * (1.0 - 1e-12)) return true;
        if (s > r2 * (1.0 + 1e-12)) return false;
    }
    const Q qx(x), qy(y), qR(R);
    const Q lhs = qx * qx + qy * qy;
    const Q rhs = qR * qR;
    return !(rhs < lhs);
}

struct RegenRain {
    std::vector<RainPt> pts;
    bool hit_slab_cap = false;
    size_t cap_prefix_len = 0; // total pts before the first slab that exceeded MG_MAX_SLAB_ARRIVALS (8192)
};

RegenRain regen_full_prefix_rain(uint64_t pair_id, const Params& p) {
    const uint32_t n_slabs = static_cast<uint32_t>(std::ceil(p.T_1 / p.slab_dt));
    const double S = p.tile_size, dt = p.slab_dt, lam = S * S * dt;
    const int32_t t_min = static_cast<int32_t>(std::floor(-p.R_out / S)) - 1;
    const int32_t t_max = static_cast<int32_t>(std::floor( p.R_out / S)) + 1;

    RegenRain res;
    for (uint32_t slab = 0; slab < n_slabs; ++slab) {
        const double t0 = double(slab) * dt;
        std::vector<RainPt> cur;
        for (int32_t ty = t_min; ty <= t_max; ++ty) {
            const double y0 = double(ty) * S, y1 = y0 + S;
            const double dyn = (y0 <= 0 && y1 >= 0) ? 0.0 : (y1 < 0 ? -y1 : y0);
            if (dyn > p.R_out) continue;
            for (int32_t tx = t_min; tx <= t_max; ++tx) {
                const double x0 = double(tx) * S, x1 = x0 + S;
                const double dxn = (x0 <= 0 && x1 >= 0) ? 0.0 : (x1 < 0 ? -x1 : x0);
                // Exact fmpq tile-disk check (NEVER drop any tile meeting closed B_{R_out})
                if (!ind_point_in_closed_disk_exact(dxn, dyn, p.R_out)) continue;
                require(tx >= -64 && tx <= 63 && ty >= -64 && ty <= 63, "tile out of range");
                const uint32_t ux = (tx >= 0) ? uint32_t(2*tx) : uint32_t(-2*tx - 1);
                const uint32_t uy = (ty >= 0) ? uint32_t(2*ty) : uint32_t(-2*ty - 1);
                const uint32_t tid = (uy << 7) | ux;

                IndPhilox rcnt(p.seed_base, pair_id, tid, slab, 0u, 0u);
                const uint64_t n = ind_sample_poisson(rcnt, lam);
                for (uint32_t k = 0; k < static_cast<uint32_t>(n); ++k) {
                    IndPhilox rxyt(p.seed_base, pair_id, tid, slab, 1u, k);
                    const double px = x0 + rxyt.uniform01() * S;
                    const double py = y0 + rxyt.uniform01() * S;
                    const double pt = t0 + rxyt.uniform01() * dt;
                    if (pt >= p.T_1) continue;
                    // Exact fmpq per-point disk check!
                    if (!ind_point_in_closed_disk_exact(px, py, p.R_out)) continue;

                    IndPhilox rang(p.seed_base, pair_id, tid, slab, 2u, k);
                    const int8_t csgn = (rang.next_u64() & 1ULL) ? int8_t(-1) : int8_t(+1);
                    double th = 0.0;
                    while (true) {
                        const double t_cand = 2.0 * rang.uniform01() - 1.0;
                        const double v_cand = rang.uniform01();
                        if (ind_haar_accept_exact(t_cand, v_cand)) { th = t_cand; break; }
                    }
                    cur.push_back({pt, px, py, th, tid, (slab << 24) | (k & 0x00FFFFFFu), csgn});
                }
            }
        }
        if (cur.size() > 8192u && !res.hit_slab_cap) {
            res.hit_slab_cap = true;
            res.cap_prefix_len = res.pts.size();
        }
        std::sort(cur.begin(), cur.end(), [](const RainPt& a, const RainPt& b) {
            if (a.time != b.time) return a.time < b.time;
            if (a.tile_id != b.tile_id) return a.tile_id < b.tile_id;
            return a.slab_obj < b.slab_obj;
        });
        res.pts.insert(res.pts.end(), cur.begin(), cur.end());
    }
    return res;
}

// ============================================================================
// 5. Independent FLINT Arb Geometry Predicates (ArcSpline + 36-Capsule C-ring)
// ============================================================================

struct Pose { double x, y, t_half; int chart; };

struct Box3D {
    double x0, x1, y0, y1, t0, t1;
    double xm, ym, hx, hy, tm;
    int chart;
};

Box3D make_box3d(uint32_t ix, uint32_t iy, uint32_t it, uint8_t lx, uint8_t ly, uint8_t lt,
                 double B_root, bool is_disk) {
    const double S = 2.0 * B_root;
    const double dx = std::ldexp(S, -int(lx));
    const double dy = std::ldexp(S, -int(ly));
    const double x0 = -B_root + double(ix) * dx, x1 = -B_root + double(ix + 1u) * dx;
    const double y0 = -B_root + double(iy) * dy, y1 = -B_root + double(iy + 1u) * dy;
    if (is_disk) {
        return {x0, x1, y0, y1, 0.0, 0.0, 0.5*(x0+x1), 0.5*(y0+y1), 0.5*dx, 0.5*dy, 0.0, +1};
    }
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const int chart = ((it >> lt) == 0u) ? +1 : -1;
    const uint32_t lit = it & mask;
    const double dt = std::ldexp(1.0, 1 - int(lt));
    const double t0 = -1.0 + double(lit) * dt, t1 = -1.0 + double(lit + 1u) * dt;
    return {x0, x1, y0, y1, t0, t1, 0.5*(x0+x1), 0.5*(y0+y1), 0.5*dx, 0.5*dy, 0.5*(t0+t1), chart};
}

B half_angle_chord_b(double t0, double t1) {
    if (t0 == t1) return B(0);
    const double tm = 0.5 * (t0 + t1);
    const double rad = 0.5 * (t1 - t0);
    const double tmin = (t0 <= 0.0 && t1 >= 0.0) ? 0.0 : std::min(std::abs(t0), std::abs(t1));
    const B den = sqrt_b((B(1) + B(tmin)*B(tmin)) * (B(1) + B(tm)*B(tm)));
    return min_b(B(2), (B(2) * B(rad)) / den);
}

// Certified Arb M(p) + R_* <= R_out (pose or voxel with sweep e_box)
bool arb_exterior_safe(
    const VerifiedShape& sh,
    const B& x, const B& y,
    const V2<B>& cs,
    const B& sweep,
    double R_out
) {
    const B rmax(sh.r_max_arb);
    const B rout(R_out);
    const B rad_x = hypot_b(x, y);
    if (rad_x + sweep + B(2)*rmax <= rout) return true;
    if (sh.is_disk) return false;

    B M_hi(0);
    if (!sh.arcs.empty()) {
        for (size_t i = 0; i < sh.arcs.size(); ++i) {
            const auto& ar = sh.arcs[i];
            const bool last = (i + 1 == sh.arcs.size());
            const V2<B> C = V2<B>{x, y} + rot(V2<B>{B(ar.x), B(ar.y)}, cs);
            const V2<B> u0 = rot(unit_b(B(ar.lo)), cs);
            const V2<B> u1 = rot(last ? V2<B>{B(1), B(0)} : unit_b(B(ar.hi)), cs);
            const B R(ar.r);
            M_hi = max_b(M_hi, norm_b(C + V2<B>{R*u0.x, R*u0.y}));
            M_hi = max_b(M_hi, norm_b(C + V2<B>{R*u1.x, R*u1.y}));
            if (!outside_cone_b(u0, u1, C)) {
                M_hi = max_b(M_hi, norm_b(C) + R);
            }
        }
    } else {
        for (const auto& c : sh.capsules) {
            const B r(c.r);
            for (const auto& pt : {c.a, c.b}) {
                const V2<B> q = V2<B>{x, y} + rot(V2<B>{B(pt.x), B(pt.y)}, cs);
                M_hi = max_b(M_hi, norm_b(q) + r);
            }
        }
    }
    return (M_hi + sweep + rmax) <= rout;
}

bool arb_box_out_of_window(const Box3D& box, double R_W) {
    const double dx = (box.x0 <= 0.0 && box.x1 >= 0.0) ? 0.0 : std::min(std::abs(box.x0), std::abs(box.x1));
    const double dy = (box.y0 <= 0.0 && box.y1 >= 0.0) ? 0.0 : std::min(std::abs(box.y0), std::abs(box.y1));
    return (B(dx)*B(dx) + B(dy)*B(dy)) > B(R_W)*B(R_W);
}

// --- ArcSpline Arb support, separation, and penetration ---

struct LocalArcB {
    V2<B> c, u0, u1;
    B R, raw_R, lo, hi;
    bool last;
};

struct ArcTableB {
    B pi, turn;
    std::vector<LocalArcB> pieces;
    explicit ArcTableB(const VerifiedShape& sh) : pi(pi_b()), turn(B(2) * pi_b()) {
        for (size_t i = 0; i < sh.arcs.size(); ++i) {
            const auto& ar = sh.arcs[i];
            const bool last = (i + 1 == sh.arcs.size());
            B R(ar.r), raw = R;
            if (last) {
                const B gap = turn - B(ar.hi);
                raw = R - R * gap * gap * B(0.5);
            }
            pieces.push_back({
                {B(ar.x), B(ar.y)}, unit_b(B(ar.lo)),
                last ? V2<B>{B(1), B(0)} : unit_b(B(ar.hi)),
                R, raw, B(ar.lo), last ? turn : B(ar.hi), last
            });
        }
    }
};

struct OrientedArcB {
    struct P { V2<B> c, u0, u1; };
    struct S { size_t idx; B lo, hi; };
    std::vector<P> pieces;
    std::vector<S> sectors;
    OrientedArcB(const ArcTableB& tab, double t_half, int chart, double delta_half, bool negate) {
        B ang; arb_atan(ang.v, B(t_half).v, g_prec);
        ang = ang + ang;
        if (chart < 0) ang = ang + tab.pi;
        if (delta_half != 0.0) {
            B dang; arb_atan(dang.v, B(delta_half).v, g_prec);
            ang = ang + dang + dang;
        }
        if (negate) ang = ang + tab.pi;
        V2<B> cs = arm_rot(B(t_half), chart, B(delta_half));
        if (negate) cs = -cs;
        pieces.reserve(tab.pieces.size());
        for (const auto& a : tab.pieces) {
            pieces.push_back({rot(a.c, cs), rot(a.u0, cs), rot(a.u1, cs)});
        }
        for (int k = -3; k <= 2; ++k) {
            const B off = ang + B(double(k)) * tab.turn;
            for (size_t i = 0; i < tab.pieces.size(); ++i) {
                B lo = off + tab.pieces[i].lo, hi = off + tab.pieces[i].hi;
                if (arb_is_negative(hi.v) || lo > tab.turn) continue;
                sectors.push_back({i, std::move(lo), std::move(hi)});
            }
        }
    }
};

B arc_support_upper_b(const ArcTableB& tab, const OrientedArcB& body, const V2<B>& u) {
    B res;
    for (size_t i = 0; i < body.pieces.size(); ++i) {
        const auto& p = body.pieces[i];
        B h = tab.pieces[i].R;
        if (outside_cone_b(p.u0, p.u1, u)) h = h * max_b(dot(p.u0, u), dot(p.u1, u));
        h = h + dot(p.c, u);
        res = (i == 0) ? h : max_b(res, h);
    }
    return res;
}

bool arc_positive_b(const ArcTableB& tab, const OrientedArcB& a, const OrientedArcB& b,
                    const V2<B>& d, const B& delta) {
    size_t first = 0;
    for (const auto& sa : a.sectors) {
        while (first < b.sectors.size() && b.sectors[first].hi < sa.lo) ++first;
        for (size_t j = first; j < b.sectors.size() && !(b.sectors[j].lo > sa.hi); ++j) {
            const auto& sb = b.sectors[j];
            const auto& x = a.pieces[sa.idx];
            const auto& y = b.pieces[sb.idx];
            const V2<B> w = x.c + y.c - d;
            const B off = tab.pieces[sa.idx].raw_R + tab.pieces[sb.idx].raw_R - delta;
            if (arb_is_positive(off.v) && off * off > norm2(w)) continue;
            const V2<B> mw = -w;
            if (!outside_cone_b(x.u0, x.u1, mw) && !outside_cone_b(y.u0, y.u1, mw)) return false;
            auto pass = [&](const V2<B>& u) { return arb_is_positive((dot(w, u) + off).v); };
            if (!(sa.lo < sb.lo) && !pass(x.u0)) return false;
            if (!(sb.lo < sa.lo) && !pass(y.u0)) return false;
            if (!(sa.hi > sb.hi) && !pass(x.u1)) return false;
            if (!(sb.hi > sa.hi) && !pass(y.u1)) return false;
        }
    }
    return true;
}

// Certify separation PD(K1, K2) <= -margin (margin >= 0) for ArcSpline in Arb!
bool arc_separated_b(const VerifiedShape& sh, const ArcTableB& tab,
                     const Pose& p1, const Pose& p2, double delta_half, const B& margin) {
    const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
    const B rmax_cut = B(2) * B(sh.r_max_arb) + margin;
    if (norm2(d) >= rmax_cut * rmax_cut) return true;
    if (sh.is_disk) return false;

    const OrientedArcB a(tab, p1.t_half, p1.chart, delta_half, false);
    const OrientedArcB b(tab, p2.t_half, p2.chart, delta_half, true);

    auto test_dir = [&](const V2<B>& u) {
        return arc_support_upper_b(tab, a, u) + arc_support_upper_b(tab, b, u) + margin <= dot(d, u);
    };

    // Build trial directions from d, arc endpoints, and feature differences (all re-verified in Arb!)
    const V2<double> dv{arb_mid_d(d.x), arb_mid_d(d.y)};
    auto try_vec = [&](double vx, double vy) -> bool {
        const double l = std::hypot(vx, vy);
        if (!(l > 1e-18)) return false;
        const B ang(std::atan2(vy, vx));
        return test_dir(unit_b(ang));
    };
    if (try_vec(dv.x, dv.y)) return true;

    struct Trial { double gap; double ang; };
    std::vector<Trial> trials;
    auto eval_approx = [&](double vx, double vy) {
        const double l = std::hypot(vx, vy);
        if (!(l > 1e-18)) return;
        const double ang = std::atan2(vy, vx);
        const double ux = std::cos(ang), uy = std::sin(ang);
        auto supp_d = [&](const OrientedArcB& o) {
            double best = -1e300;
            for (size_t i = 0; i < o.pieces.size(); ++i) {
                const double u0x = arb_mid_d(o.pieces[i].u0.x), u0y = arb_mid_d(o.pieces[i].u0.y);
                const double u1x = arb_mid_d(o.pieces[i].u1.x), u1y = arb_mid_d(o.pieces[i].u1.y);
                const double cx = arb_mid_d(o.pieces[i].c.x), cy = arb_mid_d(o.pieces[i].c.y);
                const double r = sh.arcs[i].r;
                const bool in = (u0x*uy >= u0y*ux) && (ux*u1y >= uy*u1x);
                const double rad = in ? 1.0 : std::max(u0x*ux + u0y*uy, u1x*ux + u1y*uy);
                best = std::max(best, cx*ux + cy*uy + r*rad);
            }
            return best;
        };
        trials.push_back({supp_d(a) + supp_d(b) - (dv.x*ux + dv.y*uy), ang});
    };
    for (size_t i = 0; i < a.pieces.size(); ++i) {
        eval_approx(arb_mid_d(a.pieces[i].u0.x), arb_mid_d(a.pieces[i].u0.y));
        eval_approx(arb_mid_d(a.pieces[i].u1.x), arb_mid_d(a.pieces[i].u1.y));
        for (size_t j = 0; j < b.pieces.size(); ++j) {
            eval_approx(dv.x - arb_mid_d(a.pieces[i].c.x) - arb_mid_d(b.pieces[j].c.x),
                        dv.y - arb_mid_d(a.pieces[i].c.y) - arb_mid_d(b.pieces[j].c.y));
        }
    }
    for (size_t j = 0; j < b.pieces.size(); ++j) {
        eval_approx(arb_mid_d(b.pieces[j].u0.x), arb_mid_d(b.pieces[j].u0.y));
        eval_approx(arb_mid_d(b.pieces[j].u1.x), arb_mid_d(b.pieces[j].u1.y));
    }
    std::sort(trials.begin(), trials.end(), [](const Trial& x, const Trial& y) { return x.gap < y.gap; });
    for (size_t k = 0; k < std::min<size_t>(trials.size(), 64); ++k) {
        if (test_dir(unit_b(B(trials[k].ang)))) return true;
    }
    // Exact feature normal fallback (handles grazing separation!)
    for (const auto& t : trials) {
        if (test_dir(unit_b(B(t.ang)))) return true;
    }
    return false;
}

// --- Capsule-Capsule Arb + exact Q classification ---

enum class CapVerdict { Separated, Overlap, Undecided };

template <class T>
T cap_clearance(const V2<T>& w, const V2<T>& e, const T& d, const T& sa, const T& r2) {
    const T proj = dot(w, e);
    T over;
    if constexpr (std::is_same_v<T, B>) {
        over = max_b(B(0), max_b(-proj, proj - d));
    } else {
        over = std::max(Q(0), std::max(-proj, proj - d));
    }
    return sa * sa + over * over - r2 * d;
}

template <class T>
CapVerdict classify_capsule_pair(const V2<T>& a0, const V2<T>& a1,
                                 const V2<T>& b0, const V2<T>& b1, const T& r2) {
    const auto ea = a1 - a0, eb = b1 - b0;
    const auto w0 = b0 - a0, w1 = b1 - a0, v0 = -w0, v1 = a1 - b0;
    const T sa0 = cross(ea, w0), sa1 = cross(ea, w1), sb0 = cross(eb, v0), sb1 = cross(eb, v1);
    const T sides_a = sa0 * sa1, sides_b = sb0 * sb1, zero(0);
    if (sides_a < zero && sides_b < zero) return CapVerdict::Overlap;
    const T aa = norm2(ea), bb = norm2(eb);
    const std::array<T, 4> ms{
        cap_clearance(w0, ea, aa, sa0, r2), cap_clearance(w1, ea, aa, sa1, r2),
        cap_clearance(v0, eb, bb, sb0, r2), cap_clearance(v1, eb, bb, sb1, r2)
    };
    bool sep = (sides_a >= zero || sides_b >= zero);
    for (const auto& m : ms) {
        if (m < zero) return CapVerdict::Overlap;
        sep = sep && (m >= zero);
    }
    return sep ? CapVerdict::Separated : CapVerdict::Undecided;
}

// Certify point-pair OVERLAP with adaptive precision 64 -> 128 -> 256 -> 512 (and exact Q fallback)!
bool certify_pair_overlap(const VerifiedShape& sh, const Pose& p1, const Pose& p2, double delta_half) {
    if (!sh.capsules.empty()) {
        // Fast pure-double hint to pick candidate overlapping capsule pairs FIRST (zero trust: every hit verified in Arb!)
        auto fp_rot = [&](double t, int ch) {
            const double den = 1.0 + t * t;
            double c = ch * (1.0 - t * t) / den, s = ch * (2.0 * t) / den;
            if (delta_half != 0.0) {
                const double dd = 1.0 + delta_half * delta_half;
                const double cd = (1.0 - delta_half * delta_half) / dd, sd = (2.0 * delta_half) / dd;
                const double nc = c * cd - s * sd, ns = s * cd + c * sd;
                c = nc; s = ns;
            }
            return std::pair<double, double>{c, s};
        };
        const auto [c1, s1] = fp_rot(p1.t_half, p1.chart);
        const auto [c2, s2] = fp_rot(p2.t_half, p2.chart);
        const double dx = p2.x - p1.x, dy = p2.y - p1.y;
        const size_t nc = sh.capsules.size();
        struct Cand { size_t i, j; double score; };
        std::vector<Cand> cands;
        cands.reserve(64);
        double amx[64], amy[64], ar[64], bmx[64], bmy[64], br[64];
        for (size_t i = 0; i < nc; ++i) {
            const auto& ca = sh.capsules[i];
            const double mx = 0.5 * (ca.a.x + ca.b.x), my = 0.5 * (ca.a.y + ca.b.y);
            const double hl = 0.5 * std::hypot(ca.b.x - ca.a.x, ca.b.y - ca.a.y);
            amx[i] = c1 * mx - s1 * my; amy[i] = s1 * mx + c1 * my; ar[i] = ca.r + hl + 1e-4;
            bmx[i] = c2 * mx - s2 * my + dx; bmy[i] = s2 * mx + c2 * my + dy; br[i] = ca.r + hl + 1e-4;
        }
        for (size_t i = 0; i < nc; ++i) {
            for (size_t j = 0; j < nc; ++j) {
                const double rsum = ar[i] + br[j];
                const double vx = bmx[j] - amx[i], vy = bmy[j] - amy[i];
                const double d2 = vx * vx + vy * vy;
                if (d2 <= rsum * rsum) cands.push_back({i, j, d2 - rsum * rsum});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& u, const Cand& v) { return u.score < v.score; });

        for (slong bits : {64, 128, 256, 512}) {
            g_prec = bits;
            const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
            const V2<B> cs1 = arm_rot(B(p1.t_half), p1.chart, B(delta_half));
            const V2<B> cs2 = arm_rot(B(p2.t_half), p2.chart, B(delta_half));
            // Test sorted candidate pairs first (hits on #1 almost always!)
            for (const auto& cd : cands) {
                const auto& ca = sh.capsules[cd.i];
                const auto& cb = sh.capsules[cd.j];
                const V2<B> a0 = rot(V2<B>{B(ca.a.x), B(ca.a.y)}, cs1);
                const V2<B> a1 = rot(V2<B>{B(ca.b.x), B(ca.b.y)}, cs1);
                const V2<B> b0 = rot(V2<B>{B(cb.a.x), B(cb.a.y)}, cs2) + d;
                const V2<B> b1 = rot(V2<B>{B(cb.b.x), B(cb.b.y)}, cs2) + d;
                const B r = B(ca.r) + B(cb.r);
                auto v = classify_capsule_pair(a0, a1, b0, b1, r * r);
                if (v == CapVerdict::Overlap) return true;
                if (v == CapVerdict::Undecided && bits == 512) {
                    const V2<Q> qd{Q(p2.x) - Q(p1.x), Q(p2.y) - Q(p1.y)};
                    const V2<Q> qcs1 = arm_rot(Q(p1.t_half), p1.chart, Q(delta_half));
                    const V2<Q> qcs2 = arm_rot(Q(p2.t_half), p2.chart, Q(delta_half));
                    const V2<Q> qa0 = rot(V2<Q>{Q(ca.a.x), Q(ca.a.y)}, qcs1);
                    const V2<Q> qa1 = rot(V2<Q>{Q(ca.b.x), Q(ca.b.y)}, qcs1);
                    const V2<Q> qb0 = rot(V2<Q>{Q(cb.a.x), Q(cb.a.y)}, qcs2) + qd;
                    const V2<Q> qb1 = rot(V2<Q>{Q(cb.b.x), Q(cb.b.y)}, qcs2) + qd;
                    const Q qr = Q(ca.r) + Q(cb.r);
                    if (classify_capsule_pair(qa0, qa1, qb0, qb1, qr * qr) == CapVerdict::Overlap) return true;
                }
            }
        }
        return false;
    }

    for (slong bits : {64, 128, 256, 512}) {
        g_prec = bits;
        const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
        if (sh.is_disk) {
            const B diam = B(2) * B(sh.r_max_arb);
            if (norm2(d) < diam * diam) return true;
        } else {
            const ArcTableB tab(sh);
            const OrientedArcB a(tab, p1.t_half, p1.chart, delta_half, false);
            const OrientedArcB b(tab, p2.t_half, p2.chart, delta_half, true);
            if (arc_positive_b(tab, a, b, d, B(0))) return true;
        }
    }
    return false;
}

bool certify_voxels_disjoint(
    const VerifiedShape& sh,
    const Pose& p1, const B& h1_in, const B& ch1_in,
    const Pose& p2, const B& h2_in, const B& ch2_in,
    double delta_half
) {
    for (slong bits : {64, 128, 256, 512}) {
        g_prec = bits;
        const B h1(h1_in), ch1(ch1_in), h2(h2_in), ch2(ch2_in);
        const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
        const B margin = h1 + B(sh.r_max_arb)*ch1 + h2 + B(sh.r_max_arb)*ch2;
        const B rsep = B(2)*B(sh.r_max_arb) + margin;
        if (norm2(d) >= rsep * rsep) return true;

        if (sh.is_disk) return false;
        if (!sh.arcs.empty()) {
            const ArcTableB tab(sh);
            if (arc_separated_b(sh, tab, p1, p2, delta_half, margin)) return true;
        } else {
            const V2<B> cs1 = arm_rot(B(p1.t_half), p1.chart, B(delta_half));
            const V2<B> cs2 = arm_rot(B(p2.t_half), p2.chart, B(delta_half));
            const size_t nc = sh.capsules.size();
            // Precompute all rotated capsule endpoints, midpoints & certified Arb bounding-sphere radii ONCE!
            struct RotCap { V2<B> p0, p1, mid; B r_eff, bnd_rad; };
            std::vector<RotCap> ra, rb;
            ra.reserve(nc); rb.reserve(nc);
            const B half(0.5);
            const bool zero_box = arb_is_zero(h1.v) && arb_is_zero(h2.v) &&
                                  arb_is_zero(ch1.v) && arb_is_zero(ch2.v);
            for (size_t i = 0; i < nc; ++i) {
                const auto& ca = sh.capsules[i];
                const V2<B> la0{B(ca.a.x), B(ca.a.y)}, la1{B(ca.b.x), B(ca.b.y)};
                const B rca = zero_box ? B(0) : max_b(norm_b(la0), norm_b(la1));
                const B hl  = half * norm_b(la1 - la0);
                const V2<B> a0 = rot(la0, cs1), a1 = rot(la1, cs1);
                const B re_a = B(ca.r) + h1 + rca * ch1;
                ra.push_back({a0, a1, {half*(a0.x+a1.x), half*(a0.y+a1.y)}, re_a, re_a + hl});

                const V2<B> b0 = rot(la0, cs2) + d, b1 = rot(la1, cs2) + d;
                const B re_b = B(ca.r) + h2 + rca * ch2;
                rb.push_back({b0, b1, {half*(b0.x+b1.x), half*(b0.y+b1.y)}, re_b, re_b + hl});
            }
            bool all_sep = true;
            for (size_t i = 0; i < nc && all_sep; ++i) {
                for (size_t j = 0; j < nc && all_sep; ++j) {
                    // Certified Arb bounding-disk broad-phase (eliminates ~95% of 1296 pairs instantly!)
                    const B bsum = ra[i].bnd_rad + rb[j].bnd_rad;
                    const B mdx = rb[j].mid.x - ra[i].mid.x;
                    if (abs_b(mdx) >= bsum) continue;
                    const B mdy = rb[j].mid.y - ra[i].mid.y;
                    if (abs_b(mdy) >= bsum) continue;
                    if (mdx * mdx + mdy * mdy >= bsum * bsum) continue;

                    const B r = ra[i].r_eff + rb[j].r_eff;
                    auto v = classify_capsule_pair(ra[i].p0, ra[i].p1, rb[j].p0, rb[j].p1, r * r);
                    if (v == CapVerdict::Undecided && bits == 512 && zero_box) {
                        const auto& ca = sh.capsules[i];
                        const auto& cb = sh.capsules[j];
                        const V2<Q> qd{Q(p2.x) - Q(p1.x), Q(p2.y) - Q(p1.y)};
                        const V2<Q> qcs1 = arm_rot(Q(p1.t_half), p1.chart, Q(delta_half));
                        const V2<Q> qcs2 = arm_rot(Q(p2.t_half), p2.chart, Q(delta_half));
                        const V2<Q> qa0 = rot(V2<Q>{Q(ca.a.x), Q(ca.a.y)}, qcs1);
                        const V2<Q> qa1 = rot(V2<Q>{Q(ca.b.x), Q(ca.b.y)}, qcs1);
                        const V2<Q> qb0 = rot(V2<Q>{Q(cb.a.x), Q(cb.a.y)}, qcs2) + qd;
                        const V2<Q> qb1 = rot(V2<Q>{Q(cb.b.x), Q(cb.b.y)}, qcs2) + qd;
                        const Q qr = Q(ca.r) + Q(cb.r);
                        v = classify_capsule_pair(qa0, qa1, qb0, qb1, qr * qr);
                    }
                    if (v != CapVerdict::Separated) all_sep = false;
                }
            }
            if (all_sep) return true;
        }
    }
    return false;
}

// Certify that a single blocker strictly eliminates an entire 3D dyadic box
// (SingleOwner = 1 or FourCornerConvex = 2; fixes exact (pa, pb) for C-ring!)
bool certify_leaf_elim(
    const VerifiedShape& sh,
    const Box3D& box,
    const Pose& blocker,
    double delta_half,
    uint8_t leaf_kind,
    uint16_t pa,
    uint16_t pb
) {
    require(leaf_kind == 1 || leaf_kind == 2, "invalid blocker leaf_kind");
    for (slong bits : {128, 256, 512}) {
        g_prec = bits;
        const B h_xy = sqrt_b(B(box.hx)*B(box.hx) + B(box.hy)*B(box.hy));
        const B chord = sh.is_disk ? B(0) : half_angle_chord_b(box.t0, box.t1);

        if (sh.is_disk) {
            const B diam = B(2) * B(sh.r_max_arb);
            if (leaf_kind == 1) {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B eff = diam - h_xy;
                if (arb_is_positive(eff.v) && norm2(d) < eff * eff) return true;
            }
            // Also 4 corners of spatial rectangle cover by convexity of disk!
            bool ok4 = true;
            for (double cx : {box.x0, box.x1}) {
                for (double cy : {box.y0, box.y1}) {
                    const V2<B> d{B(blocker.x) - B(cx), B(blocker.y) - B(cy)};
                    if (!(norm2(d) < diam * diam)) ok4 = false;
                }
            }
            if (ok4) return true;
            continue;
        }

        if (!sh.arcs.empty()) {
            const ArcTableB tab(sh);
            const OrientedArcB b(tab, blocker.t_half, blocker.chart, delta_half, true);
            const B diam_in = B(2) * B(sh.r_in_arb);
            // Inscribed disk quick kill
            {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B eff = diam_in - h_xy;
                if (arb_is_positive(eff.v) && norm2(d) < eff * eff) return true;
            }
            const OrientedArcB a(tab, box.tm, box.chart, delta_half, false);
            if (leaf_kind == 1) {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B delta = h_xy + B(sh.r_max_arb) * chord;
                if (arc_positive_b(tab, a, b, d, delta)) return true;
            }
            // Four-corner convexity for fixed angle interval [t0, t1]
            const B delta_ang = B(sh.r_max_arb) * chord;
            bool ok4 = true;
            for (double cx : {box.x0, box.x1}) {
                for (double cy : {box.y0, box.y1}) {
                    const V2<B> d{B(blocker.x) - B(cx), B(blocker.y) - B(cy)};
                    if (!arc_positive_b(tab, a, b, d, delta_ang)) { ok4 = false; break; }
                }
                if (!ok4) break;
            }
            if (ok4) return true;
            continue;
        }

        // Mode B: 36-capsule C-ring -> MUST fix the EXACT SAME capsule pair (pa, pb)!
        require(pa < sh.capsules.size() && pb < sh.capsules.size(), "C-ring leaf missing valid fixed (pa,pb)");
        const Capsule& ca = sh.capsules[pa];
        const Capsule& cb = sh.capsules[pb];
        const B rsum = B(ca.r) + B(cb.r);
        const V2<B> cs2 = arm_rot(B(blocker.t_half), blocker.chart, B(delta_half));
        const V2<B> b0_w = rot(V2<B>{B(cb.a.x), B(cb.a.y)}, cs2) + V2<B>{B(blocker.x), B(blocker.y)};
        const V2<B> b1_w = rot(V2<B>{B(cb.b.x), B(cb.b.y)}, cs2) + V2<B>{B(blocker.x), B(blocker.y)};
        const V2<B> a0_loc{B(ca.a.x), B(ca.a.y)}, a1_loc{B(ca.b.x), B(ca.b.y)};
        const B rcore_a = max_b(sqrt_b(norm2(a0_loc)), sqrt_b(norm2(a1_loc)));
        const V2<B> cs1 = arm_rot(B(box.tm), box.chart, B(delta_half));

        auto test_corner_cap = [&](double cx, double cy, const B& delta_c) -> bool {
            const V2<B> a0 = rot(a0_loc, cs1) + V2<B>{B(cx), B(cy)};
            const V2<B> a1 = rot(a1_loc, cs1) + V2<B>{B(cx), B(cy)};
            const B eff = rsum - delta_c;
            if (arb_is_positive(eff.v)) {
                if (classify_capsule_pair(a0, a1, b0_w, b1_w, eff * eff) == CapVerdict::Overlap) return true;
            }
            // Core crossing case (eff <= 0): check exact parallelogram core depth > -eff
            if (!arb_is_positive(eff.v)) {
                const B need = -eff;
                const V2<B> ea = a1 - a0, eb = b1_w - b0_w, dd = b0_w - a0;
                const B la = sqrt_b(norm2(ea)), lb = sqrt_b(norm2(eb));
                auto margin = [&](const V2<B>& e, const V2<B>& v, const V2<B>& f, const B& l) {
                    const B h = cross(e, v), k = cross(e, f);
                    const B mn = min_b(h, h + k), mx = max_b(h, h + k);
                    return min_b(-mn, mx) / l;
                };
                if (min_b(margin(ea, dd, eb, la), margin(eb, -dd, ea, lb)) > need) return true;
            }
            return false;
        };

        if (leaf_kind == 1) {
            const B delta_all = h_xy + rcore_a * chord;
            if (test_corner_cap(box.xm, box.ym, delta_all)) return true;
        }
        // Four-corner convexity with the EXACT SAME capsule pair (pa, pb) at all 4 spatial corners!
        const B delta_ang = rcore_a * chord;
        if (test_corner_cap(box.x0, box.y0, delta_ang) &&
            test_corner_cap(box.x1, box.y0, delta_ang) &&
            test_corner_cap(box.x0, box.y1, delta_ang) &&
            test_corner_cap(box.x1, box.y1, delta_ang)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// 6. Exact Dyadic Partition Completeness Verifier (3D Binary Trie — Zero Gaps/Overlaps!)
// ============================================================================

struct DyadicBoxKey {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt;
};

// Verify that `leaves` form a 100% disjoint, complete partition of a single dyadic root
// (root_ix, root_iy, root_lx, root_ly) x chart (chart_idx in {0, 1}, lt = 0)!
// Uses exact rational dyadic volume sum + pairwise spatial-angular non-overlap via sorted intervals!
void verify_dyadic_tile_partition(
    uint32_t root_ix, uint32_t root_iy, uint8_t root_lx, uint8_t root_ly,
    int n_charts,
    const std::vector<DyadicBoxKey>& leaves
) {
    // Check each leaf belongs to root tile & compute exact dyadic volume per chart in fmpq
    std::array<Q, 2> vol{Q(0), Q(0)};
    struct Rect3 {
        uint64_t x0, x1, y0, y1, t0, t1;
    };
    std::array<std::vector<Rect3>, 2> rects;
    uint8_t max_lx = root_lx, max_ly = root_ly, max_lt = 0;

    for (const auto& l : leaves) {
        require(l.lx >= root_lx && l.ly >= root_ly, "leaf coarser than root tile");
        require((l.ix >> (l.lx - root_lx)) == root_ix && (l.iy >> (l.ly - root_ly)) == root_iy,
                "leaf outside root tile");
        const uint32_t cidx = (n_charts == 1) ? 0u : (l.it >> l.lt);
        require(cidx < static_cast<uint32_t>(n_charts), "invalid chart index in leaf");
        if (l.lx > max_lx) max_lx = l.lx;
        if (l.ly > max_ly) max_ly = l.ly;
        if (l.lt > max_lt) max_lt = l.lt;

        // Exact dyadic weight = 2^{-((lx-root_lx) + (ly-root_ly) + lt)}
        const uint32_t exp = uint32_t(l.lx - root_lx) + uint32_t(l.ly - root_ly) + uint32_t(l.lt);
        fmpq_t w; fmpq_init(w);
        fmpz_one(fmpq_numref(w));
        fmpz_one(fmpq_denref(w));
        fmpz_mul_2exp(fmpq_denref(w), fmpq_denref(w), exp);
        fmpq_add(vol[cidx].v, vol[cidx].v, w);
        fmpq_clear(w);
    }

    for (int c = 0; c < n_charts; ++c) {
        require(vol[c] == Q(1), "dyadic partition volume sum != 1 (gap or overlap!)");
    }

    // Exact non-overlap check: scale local coordinates to integer grid [0, 2^span_x] x [0, 2^span_y] x [0, 2^max_lt]
    // and sweep-line verify ZERO interior overlaps!
    const uint32_t sx_bits = max_lx - root_lx;
    const uint32_t sy_bits = max_ly - root_ly;
    require(sx_bits <= 30 && sy_bits <= 30 && max_lt <= 30, "dyadic leaf span exceeds 30 bits");
    for (const auto& l : leaves) {
        const uint32_t cidx = (n_charts == 1) ? 0u : (l.it >> l.lt);
        const uint32_t lix = l.ix - (root_ix << (l.lx - root_lx));
        const uint32_t liy = l.iy - (root_iy << (l.ly - root_ly));
        const uint32_t lit = (n_charts == 1) ? 0u : (l.it & ((l.lt == 0u) ? 0u : ((1u << l.lt) - 1u)));
        const uint64_t x0 = uint64_t(lix) << (max_lx - l.lx);
        const uint64_t x1 = uint64_t(lix + 1u) << (max_lx - l.lx);
        const uint64_t y0 = uint64_t(liy) << (max_ly - l.ly);
        const uint64_t y1 = uint64_t(liy + 1u) << (max_ly - l.ly);
        const uint64_t t0 = (n_charts == 1) ? 0ULL : (uint64_t(lit) << (max_lt - l.lt));
        const uint64_t t1 = (n_charts == 1) ? 1ULL : (uint64_t(lit + 1u) << (max_lt - l.lt));
        rects[cidx].push_back({x0, x1, y0, y1, t0, t1});
    }

    for (int c = 0; c < n_charts; ++c) {
        auto& rv = rects[c];
        std::sort(rv.begin(), rv.end(), [](const Rect3& a, const Rect3& b) {
            if (a.x0 != b.x0) return a.x0 < b.x0;
            if (a.y0 != b.y0) return a.y0 < b.y0;
            return a.t0 < b.t0;
        });
        for (size_t i = 0; i < rv.size(); ++i) {
            for (size_t j = i + 1; j < rv.size() && rv[j].x0 < rv[i].x1; ++j) {
                if (rv[j].y0 < rv[i].y1 && rv[i].y0 < rv[j].y1 &&
                    rv[j].t0 < rv[i].t1 && rv[i].t0 < rv[j].t1) {
                    throw std::runtime_error("dyadic partition contains overlapping leaves!");
                }
            }
        }
    }
}

// ============================================================================
// 7. Receipt Deserialization & Complete Arm / Pair Cold Verification
// ============================================================================

struct LeafRec {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt, kind, blocker_fin;
    uint16_t pa, pb;
    uint32_t blocker_id;
};

struct VoxelRec {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt, mask;
};

struct FinOpRec {
    uint8_t op, axis_or_arm, leaf_kind, blocker_fin;
    uint16_t idx, pa, pb;
    uint32_t blocker_id;
};

struct FinAccRec {
    double x, y, t_half;
    int32_t chart;
    uint32_t fin_step;
};

struct ArmSummary {
    uint64_t pair_id;
    uint8_t status, iso_used_fine, arm_idx;
    uint32_t flags;
    uint64_t n_arrivals, n_acc_p1, n_rej_p1, n_unc_p1;
    uint32_t n_A_in_W, n_U_in_W;
    uint64_t n_fin_thin_steps, n_fin_proposals;
    uint32_t n_fin_acc, n_fin_acc_in_W;
    uint32_t L_int, U_int;
    double X_lo, X_hi;
    uint32_t direct_leaves, iso_tiles_exp, iso_active_init, iso_moat_leaves, iso_disjoint_surv, fin_ops_count;
    uint64_t witness_digest;
};

struct ArmReceipt {
    uint64_t pair_id;
    uint8_t arm_idx, status, iso_lxy, iso_lt, iso_tile_shift;
    uint32_t fin_stream_tag;
    double delta_half;
    std::string shape_name;
    ArmSummary summary;
    std::vector<uint8_t> arrival_states;
    std::vector<LeafRec> direct_leaves;
    std::vector<std::pair<uint16_t, uint16_t>> iso_tiles;
    std::vector<LeafRec> iso_moat_leaves;
    std::vector<VoxelRec> iso_active;
    std::vector<VoxelRec> iso_disjoint_surv;
    std::vector<FinAccRec> fin_accepted;
    std::vector<FinOpRec> fin_ops;
};

struct PairReceipt {
    uint64_t pair_id;
    uint8_t is_paired, coupled_finisher;
    ArmReceipt arm_a, arm_b;
    std::vector<VoxelRec> coupled_init_C;
    std::vector<FinOpRec> coupled_fin_ops;
};

ArmReceipt read_arm_receipt(BinReader& r) {
    ArmReceipt a{};
    a.pair_id        = r.u64();
    a.arm_idx        = r.u8();
    a.status         = r.u8();
    a.iso_lxy        = r.u8();
    a.iso_lt         = r.u8();
    a.iso_tile_shift = r.u8();
    r.take(3);
    a.fin_stream_tag = r.u32();
    a.delta_half     = r.f64();
    a.shape_name     = r.cstr64();

    // MoatGenArmRecord exact layout
    auto& s = a.summary;
    s.pair_id       = r.u64();
    s.status        = r.u8();
    s.iso_used_fine = r.u8();
    s.arm_idx       = r.u8();
    r.u8(); // pad0
    s.flags         = r.u32();
    s.n_arrivals    = r.u64();
    s.n_acc_p1      = r.u64();
    s.n_rej_p1      = r.u64();
    s.n_unc_p1      = r.u64();
    s.n_A_in_W      = r.u32();
    s.n_U_in_W      = r.u32();
    s.n_fin_thin_steps = r.u64();
    s.n_fin_proposals  = r.u64();
    s.n_fin_acc        = r.u32();
    s.n_fin_acc_in_W   = r.u32();
    s.L_int         = r.u32();
    s.U_int         = r.u32();
    s.X_lo          = r.f64();
    s.X_hi          = r.f64();
    s.direct_leaves     = r.u32();
    s.iso_tiles_exp     = r.u32();
    s.iso_active_init   = r.u32();
    s.iso_moat_leaves   = r.u32();
    s.iso_disjoint_surv = r.u32();
    s.fin_ops_count     = r.u32();
    s.witness_digest    = r.u64();

    auto read_leaves = [&]() {
        const uint32_t n = r.u32();
        std::vector<LeafRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].ix = r.u32(); out[i].iy = r.u32(); out[i].it = r.u32();
            out[i].lx = r.u8(); out[i].ly = r.u8(); out[i].lt = r.u8();
            out[i].kind = r.u8(); out[i].blocker_fin = r.u8(); r.u8();
            out[i].pa = r.u16(); out[i].pb = r.u16(); r.u16(); // 2-byte alignment pad before blocker_id
            out[i].blocker_id = r.u32();
        }
        return out;
    };
    auto read_voxels = [&]() {
        const uint32_t n = r.u32();
        std::vector<VoxelRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].ix = r.u32(); out[i].iy = r.u32(); out[i].it = r.u32();
            out[i].lx = r.u8(); out[i].ly = r.u8(); out[i].lt = r.u8(); out[i].mask = r.u8();
        }
        return out;
    };
    auto read_ops = [&]() {
        const uint32_t n = r.u32();
        std::vector<FinOpRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].op = r.u8(); out[i].axis_or_arm = r.u8();
            out[i].leaf_kind = r.u8(); out[i].blocker_fin = r.u8();
            out[i].idx = r.u16(); out[i].pa = r.u16(); out[i].pb = r.u16(); r.u16();
            out[i].blocker_id = r.u32();
        }
        return out;
    };

    const uint32_t n_as = r.u32();
    auto as_bytes = r.take(n_as);
    a.arrival_states.assign(as_bytes.begin(), as_bytes.end());
    a.direct_leaves = read_leaves();
    const uint32_t n_tiles = r.u32();
    a.iso_tiles.resize(n_tiles);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        uint16_t tx = r.u16(), ty = r.u16();
        a.iso_tiles[i] = {tx, ty};
    }
    a.iso_moat_leaves   = read_leaves();
    a.iso_active        = read_voxels();
    a.iso_disjoint_surv = read_voxels();
    const uint32_t n_fa = r.u32();
    a.fin_accepted.resize(n_fa);
    for (uint32_t i = 0; i < n_fa; ++i) {
        a.fin_accepted[i].x = r.f64();
        a.fin_accepted[i].y = r.f64();
        a.fin_accepted[i].t_half = r.f64();
        a.fin_accepted[i].chart = r.i32();
        a.fin_accepted[i].fin_step = r.u32();
    }
    a.fin_ops = read_ops();
    return a;
}

// Strict header parameter validation BEFORE touching rain or any receipt!
void validate_header_params(const Params& p, double max_rmax) {
    require(std::isfinite(p.R_W) && std::isfinite(p.R_out) && std::isfinite(p.T_1) &&
            std::isfinite(p.tile_size) && std::isfinite(p.slab_dt) && std::isfinite(p.B_root) &&
            std::isfinite(p.delta_half_a) && std::isfinite(p.delta_half_b),
            "non-finite header parameter");
    require(p.R_W > 0.0 && p.R_W <= 1000.0, "header R_W out of valid range (0, 1000]");
    require(p.R_out > p.R_W + 2.0 * max_rmax, "header R_out <= R_W + 2*r_max");
    require(p.T_1 > 0.0 && p.tile_size > 0.0 && p.slab_dt > 0.0, "non-positive header T_1 / tile_size / slab_dt");
    require(p.B_root >= p.R_W && p.B_root >= p.R_out && p.B_root >= 1.0 && p.B_root <= 1024.0,
            "header B_root fails B_root >= max(R_W, R_out) or out of [1, 1024]");
    // Exact power-of-2 check on B_root (zero fraction bits in IEEE-754 binary64)
    require((std::bit_cast<uint64_t>(p.B_root) & ((1ULL << 52) - 1ULL)) == 0ULL,
            "header B_root is not an exact power of 2");
    require(std::abs(p.delta_half_a) <= 1.0 && std::abs(p.delta_half_b) <= 1.0,
            "header delta_half out of [-1, 1]");
    require(p.max_cover_depth >= 1u && p.max_cover_depth <= 60u, "header max_cover_depth out of [1, 60]");
    require(p.iso_lxy_coarse >= 1u && p.iso_lxy_coarse <= 16u &&
            p.iso_lxy_fine >= 1u && p.iso_lxy_fine <= 16u, "header iso_lxy out of [1, 16]");
    require(p.iso_lt_coarse <= 14u && p.iso_lt_fine <= 14u, "header iso_lt out of [0, 14]");
    require(p.iso_tile_shift <= 6u && p.iso_lxy_coarse >= p.iso_tile_shift &&
            p.iso_lxy_fine >= p.iso_tile_shift, "header iso_tile_shift invalid");
    require(p.fin_max_depth >= 1u && p.fin_max_depth <= 60u && p.fin_refine_rej >= 1u &&
            p.fin_max_steps >= 1u && p.fin_ang_shift <= 12u, "header finisher params out of bounds");
    require(p.enable_stage3 <= 1u && p.enable_finisher <= 1u, "header enable flags invalid");
    const double n_slabs_d = std::ceil(p.T_1 / p.slab_dt);
    require(std::isfinite(n_slabs_d) && n_slabs_d >= 1.0 && n_slabs_d <= 256.0, "header n_slabs out of [1, 256]");
    const double t_span = std::floor(p.R_out / p.tile_size) + 2.0;
    require(t_span <= 63.0, "header tile span exceeds ZigZag [-64, 63] bijection");
}

// Strict per-arm record binding against header (pair_id, arm_idx, shape, delta_half, status, iso levels!)
void bind_arm_receipt(
    const ArmReceipt& rec,
    uint64_t expected_pair_id,
    uint8_t expected_arm_idx,
    const VerifiedShape& sh,
    const Params& params,
    double expected_delta_half
) {
    require(rec.pair_id == expected_pair_id, "arm pair_id mismatch");
    require(rec.summary.pair_id == expected_pair_id, "arm summary.pair_id mismatch");
    require(rec.arm_idx == expected_arm_idx && rec.summary.arm_idx == expected_arm_idx, "arm_idx mismatch");
    require(rec.status <= 3u && rec.status == rec.summary.status, "arm status invalid or summary mismatch");
    require(rec.shape_name == sh.name, "arm shape_name does not match header shape!");
    require(std::bit_cast<uint64_t>(rec.delta_half) == std::bit_cast<uint64_t>(expected_delta_half),
            "arm delta_half does not match header delta_half_a/b!");
    require(rec.summary.iso_used_fine <= 1u, "arm iso_used_fine invalid");
    if (params.enable_stage3 == 0u) {
        require(rec.status != 1u && rec.status != 2u,
                "ISOLATED_ACTIVE / FINISHED_STRICT claimed when header.enable_stage3 == 0!");
        require(rec.iso_tiles.empty() && rec.iso_moat_leaves.empty() &&
                rec.iso_active.empty() && rec.iso_disjoint_surv.empty() &&
                rec.fin_ops.empty() && rec.fin_accepted.empty(),
                "Stage-3 isolation/finisher payload present when header.enable_stage3 == 0!");
    }
    if (rec.status == 0u) {
        require(rec.iso_tiles.empty() && rec.iso_moat_leaves.empty() &&
                rec.iso_active.empty() && rec.iso_disjoint_surv.empty(),
                "DIRECT_STRICT has Stage-3 isolation payload!");
    }
    if (rec.status == 1u || rec.status == 2u) {
        const uint8_t exp_lxy = (rec.summary.iso_used_fine != 0u) ? params.iso_lxy_fine : params.iso_lxy_coarse;
        const uint8_t exp_lt  = sh.is_disk ? 0u : ((rec.summary.iso_used_fine != 0u) ? params.iso_lt_fine : params.iso_lt_coarse);
        require(rec.iso_lxy == exp_lxy && rec.iso_lt == exp_lt,
                "arm iso_lxy/iso_lt does not match header coarse/fine resolution!");
    }
}

// Replay & verify Stage 1 3-state {R, A, U} for one arm in FLINT Arb!
// Supports verifiable partial prefix ONLY when a genuine prefix cap flag fired on UNSEALED_SAFE_INTERVAL!
struct VerifiedPrefix {
    std::vector<Pose> A;
    std::vector<Pose> U;
    uint32_t n_A_in_W = 0;
    uint32_t n_U_in_W = 0;
    bool partial_cap = false;
};

VerifiedPrefix verify_stage1_prefix(
    const VerifiedShape& sh,
    const Params& params,
    const RegenRain& rrain,
    const ArmReceipt& rec
) {
    const auto& rain = rrain.pts;
    constexpr uint32_t F_PREFIX_CAPS = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5);
    const bool has_cap_flag = (rec.summary.flags & F_PREFIX_CAPS) != 0u;
    VerifiedPrefix out;
    if (rec.arrival_states.size() < rain.size()) {
        // Partial prefix permitted ONLY for UNSEALED_SAFE_INTERVAL with a verified real cap!
        require(rec.status == 3u && has_cap_flag,
                "truncated arrival_states without UNSEALED prefix-cap flag");
        out.partial_cap = true;
    } else {
        require(rec.arrival_states.size() == rain.size(),
                "arrival count mismatch between regenerated rain and receipt");
    }

    const size_t n_check = rec.arrival_states.size();
    const double cut2 = (2.0 * sh.r_max_arb + 1e-6) * (2.0 * sh.r_max_arb + 1e-6);
    uint64_t n_rej_cnt = 0;

    for (size_t i = 0; i < n_check; ++i) {
        const auto& pt = rain[i];
        const Pose p{pt.x, pt.y, pt.t_half, int(pt.chart)};
        const uint8_t cls = rec.arrival_states[i];
        if (cls == 1u) {
            // Engine marked R: MUST prove strict overlap with at least one earlier A!
            bool proved_ov = false;
            for (const auto& a : out.A) {
                const double dx = a.x - p.x, dy = a.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (certify_pair_overlap(sh, p, a, rec.delta_half)) { proved_ov = true; break; }
            }
            require(proved_ov, "Stage 1 R arrival failed Arb overlap proof against earlier A");
            ++n_rej_cnt;
        } else if (cls == 0u) {
            // Engine marked A: MUST prove M(p)+R_* <= R_out AND disjoint from ALL earlier A and U!
            g_prec = 128;
            const V2<B> cs = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(p.t_half), p.chart, B(rec.delta_half));
            require(arb_exterior_safe(sh, B(p.x), B(p.y), cs, B(0), params.R_out),
                    "Stage 1 A arrival failed Arb exterior exclusion M(p)+R_* <= R_out");
            for (const auto& a : out.A) {
                const double dx = a.x - p.x, dy = a.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                require(certify_voxels_disjoint(sh, p, B(0), B(0), a, B(0), B(0), rec.delta_half),
                        "Stage 1 A arrival failed Arb disjointness against earlier A");
            }
            for (const auto& u : out.U) {
                const double dx = u.x - p.x, dy = u.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                require(certify_voxels_disjoint(sh, p, B(0), B(0), u, B(0), B(0), rec.delta_half),
                        "Stage 1 A arrival failed Arb disjointness against earlier U");
            }
            out.A.push_back(p);
        } else {
            require(cls == 2u, "invalid 3-state tag");
            out.U.push_back(p);
        }
    }

    if (out.partial_cap) {
        // Verify that a real engine cap was actually hit at rain[n_check]!
        bool ok_acc = false;
        if (((rec.summary.flags & (1u << 4)) != 0u) && (out.A.size() == 2048u) && (n_check < rain.size())) {
            // Confirm rain[n_check] genuinely qualifies as A (exterior-safe and disjoint from all A and U)!
            const auto& nxt = rain[n_check];
            const Pose np{nxt.x, nxt.y, nxt.t_half, int(nxt.chart)};
            g_prec = 128;
            const V2<B> ncs = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(np.t_half), np.chart, B(rec.delta_half));
            bool ok_next_a = arb_exterior_safe(sh, B(np.x), B(np.y), ncs, B(0), params.R_out);
            for (const auto& a : out.A) {
                if (!ok_next_a) break;
                const double dx = a.x - np.x, dy = a.y - np.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (!certify_voxels_disjoint(sh, np, B(0), B(0), a, B(0), B(0), rec.delta_half)) ok_next_a = false;
            }
            for (const auto& u : out.U) {
                if (!ok_next_a) break;
                const double dx = u.x - np.x, dy = u.y - np.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (!certify_voxels_disjoint(sh, np, B(0), B(0), u, B(0), B(0), rec.delta_half)) ok_next_a = false;
            }
            ok_acc = ok_next_a;
        }
        const bool ok_unc  = ((rec.summary.flags & (1u << 5)) != 0u) && (out.U.size() == 24576u) && (n_check < rain.size());
        const bool ok_slab = ((rec.summary.flags & (1u << 3)) != 0u) && rrain.hit_slab_cap &&
                             (n_check == rrain.cap_prefix_len);
        require(ok_acc || ok_unc || ok_slab,
                "partial prefix did not actually hit claimed ACC/UNC/SLAB cap!");
    }

    require(out.A.size() == rec.summary.n_acc_p1, "n_acc_p1 mismatch");
    require(out.U.size() == rec.summary.n_unc_p1, "n_unc_p1 mismatch");
    require(n_rej_cnt == rec.summary.n_rej_p1, "n_rej_p1 mismatch");
    require(n_check == rec.summary.n_arrivals, "n_arrivals mismatch");

    const bool bdy_flag = (rec.status == 3u) && ((rec.summary.flags & (1u << 17)) != 0u);
    g_prec = 128;
    const B rw2 = B(params.R_W) * B(params.R_W);
    for (const auto& a : out.A) {
        const B r2 = B(a.x)*B(a.x) + B(a.y)*B(a.y);
        if (r2 <= rw2) ++out.n_A_in_W;
        else if (!(r2 > rw2)) require(bdy_flag, "Stage 1 A center ambiguous on boundary of W");
    }
    for (const auto& u : out.U) {
        const B r2 = B(u.x)*B(u.x) + B(u.y)*B(u.y);
        if (r2 <= rw2) ++out.n_U_in_W;
        else if (!(r2 > rw2)) require(bdy_flag, "Stage 1 U center ambiguous on boundary of W");
    }
    if (!bdy_flag) {
        require(out.n_A_in_W == rec.summary.n_A_in_W, "n_A_in_W mismatch");
        require(out.n_U_in_W == rec.summary.n_U_in_W, "n_U_in_W mismatch");
    }
    if (rec.status != 3u) {
        // Enforce n_U(W) == 0 for DIRECT_STRICT, ISOLATED_ACTIVE, and FINISHED_STRICT!
        require(out.n_U_in_W == 0u && rec.summary.n_U_in_W == 0u,
                "non-UNSEALED status has n_U(W) > 0!");
    }
    return out;
}

// Verify Stage 2 DIRECT_STRICT certificate in FLINT Arb!
void verify_direct_strict(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const ArmReceipt& rec
) {
    require(!rec.direct_leaves.empty(), "DIRECT_STRICT receipt has empty leaf list");
    require(pref.n_U_in_W == 0u && rec.summary.n_U_in_W == 0u, "DIRECT_STRICT has n_U(W) != 0");
    std::vector<DyadicBoxKey> keys;
    keys.reserve(rec.direct_leaves.size());
    for (const auto& l : rec.direct_leaves) {
        keys.push_back({l.ix, l.iy, l.it, l.lx, l.ly, l.lt});
        const Box3D box = make_box3d(l.ix, l.iy, l.it, l.lx, l.ly, l.lt, params.B_root, sh.is_disk);
        if (l.kind == 0u) {
            g_prec = 128;
            require(arb_box_out_of_window(box, params.R_W), "OUT_OF_WINDOW leaf intersects closed W");
        } else {
            require(l.blocker_fin == 0u && l.blocker_id < pref.A.size(), "DIRECT_STRICT blocker not in A_T1");
            require(certify_leaf_elim(sh, box, pref.A[l.blocker_id], rec.delta_half, l.kind, l.pa, l.pb),
                    "DIRECT_STRICT leaf failed Arb blocker elimination proof");
        }
    }
    // Exact dyadic partition completeness over root [-B_root, B_root]^2 x S^1 (already verified B_root >= R_W)!
    verify_dyadic_tile_partition(0u, 0u, 0u, 0u, sh.charts, keys);
    require(rec.summary.L_int == pref.n_A_in_W && rec.summary.U_int == pref.n_A_in_W,
            "DIRECT_STRICT L_int / U_int != n_A_in_W");
}

// Verify Stage 3 Isolation Theorem (Conditions 1-4) in FLINT Arb!
void verify_isolation_certificate(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const ArmReceipt& rec
) {
    const uint8_t l_xy = rec.iso_lxy;
    const uint8_t l_tile = (l_xy > 6u) ? 6u : l_xy;
    const uint32_t n_tiles_side = 1u << l_tile;
    require(rec.iso_tile_shift == uint8_t(l_xy - l_tile), "iso_tile_shift mismatch");

    std::set<std::pair<uint16_t, uint16_t>> exp_tiles;
    for (const auto& tc : rec.iso_tiles) {
        require(tc.first < n_tiles_side && tc.second < n_tiles_side, "iso tile out of range");
        require(exp_tiles.insert(tc).second, "duplicate tile in iso_tiles");
    }

    // Condition (a): EVERY tile overlapping closed W = B_{R_W}(0) MUST be in exp_tiles!
    g_prec = 128;
    for (uint32_t ty = 0; ty < n_tiles_side; ++ty) {
        for (uint32_t tx = 0; tx < n_tiles_side; ++tx) {
            const Box3D tbox = make_box3d(tx, ty, 0u, l_tile, l_tile, 0u, params.B_root, true);
            if (!arb_box_out_of_window(tbox, params.R_W)) {
                require(exp_tiles.count({uint16_t(tx), uint16_t(ty)}) > 0,
                        "tile intersecting W missing from iso_tiles!");
            }
        }
    }

    // Group all moat leaves + iso_active + iso_disjoint_surv by expanded tile & verify exact partition!
    std::map<std::pair<uint16_t, uint16_t>, std::vector<DyadicBoxKey>> by_tile;
    for (const auto& tc : exp_tiles) by_tile[tc];

    for (const auto& l : rec.iso_moat_leaves) {
        require(l.lx >= l_tile && l.ly >= l_tile, "iso moat leaf coarser than tile");
        const uint16_t tx = uint16_t(l.ix >> (l.lx - l_tile));
        const uint16_t ty = uint16_t(l.iy >> (l.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso moat leaf outside exp_tiles");
        require(l.blocker_fin == 0u && l.blocker_id < pref.A.size(), "iso moat blocker not in A_T1");
        const Box3D box = make_box3d(l.ix, l.iy, l.it, l.lx, l.ly, l.lt, params.B_root, sh.is_disk);
        require(certify_leaf_elim(sh, box, pref.A[l.blocker_id], rec.delta_half, l.kind, l.pa, l.pb),
                "iso moat leaf failed Arb blocker elimination");
        by_tile[{tx, ty}].push_back({l.ix, l.iy, l.it, l.lx, l.ly, l.lt});
    }
    for (const auto& v : rec.iso_active) {
        require(v.lx == l_xy && v.ly == l_xy && v.lt == rec.iso_lt, "iso_active voxel wrong level");
        const uint16_t tx = uint16_t(v.ix >> (v.lx - l_tile));
        const uint16_t ty = uint16_t(v.iy >> (v.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso_active voxel outside exp_tiles");
        by_tile[{tx, ty}].push_back({v.ix, v.iy, v.it, v.lx, v.ly, v.lt});
    }
    for (const auto& w : rec.iso_disjoint_surv) {
        require(w.lx == l_xy && w.ly == l_xy && w.lt == rec.iso_lt, "iso_disjoint_surv voxel wrong level");
        const uint16_t tx = uint16_t(w.ix >> (w.lx - l_tile));
        const uint16_t ty = uint16_t(w.iy >> (w.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso_disjoint_surv voxel outside exp_tiles");
        const Box3D wbox = make_box3d(w.ix, w.iy, w.it, w.lx, w.ly, w.lt, params.B_root, sh.is_disk);
        g_prec = 128;
        require(arb_box_out_of_window(wbox, params.R_W), "iso_disjoint_surv voxel intersects W!");
        by_tile[{tx, ty}].push_back({w.ix, w.iy, w.it, w.lx, w.ly, w.lt});
    }
    for (const auto& [tc, keys] : by_tile) {
        verify_dyadic_tile_partition(tc.first, tc.second, l_tile, l_tile, sh.charts, keys);
    }

    // Condition (b)-(d): For EVERY active voxel v in C_0:
    //   1. Exterior safety M(v) + R_* <= R_out
    //   2. Every tile within 2*R_max + 2*h_xy of v is in exp_tiles (no omitted domain!)
    //   3. Certified disjoint from EVERY u in U_T1!
    //   4. Certified disjoint from EVERY w in iso_disjoint_surv!
    const double S_root = 2.0 * params.B_root;
    const double tile_side = std::ldexp(S_root, -int(l_tile));
    const double fine_h = std::ldexp(S_root, -int(l_xy));
    const double hxy_ub = fine_h * 0.7071067811865476 + 1e-12;
    const double R_reach = 2.0 * sh.r_max_arb + 2.0 * hxy_ub + 1e-6;

    for (const auto& v : rec.iso_active) {
        const Box3D vbox = make_box3d(v.ix, v.iy, v.it, v.lx, v.ly, v.lt, params.B_root, sh.is_disk);
        g_prec = 128;
        const B h1 = sqrt_b(B(vbox.hx)*B(vbox.hx) + B(vbox.hy)*B(vbox.hy));
        const B ch1 = sh.is_disk ? B(0) : half_angle_chord_b(vbox.t0, vbox.t1);
        const V2<B> cs1 = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(vbox.tm), vbox.chart, B(rec.delta_half));
        const B sweep1 = h1 + B(sh.r_max_arb) * ch1;
        require(arb_exterior_safe(sh, B(vbox.xm), B(vbox.ym), cs1, sweep1, params.R_out),
                "iso_active voxel failed Arb exterior exclusion!");

        // Tile-neighborhood closure (no omitted tile can touch N(v)!)
        const int32_t tx0 = static_cast<int32_t>(std::floor((vbox.xm - R_reach + params.B_root) / tile_side));
        const int32_t tx1 = static_cast<int32_t>(std::floor((vbox.xm + R_reach + params.B_root) / tile_side));
        const int32_t ty0 = static_cast<int32_t>(std::floor((vbox.ym - R_reach + params.B_root) / tile_side));
        const int32_t ty1 = static_cast<int32_t>(std::floor((vbox.ym + R_reach + params.B_root) / tile_side));
        require(tx0 >= 0 && tx1 < int32_t(n_tiles_side) && ty0 >= 0 && ty1 < int32_t(n_tiles_side),
                "iso_active conflict neighborhood reaches outside B_root!");
        for (int32_t ty = ty0; ty <= ty1; ++ty) {
            for (int32_t tx = tx0; tx <= tx1; ++tx) {
                require(exp_tiles.count({uint16_t(tx), uint16_t(ty)}) > 0,
                        "iso_active conflict neighborhood touches unexpanded tile!");
            }
        }

        const Pose pv{vbox.xm, vbox.ym, vbox.tm, vbox.chart};
        for (const auto& u : pref.U) {
            const double dx = u.x - pv.x, dy = u.y - pv.y;
            if (dx*dx + dy*dy > (R_reach + 1e-3)*(R_reach + 1e-3)) continue;
            require(certify_voxels_disjoint(sh, pv, h1, ch1, u, B(0), B(0), rec.delta_half),
                    "iso_active voxel failed Arb disjointness from U!");
        }
        for (const auto& w : rec.iso_disjoint_surv) {
            const Box3D wbox = make_box3d(w.ix, w.iy, w.it, w.lx, w.ly, w.lt, params.B_root, sh.is_disk);
            const double dx = wbox.xm - pv.x, dy = wbox.ym - pv.y;
            if (dx*dx + dy*dy > (R_reach + 1e-3)*(R_reach + 1e-3)) continue;
            g_prec = 128;
            const B h2 = sqrt_b(B(wbox.hx)*B(wbox.hx) + B(wbox.hy)*B(wbox.hy));
            const B ch2 = sh.is_disk ? B(0) : half_angle_chord_b(wbox.t0, wbox.t1);
            const Pose pw{wbox.xm, wbox.ym, wbox.tm, wbox.chart};
            require(certify_voxels_disjoint(sh, pv, h1, ch1, pw, h2, ch2, rec.delta_half),
                    "iso_active voxel failed Arb disjointness from iso_disjoint_surv!");
        }
    }
}

uint64_t ind_unbiased_u64_below(IndPhilox& rng, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    const uint64_t thresh = (0ULL - bound) % bound;
    while (true) {
        const uint64_t x = rng.next_u64();
        const unsigned __int128 prod = static_cast<unsigned __int128>(x) * bound;
        if (static_cast<uint64_t>(prod) >= thresh) return static_cast<uint64_t>(prod >> 64);
    }
}

bool voxel_key_less(const VoxelRec& a, const VoxelRec& b) {
    if (a.lx != b.lx) return a.lx < b.lx;
    if (a.ly != b.ly) return a.ly < b.ly;
    if (a.lt != b.lt) return a.lt < b.lt;
    if (a.it != b.it) return a.it < b.it;
    if (a.iy != b.iy) return a.iy < b.iy;
    return a.ix < b.ix;
}

void sort_voxels_canonical(std::vector<VoxelRec>& C) {
    std::sort(C.begin(), C.end(), voxel_key_less);
}

struct VerifiedFinisher {
    std::array<std::vector<Pose>, 2> fin_acc;
    std::array<uint32_t, 2> fin_in_W{0u, 0u};
};

// Zero-Trust Bit-Exact Finisher Op Replay in FLINT Arb!
//   - Canonical-sorts C at entry, before every DRAW_STEP, and before every SPLIT batch!
//   - Independently tracks consec_rej and enforces the EXACT deterministic integer SPLIT schedule!
//   - Replays BOTH FINISHED_STRICT AND ISOLATED_ACTIVE (when finisher ran) and returns independently
//     verified fin_acc & fin_in_W counts (NEVER trusting self-reported n_fin_acc_in_W!).
VerifiedFinisher verify_finisher_replay(
    uint64_t pair_id,
    uint32_t fin_stream_tag,
    const Params& params,
    std::vector<VoxelRec> C,
    const std::vector<FinOpRec>& ops,
    const VerifiedShape* sh[2],
    const VerifiedPrefix* pref[2],
    const ArmReceipt* rec[2]
) {
    if (sh[0] != nullptr && sh[1] != nullptr) {
        require(sh[0]->is_disk == sh[1]->is_disk,
                "FORBIDDEN: coupled finisher cannot mix disk and oriented shapes!");
    }
    const bool is_disk = (sh[0] != nullptr) ? sh[0]->is_disk : sh[1]->is_disk;
    VerifiedFinisher out;
    bool arm_done[2] = {sh[0] == nullptr, sh[1] == nullptr};
    uint32_t expected_step = 0u;
    uint32_t consec_rej = 0u;
    size_t op_i = 0u;

    auto consume_clear_arm = [&](int a) {
        require(op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a),
                "expected CLEAR_ARM_DONE op for sealed arm");
        ++op_i;
        const uint8_t bit = uint8_t(1u << a);
        g_prec = 128;
        size_t i = 0;
        while (i < C.size()) {
            if (C[i].mask & bit) {
                const Box3D box = make_box3d(C[i].ix, C[i].iy, C[i].it, C[i].lx, C[i].ly, C[i].lt,
                                             params.B_root, is_disk);
                require(arb_box_out_of_window(box, params.R_W),
                        "CLEAR_ARM_DONE claimed while active voxel still intersects W!");
                C[i].mask = uint8_t(C[i].mask & ~bit);
            }
            if (C[i].mask == 0u) { C[i] = C.back(); C.pop_back(); }
            else ++i;
        }
        arm_done[a] = true;
    };

    auto consume_elims_and_maybe_clear = [&](int a, bool only_newest_fin) {
        const uint8_t bit = uint8_t(1u << a);
        while (op_i < ops.size() && ops[op_i].op == 1u && ops[op_i].axis_or_arm == uint8_t(a)) {
            const auto& op = ops[op_i++];
            require(op.idx < C.size(), "ELIM_ARM idx out of bounds");
            require((C[op.idx].mask & bit) != 0u, "ELIM_ARM on inactive arm bit");
            if (only_newest_fin) {
                require(op.blocker_fin == 1u && !out.fin_acc[a].empty() &&
                        op.blocker_id == out.fin_acc[a].size() - 1u,
                        "post-accept ELIM_ARM must cite newest accepted particle");
            }
            const Pose blocker = (op.blocker_fin == 0u)
                ? (require(op.blocker_id < pref[a]->A.size(), "ELIM A id OOB"), pref[a]->A[op.blocker_id])
                : (require(op.blocker_id < out.fin_acc[a].size(), "ELIM A_fin id OOB"), out.fin_acc[a][op.blocker_id]);
            const Box3D box = make_box3d(C[op.idx].ix, C[op.idx].iy, C[op.idx].it,
                                         C[op.idx].lx, C[op.idx].ly, C[op.idx].lt, params.B_root, is_disk);
            require(certify_leaf_elim(*sh[a], box, blocker, rec[a]->delta_half, op.leaf_kind, op.pa, op.pb),
                    "Finisher ELIM_ARM witness failed FLINT Arb check!");
            C[op.idx].mask = uint8_t(C[op.idx].mask & ~bit);
            if (C[op.idx].mask == 0u) {
                C[op.idx] = C.back();
                C.pop_back();
            }
        }
        if (op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a)) {
            consume_clear_arm(a);
        }
    };

    // Initial canonical sort & optional immediate CLEAR_ARM_DONE if C already disjoint from W
    sort_voxels_canonical(C);
    for (int a = 0; a < 2; ++a) {
        if (!arm_done[a] && op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a)) {
            consume_clear_arm(a);
        }
    }

    bool stopped_fin_acc_cap = false;
    bool stopped_ambig_pred  = false;

    while (op_i < ops.size()) {
        require(!arm_done[0] || !arm_done[1], "unexpected finisher ops after all arms done");
        require(!C.empty(), "DRAW_STEP on empty C");
        require(expected_step < params.fin_max_steps, "finisher exceeded fin_max_steps");

        // Canonical sort C BEFORE DRAW_STEP (eliminates any dependence on voxel / ELIM order!)
        sort_voxels_canonical(C);

        const auto& dop = ops[op_i++];
        require(dop.op == 3u, "expected DRAW_STEP op (unexpected SPLIT/ELIM outside deterministic cadence!)");
        require(dop.blocker_id == expected_step, "DRAW_STEP fin_step sequence mismatch");
        ++expected_step;

        uint32_t d_min = 999u, d_max = 0u;
        for (const auto& v : C) {
            const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
            if (d < d_min) d_min = d;
            if (d > d_max) d_max = d;
        }
        require(d_max - d_min <= 48u, "finisher weight exponent spread > 48");
        std::vector<uint64_t> cum(C.size());
        uint64_t total_w = 0;
        for (size_t i = 0; i < C.size(); ++i) {
            const uint32_t d = uint32_t(C[i].lx) + uint32_t(C[i].ly) + uint32_t(C[i].lt);
            const uint64_t w = 1ULL << (d_max - d);
            require(total_w <= (~uint64_t{0} - w), "finisher cumulative weight overflow");
            total_w += w;
            cum[i] = total_w;
        }

        IndPhilox rng(params.seed_base, pair_id, fin_stream_tag, 0u, 3u, dop.blocker_id);
        const uint64_t target = ind_unbiased_u64_below(rng, total_w);
        const double ux = rng.uniform01();
        const double uy = rng.uniform01();
        const double ut = is_disk ? 0.0 : rng.uniform01();
        const double uv = is_disk ? 0.0 : rng.uniform01();

        const size_t j = size_t(std::upper_bound(cum.begin(), cum.end(), target) - cum.begin());
        require(j < C.size(), "binary search out of bounds");
        const auto v = C[j];
        const Box3D box = make_box3d(v.ix, v.iy, v.it, v.lx, v.ly, v.lt, params.B_root, is_disk);
        const double px = box.x0 + ux * (box.x1 - box.x0);
        const double py = box.y0 + uy * (box.y1 - box.y0);
        const double pt = is_disk ? 0.0 : (box.t0 + ut * (box.t1 - box.t0));

        if (!is_disk && !ind_haar_accept_exact(pt, uv)) {
            continue; // Haar-thinned reject: consec_rej unchanged, NO splits/elims allowed!
        }

        const Pose cand{px, py, pt, box.chart};
        bool any_accepted = false;
        bool early_stop = false;
        for (int a = 0; a < 2; ++a) {
            if (sh[a] == nullptr || arm_done[a]) continue;
            const uint8_t bit = uint8_t(1u << a);
            if ((v.mask & bit) == 0u) continue;
            const double cut2 = (2.0 * sh[a]->r_max_arb + 1e-6) * (2.0 * sh[a]->r_max_arb + 1e-6);

            bool blocked = false;
            bool ambig_hit = false;
            bool near_bdy = false;
            const bool allow_ambig_stop =
                (op_i == ops.size()) && (rec[a]->status == 1u) && ((rec[a]->summary.flags & (1u << 19)) != 0u);
            auto check_list = [&](const std::vector<Pose>& list) {
                for (const auto& q : list) {
                    const double dx = q.x - cand.x, dy = q.y - cand.y;
                    if (dx*dx + dy*dy > cut2) continue;
                    if (certify_pair_overlap(*sh[a], cand, q, rec[a]->delta_half)) {
                        blocked = true;
                        return;
                    }
                    if (!certify_voxels_disjoint(*sh[a], cand, B(0), B(0), q, B(0), B(0), rec[a]->delta_half)) {
                        if (allow_ambig_stop) {
                            ambig_hit = true;
                            return;
                        }
                        throw std::runtime_error("finisher proposal ambiguous against A union A_fin!");
                    }
                    if (allow_ambig_stop &&
                        !certify_voxels_disjoint(*sh[a], cand, B(1e-6), B(0), q, B(0), B(0), rec[a]->delta_half)) {
                        near_bdy = true;
                    }
                }
            };
            check_list(out.fin_acc[a]);
            if (!blocked && !ambig_hit) check_list(pref[a]->A);
            if (ambig_hit) {
                stopped_ambig_pred = true;
                early_stop = true;
                break;
            }
            if (!blocked) {
                if (out.fin_acc[a].size() >= 256u && op_i == ops.size() && rec[a]->status == 1u &&
                    ((rec[a]->summary.flags & (1u << 14)) != 0u)) {
                    stopped_fin_acc_cap = true;
                    early_stop = true;
                    break;
                }
                if (allow_ambig_stop && out.fin_acc[a].size() == rec[a]->fin_accepted.size() && near_bdy) {
                    stopped_ambig_pred = true;
                    early_stop = true;
                    break;
                }
                const size_t idx = out.fin_acc[a].size();
                require(idx < rec[a]->fin_accepted.size(), "cold replay accepted more particles than receipt!");
                const auto& exp_acc = rec[a]->fin_accepted[idx];
                if (!(std::bit_cast<uint64_t>(cand.x) == std::bit_cast<uint64_t>(exp_acc.x) &&
                      std::bit_cast<uint64_t>(cand.y) == std::bit_cast<uint64_t>(exp_acc.y) &&
                      std::bit_cast<uint64_t>(cand.t_half) == std::bit_cast<uint64_t>(exp_acc.t_half) &&
                      cand.chart == exp_acc.chart &&
                      dop.blocker_id == exp_acc.fin_step)) {
                    std::ostringstream oss;
                    oss << std::setprecision(17)
                        << "bit-exact finisher accepted pose mismatch! step=" << dop.blocker_id
                        << " exp_step=" << exp_acc.fin_step
                        << " cand=(" << cand.x << "," << cand.y << "," << cand.t_half << "," << cand.chart << ")"
                        << " exp=(" << exp_acc.x << "," << exp_acc.y << "," << exp_acc.t_half << "," << exp_acc.chart << ")"
                        << " j=" << j << " C_sz=" << C.size() << " total_w=" << total_w;
                    throw std::runtime_error(oss.str());
                }
                out.fin_acc[a].push_back(cand);
                any_accepted = true;
                consume_elims_and_maybe_clear(a, true);
            }
        }
        if (early_stop) break;

        if (any_accepted) consec_rej = 0u;
        else ++consec_rej;

        // Enforce 100% pure-integer deterministic SPLIT batch if and only if consec_rej == params.fin_refine_rej!
        if ((!arm_done[0] || !arm_done[1]) && !C.empty() && consec_rej >= params.fin_refine_rej) {
            consec_rej = 0u;
            sort_voxels_canonical(C);

            uint32_t cur_dmin = 999u;
            for (const auto& cv : C) {
                const uint32_t d = uint32_t(cv.lx) + uint32_t(cv.ly) + uint32_t(cv.lt);
                if (d < cur_dmin) cur_dmin = d;
            }
            const size_t snap_n = C.size();
            const uint32_t max_split_d = (snap_n <= 128u) ? (cur_dmin + 1u) : cur_dmin;
            for (size_t i = 0; i < snap_n; ++i) {
                if (C.size() >= 32768u) break;
                const VoxelRec cur = C[i];
                const uint32_t d = uint32_t(cur.lx) + uint32_t(cur.ly) + uint32_t(cur.lt);
                if (d >= params.fin_max_depth || d > max_split_d || d > cur_dmin + 40u) continue;

                const uint32_t ex_lvl = uint32_t(cur.lx);
                const uint32_t ey_lvl = uint32_t(cur.ly);
                const uint32_t et_lvl = is_disk ? 255u : (uint32_t(cur.lt) + uint32_t(params.fin_ang_shift));
                uint8_t exp_axis = 0u;
                if (ex_lvl <= ey_lvl && ex_lvl <= et_lvl) exp_axis = 0u;
                else if (ey_lvl <= et_lvl) exp_axis = 1u;
                else exp_axis = 2u;
                if (exp_axis == 2u && cur.lt >= 28u) exp_axis = (ex_lvl <= ey_lvl) ? 0u : 1u;

                require(op_i < ops.size(), "missing required deterministic SPLIT op!");
                const auto& sop = ops[op_i++];
                require(sop.op == 0u && sop.idx == uint16_t(i) && sop.axis_or_arm == exp_axis,
                        "SPLIT op violated canonical deterministic schedule (idx/axis mismatch)!");

                VoxelRec c0 = cur, c1 = cur;
                if (exp_axis == 0u) {
                    ++c0.lx; ++c1.lx; c0.ix = cur.ix << 1; c1.ix = c0.ix | 1u;
                } else if (exp_axis == 1u) {
                    ++c0.ly; ++c1.ly; c0.iy = cur.iy << 1; c1.iy = c0.iy | 1u;
                } else {
                    const uint32_t cidx = cur.it >> cur.lt;
                    const uint32_t lit = cur.it & ((cur.lt == 0u) ? 0u : ((1u << cur.lt) - 1u));
                    const uint8_t nlt = uint8_t(cur.lt + 1u);
                    c0.lt = c1.lt = nlt;
                    c0.it = (cidx << nlt) | (lit << 1);
                    c1.it = (cidx << nlt) | (lit << 1) | 1u;
                }
                C[i] = c0;
                C.push_back(c1);
            }

            for (int a = 0; a < 2; ++a) {
                if (sh[a] == nullptr || arm_done[a]) continue;
                consume_elims_and_maybe_clear(a, false);
            }
        }
    }

    require(op_i == ops.size(), "trailing unconsumed finisher ops!");
    const bool any_unfinished = (sh[0] != nullptr && !arm_done[0]) || (sh[1] != nullptr && !arm_done[1]);
    if (any_unfinished) {
        // Prove a GENUINE finisher stop condition actually fired at the end of replay!
        // Rejects forged header fin_max_steps = 65536 when replay only ran 2 steps!
        bool valid_stop = false;
        if (expected_step == params.fin_max_steps) {
            bool all_flag = true;
            for (int a = 0; a < 2; ++a) {
                if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 12)) == 0u)) all_flag = false;
            }
            if (all_flag) valid_stop = true;
        }
        if (!valid_stop && !C.empty()) {
            uint32_t dm = 999u, dx = 0u;
            for (const auto& v : C) {
                const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
                if (d < dm) dm = d;
                if (d > dx) dx = d;
            }
            bool w_bad = (dx - dm > 48u);
            if (!w_bad) {
                uint64_t tw = 0;
                for (const auto& v : C) {
                    const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
                    const uint64_t w = 1ULL << (dx - d);
                    if (tw > (~uint64_t{0} - w)) { w_bad = true; break; }
                    tw += w;
                }
            }
            if (w_bad) {
                bool all_flag = true;
                for (int a = 0; a < 2; ++a) {
                    if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 16)) == 0u)) all_flag = false;
                }
                if (all_flag) valid_stop = true;
            }
        }
        if (!valid_stop && stopped_fin_acc_cap) valid_stop = true;
        if (!valid_stop && expected_step >= 0x400000u) {
            bool any_rng = false;
            for (int a = 0; a < 2; ++a) {
                if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 0)) != 0u)) any_rng = true;
            }
            if (any_rng) valid_stop = true;
        }
        if (!valid_stop && stopped_ambig_pred) valid_stop = true;
        require(valid_stop,
                "ISOLATED_ACTIVE finisher stopped early without a verified stop condition!");
    }

    for (int a = 0; a < 2; ++a) {
        if (sh[a] == nullptr) continue;
        require(out.fin_acc[a].size() == rec[a]->fin_accepted.size(), "fin_accepted count mismatch");
        require(out.fin_acc[a].size() == rec[a]->summary.n_fin_acc, "summary.n_fin_acc mismatch");
        require(rec[a]->summary.n_fin_thin_steps == expected_step, "summary.n_fin_thin_steps mismatch");
        if (rec[a]->status == 2u) {
            require(arm_done[a], "FINISHED_STRICT arm never proved CLEAR_ARM_DONE!");
        } else if (rec[a]->status == 1u) {
            require(!arm_done[a], "ISOLATED_ACTIVE arm already proved CLEAR_ARM_DONE!");
        }
        g_prec = 128;
        const B rw2 = B(params.R_W) * B(params.R_W);
        uint32_t fin_in_W = 0;
        for (const auto& p : out.fin_acc[a]) {
            const B r2 = B(p.x)*B(p.x) + B(p.y)*B(p.y);
            if (r2 <= rw2) ++fin_in_W;
            else require(r2 > rw2, "finisher accepted center ambiguous on boundary of W");
        }
        require(fin_in_W == rec[a]->summary.n_fin_acc_in_W, "n_fin_acc_in_W mismatch");
        out.fin_in_W[a] = fin_in_W;
    }
    return out;
}

uint64_t compute_witness_digest_cold(
    const ArmSummary& s,
    const std::vector<Pose>& A,
    const std::vector<Pose>& U,
    const std::vector<Pose>& fin_acc
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(s.pair_id);
    mix((uint64_t(s.status) << 32) | (uint64_t(s.iso_used_fine) << 24) |
        (uint64_t(s.arm_idx) << 16) | uint64_t(s.flags));
    mix(s.n_arrivals);
    mix(s.n_acc_p1);
    mix(s.n_rej_p1);
    mix(s.n_unc_p1);
    mix((uint64_t(s.n_A_in_W) << 32) | uint64_t(s.n_U_in_W));
    mix(s.n_fin_thin_steps);
    mix(s.n_fin_proposals);
    mix((uint64_t(s.n_fin_acc) << 32) | uint64_t(s.n_fin_acc_in_W));
    mix((uint64_t(s.L_int) << 32) | uint64_t(s.U_int));
    mix(std::bit_cast<uint64_t>(s.X_lo));
    mix(std::bit_cast<uint64_t>(s.X_hi));
    mix((uint64_t(s.direct_leaves) << 32) | uint64_t(s.iso_tiles_exp));
    mix((uint64_t(s.iso_active_init) << 32) | uint64_t(s.iso_moat_leaves));
    mix((uint64_t(s.iso_disjoint_surv) << 32) | uint64_t(s.fin_ops_count));
    for (const auto& p : A) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    for (const auto& p : U) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    for (const auto& p : fin_acc) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    return h;
}

void verify_arm_bounds(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const std::vector<Pose>& verified_fin_acc,
    uint32_t verified_fin_in_W,
    const ArmReceipt& rec
) {
    g_prec = 128;
    const B W_area = pi_b() * B(params.R_W) * B(params.R_W);
    const B A_lo(sh.area_lo_arb), A_hi(sh.area_hi_arb);
    const B num_area = pi_b() * (B(params.R_W) + B(sh.r_max_arb)) * (B(params.R_W) + B(sh.r_max_arb));
    const B ratio = num_area / A_lo;

    // Exact FLINT fmpz lower bound on required U_int:
    //   U_int MUST be >= floor(upper_bound(|W + B_{R_max}| / |K|)) AND U_int >= L_int!
    //   Rejects R_W = 2^-60, U_int = 0 counterexample cleanly!
    arf_t ratio_ub; arf_init(ratio_ub);
    arb_get_ubound_arf(ratio_ub, ratio.v, g_prec);
    fmpz_t u_req; fmpz_init(u_req);
    arf_get_fmpz(u_req, ratio_ub, ARF_RND_FLOOR);
    fmpz_t u_rep; fmpz_init(u_rep);
    fmpz_set_ui(u_rep, rec.summary.U_int);
    const bool u_ge_req = (fmpz_cmp(u_rep, u_req) >= 0);
    fmpz_clear(u_rep);
    fmpz_clear(u_req);
    arf_clear(ratio_ub);

    require(rec.summary.L_int <= rec.summary.U_int, "L_int > U_int!");
    if (rec.status == 0u) { // DIRECT_STRICT
        require(verified_fin_acc.empty() && rec.summary.n_fin_acc == 0u && rec.summary.n_fin_acc_in_W == 0u,
                "DIRECT_STRICT has non-empty finisher counts");
        require(rec.summary.L_int == pref.n_A_in_W && rec.summary.U_int == pref.n_A_in_W,
                "DIRECT_STRICT bounds != n_A_in_W");
    } else if (rec.status == 2u) { // FINISHED_STRICT
        const uint32_t exact_n = pref.n_A_in_W + verified_fin_in_W;
        require(rec.summary.L_int == exact_n && rec.summary.U_int == exact_n,
                "FINISHED_STRICT bounds != n_A_in_W + verified_fin_in_W");
    } else if (rec.status == 1u) { // ISOLATED_ACTIVE
        require(rec.summary.L_int <= pref.n_A_in_W + verified_fin_in_W,
                "ISOLATED_ACTIVE L_int exceeds verified n_A_in_W + verified_fin_in_W!");
        require(u_ge_req, "ISOLATED_ACTIVE U_int < floor(Arb upper bound of |W+B_rmax|/|K|)!");
    } else { // UNSEALED_SAFE_INTERVAL
        require(verified_fin_acc.empty() && rec.summary.n_fin_acc == 0u,
                "UNSEALED has unverified fin_acc");
        const uint32_t max_L = pref.partial_cap ? 0u : pref.n_A_in_W;
        require(rec.summary.L_int <= max_L, "UNSEALED L_int too high");
        require(u_ge_req, "UNSEALED U_int < floor(Arb upper bound of |W+B_rmax|/|K|)!");
    }

    const B true_X_lo = (A_lo * B(double(rec.summary.L_int))) / W_area;
    const B true_X_hi = (A_hi * B(double(rec.summary.U_int))) / W_area;
    require(B(rec.summary.X_lo) <= true_X_lo, "reported X_lo exceeds Arb true X_lo");
    require(B(rec.summary.X_hi) >= true_X_hi, "reported X_hi below Arb true X_hi");

    // Verify deterministic 64-bit witness digest matches independently verified poses & summary!
    const uint64_t calc_dig = compute_witness_digest_cold(rec.summary, pref.A, pref.U, verified_fin_acc);
    require(calc_dig == rec.summary.witness_digest, "witness_digest mismatch between cold replay and receipt!");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: moat_general_cold_verify FILE [--threads N] [--out-json PATH]\n";
            return 2;
        }
        const std::string path = argv[1];
        int threads = 6;
        std::string out_json;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
            else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
            else throw std::runtime_error("Unknown option: " + arg);
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        require(bool(ifs), "cannot open receipt file: " + path);
        const size_t fsize = static_cast<size_t>(ifs.tellg());
        require(fsize > 64 + 32, "receipt file too small");
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsize);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsize));
        require(bool(ifs), "failed reading receipt file");

        // 1. Verify SHA-256 footer!
        const Bytes body(raw.data(), fsize - 64);
        const std::string footer_sha(reinterpret_cast<const char*>(raw.data() + fsize - 64), 64);
        const std::string calc_sha = sha256_hex(body);
        require(footer_sha == calc_sha, "SHA-256 footer mismatch!");

        // 2. Parse Header & Verify Frozen Shapes in FLINT Arb!
        BinReader r{body, 0};
        auto magic = r.take(8);
        require(std::memcmp(magic.data(), "MGCRT001", 8) == 0, "bad MGCRT001 magic");
        const uint32_t version = r.u32();
        require(version == 1u, "unsupported MGCRT version");
        const uint8_t is_paired = r.u8();
        r.take(3);
        const uint32_t n_records    = r.u32();
        const uint32_t params_bytes = r.u32();
        const uint32_t shape_bytes  = r.u32();
        const uint32_t meta_bytes   = r.u32();
        require(params_bytes == 96u && shape_bytes == 26400u, "ABI size mismatch in header");

        Params params{};
        {
            auto pb = r.take(params_bytes);
            BinReader pr{pb, 0};
            params.seed_base = pr.u64();
            params.R_W = pr.f64(); params.R_out = pr.f64(); params.T_1 = pr.f64();
            params.tile_size = pr.f64(); params.slab_dt = pr.f64(); params.B_root = pr.f64();
            params.delta_half_a = pr.f64(); params.delta_half_b = pr.f64();
            params.max_cover_leaves = pr.u32();
            params.max_cover_depth = pr.u8();
            params.iso_lxy_coarse = pr.u8(); params.iso_lt_coarse = pr.u8();
            params.iso_lxy_fine = pr.u8(); params.iso_lt_fine = pr.u8();
            params.iso_tile_shift = pr.u8(); params.enable_stage3 = pr.u8(); params.enable_finisher = pr.u8();
            params.fin_max_steps = pr.u32();
            params.fin_max_depth = pr.u8(); params.fin_refine_rej = pr.u8();
            params.fin_ang_shift = pr.u8();
        }

        const Bytes sh_a_raw = r.take(shape_bytes);
        const Bytes mt_a_raw = r.take(meta_bytes);
        const VerifiedShape sh_a = verify_frozen_shape(sh_a_raw, mt_a_raw);

        VerifiedShape sh_b{};
        if (is_paired) {
            const Bytes sh_b_raw = r.take(shape_bytes);
            const Bytes mt_b_raw = r.take(meta_bytes);
            sh_b = verify_frozen_shape(sh_b_raw, mt_b_raw);
        }

        // Strictly validate ALL header parameters BEFORE parsing or touching rain!
        const double max_rmax = is_paired ? std::max(sh_a.r_max_arb, sh_b.r_max_arb) : sh_a.r_max_arb;
        validate_header_params(params, max_rmax);

        // Parse all records into memory for parallel FLINT verification
        std::vector<ArmReceipt> single_recs;
        std::vector<PairReceipt> pair_recs;
        if (!is_paired) {
            single_recs.reserve(n_records);
            for (uint32_t i = 0; i < n_records; ++i) single_recs.push_back(read_arm_receipt(r));
        } else {
            pair_recs.reserve(n_records);
            for (uint32_t i = 0; i < n_records; ++i) {
                PairReceipt pr{};
                pr.pair_id = r.u64();
                pr.is_paired = r.u8();
                pr.coupled_finisher = r.u8();
                r.take(6);
                pr.arm_a = read_arm_receipt(r);
                pr.arm_b = read_arm_receipt(r);
                const uint32_t nc = r.u32();
                pr.coupled_init_C.resize(nc);
                for (uint32_t k = 0; k < nc; ++k) {
                    pr.coupled_init_C[k].ix = r.u32(); pr.coupled_init_C[k].iy = r.u32(); pr.coupled_init_C[k].it = r.u32();
                    pr.coupled_init_C[k].lx = r.u8(); pr.coupled_init_C[k].ly = r.u8(); pr.coupled_init_C[k].lt = r.u8();
                    pr.coupled_init_C[k].mask = r.u8();
                }
                const uint32_t no = r.u32();
                pr.coupled_fin_ops.resize(no);
                for (uint32_t k = 0; k < no; ++k) {
                    pr.coupled_fin_ops[k].op = r.u8(); pr.coupled_fin_ops[k].axis_or_arm = r.u8();
                    pr.coupled_fin_ops[k].leaf_kind = r.u8(); pr.coupled_fin_ops[k].blocker_fin = r.u8();
                    pr.coupled_fin_ops[k].idx = r.u16(); pr.coupled_fin_ops[k].pa = r.u16(); pr.coupled_fin_ops[k].pb = r.u16(); r.u16();
                    pr.coupled_fin_ops[k].blocker_id = r.u32();
                }
                pair_recs.push_back(std::move(pr));
            }
        }
        require(r.pos == body.size(), "trailing unparsed bytes before SHA-256 footer");

        // 3. Multi-threaded FLINT Arb Verification of ALL Records!
        std::atomic<uint32_t> next_i{0};
        std::atomic<uint32_t> n_pass{0}, n_fail{0};
        std::atomic<uint32_t> cnt_direct{0}, cnt_finished{0}, cnt_iso{0}, cnt_unsealed{0};
        std::mutex err_mu;
        std::vector<std::string> errors;

        auto bump_status = [&](uint8_t st) {
            if (st == 0u) ++cnt_direct;
            else if (st == 2u) ++cnt_finished;
            else if (st == 1u) ++cnt_iso;
            else ++cnt_unsealed;
        };

        auto worker = [&]() {
            while (true) {
                const uint32_t idx = next_i.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_records) break;
                try {
                    if (!is_paired) {
                        const auto& ar = single_recs[idx];
                        bind_arm_receipt(ar, ar.pair_id, 0u, sh_a, params, params.delta_half_a);
                        require(ar.fin_stream_tag == 0u, "single-mode fin_stream_tag != 0");
                        const auto rain = regen_full_prefix_rain(ar.pair_id, params);
                        const auto pref = verify_stage1_prefix(sh_a, params, rain, ar);
                        std::vector<Pose> v_fin_acc;
                        uint32_t v_fin_in_W = 0u;
                        if (ar.status == 0u) {
                            require(ar.fin_ops.empty() && ar.fin_accepted.empty(), "DIRECT_STRICT has finisher data");
                            verify_direct_strict(sh_a, params, pref, ar);
                        } else if (ar.status == 1u || ar.status == 2u) {
                            verify_isolation_certificate(sh_a, params, pref, ar);
                            const bool should_run_fin = (params.enable_finisher != 0u) && (ar.iso_active.size() <= 32768u);
                            if (should_run_fin) {
                                std::vector<VoxelRec> init_C = ar.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_a, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref, nullptr};
                                const ArmReceipt* recs[2] = {&ar, nullptr};
                                const auto vf = verify_finisher_replay(ar.pair_id, 0u, params,
                                                                       std::move(init_C), ar.fin_ops, shs, prefs, recs);
                                v_fin_acc  = vf.fin_acc[0];
                                v_fin_in_W = vf.fin_in_W[0];
                            } else {
                                require(ar.status == 1u, "FINISHED_STRICT claimed when finisher disabled or C > cap");
                                require(ar.fin_ops.empty() && ar.fin_accepted.empty(),
                                        "finisher data present when finisher disabled or C > cap");
                            }
                        } else {
                            require(ar.fin_ops.empty() && ar.fin_accepted.empty(), "UNSEALED has finisher data");
                        }
                        verify_arm_bounds(sh_a, params, pref, v_fin_acc, v_fin_in_W, ar);
                        bump_status(ar.status);
                    } else {
                        const auto& pr = pair_recs[idx];
                        require(pr.is_paired == 1u, "paired record has is_paired != 1");
                        require(pr.coupled_finisher <= 1u, "invalid coupled_finisher flag");
                        bind_arm_receipt(pr.arm_a, pr.pair_id, 0u, sh_a, params, params.delta_half_a);
                        bind_arm_receipt(pr.arm_b, pr.pair_id, 1u, sh_b, params, params.delta_half_b);
                        const auto rain = regen_full_prefix_rain(pr.pair_id, params);
                        const auto pref_a = verify_stage1_prefix(sh_a, params, rain, pr.arm_a);
                        const auto pref_b = verify_stage1_prefix(sh_b, params, rain, pr.arm_b);

                        if (pr.arm_a.status == 0u) verify_direct_strict(sh_a, params, pref_a, pr.arm_a);
                        else if (pr.arm_a.status == 1u || pr.arm_a.status == 2u)
                            verify_isolation_certificate(sh_a, params, pref_a, pr.arm_a);

                        if (pr.arm_b.status == 0u) verify_direct_strict(sh_b, params, pref_b, pr.arm_b);
                        else if (pr.arm_b.status == 1u || pr.arm_b.status == 2u)
                            verify_isolation_certificate(sh_b, params, pref_b, pr.arm_b);

                        // Independently derive need_fin, coupled eligibility, stream tags, and canonical exp_C!
                        const bool need_fin_a = (params.enable_finisher != 0u) && (pr.arm_a.status == 1u || pr.arm_a.status == 2u);
                        const bool need_fin_b = (params.enable_finisher != 0u) && (pr.arm_b.status == 1u || pr.arm_b.status == 2u);

                        bool exp_coupled = false;
                        std::vector<VoxelRec> exp_C;
                        if (need_fin_a && need_fin_b && (sh_a.is_disk == sh_b.is_disk)) {
                            const uint8_t dlxy = std::max(pr.arm_a.iso_lxy, pr.arm_b.iso_lxy);
                            const uint8_t dlt  = std::max(pr.arm_a.iso_lt,  pr.arm_b.iso_lt);
                            bool merge_ok = true;
                            auto add_ref = [&](const std::vector<VoxelRec>& src, uint8_t bit, bool disk) {
                                for (const auto& v : src) {
                                    if (!merge_ok) return;
                                    const uint32_t sx = 1u << (dlxy - v.lx);
                                    const uint32_t sy = 1u << (dlxy - v.ly);
                                    const uint32_t st = disk ? 1u : (1u << (dlt - v.lt));
                                    const uint32_t cidx = disk ? 0u : (v.it >> v.lt);
                                    const uint32_t blit = disk ? 0u : ((v.it & ((v.lt == 0u) ? 0u : ((1u << v.lt) - 1u))) << (dlt - v.lt));
                                    for (uint32_t dy = 0; dy < sy && merge_ok; ++dy)
                                        for (uint32_t dx = 0; dx < sx && merge_ok; ++dx)
                                            for (uint32_t dt = 0; dt < st && merge_ok; ++dt) {
                                                VoxelRec nv{(v.ix << (dlxy - v.lx)) | dx,
                                                            (v.iy << (dlxy - v.ly)) | dy,
                                                            disk ? 0u : ((cidx << dlt) | (blit | dt)),
                                                            dlxy, dlxy, disk ? uint8_t(0) : dlt, bit};
                                                bool found = false;
                                                for (auto& e : exp_C) {
                                                    if (e.ix == nv.ix && e.iy == nv.iy && e.it == nv.it &&
                                                        e.lx == nv.lx && e.ly == nv.ly && e.lt == nv.lt) {
                                                        e.mask |= bit; found = true; break;
                                                    }
                                                }
                                                if (!found) {
                                                    if (exp_C.size() >= 32768u) { merge_ok = false; return; }
                                                    exp_C.push_back(nv);
                                                }
                                            }
                                }
                            };
                            add_ref(pr.arm_a.iso_active, 1u, sh_a.is_disk);
                            add_ref(pr.arm_b.iso_active, 2u, sh_b.is_disk);
                            if (merge_ok) {
                                exp_coupled = true;
                                sort_voxels_canonical(exp_C);
                            }
                        }

                        require(pr.coupled_finisher == (exp_coupled ? 1u : 0u),
                                "coupled_finisher flag disagrees with independently derived eligibility!");

                        std::vector<Pose> v_fin_acc_a, v_fin_acc_b;
                        uint32_t v_fin_in_W_a = 0u, v_fin_in_W_b = 0u;
                        if (exp_coupled) {
                            require(pr.arm_a.fin_stream_tag == 0u && pr.arm_b.fin_stream_tag == 0u,
                                    "coupled mode arm fin_stream_tag != 0");
                            require(pr.arm_a.fin_ops.empty() && pr.arm_b.fin_ops.empty(),
                                    "coupled mode has unexpected per-arm fin_ops");
                            require(exp_C.size() == pr.coupled_init_C.size(), "coupled_init_C size mismatch");
                            for (size_t k = 0; k < exp_C.size(); ++k) {
                                const auto& e = exp_C[k]; const auto& g = pr.coupled_init_C[k];
                                require(e.ix==g.ix && e.iy==g.iy && e.it==g.it && e.lx==g.lx && e.ly==g.ly && e.lt==g.lt && e.mask==g.mask,
                                        "coupled_init_C does not match canonical sorted refined union!");
                            }
                            const VerifiedShape* shs[2] = {&sh_a, &sh_b};
                            const VerifiedPrefix* prefs[2] = {&pref_a, &pref_b};
                            const ArmReceipt* recs[2] = {&pr.arm_a, &pr.arm_b};
                            const auto vf = verify_finisher_replay(pr.pair_id, 0u, params, std::move(exp_C),
                                                                   pr.coupled_fin_ops, shs, prefs, recs);
                            v_fin_acc_a = vf.fin_acc[0]; v_fin_in_W_a = vf.fin_in_W[0];
                            v_fin_acc_b = vf.fin_acc[1]; v_fin_in_W_b = vf.fin_in_W[1];
                        } else {
                            require(pr.coupled_init_C.empty() && pr.coupled_fin_ops.empty(),
                                    "uncoupled mode has unexpected coupled finisher data");
                            const bool run_a = need_fin_a && (pr.arm_a.iso_active.size() <= 32768u);
                            const bool run_b = need_fin_b && (pr.arm_b.iso_active.size() <= 32768u);
                            require(pr.arm_a.fin_stream_tag == (run_a ? 1u : 0u),
                                    "uncoupled Arm A fin_stream_tag mismatch!");
                            require(pr.arm_b.fin_stream_tag == (run_b ? 2u : 0u),
                                    "uncoupled Arm B fin_stream_tag mismatch!");
                            if (run_a) {
                                std::vector<VoxelRec> init_C = pr.arm_a.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_a, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref_a, nullptr};
                                const ArmReceipt* recs[2] = {&pr.arm_a, nullptr};
                                const auto vf = verify_finisher_replay(pr.pair_id, 1u, params,
                                                                       std::move(init_C), pr.arm_a.fin_ops, shs, prefs, recs);
                                v_fin_acc_a = vf.fin_acc[0]; v_fin_in_W_a = vf.fin_in_W[0];
                            } else {
                                require(pr.arm_a.status != 2u, "Arm A FINISHED_STRICT without eligible finisher");
                                require(pr.arm_a.fin_ops.empty() && pr.arm_a.fin_accepted.empty(),
                                        "Arm A unexpected finisher data");
                            }
                            if (run_b) {
                                std::vector<VoxelRec> init_C = pr.arm_b.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_b, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref_b, nullptr};
                                const ArmReceipt* recs[2] = {&pr.arm_b, nullptr};
                                const auto vf = verify_finisher_replay(pr.pair_id, 2u, params,
                                                                       std::move(init_C), pr.arm_b.fin_ops, shs, prefs, recs);
                                v_fin_acc_b = vf.fin_acc[0]; v_fin_in_W_b = vf.fin_in_W[0];
                            } else {
                                require(pr.arm_b.status != 2u, "Arm B FINISHED_STRICT without eligible finisher");
                                require(pr.arm_b.fin_ops.empty() && pr.arm_b.fin_accepted.empty(),
                                        "Arm B unexpected finisher data");
                            }
                        }
                        verify_arm_bounds(sh_a, params, pref_a, v_fin_acc_a, v_fin_in_W_a, pr.arm_a);
                        verify_arm_bounds(sh_b, params, pref_b, v_fin_acc_b, v_fin_in_W_b, pr.arm_b);
                        bump_status(pr.arm_a.status);
                        bump_status(pr.arm_b.status);
                    }
                    ++n_pass;
                } catch (const std::exception& ex) {
                    ++n_fail;
                    std::lock_guard<std::mutex> lk(err_mu);
                    errors.push_back("record[" + std::to_string(idx) + "]: " + ex.what());
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        std::printf(
            "=== moat_general_cold_verify (FLINT 3.3.1 Arb) ===\n"
            "file=%s | sha256=%s | paired=%u | records=%u | PASS=%u | FAIL=%u | wall_ms=%.2f\n"
            "shape_a=%s | Arb r_max=%.12f r_in=%.12f area=[%.16f, %.16f]\n",
            path.c_str(), calc_sha.c_str(), unsigned(is_paired), n_records,
            n_pass.load(), n_fail.load(), wall_ms,
            sh_a.name.c_str(), sh_a.r_max_arb, sh_a.r_in_arb, sh_a.area_lo_arb, sh_a.area_hi_arb
        );
        if (is_paired) {
            std::printf("shape_b=%s | Arb r_max=%.12f r_in=%.12f area=[%.16f, %.16f]\n",
                        sh_b.name.c_str(), sh_b.r_max_arb, sh_b.r_in_arb, sh_b.area_lo_arb, sh_b.area_hi_arb);
        }
        std::printf("verified_arms: DIRECT_STRICT=%u FINISHED_STRICT=%u ISOLATED_ACTIVE=%u UNSEALED=%u\n",
                    cnt_direct.load(), cnt_finished.load(), cnt_iso.load(), cnt_unsealed.load());

        for (const auto& e : errors) std::fprintf(stderr, "VERIFY_FAIL: %s\n", e.c_str());

        if (!out_json.empty()) {
            std::ofstream ofs(out_json);
            ofs << std::setprecision(17)
                << "{\n"
                << "  \"file\": \"" << path << "\",\n"
                << "  \"sha256\": \"" << calc_sha << "\",\n"
                << "  \"is_paired\": " << unsigned(is_paired) << ",\n"
                << "  \"records\": " << n_records << ",\n"
                << "  \"passed\": " << n_pass.load() << ",\n"
                << "  \"failed\": " << n_fail.load() << ",\n"
                << "  \"wall_ms\": " << wall_ms << ",\n"
                << "  \"shape_a\": \"" << sh_a.name << "\",\n"
                << "  \"shape_a_arb_area_lo\": " << sh_a.area_lo_arb << ",\n"
                << "  \"shape_a_arb_area_hi\": " << sh_a.area_hi_arb << ",\n"
                << "  \"shape_b\": \"" << (is_paired ? sh_b.name : "") << "\",\n"
                << "  \"shape_b_arb_area_lo\": " << (is_paired ? sh_b.area_lo_arb : 0.0) << ",\n"
                << "  \"shape_b_arb_area_hi\": " << (is_paired ? sh_b.area_hi_arb : 0.0) << ",\n"
                << "  \"verified_direct_strict\": " << cnt_direct.load() << ",\n"
                << "  \"verified_finished_strict\": " << cnt_finished.load() << ",\n"
                << "  \"verified_isolated_active\": " << cnt_iso.load() << ",\n"
                << "  \"verified_unsealed\": " << cnt_unsealed.load() << "\n"
                << "}\n";
        }
        return (n_fail.load() == 0u) ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "COLD_VERIFY FATAL: %s\n", ex.what());
        return 1;
    }
}
