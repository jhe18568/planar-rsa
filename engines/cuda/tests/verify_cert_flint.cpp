// Independent RSACERT2 cold verifier for frozen production geometries.
// Run: verify_cert_flint FILE --shape SPEC --L SIDE --seed UINT64 [--threads N]
// The footer hashes the body. Stage 2 receipts identify the complete file.
// The reported pair count includes unordered pairs discharged by the exact
// periodic grid. Self-images are checked separately when their bounds meet.
#include <flint/arb.h>
#include <flint/arf.h>
#include <flint/fmpq.h>
#include <flint/fmpz.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using Bytes = std::span<const uint8_t>;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Q {
    fmpq_t v;
    Q() { fmpq_init(v); }
    explicit Q(double d) : Q() {
        if (!std::isfinite(d)) throw std::runtime_error("nonfinite rational input");
        arf_t a;
        arf_init(a);
        arf_set_d(a, d);
        arf_get_fmpq(v, a);
        arf_clear(a);
    }
    Q(const Q& q) : Q() { fmpq_set(v, q.v); }
    Q(Q&& q) noexcept : Q() { fmpq_swap(v, q.v); }
    Q& operator=(Q q) noexcept { fmpq_swap(v, q.v); return *this; }
    ~Q() { fmpq_clear(v); }
};
Q operator+(const Q& a, const Q& b) { Q r; fmpq_add(r.v,a.v,b.v); return r; }
Q operator-(const Q& a, const Q& b) { Q r; fmpq_sub(r.v,a.v,b.v); return r; }
Q operator*(const Q& a, const Q& b) { Q r; fmpq_mul(r.v,a.v,b.v); return r; }
Q operator/(const Q& a, const Q& b) {
    if (fmpq_is_zero(b.v)) throw std::runtime_error("zero rational divisor");
    Q r; fmpq_div(r.v,a.v,b.v); return r;
}
Q operator-(const Q& a) { Q r; fmpq_neg(r.v,a.v); return r; }
bool operator<(const Q& a, const Q& b) { return fmpq_cmp(a.v,b.v) < 0; }
bool operator>(const Q& a, const Q& b) { return b < a; }
bool operator<=(const Q& a, const Q& b) { return !(b < a); }
bool operator>=(const Q& a, const Q& b) { return !(a < b); }
bool operator==(const Q& a, const Q& b) { return fmpq_equal(a.v,b.v); }

thread_local slong prec = 128;
std::atomic<uint64_t> leaf_retry256{}, leaf_retry512{}, pair_retry256{}, pair_retry512{};
struct B {
    arb_t v;
    B() { arb_init(v); }
    explicit B(double d) : B() { arb_set_d(v,d); }
    B(const Q& q, slong p) : B() { arb_set_fmpq(v,q.v,p); }
    B(const B& b) : B() { arb_set(v,b.v); }
    B(B&& b) noexcept : B() { arb_swap(v,b.v); }
    B& operator=(B b) noexcept { arb_swap(v,b.v); return *this; }
    ~B() { arb_clear(v); }
};
B operator+(const B& a, const B& b) { B r; arb_add(r.v,a.v,b.v,prec); return r; }
B operator-(const B& a, const B& b) { B r; arb_sub(r.v,a.v,b.v,prec); return r; }
B operator*(const B& a, const B& b) { B r; arb_mul(r.v,a.v,b.v,prec); return r; }
B operator/(const B& a, const B& b) { B r; arb_div(r.v,a.v,b.v,prec); return r; }
B operator-(const B& a) { B r; arb_neg(r.v,a.v); return r; }
B sqrt_b(const B& a) { B r; arb_sqrt(r.v,a.v,prec); return r; }
B abs_b(const B& a) { B r; arb_abs(r.v,a.v); return r; }
bool operator<(const B& a, const B& b) { return arb_lt(a.v,b.v); }
bool operator>(const B& a, const B& b) { return arb_gt(a.v,b.v); }
bool operator<=(const B& a, const B& b) { return arb_le(a.v,b.v); }
bool operator>=(const B& a, const B& b) { return arb_ge(a.v,b.v); }

template<class T> struct V { T x,y; };
template<class T> V<T> operator+(const V<T>& a,const V<T>& b) { return {a.x+b.x,a.y+b.y}; }
template<class T> V<T> operator-(const V<T>& a,const V<T>& b) { return {a.x-b.x,a.y-b.y}; }
template<class T> V<T> operator-(const V<T>& a) { return {-a.x,-a.y}; }
template<class T> T dot(const V<T>& a,const V<T>& b) { return a.x*b.x + a.y*b.y; }
template<class T> T norm2(const V<T>& a) { return dot(a,a); }
template<class T> V<T> rot(const V<T>& point,const V<T>& cs) {
    return {cs.x*point.x-cs.y*point.y,cs.y*point.x+cs.x*point.y};
}
template<class T> V<T> rotation(const T& t,int chart) {
    T tt=t*t, den=T(1)+tt;
    V<T> cs{(T(1)-tt)/den,(t+t)/den};
    return chart == 1 ? cs : -cs;
}
struct Arc { double x,y,r,lo,hi; };
struct Capsule { V<double> a, b; double r; };
struct Shape {
    std::string name;
    bool disk{};
    std::vector<Arc> arcs;
    std::vector<Capsule> capsules;
    std::vector<V<double>> vertices;
    double rin{},rmax{};
    int charts{};
};
struct Pose { double x,y,t; int chart; };
struct Leaf {
    uint32_t ix,iy,it;
    uint8_t lx,ly,lt,kind,k,sub;
    std::array<uint8_t,4> mode,cut;
    std::array<int8_t,4> sx,sy;
    std::array<uint16_t,4> pa,pb;
    std::array<uint32_t,4> pid;
    std::array<double,4> weight;
};

// Callers first slice the input into checked, fixed-size records.
uint32_t u32at(Bytes b, size_t j) {
    return uint32_t(b[j]) | (uint32_t(b[j+1]) << 8) | (uint32_t(b[j+2]) << 16) | (uint32_t(b[j+3]) << 24);
}
uint64_t u64at(Bytes b, size_t j) { return u32at(b,j) | (uint64_t(u32at(b,j+4)) << 32); }
uint16_t u16at(Bytes b, size_t j) { return uint16_t(b[j]) | (uint16_t(b[j+1]) << 8); }
double f64at(Bytes b, size_t j) { return std::bit_cast<double>(u64at(b,j)); }
// FIPS 180-4, sections 5 and 6.2. Process complete blocks in place, then
// append the single-bit terminator and the big-endian 64-bit bit length.
using Digest = std::array<uint8_t,32>;
Digest sha256(Bytes data) {
    static constexpr std::array<uint32_t,64> k = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::array<uint32_t,8> state{
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    auto compress = [&](const uint8_t* block) {
        uint32_t w[64];
        for (int i=0;i<16;++i) {
            w[i] = uint32_t(block[4*i])<<24 | uint32_t(block[4*i+1])<<16 |
                   uint32_t(block[4*i+2])<<8 | block[4*i+3];
        }
        for (int i=16;i<64;++i) {
            uint32_t x=w[i-15], y=w[i-2];
            w[i]=w[i-16]+(std::rotr(x,7)^std::rotr(x,18)^(x>>3))+w[i-7]+
                 (std::rotr(y,17)^std::rotr(y,19)^(y>>10));
        }
        auto [a,b,c,d,e,f,g,h]=state;
        for (int i=0;i<64;++i) {
            const uint32_t t=h+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            const uint32_t u=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
        }
        const std::array<uint32_t,8> result{a,b,c,d,e,f,g,h};
        for (size_t i=0;i<8;++i) state[i]+=result[i];
    };
    require(data.size() <= UINT64_MAX/8, "SHA-256 input too long");
    const size_t full=data.size()/64, rem=data.size()%64;
    for (size_t i=0;i<full;++i) compress(data.data()+64*i);
    std::array<uint8_t,128> tail{};
    std::copy(data.begin()+64*full,data.end(),tail.begin());
    tail[rem]=0x80;
    const size_t last=rem<56 ? 64 : 128;
    const uint64_t bits=uint64_t(data.size())*8;
    for (int i=0;i<8;++i) tail[last-1-i]=uint8_t(bits>>(8*i));
    compress(tail.data());
    if (last==128) compress(tail.data()+64);
    Digest digest;
    for (int i=0;i<32;++i) digest[i]=uint8_t(state[i/4]>>(24-8*(i%4)));
    return digest;
}
std::string sha_hex(Bytes bytes) {
    const auto digest=sha256(bytes);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (uint8_t d:digest) out << std::setw(2) << unsigned(d);
    return out.str();
}

// Stage 2 production editions. Hexadecimal literals denote exact IEEE-754 dyadics.
// These tables define the geometry used to derive symmetry and both radii.
// Each row specifies the center, radius and starting angle. The next row
// supplies its ending angle. The final angle is the literal frozen binary64
// value, which differs from mathematical 2*pi.
struct FrozenPiece { double x, y, r, start; };
constexpr double frozen_final_angle = 0x1.921fb54442d18p+2;
static constexpr FrozenPiece disk_pieces[] = {
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0.0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.e28c731eb6950p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+2},
};

static constexpr FrozenPiece ckk_pieces[] = {
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0.0},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.15731754a1821p-2},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.921fb54442d18p+0},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.6f715259aea14p+1},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.e5507120096dcp+1},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.2d97c7f3321d2p+2},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.5fdbbe9bba775p+2},
};

static constexpr FrozenPiece w2a_pieces[] = {
    {0x1.cbd9e84fcb3dap-3, -0x1.590ccbc3dfb93p-2, 0x1.09a5f76c9846cp-2, 0.0},
    {-0x1.6a9f1cdca2879p+3, -0x1.870b0769676d7p+1, 0x1.8432f73304990p+3, 0x1.d916872b020c2p-3},
    {0x1.09a5f76c9846cp-50, 0x1.2cbfda64b595bp-1, 0x1.d38a80443f34dp-3, 0x1.3e76c8b439581p-2},
    {0x1.09a5f76c9846cp-50, 0x1.2cbfda64b595bp-1, 0x1.d38a80443f34dp-3, 0x1.921fb54442d18p+0},
    {0x1.6a9f1cdca2879p+3, -0x1.870b0769676d9p+1, 0x1.8432f73304990p+3, 0x1.6a50dc2dbba68p+1},
    {-0x1.cbd9e84fcb3d4p-3, -0x1.590ccbc3dfba4p-2, 0x1.09a5f76c9846cp-2, 0x1.748e4cd192b0cp+1},
    {-0x1.cbd9e84fcb3d4p-3, -0x1.590ccbc3dfba4p-2, 0x1.09a5f76c9846cp-2, 0x1.d9ca737ab3c77p+1},
    {-0x1.09a5f76c9846cp-54, 0x1.559344077c86bp-1, 0x1.49cf8f647a026p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.cbd9e84fcb3dap-3, -0x1.590ccbc3dfb93p-2, 0x1.09a5f76c9846cp-2, 0x1.3bac42d479cb3p+2},
};

static constexpr FrozenPiece vc8_pieces[] = {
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

// F6 w25_e30 exact iso-E(dphi) 3-copy Minkowski twins (25 frozen binary64 arcs each).
static constexpr FrozenPiece f6_ks_w25_e30_pieces[] = {
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x0.0p+0},
    {0x1.af56eb3ff11e4p-3, -0x1.50cc4840459d7p-3, 0x1.0671ddc325980p-2, 0x1.6872b020c49e0p-7},
    {-0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607ap+0, 0x1.d7e23d1924f0bp+2, 0x1.d916872b020c5p-3},
    {0x1.1b10d81f22747p-5, 0x1.816448c01ce25p-2, 0x1.1fecc411be5ebp-2, 0x1.3e76c8b439581p-2},
    {-0x1.ce77dff9598fbp+0, -0x1.68df7ac8641f4p-1, 0x1.3547780d2fc03p+1, 0x1.0fdf3b645a1cbp-1},
    {-0x1.058930268980ep-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.6ec2067324a6bp-5, 0x1.128cafa9dcfd4p-1, 0x1.0ae75faa80546p-2, 0x1.a43f6a8885a30p-1},
    {-0x1.12276f88e3913p-8, 0x1.3d918c2e30e83p-1, 0x1.56b5000786d6ap-3, 0x1.1eec82110f9e5p+0},
    {0x1.082c80a017a83p-54, 0x1.4bbd7a6dde559p-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {0x1.12276f88e39d8p-8, 0x1.3d918c2e30e84p-1, 0x1.56b5000786d6ap-3, 0x1.b8861baaa937fp+0},
    {0x1.6ec2067324a83p-5, 0x1.128cafa9dcfd5p-1, 0x1.0ae75faa80546p-2, 0x1.02a9743bbb026p+1},
    {0x1.0589302689816p-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.ce77dff9598fdp+0, -0x1.68df7ac8641f2p-1, 0x1.3547780d2fc03p+1, 0x1.43ea75c755402p+1},
    {-0x1.1b10d81f2274ep-5, 0x1.816448c01ce23p-2, 0x1.1fecc411be5ebp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607dp+0, 0x1.d7e23d1924f0bp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.af56eb3ff11dep-3, -0x1.50cc4840459f9p-3, 0x1.0671ddc325980p-2, 0x1.748e4cd192b0cp+1},
    {0x1.eab73a775b2d1p+0, -0x1.80ba45f8fce27p-3, 0x1.31237f6d36ecbp+1, 0x1.90b74294220cep+1},
    {-0x1.b47c7e5ba8c8ap-3, -0x1.5719742e6ee16p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.edf0ea0b209edp-4, -0x1.6333e3fd06dd6p-3, 0x1.bd81a90ad7ec2p-2, 0x1.0c5019deb73bep+2},
    {0x1.e7afa121624bep-7, 0x1.bac3426c72b83p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.082c80a017a83p-54, 0x1.f9557a0716580p-3, 0x1.bd3e457d1c265p-1, 0x1.28790fa146980p+2},
    {-0x1.e7afa1216247bp-7, 0x1.bac3426c72b85p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.32b680451da24p+2},
    {0x1.edf0ea0b209e9p-4, -0x1.6333e3fd06ddap-3, 0x1.bd81a90ad7ec2p-2, 0x1.3bac42d479cb3p+2},
    {0x1.b47c7e5ba8c84p-3, -0x1.5719742e6ee1ap-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece f6_kc_w25_e30_pieces[] = {
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x0.0p+0},
    {0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709ep-2, 0x1.6872b020c49e0p-7},
    {-0x1.f2dc86e947831p+1, -0x1.385df11c56509p+0, 0x1.215f741fc8650p+2, 0x1.d916872b020c5p-3},
    {0x1.3ad0dbafc000ep-3, 0x1.4fb01a9f4d60ep-4, 0x1.10a306af62b44p-2, 0x1.3e76c8b439581p-2},
    {-0x1.57a5c62e3ffa7p+2, -0x1.94afb6895b813p+1, 0x1.aaf8ffbb6a19cp+2, 0x1.0fdf3b645a1cbp-1},
    {-0x1.21c98ea16818cp-3, 0x1.000fa88317543p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.14c2dc79e9911p-3, 0x1.038e8bb2e553dp-1, 0x1.1e038c6572e96p-2, 0x1.a43f6a8885a30p-1},
    {-0x1.c5c6980003df0p-4, 0x1.1d5e43357e140p-1, 0x1.c95e0c693654bp-3, 0x1.1eec82110f9e5p+0},
    {-0x1.925f331659328p-4, 0x1.47e20df4865c0p-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {-0x1.8ca90b6e29ca0p-4, 0x1.4328be89f7379p-1, 0x1.307ca691a1acbp-3, 0x1.b8861baaa937fp+0},
    {-0x1.28e9ea7a5a86fp-4, 0x1.295907075e776p-1, 0x1.a325b2f3512abp-3, 0x1.02a9743bbb026p+1},
    {-0x1.f38b1d9ba7f70p-7, 0x1.09e30a59207b1p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.219c06d8dcafdp-1, 0x1.cc99a5c170e00p-4, 0x1.fee52ba7e3bc2p-1, 0x1.43ea75c755402p+1},
    {-0x1.89992f8afbd05p-5, 0x1.e43228e0a8981p-2, 0x1.25055887dcecdp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.003197f30bc9ep+2, -0x1.a898d11c42014p-1, 0x1.22a5993d50088p+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.3abe5237a40ecp-3, 0x1.2fd7cf1a9e5a9p-3, 0x1.15bb9b2581426p-2, 0x1.748e4cd192b0cp+1},
    {0x1.8ea39f55c5dc1p+2, 0x1.401babe0f1243p-4, 0x1.a9db9f41936aap+2, 0x1.90b74294220cep+1},
    {-0x1.4a2f0b8acb0f0p-3, -0x1.742e089d95079p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.0b03086e183bep-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d0ap-2, 0x1.0c5019deb73bep+2},
    {-0x1.922a4a4c6b0bep-5, 0x1.b9a322e9e09fbp-5, 0x1.5de3f080ac11ap-1, 0x1.1f834d11ea6f1p+2},
    {-0x1.bace42648891dp-5, -0x1.0523ae0cce04bp-7, 0x1.3e1b2981dc0abp-1, 0x1.28790fa146980p+2},
    {-0x1.9448fd9ec9245p-4, 0x1.19103965281a6p-1, 0x1.2e15143b96246p+0, 0x1.32b680451da24p+2},
    {-0x1.1d6047a338cc5p-6, 0x1.7bd10d1445d47p-3, 0x1.9d757e7e4c1f7p-1, 0x1.3bac42d479cb3p+2},
    {0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece f6_kc_mirror_w25_e30_pieces[] = {
    {-0x1.8ea39f55c5dc0p+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x0.0p+0},
    {0x1.3abe5237a40e9p-3, 0x1.2fd7cf1a9e5a6p-3, 0x1.15bb9b2581425p-2, 0x1.6872b020c4a00p-7},
    {-0x1.003197f30bc9dp+2, -0x1.a898d11c42013p-1, 0x1.22a5993d50087p+2, 0x1.d916872b020c0p-3},
    {0x1.89992f8afbcfbp-5, 0x1.e43228e0a897ep-2, 0x1.25055887dceccp-2, 0x1.3e76c8b439580p-2},
    {-0x1.219c06d8dcafdp-1, 0x1.cc99a5c170dfbp-4, 0x1.fee52ba7e3bc0p-1, 0x1.0fdf3b645a1c8p-1},
    {0x1.f38b1d9ba7f4cp-7, 0x1.09e30a59207b0p-1, 0x1.2791a2c2ec33dp-2, 0x1.38d4fdf3b6458p-1},
    {0x1.28e9ea7a5a86ap-4, 0x1.295907075e775p-1, 0x1.a325b2f3512aap-3, 0x1.a43f6a8885a30p-1},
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
    {0x1.9448fd9ec9240p-4, 0x1.19103965281a5p-1, 0x1.2e15143b96245p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.bace426488913p-5, -0x1.0523ae0cce062p-7, 0x1.3e1b2981dc0aap-1, 0x1.28790fa146980p+2},
    {0x1.922a4a4c6b0b4p-5, 0x1.b9a322e9e09f4p-5, 0x1.5de3f080ac118p-1, 0x1.32b680451da24p+2},
    {0x1.0b03086e183bbp-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d09p-2, 0x1.3bac42d479cb3p+2},
    {0x1.4a2f0b8acb0ecp-3, -0x1.742e089d95078p-2, 0x1.fd99fe23ef858p-3, 0x1.4edf7607acfe6p+2},
    {-0x1.8ea39f55c5dc0p+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x1.8db5364a67aebp+2},
};

// E8 frozen editions in RSACERT2 primitive-index order. Each entry gives the
// two endpoints of the center segment and the common binary64 cap radius.
static constexpr double q1000_radius = 0x1.79bdbd9c8e5e5p-3;
static constexpr Capsule q1000_capsules[] = {
    {{0x1.da298aa9479c6p-2, 0x1.79bdbd9c8e5e6p-2}, {0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, q1000_radius},
    {{0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, {0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, q1000_radius},
    {{0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, {0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, q1000_radius},
    {{0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, {0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, q1000_radius},
    {{0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, {0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, q1000_radius},
    {{0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, {0x1.da298aa9479c4p-2, -0x1.79bdbd9c8e5e5p-2}, q1000_radius},
    {{0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, {0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, q1000_radius},
    {{0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, {0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, q1000_radius},
    {{0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, {0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, q1000_radius},
    {{0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, {0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, q1000_radius},
    {{0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, {0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, q1000_radius},
    {{0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, {0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, q1000_radius},
    {{0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, {-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, q1000_radius},
    {{-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, {-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, q1000_radius},
    {{-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, {-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, q1000_radius},
    {{0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, {0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, q1000_radius},
    {{0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, {0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, q1000_radius},
    {{-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, {0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, q1000_radius},
    {{-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, {-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, q1000_radius},
    {{-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, {-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, q1000_radius},
    {{-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, {-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, q1000_radius},
    {{-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, {-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, q1000_radius},
    {{-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, {-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, q1000_radius},
    {{-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, {-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, q1000_radius},
    {{-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, {-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, q1000_radius},
    {{-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, {-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, q1000_radius},
    {{-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, {-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, q1000_radius},
    {{-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, {-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, q1000_radius},
    {{-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, {-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, q1000_radius},
    {{-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, {-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, q1000_radius},
    {{-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, {-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, q1000_radius},
    {{-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, {-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, q1000_radius},
    {{-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, {-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, q1000_radius},
    {{-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, {-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, q1000_radius},
    {{-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, {-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, q1000_radius},
    {{-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, {-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, q1000_radius},
};

static constexpr double q1005_radius = 0x1.79ecb9b18798ap-3;
static constexpr Capsule q1005_capsules[] = {
    {{0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, {0x1.d9fda19e56393p-2, -0x1.7ade98e0b1897p-2}, q1005_radius},
    {{0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, {0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, q1005_radius},
    {{0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, {0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, q1005_radius},
    {{0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, {0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, q1005_radius},
    {{0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, {0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, q1005_radius},
    {{0x1.d9fda19e56399p-2, 0x1.7ade98e0b188ep-2}, {0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, q1005_radius},
    {{0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, {0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, q1005_radius},
    {{0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, {0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, q1005_radius},
    {{0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, {0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, q1005_radius},
    {{0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, {0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, q1005_radius},
    {{0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, {0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, q1005_radius},
    {{0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, {0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, q1005_radius},
    {{-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, {0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, q1005_radius},
    {{-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, {-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, q1005_radius},
    {{-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, {-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, q1005_radius},
    {{0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, {0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, q1005_radius},
    {{0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, {0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, q1005_radius},
    {{0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, {-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, q1005_radius},
    {{-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, {-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, q1005_radius},
    {{-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, {-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, q1005_radius},
    {{-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, {-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, q1005_radius},
    {{-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, {-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, q1005_radius},
    {{-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, {-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, q1005_radius},
    {{-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, {-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, q1005_radius},
    {{-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, {-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, q1005_radius},
    {{-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, {-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, q1005_radius},
    {{-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, {-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, q1005_radius},
    {{-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, {-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, q1005_radius},
    {{-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, {-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, q1005_radius},
    {{-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, {-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, q1005_radius},
    {{-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, {-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, q1005_radius},
    {{-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, {-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, q1005_radius},
    {{-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, {-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, q1005_radius},
    {{-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, {-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, q1005_radius},
    {{-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, {-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, q1005_radius},
    {{-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, {-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, q1005_radius},
};

static void check_frozen_ring(const Shape& shape) {
    for (const auto& c : shape.capsules) {
        const V<B> a{B(c.a.x), B(c.a.y)}, b{B(c.b.x), B(c.b.y)};
        const B r(c.r), outer = B(shape.rmax)-r;
        const B length2 = norm2(b-a);
        require(c.r == shape.capsules.front().r && r > B(0) && length2 > B(0),
                "expected nondegenerate capsules of equal radius");
        require(outer >= B(0) && norm2(a) <= outer*outer && norm2(b) <= outer*outer,
                "frozen ring exceeds its bounding disk");
        // The entire capsule lies within ||a-b||+r of a. Excluding the
        // origin from every such ball proves the zero origin-centered inradius.
        require(sqrt_b(norm2(a)) > sqrt_b(length2)+r,
                "could not certify the frozen ring's central opening");
    }
    // If any center z of half-turn symmetry exists, h(d)-h(-d)=2 z.d
    // is linear in d. The common cap radius cancels from this difference,
    // leaving the maximum plus the minimum endpoint projection.
    const auto support_difference = [&](const V<B>& direction) {
        const auto& first=shape.capsules.front().a;
        B low=dot(direction,V<B>{B(first.x),B(first.y)}), high=low;
        for (const auto& capsule:shape.capsules) {
            for (const auto& point:{capsule.a,capsule.b}) {
                const B h=dot(direction,V<B>{B(point.x),B(point.y)});
                arb_min(low.v,low.v,h.v,prec);
                arb_max(high.v,high.v,h.v,prec);
            }
        }
        return high+low;
    };
    require(support_difference({B(1),B(1)}) >
            support_difference({B(1),B(0)})+support_difference({B(0),B(1)}),
            "could not prove non-C2 symmetry of the frozen ring");
}

static double directed_radius(const Q& square, bool upper) {
    const B radius = sqrt_b(B(square, 128));
    arf_t endpoint;
    arf_init(endpoint);
    if (upper) arb_get_ubound_arf(endpoint, radius.v, 128);
    else arb_get_lbound_arf(endpoint, radius.v, 128);
    const double result = arf_get_d(endpoint, upper ? ARF_RND_CEIL : ARF_RND_FLOOR);
    arf_clear(endpoint);
    return result;
}

static void check_frozen_polygon(Shape& shape) {
    std::vector<V<Q>> v;
    for (auto p : shape.vertices) v.push_back({Q(p.x), Q(p.y)});
    Q inner2, outer2;
    for (size_t i = 0; i < v.size(); ++i) {
        const auto& a = v[i];
        const auto& b = v[(i+1) % v.size()];
        const Q dx = b.x-a.x, dy = b.y-a.y;
        const Q det = a.x*b.y-a.y*b.x;
        require(fmpq_sgn(det.v) > 0, "polygon origin outside a supporting edge");
        bool has_opposite = false;
        for (size_t j = 0; j < v.size(); ++j) {
            const auto& p = v[j];
            if (p.x == -a.x && p.y == -a.y) has_opposite = true;
            if (j != i && j != (i+1) % v.size()) {
                Q side = dx*(p.y-a.y)-dy*(p.x-a.x);
                require(fmpq_sgn(side.v) > 0, "polygon is not strictly convex CCW");
            }
        }
        require(has_opposite, "frozen polygon fails the exact C2 test");
        const Q distance2 = det*det/(dx*dx+dy*dy);
        const Q vertex2 = a.x*a.x+a.y*a.y;
        if (i == 0 || distance2 < inner2) inner2 = distance2;
        if (outer2 < vertex2) outer2 = vertex2;
    }
    shape.rin = directed_radius(inner2, false);
    shape.rmax = directed_radius(outer2, true);
    shape.charts = 1;
}

// h(+ey) > h(-ey) disproves -K=K, also for the convex hull of disconnected
// closed arcs. Endpoint ordinates give a lower bound on h(+ey). The minimum y
// of each actual arc occurs at an endpoint or the downward vertical radius.
static void check_asymmetric_arcs(const std::vector<Arc>& arcs) {
    B down_angle;
    arb_const_pi(down_angle.v, 128);
    down_angle = down_angle*B(1.5);
    B top, bottom;
    for (size_t i = 0; i < arcs.size(); ++i) {
        const auto& a = arcs[i];
        B lo(a.lo), hi(a.hi), s0, s1, cap, floor;
        arb_sin(s0.v, lo.v, 128);
        arb_sin(s1.v, hi.v, 128);
        const B y0 = B(a.y)+B(a.r)*s0, y1 = B(a.y)+B(a.r)*s1;
        arb_max(cap.v, y0.v, y1.v, 128);
        arb_min(floor.v, y0.v, y1.v, 128);
        if (!arb_lt(down_angle.v, lo.v) && !arb_lt(hi.v, down_angle.v)) {
            const B stationary = B(a.y)-B(a.r);
            arb_min(floor.v, floor.v, stationary.v, 128);
        }
        if (i == 0) {
            top = cap;
            bottom = floor;
        } else {
            arb_max(top.v, top.v, cap.v, 128);
            arb_min(bottom.v, bottom.v, floor.v, 128);
        }
    }
    const B difference = top+bottom;
    require(arb_is_positive(difference.v), "failed to prove asymmetry of the frozen arcs");
}

static Shape external_shape(const std::string& name, std::span<const uint8_t> data) {
    require(data.size() == 26400, "invalid frozen shape record size");
    Shape s{};
    s.name = name;
    std::span<const FrozenPiece> pieces;
    std::span<const Capsule> ring;
    double ring_area{};
    const char* digest;
    // The T10 binary64 coordinate recipe uses X=16/28, p=8/28, q=15/28.
    // In the frozen table X-q is a rounded subtraction, not round(1/28).
    constexpr double X = 0x1.2492492492492p-1;
    constexpr double A = 0x1.2492492492492p-2, D = 0x1.2492492492490p-5;
    if (name == "disk") {
        pieces = disk_pieces;
        s.disk = true;
        digest = "baae47ab59d61d3c0dc6270c1aea1798b37c2e1c25470dddba228b620e741044";
    } else if (name == "unit_square") {
        s.vertices = {{-.5,-.5},{.5,-.5},{.5,.5},{-.5,.5}};
        digest = "fa3246ee60ea500a90b874954ecc83543475042abd33e457215c78fd5e59ef02";
    } else if (name == "iso_rad_8_15_D2") {
        s.vertices = {{A,-X},{X,-D},{X,D},{A,X},{-A,X},{-X,D},{-X,-D},{-A,-X}};
        digest = "3594010b7fa8eba1a8d65e6ccec65ea9a51da8bab2693a1b7ff29bd2e8af15a8";
    } else if (name == "iso_rad_8_15_C4") {
        s.vertices = {{D,-X},{X,-A},{X,D},{A,X},{-D,X},{-X,A},{-X,-D},{-A,-X}};
        digest = "2a248a7dd27c7c997bd02b4c66a933d1361bb31f258201b73f12c1fc03c1e928";
    } else if (name == "c_ring:2.8:1.000:36") {
        ring = q1000_capsules;
        ring_area = 0x1.ffffffffffffap-1;
        s.rmax = 0x1.8d8d3d12acc8fp-1;
        digest = "76580a6fb8cb4964d0ad422d69fec7ffc070a62fe52b1e1bae6f46c60113e914";
    } else if (name == "c_ring:2.8:1.005:36") {
        ring = q1005_capsules;
        ring_area = 0x1.ffffffffffffdp-1;
        s.rmax = 0x1.8de1e893d48fcp-1;
        digest = "a5aceaf808b777d6efc86399977650a46b99e8fc5f02fd2bc9f590ba408b2914";
    } else if (name == "ckk_hw140_r025") {
        pieces = ckk_pieces;
        digest = "021c698a1208879a556ef9d9cfba69bdbea9762f9ccbd1edd8bf645442ee571a";
    } else if (name == "w2a_rt0.44_ds0.04_db0.22") {
        pieces = w2a_pieces;
        digest = "9e3bdf29430421c1d089a6e2b5406c272eab86aac098bc3a2223501409bcdcdd";
    } else if (name == "vc8_apex_ogive_c28_s58") {
        pieces = vc8_pieces;
        digest = "3f966da0386a624447102f5fced298b69db1cb86a6e5a13a0b5189cacf5edf6c";
    } else if (name == "f6_ks_w25_e30") {
        pieces = f6_ks_w25_e30_pieces;
        digest = "2f85c0c45a98f88fc3565338973208ec7c5fd1af2f3ac7a477f09808d7260380";
    } else if (name == "f6_kc_w25_e30") {
        pieces = f6_kc_w25_e30_pieces;
        digest = "ce3b6070ad5c16460f4e208ce637b96ee60d8f31ac7d4f1fbc8c6ab1022b3961";
    } else if (name == "f6_kc_mirror_w25_e30") {
        pieces = f6_kc_mirror_w25_e30_pieces;
        digest = "9bffe20bfd0b530b1b5c0ccc2ec1e545f5160f1ea660301d1053590a7df9d52a";
    } else {
        throw std::runtime_error("unknown external shape: "+name);
    }
    auto field = [&](size_t offset, double expected) {
        // Also distinguish the two zero encodings in the frozen wire data.
        require(std::bit_cast<uint64_t>(f64at(data, offset)) == std::bit_cast<uint64_t>(expected),
                "frozen geometry mismatch at shape byte "+std::to_string(offset));
    };
    require(u32at(data,8) == pieces.size() && u32at(data,20) == s.vertices.size(),
            "frozen geometry count mismatch");
    if (!ring.empty()) {
        require(ring.size() == 36 && u32at(data,12) == 36 && data[0] == 1 && data[2] == 1,
                "expected a frozen 36-capsule primitive union");
        field(24,ring_area);
        field(48,s.rmax);
        field(64,0x0p+0);  // r_in
        for (size_t i = 0; i < ring.size(); ++i) {
            require(data[3264+i] == 1, "frozen primitive is not a capsule");
            const Capsule& c = ring[i];
            field(11744+8*i,c.a.x);
            field(13024+8*i,c.a.y);
            field(14304+8*i,c.b.x);
            field(15584+8*i,c.b.y);
            field(4064+8*i,c.r);
        }
        s.capsules.assign(ring.begin(),ring.end());
        check_frozen_ring(s);
        s.charts = 2;
    } else if (!s.vertices.empty()) {
        constexpr size_t vertex_x = 16864;
        for (size_t i = 0; i < s.vertices.size(); ++i) {
            field(vertex_x+8*i, s.vertices[i].x);
            field(vertex_x+8*(256+i), s.vertices[i].y);
        }
        check_frozen_polygon(s);
    } else {
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto p = pieces[i];
            field(168+8*i, p.x);
            field(168+8*(64+i), p.y);
            field(168+8*(128+i), p.r);
            field(168+8*(192+i), p.start);
            const double end = i+1 == pieces.size() ? frozen_final_angle : pieces[i+1].start;
            s.arcs.push_back({p.x, p.y, p.r, p.start, end});
        }
        field(168+8*(192+pieces.size()), frozen_final_angle);
        if (s.disk) {
            const double radius = pieces.front().r;
            for (const auto& p : pieces)
                require(p.x == 0 && p.y == 0 && p.r == radius, "disk is not centered");
            s.rin = s.rmax = radius;
            s.charts = 1;
        } else {
            check_asymmetric_arcs(s.arcs);
            s.charts = 2;
        }
    }
    // Pin the complete production ABI record too, including hints, primitive
    // maps, cached normals and flags. No embedded bound enters a proof.
    require(sha_hex(data) == digest, "frozen shape metadata or geometry mismatch");
    return s;
}


namespace arc_proof {
using Vec = V<B>;

B pi() { B result; arb_const_pi(result.v, prec); return result; }
Vec unit(const B& angle) {
    Vec u;
    arb_sin_cos(u.y.v,u.x.v,angle.v,prec);
    return u;
}
B cross(const Vec& u,const Vec& v) { return u.x*v.y-u.y*v.x; }
bool outside(const Vec& a,const Vec& b,const Vec& direction) {
    // All frozen normal cones have width strictly between zero and pi.
    return arb_is_negative(cross(a,direction).v) || arb_is_negative(cross(direction,b).v);
}
B maximum(const B& a,const B& b) { B r; arb_max(r.v,a.v,b.v,prec); return r; }
double directed(const B& v,bool upper) {
    arf_t bound;
    arf_init(bound);
    if (upper) arb_get_ubound_arf(bound,v.v,prec);
    else arb_get_lbound_arf(bound,v.v,prec);
    const double result=arf_get_d(bound,upper ? ARF_RND_CEIL : ARF_RND_FLOOR);
    arf_clear(bound);
    return result;
}
double midpoint(const B& v) { return arf_get_d(arb_midref(v.v),ARF_RND_NEAR); }

struct LocalArc {
    Vec center, left, right;
    B radius, lo, hi, raw_radius;
    bool last;
};

struct Table {
    B halfturn=pi(), turn=halfturn+halfturn;
    std::vector<LocalArc> pieces;
    explicit Table(const Shape& sh) {
        require(!sh.arcs.empty() && sh.arcs.front().lo==0,"missing first arc");
        for (size_t i=0;i<sh.arcs.size();++i) {
            const auto& ar=sh.arcs[i];
            const bool last=i+1==sh.arcs.size();
            require(ar.r>0 && ar.lo<ar.hi && B(ar.hi)-B(ar.lo)<halfturn &&
                    (last || ar.hi==sh.arcs[i+1].lo),"invalid frozen arc interval");
            B radius(ar.r), raw=radius;
            if (last) {
                // The frozen binary64 final angle lies just below the true turn.
                // On the missing wedge the actual final endpoint has radial
                // contribution R cos(e) >= R (1-e^2/2), with e <= turn-hi.
                const B gap=turn-B(ar.hi);
                require(arb_is_nonnegative(gap.v) && turn-B(ar.lo)<halfturn,
                        "unsupported final arc interval");
                raw=radius-radius*gap*gap*B(.5);
            }
            pieces.push_back({{B(ar.x),B(ar.y)},unit(B(ar.lo)),unit(B(ar.hi)),
                              radius,B(ar.lo),B(ar.hi),raw,last});
        }
    }
};

struct RotatedPiece {
    Vec center,left,right,raw_right;
};
struct Sector {
    size_t piece;
    B lo,hi;
};
struct Oriented {
    std::vector<RotatedPiece> pieces;
    std::vector<Sector> sectors;
    Oriented(const Table& table,double t,int chart) {
        B b(t), angle;
        arb_atan(angle.v,b.v,prec);
        angle=angle+angle;
        if (chart<0) angle=angle+table.halfturn;
        const Vec cs=rotation(b,chart);
        for (const auto& ar:table.pieces) {
            Vec right=rot(ar.right,cs);
            pieces.push_back({rot(ar.center,cs),rot(ar.left,cs),right,ar.last ? cs : right});
        }
        // theta in [-pi/2,3pi/2]. Keep every periodic interval which might
        // meet [0,2pi]. Ties and indeterminate boundary comparisons are kept.
        for (int k=-2;k<=1;++k) {
            const B offset=angle+B(double(k))*table.turn;
            for (size_t i=0;i<pieces.size();++i) {
                const auto& ar=table.pieces[i];
                B lo=offset+ar.lo,hi=offset+(ar.last ? table.turn : ar.hi);
                if (arb_is_negative(hi.v) || lo>table.turn) continue;
                sectors.push_back({i,std::move(lo),std::move(hi)});
            }
        }
    }
};

struct Rotations {
    Table table;
    std::map<std::pair<double,int>,Oriented> entries;
    explicit Rotations(const Shape& sh):table(sh) {}
    const Oriented& get(double t,int chart) {
        return entries.try_emplace({t,chart},table,t,chart).first->second;
    }
};
thread_local std::optional<Rotations> cache;
Rotations& cached(const Shape& sh) {
    thread_local std::string owner;
    thread_local slong bits=0;
    if (!cache || owner!=sh.name || bits!=prec) {
        cache.emplace(sh);
        owner=sh.name;
        bits=prec;
    }
    // Limit the memory used by exceptionally deep subdivisions. Check only
    // before obtaining *either* reference for the current predicate.
    if (cache->entries.size()>2048) cache->entries.clear();
    return *cache;
}

// Support of the convex hull is the maximum of the component supports.
// For a short circular arc, only its two endpoints and a radial stationary
// maximum can attain that support. Include the latter on uncertain cone signs.
B support_upper(const Table& tab,const Oriented& body,const Vec& u) {
    B result;
    for (size_t i=0;i<body.pieces.size();++i) {
        const auto& ar=body.pieces[i];
        B h=tab.pieces[i].radius;
        if (outside(ar.left,ar.right,u)) h=h*maximum(dot(ar.left,u),dot(ar.right,u));
        h=h+dot(ar.center,u);
        result=i ? maximum(result,h) : h;
    }
    return result;
}

// The following search only proposes directions. Every accepted separation
// recomputes both convex-hull supports using all the actual frozen arcs in Arb.
struct TrialArc {
    V<double> center, left, right;
    double radius;
};
V<double> approx(const Vec& p) { return {midpoint(p.x),midpoint(p.y)}; }
std::vector<TrialArc> trial_arcs(const Table& t,const Oriented& o) {
    std::vector<TrialArc> result;
    for (size_t i=0;i<o.pieces.size();++i) {
        const auto& a=o.pieces[i];
        result.push_back({approx(a.center),approx(a.left),approx(a.right),midpoint(t.pieces[i].radius)});
    }
    return result;
}
double trial_support(const std::vector<TrialArc>& arcs,V<double> u) {
    double h=-std::numeric_limits<double>::infinity();
    for (const auto& a:arcs) {
        const bool inside=a.left.x*u.y>=a.left.y*u.x && u.x*a.right.y>=u.y*a.right.x;
        double radial=inside ? 1.0 : std::max(dot(a.left,u),dot(a.right,u));
        h=std::max(h,dot(a.center,u)+a.radius*radial);
    }
    return h;
}
struct Feature {
    Vec point;
    B radius;
};
std::vector<Feature> features(const Table& table,const Oriented& body) {
    // Every support branch is p.u+r: a radial circle maximum or an endpoint.
    std::vector<Feature> result;
    for (size_t i=0;i<body.pieces.size();++i) {
        const auto& a=body.pieces[i];
        const B& r=table.pieces[i].radius;
        result.push_back({a.center,r});
        for (const Vec* u:{&a.left,&a.right})
            result.push_back({a.center+Vec{r*u->x,r*u->y},B(0)});
    }
    return result;
}
bool separates_on(const Table& tab,const Oriented& a,const Oriented& b,
                  const Vec& d,const Vec& unit_dir) {
    return support_upper(tab,a,unit_dir)+support_upper(tab,b,unit_dir)<=dot(d,unit_dir);
}
bool feature_search(const Table& tab,const Oriented& a,const Oriented& b,const Vec& d) {
    const auto fa=features(tab,a), fb=features(tab,b);
    auto test=[&](const Vec& u){ return separates_on(tab,a,b,d,u); };
    for (const auto* body:{&a,&b})
        for (const auto& arc:body->pieces)
            if (test(arc.left) || test(arc.right)) return true;
    // On an interval with two fixed active branches the gap is affine in u.
    // Its interior minimum is in direction (d-pa-pb)/|d-pa-pb|.
    for (const auto& x:fa) for (const auto& y:fb) {
        const Vec w=d-x.point-y.point;
        const B square=norm2(w);
        if (!arb_is_positive(square.v)) continue;
        const B len=sqrt_b(square);
        if (test({w.x/len,w.y/len})) return true;
    }
    // At a change of active branch, v.u=h. Intersect that line with the unit
    // circle in Arb, without rounding the direction to a binary64 angle.
    for (const auto* fs:{&fa,&fb}) {
        for (size_t i=0;i<fs->size();++i) for (size_t j=0;j<i;++j) {
            const Vec v=(*fs)[i].point-(*fs)[j].point;
            const B h=(*fs)[j].radius-(*fs)[i].radius;
            const B square=norm2(v), disc=square-h*h;
            if (!arb_is_positive(square.v) || !arb_is_nonnegative(disc.v)) continue;
            const B root=sqrt_b(disc), x=h*v.x, y=h*v.y;
            const B rx=root*v.x, ry=root*v.y;
            if (test({(x-ry)/square,(y+rx)/square}) ||
                test({(x+ry)/square,(y-rx)/square})) return true;
        }
    }
    return false;
}
bool separate(const Shape& sh,const Pose& p,const Pose& q,const Vec& d) {
    auto& cache=cached(sh);
    const auto& a=cache.get(p.t,p.chart);
    const auto& b=cache.get(q.t,-q.chart); // negative placed body in the Minkowski difference
    auto ta=trial_arcs(cache.table,a), tb=trial_arcs(cache.table,b);
    const auto dv=approx(d);
    std::vector<std::pair<double,double>> trials;
    auto add=[&](V<double> v) {
        if (v.x==0 && v.y==0) return;
        double theta=std::atan2(v.y,v.x);
        V<double> u{std::cos(theta),std::sin(theta)};
        double gap=trial_support(ta,u)+trial_support(tb,u)-dot(dv,u);
        trials.emplace_back(gap,theta);
    };
    add(dv);
    for (const auto& x:ta) {
        add(x.left);
        add(x.right);
        for (const auto& y:tb) add(dv-(x.center+y.center));
    }
    for (const auto& y:tb) {
        add(y.left);
        add(y.right);
    }
    std::sort(trials.begin(),trials.end());
    for (const auto& trial:trials) {
        const Vec u=unit(B(trial.second));
        if (separates_on(cache.table,a,b,d,u)) return true;
    }
    return feature_search(cache.table,a,b,d);
}

bool passes(const Vec& w,const Vec& u,const B& offset) {
    return arb_is_positive((dot(w,u)+offset).v);
}
bool min_positive(const Table& tab,const Oriented& a,const Sector& sa,
                  const Oriented& b,const Sector& sb,const Vec& d,const B& delta) {
    const auto& x=a.pieces[sa.piece];
    const auto& y=b.pieces[sb.piece];
    const Vec w=x.center+y.center-d;
    const B offset=tab.pieces[sa.piece].raw_radius+tab.pieces[sb.piece].raw_radius-delta;
    // On this sector the certified lower bound is offset + w.u. Its only
    // possible non-endpoint minimum occurs at -w/|w|.
    if (arb_is_positive(offset.v) && offset*offset>norm2(w)) return true;
    const Vec minus_w=-w;
    if (!outside(x.left,x.raw_right,minus_w) && !outside(y.left,y.raw_right,minus_w))
        return false;
    // The intersection endpoints are max(left) and min(right). Overlapping
    // boundary enclosures require checking both candidates independently.
    if (!(sa.lo<sb.lo) && !passes(w,x.left,offset)) return false;
    if (!(sb.lo<sa.lo) && !passes(w,y.left,offset)) return false;
    if (!(sa.hi>sb.hi) && !passes(w,x.raw_right,offset)) return false;
    if (!(sb.hi>sa.hi) && !passes(w,y.raw_right,offset)) return false;
    return true;
}
} // namespace arc_proof

void arc_bounds(Shape& sh) {
    using namespace arc_proof;
    if (sh.disk) {
        sh.rin=sh.rmax=sh.arcs.at(0).r;
        return;
    }
    const Table table(sh);
    double low=std::numeric_limits<double>::infinity(), high=0;
    for (const auto& a:table.pieces) {
        // The farthest actual point of a convex hull is no farther than the
        // farthest generator. Maximize |c + R v| over this literal arc.
        auto norm_at=[&](const Vec& v) {
            return sqrt_b(norm2(a.center+Vec{a.radius*v.x,a.radius*v.y}));
        };
        high=std::max({high,directed(norm_at(a.left),true),directed(norm_at(a.right),true)});
        const B cn=sqrt_b(norm2(a.center));
        if (!outside(a.left,a.right,a.center)) high=std::max(high,directed(cn+a.radius,true));
        // The minimum lower support over the complete normal circle yields a
        // centered inscribed disk by the supporting-halfspace characterization.
        const Vec right=a.last ? Vec{B(1),B(0)} : a.right;
        low=std::min({low,directed(a.raw_radius+dot(a.center,a.left),false),
                      directed(a.raw_radius+dot(a.center,right),false)});
        if (!outside(a.left,right,-a.center)) low=std::min(low,directed(a.raw_radius-cn,false));
    }
    require(std::isfinite(high) && low>0 && high>=low,"unresolved arc radius bounds");
    sh.rin=low;
    sh.rmax=high;
}

bool arc_positive(const Shape& sh,const B& dx,const B& dy,double t1,int chart1,
                  double t2,int chart2,const B& delta) {
    auto& cache=arc_proof::cached(sh);
    const auto& a=cache.get(t1,chart1);
    const auto& b=cache.get(t2,-chart2);
    const arc_proof::Vec d{dx,dy};
    size_t first=0;
    for (const auto& sa:a.sectors) {
        while (first<b.sectors.size() && b.sectors[first].hi<sa.lo) ++first;
        for (size_t j=first;j<b.sectors.size() && !(b.sectors[j].lo>sa.hi);++j)
            if (!arc_proof::min_positive(cache.table,a,sa,b,b.sectors[j],d,delta)) return false;
    }
    return true;
}

bool arc_separated(const Shape& sh,const Pose& a,const Pose& b,const Q& dx,const Q& dy) {
    const slong original=prec;
    for (slong bits:{128,256,512}) {
        if (bits==256) ++pair_retry256;
        if (bits==512) ++pair_retry512;
        prec=bits;
        if (arc_proof::separate(sh,a,b,{B(dx,prec),B(dy,prec)})) {
            prec=original;
            return true;
        }
    }
    prec=original;
    return false;
}

long floor_to_long(const Q& q) {
    fmpz_t z;
    fmpz_init(z);
    fmpz_fdiv_q(z, fmpq_numref(q.v), fmpq_denref(q.v));
    bool fits=fmpz_fits_si(z);
    long result=fits ? fmpz_get_si(z) : 0;
    fmpz_clear(z);
    require(fits,"integer index out of range");
    return result;
}

struct PlacedPolygon {
    std::vector<V<Q>> points, outward;
    std::vector<Q> offset;
    PlacedPolygon(const Shape& s, const Pose& p) {
        auto cs=rotation(Q(p.t),p.chart);
        for (const auto& v:s.vertices) points.push_back(rot(V<Q>{Q(v.x),Q(v.y)},cs));
        for (size_t i=0;i<points.size();++i) {
            auto edge=points[(i+1)%points.size()]-points[i];
            outward.push_back({edge.y,-edge.x});
            offset.push_back(dot(outward.back(),points[i]));
        }
    }
    bool separating_edge(const PlacedPolygon& other,const V<Q>& delta) const {
        for (size_t i=0;i<points.size();++i) {
            const auto& normal=outward[i];
            const Q threshold=offset[i]-dot(normal,delta);
            // Equality permits contact. The external polygon is strictly CCW.
            if (std::all_of(other.points.begin(),other.points.end(),[&](const V<Q>& v) {
                return dot(v,normal)>=threshold;
            })) return true;
        }
        return false;
    }
};

namespace capsule_pairs {
template<class T> struct Segment { V<T> a,b; };

template<class T> Segment<T> oriented(const Capsule& c,const V<T>& cs) {
    return {rot(V<T>{T(c.a.x),T(c.a.y)},cs),rot(V<T>{T(c.b.x),T(c.b.y)},cs)};
}

struct Bound {
    Segment<B> segment;
    V<B> mid;
    B extent;
};
using Ring = std::vector<Bound>;

Ring bounds(const Shape& s,const Pose& p) {
    const V<B> cs=rotation(B(p.t),p.chart);
    Ring result;
    result.reserve(s.capsules.size());
    for (const auto& c:s.capsules) {
        auto seg=oriented(c,cs);
        V<B> mid{(seg.a.x+seg.b.x)*B(.5),(seg.a.y+seg.b.y)*B(.5)};
        // A rigid rotation preserves segment length. Enclose it before rotation.
        const V<B> edge{B(c.b.x)-B(c.a.x),B(c.b.y)-B(c.a.y)};
        result.push_back({std::move(seg),std::move(mid),B(.5)*sqrt_b(norm2(edge))+B(c.r)});
    }
    return result;
}

B maximum(const B& a,const B& b) { B r; arb_max(r.v,a.v,b.v,prec); return r; }
Q maximum(const Q& a,const Q& b) { return std::max(a,b); }
template<class T> T det(const V<T>& a,const V<T>& b) { return a.x*b.y-a.y*b.x; }

// With e=b-a, w=p-a, d=|e|², d*dist(p,[a,b])² is the sum of
// det(e,w)² and the squared distance of dot(e,w) from [0,d].
// This division-free formula also encloses projections that straddle an endpoint.
template<class T> T clearance(const V<T>& w,const V<T>& e,const T& d,
                              const T& signed_area,const T& radius2) {
    const T projection=dot(w,e);
    const T overrun=maximum(T(0),maximum(-projection,projection-d));
    return signed_area*signed_area+overrun*overrun-radius2*d;
}

enum class Verdict { separated, overlap, undecided };

template<class T> Verdict classify(const Segment<T>& a,const Segment<T>& b,const T& radius2) {
    const auto ea=a.b-a.a, eb=b.b-b.a;
    const auto w0=b.a-a.a, w1=b.b-a.a, v0=-w0, v1=a.b-b.a;
    const T sa0=det(ea,w0), sa1=det(ea,w1), sb0=det(eb,v0), sb1=det(eb,v1);
    const T sides_a=sa0*sa1, sides_b=sb0*sb1, zero(0);
    if (sides_a<zero && sides_b<zero) return Verdict::overlap; // transverse crossing
    const T aa=norm2(ea), bb=norm2(eb);
    const std::array<T,4> margins{
        clearance(w0,ea,aa,sa0,radius2),clearance(w1,ea,aa,sa1,radius2),
        clearance(v0,eb,bb,sb0,radius2),clearance(v1,eb,bb,sb1,radius2)};
    // In the absence of a transverse crossing, a closest pair for two
    // closed segments in the plane can be chosen with an endpoint.
    bool separated=sides_a>=zero || sides_b>=zero;
    for (const auto& margin:margins) {
        if (margin<zero) return Verdict::overlap;
        separated=separated && margin>=zero;
    }
    return separated ? Verdict::separated : Verdict::undecided;
}

Verdict check_image(const Shape& s,const Pose& pa,const Pose& pb,const V<Q>& offset,
                    const Ring& first,const Ring& second) {
    const V<B> shift{B(offset.x,prec),B(offset.y,prec)};
    for (size_t i=0;i<first.size();++i) {
        const auto& a=first[i];
        const auto mid=a.mid-shift;
        const Segment<B> seg{a.segment.a-shift,a.segment.b-shift};
        for (size_t j=0;j<second.size();++j) {
            const auto& b=second[j];
            const B extent=a.extent+b.extent;
            if (norm2(mid-b.mid)>extent*extent) continue;
            const B radius=B(s.capsules[i].r)+B(s.capsules[j].r);
            auto verdict=classify(seg,b.segment,radius*radius);
            if (verdict==Verdict::undecided && prec==512) {
                // Rational half-angle rotations make the exact equality test
                // possible even for non-dyadic transformed endpoints.
                auto exact_a=oriented(s.capsules[i],rotation(Q(pa.t),pa.chart));
                exact_a.a=exact_a.a-offset;
                exact_a.b=exact_a.b-offset;
                const auto exact_b=oriented(s.capsules[j],rotation(Q(pb.t),pb.chart));
                const Q r=Q(s.capsules[i].r)+Q(s.capsules[j].r);
                verdict=classify(exact_a,exact_b,r*r);
            }
            if (verdict!=Verdict::separated) return verdict;
        }
    }
    return Verdict::separated;
}

bool separated(const Shape& s,const Pose& a,const Pose& b,const V<Q>& offset,
               const Ring& first,const Ring& second) {
    auto result=check_image(s,a,b,offset,first,second);
    for (slong bits:{256,512}) {
        if (result!=Verdict::undecided) break;
        if (bits==256) ++pair_retry256;
        else ++pair_retry512;
        prec=bits;
        result=check_image(s,a,b,offset,bounds(s,a),bounds(s,b));
    }
    prec=128;
    return result==Verdict::separated;
}
} // namespace capsule_pairs

void pairwise(const Shape& s,double side,const std::vector<Pose>& poses) {
    const Q L(side), diameter=Q(2)*Q(s.rmax), cutoff=diameter*diameter;
    require(L>=Q(2)*Q(s.rin),"periodic self-overlap of certified inscribed disks");
    if (!s.capsules.empty()) {
        // A cap and its own translated copy already overlap below this side.
        require(L>=Q(2)*Q(s.capsules.front().r),"periodic self-overlap of capsule end disks");
    }
    // For any two fundamental-domain centers, |d|<L on each axis.
    // Hence |d+nL|<=diameter implies |n|<=floor(diameter/L)+1.
    const long reach=1+floor_to_long(diameter/L);
    std::vector<Q> shifts;
    for (long n=-reach;n<=reach;++n) shifts.emplace_back(Q(static_cast<double>(n))*L);
    std::vector<PlacedPolygon> polys;
    std::vector<capsule_pairs::Ring> rings;
    std::vector<V<Q>> centers;
    for (const auto& p:poses) {
        centers.push_back({Q(p.x),Q(p.y)});
        if (!s.vertices.empty()) polys.emplace_back(s,p);
        if (!s.capsules.empty()) rings.push_back(capsule_pairs::bounds(s,p));
    }
    const auto check_images=[&](size_t i,size_t j) {
        const auto raw=centers[j]-centers[i];
        for (long nx=-reach;nx<=reach;++nx) {
            const Q x=raw.x+shifts[nx+reach], xx=x*x;
            if (xx>cutoff) continue;
            for (long ny=-reach;ny<=reach;++ny) {
                if (i==j && (nx<0 || (nx==0 && ny<=0))) continue;
                const Q y=raw.y+shifts[ny+reach], rr=xx+y*y;
                if (rr>cutoff) continue;
                bool separate;
                if (s.disk) separate=rr>=cutoff;
                else if (!polys.empty()) {
                    V<Q> delta{x,y};
                    separate=polys[i].separating_edge(polys[j],delta) ||
                             polys[j].separating_edge(polys[i],-delta);
                } else if (!rings.empty()) {
                    separate=capsule_pairs::separated(s,poses[i],poses[j],{x,y},rings[i],rings[j]);
                } else separate=arc_separated(s,poses[i],poses[j],x,y);
                if (!separate) throw std::runtime_error("pair overlap or separation unproved: particles "+
                    std::to_string(i)+","+std::to_string(j)+" image ("+std::to_string(nx)+","+std::to_string(ny)+")");
            }
        }
    };
    if (L<=diameter) {
        for (size_t i=0;i<poses.size();++i) check_images(i,i);
    }
    // Every cell has width >= diameter (except in the one-cell grid).
    // Exact fmpq flooring avoids losing a center on either side of a seam.
    const long budget=std::max<long>(1,std::ceil(std::sqrt(static_cast<double>(poses.size()))));
    const long m=std::max(1L,floor_to_long(std::min(Q(static_cast<double>(budget)),L/diameter)));
    const Q scale=Q(static_cast<double>(m))/L;
    std::vector<std::vector<size_t>> bins(size_t(m)*m);
    for (size_t j=0;j<poses.size();++j) {
        const long bx=floor_to_long(centers[j].x*scale), by=floor_to_long(centers[j].y*scale);
        // Consecutive offsets modulo m are unique for min(3,m) steps.
        for (long a=0;a<std::min(3L,m);++a) {
            const long x=(bx-1+a+m)%m;
            for (long b=0;b<std::min(3L,m);++b) {
                const long y=(by-1+b+m)%m;
                for (size_t i:bins[size_t(y)*m+x]) check_images(i,j);
            }
        }
        bins[size_t(by)*m+bx].push_back(j);
    }
}

// The mixed finite difference of a box indicator has signed unit masses
// at its corners. Its coordinate-wise prefix sum is exactly the half-open
// box indicator, so equality of differences proves multiplicity one.
void partition(const Shape& s, const std::vector<Leaf>& leaves) {
    struct Corner { uint32_t x,y,t; int sign; };
    constexpr uint32_t grid = uint32_t{1} << 30;
    std::vector<Corner> corners;
    corners.reserve((s.disk ? 4 : 8) * (leaves.size() + 1));
    auto box = [&](uint32_t x,uint32_t y,uint32_t t,uint32_t w,uint32_t h,uint32_t d,int sign) {
        for (int i=0;i<2;++i) for (int j=0;j<2;++j) for (int k=0;k<(s.disk?1:2);++k)
            corners.push_back({x+i*w,y+j*h,t+k*d, ((i+j+k)%2 ? -sign : sign)});
    };
    box(0,0,0,grid,grid,grid*s.charts,-1);
    for (const auto& l : leaves) {
        require(l.lx<=30 && l.ly<=30 && l.lt<=30, "dyadic level out of range");
        const uint32_t w=grid>>l.lx, h=grid>>l.ly, d=grid>>l.lt;
        require(l.ix<(1u<<l.lx) && l.iy<(1u<<l.ly) &&
                (l.it>>l.lt)<static_cast<unsigned>(s.charts) &&
                (!s.disk || (l.lt==0 && l.it==0)), "dyadic index or chart out of range");
        box(l.ix*w,l.iy*h,l.it*d,w,h,d,1);
    }
    auto key=[](const Corner& c) { return std::tie(c.x,c.y,c.t); };
    std::sort(corners.begin(),corners.end(),[&](auto& a,auto& b){return key(a)<key(b);});
    for (size_t i=0;i<corners.size();) {
        const auto start=i;
        int64_t coefficient=0;
        do { coefficient+=corners[i++].sign; } while(i<corners.size() && key(corners[i])==key(corners[start]));
        require(coefficient==0,"dyadic partition gap or overlapping interiors");
    }
}

namespace leaf_proof {
using Cell=std::vector<V<Q>>;
struct Plane { Q m,x,y; }; // m + x*u + y*v >= 0

Cell clip(const Cell& cell,const Plane& p,bool positive) {
    Cell out;
    if (cell.empty()) return out;
    auto value=[&](const V<Q>& v){return p.m + p.x*v.x + p.y*v.y;};
    auto prev=cell.back();
    Q a=value(prev);
    for (const auto& pt : cell) {
        Q b=value(pt);
        const int sa=fmpq_sgn(a.v),sb=fmpq_sgn(b.v);
        if (sa*sb<0) {
            const auto lambda=a/(a-b);
            out.push_back({prev.x+lambda*(pt.x-prev.x),prev.y+lambda*(pt.y-prev.y)});
        }
        if (positive ? sb>=0 : sb<=0) out.push_back(pt);
        prev=pt;
        a=std::move(b);
    }
    return out;
}

struct Slab {
    B x,y,hx,hy;
    double t0,t1;
    int chart;
};
struct Site {
    B x,y;
    const Pose* pose;
    uint32_t pid;
};

// The farthest point of a rectangular translation cell from the center
// of an exclusion disk is one of its four corners.
bool inball(const Site& site,const Slab& b,const B& diam2) {
    const auto dx=abs_b(site.x-b.x)+b.hx, dy=abs_b(site.y-b.y)+b.hy;
    return dx*dx+dy*dy<diam2;
}

bool disk_union(const Leaf& l,double side,const std::vector<Pose>& poses,double radius) {
    const Q L(side), dia(2*radius);
    const Q x0=L*Q(std::ldexp(double(l.ix),-l.lx)), x1=L*Q(std::ldexp(double(l.ix+1),-l.lx));
    const Q y0=L*Q(std::ldexp(double(l.iy),-l.ly)), y1=L*Q(std::ldexp(double(l.iy+1),-l.ly));
    const Cell rect{{x0,y0},{x1,y0},{x1,y1},{x0,y1}};
    std::vector<V<Q>> sites;
    for(unsigned i=0;i<l.k;++i) {
        const auto& p=poses[l.pid[i]];
        sites.push_back({Q(p.x)+L*Q(l.sx[i]),Q(p.y)+L*Q(l.sy[i])});
    }
    const Q dia2=dia*dia;
    for (const auto& p : sites) {
        Cell cell=rect;
        for (const auto& q : sites) {
            // Nearer to p iff |q|²-|p|²-2(q-p).x >= 0.
            const auto d=p-q;
            cell=clip(cell,{norm2(q)-norm2(p),d.x+d.x,d.y+d.y},true);
        }
        for (const auto& v : cell) if (!(norm2(v-p)<dia2)) return false;
    }
    return true;
}

// Rotation proposals select a support vertex only. Any actual vertex gives
// a certified lower bound even if the floating point selection is wrong.
double mid(const B& x) { return arf_get_d(arb_midref(x.v),ARF_RND_NEAR); }
struct Frame {
    std::vector<V<B>> vertices,normals;
    std::vector<V<double>> approx;
    std::vector<B> edge_support;
};
Frame frame(const Shape& shape,double t,int chart) {
    Frame f;
    auto cs=rotation(B(t),chart);
    for(size_t j=0;j<shape.vertices.size();++j) {
        const auto& p=shape.vertices[j];
        const auto& q=shape.vertices[(j+1)%shape.vertices.size()];
        V<B> point{B(p.x),B(p.y)}, normal{B(q.y)-point.y,point.x-B(q.x)};
        f.vertices.push_back(rot(point,cs));
        f.normals.push_back(rot(normal,cs));
        f.edge_support.push_back(dot(normal,point));
        f.approx.push_back({mid(f.vertices.back().x),mid(f.vertices.back().y)});
    }
    return f;
}
size_t max_vertex(const Frame& f,const V<double>& dir) {
    size_t index=0;
    double best=dot(f.approx.front(),dir);
    for(size_t j=1;j<f.approx.size();++j) {
        double score=dot(f.approx[j],dir);
        if(score>best) { best=score; index=j; }
    }
    return index;
}

// On normalized spatial coordinates [-1,1]², round both slopes to
// binary64 and debit their absolute errors from the intercept. The exact
// rational plane then minorizes the Arb-enclosed affine expression.
Plane minorant(const B& m,const B& x,const B& y) {
    const double a=mid(x), b=mid(y);
    const B lower=m-abs_b(x-B(a))-abs_b(y-B(b));
    arf_t bound;
    arf_init(bound);
    arb_get_lbound_arf(bound,lower.v,prec);
    Q c;
    arf_get_fmpq(c.v,bound);
    arf_clear(bound);
    return {std::move(c),Q(a),Q(b)};
}

// Every listed edge of A and -B defines a possible facet of A + (-B).
// In the rational half-angle parameter, each facet test times (1+t²)
// is a quadratic in t, affine in translation. Positive Bernstein control
// values throughout a translation region imply strict overlap for all t.
struct Control { B d; V<B> cs; };
Control control(double a,double b,int chart) {
    const B product=B(a)*B(b);
    V<B> numerator{B(1)-product,B(a)+B(b)};
    return {B(1)+product,chart==1 ? numerator : -numerator};
}
struct CutRegion {
    std::vector<Plane> planes;
    bool empty=false;
};

CutRegion polygon_region(const Frame& local,const Frame& fixed,const Site& site,
                         const Slab& box,bool single) {
    const V<B> d{site.x-box.x,site.y-box.y};
    const std::array<Control,3> controls{control(box.t0,box.t0,box.chart),
        control(box.t0,box.t1,box.chart),control(box.t1,box.t1,box.chart)};
    const auto cs=rotation((box.t0+box.t1)*0.5,box.chart);
    const V<double> inverse{cs.x,-cs.y};
    CutRegion result;
    auto add=[&](const B& m,const B& nx,const B& ny) {
        const B extent=abs_b(nx)+abs_b(ny);
        if (m>extent) return true;
        if (single || m<=-extent) { result.empty=true; return false; }
        result.planes.push_back(minorant(m,nx,ny));
        return true;
    };
    for(size_t i=0;i<local.normals.size();++i) {
        const auto& n=local.normals[i];
        V<double> approximate=rot(V<double>{mid(n.x),mid(n.y)},cs);
        const auto& v=fixed.vertices[max_vertex(fixed,-approximate)];
        const V<B> w=-(d+v);
        for(const auto& c : controls) {
            auto u=rot(n,c.cs);
            if (!add(c.d*local.edge_support[i]+dot(u,w),u.x*box.hx,u.y*box.hy)) return result;
        }
        const V<B> u=-fixed.normals[i];
        approximate=rot(V<double>{mid(u.x),mid(u.y)},inverse);
        const auto& a=local.vertices[max_vertex(local,approximate)];
        const B constant=fixed.edge_support[i]-dot(u,d), x=u.x*box.hx, y=u.y*box.hy;
        for(const auto& c : controls) {
            const auto wprobe=rot(a,c.cs);
            if(!add(c.d*constant+dot(u,wprobe),c.d*x,c.d*y)) return result;
        }
    }
    return result;
}

// Intersect the rectangle with the complement of each owner's open
// exclusion polygon. Keep equality faces (even isolated points).
bool polygon_union(const std::vector<CutRegion>& regions,size_t next,Cell cell) {
    if(cell.empty()) return true;
    if(next==regions.size()) return false;
    for(const auto& plane : regions[next].planes) {
        if(!polygon_union(regions,next+1,clip(cell,plane,false))) return false;
        cell=clip(cell,plane,true);
        if(cell.empty()) break;
    }
    return true;
}

bool polygon_slab(const Frame& local,const std::vector<const Frame*>& placed,
                  const std::vector<Site>& sites,Slab box,int depth) {
    std::vector<CutRegion> regions;
    for(size_t i=0;i<sites.size();++i) {
        auto r=polygon_region(local,*placed[i],sites[i],box,sites.size()==1);
        if(!r.empty && r.planes.empty()) return true;
        if(!r.empty) regions.push_back(std::move(r));
    }
    if(!regions.empty()) {
        const Q lo(-1),hi(1);
        if(polygon_union(regions,0,{{lo,lo},{hi,lo},{hi,hi},{lo,hi}})) return true;
    }
    const double m=(box.t0+box.t1)*0.5;
    if(depth>=24 || m==box.t0 || m==box.t1) return false;
    auto right=box;
    right.t0=m;
    box.t1=m;
    return polygon_slab(local,placed,sites,box,depth+1) && polygon_slab(local,placed,sites,right,depth+1);
}
// Maximum half-angle rotation chord on a slab. The farthest rotation
// from the midpoint rotation is attained at one of the two endpoints.
B chord(const Slab& b,double m) {
    auto at=[m](double t) {
        B x(t),y(m);
        return B(2)*abs_b(x-y)/sqrt_b((B(1)+x*x)*(B(1)+y*y));
    };
    B left=at(b.t0),right=at(b.t1),out;
    arb_max(out.v,left.v,right.v,prec);
    return out;
}

bool arc_slab(const Shape& s,const std::vector<Site>& sites,Slab b,const B& diam2,
              bool corners_first,int depth) {
    for(const auto& p : sites) if(inball(p,b,diam2)) return true;
    const double m=(b.t0+b.t1)*0.5;
    const auto angle_error=B(s.rmax)*chord(b,m);
    const auto center_error=angle_error+sqrt_b(b.hx*b.hx+b.hy*b.hy);
    for(const auto& p : sites) {
        const B dx=p.x-b.x,dy=p.y-b.y;
        auto test=[&](const B& x,const B& y,const B& margin) {
            return arc_positive(s,x,y,m,b.chart,p.pose->t,p.pose->chart,margin);
        };
        if (!corners_first && test(dx,dy,center_error)) return true;
        // At fixed angle the open exclusion body is convex. Erosion by
        // the rotation uncertainty is also convex, so four corners suffice.
        if (test(dx-b.hx,dy-b.hy,angle_error) && test(dx+b.hx,dy-b.hy,angle_error) &&
            test(dx-b.hx,dy+b.hy,angle_error) && test(dx+b.hx,dy+b.hy,angle_error)) return true;
    }
    if(depth>=70) return false;
    auto other=b;
    const double wx=mid(b.hx),wy=mid(b.hy),wa=mid(angle_error);
    if(sites.size()==1 || wa>=std::max(wx,wy)) {
        if(m==b.t0 || m==b.t1) return false;
        other.t0=m;
        b.t1=m;
    } else if(wx>=wy) {
        other.hx=b.hx=B(0.5)*b.hx;
        other.x=b.x+b.hx;
        b.x=b.x-b.hx;
    } else {
        other.hy=b.hy=B(0.5)*b.hy;
        other.y=b.y+b.hy;
        b.y=b.y-b.hy;
    }
    return arc_slab(s,sites,b,diam2,corners_first,depth+1) &&
           arc_slab(s,sites,other,diam2,corners_first,depth+1);
}

namespace capsule_leaf {
template<class T> V<T> scaled(const V<T>& v,const T& k) { return {k*v.x,k*v.y}; }

// The fixed segment is relative to the voxel's translation center. The
// moving segment stays in body coordinates until its chart is evaluated.
struct Pair {
    V<B> a,ea,b,eb;
    B radius;
};
Pair pair(const Shape& s,const Leaf& l,unsigned i,const Slab& box,const Site& site) {
    const auto& a=s.capsules[l.pa[i]];
    const auto& b=s.capsules[l.pb[i]];
    const auto fixed=rotation(B(site.pose->t),site.pose->chart);
    const V<B> a0{B(a.a.x),B(a.a.y)},a1{B(a.b.x),B(a.b.y)};
    const V<B> b0{B(b.a.x),B(b.a.y)},b1{B(b.b.x),B(b.b.y)};
    return {a0,a1-a0,rot(b0,fixed)+V<B>{site.x-box.x,site.y-box.y},rot(b1-b0,fixed),B(a.r)+B(b.r)};
}

// Floating point proposes material points only. Each returned parameter is
// a binary64 in [0,1]; the interpolations and every proof use Arb.
std::pair<double,double> parameters(const V<double>& offset,const V<double>& ea,const V<double>& eb) {
    double u=0,v=0,best=norm2(offset);
    auto consider=[&](double a,double b) {
        if (!(a>=0 && a<=1 && b>=0 && b<=1)) return;
        const double d=norm2(offset+scaled(ea,a)-scaled(eb,b));
        if(d<best) {best=d;u=a;v=b;}
    };
    const auto cross=[](const auto& x,const auto& y){return x.x*y.y-x.y*y.x;};
    const double det=cross(ea,eb);
    if(det!=0) consider(cross(-offset,eb)/det,cross(ea,offset)/det);
    for(double t : {0.0,1.0}) {
        consider(t,std::clamp(dot(offset+scaled(ea,t),eb)/norm2(eb),0.0,1.0));
        consider(std::clamp(dot(scaled(eb,t)-offset,ea)/norm2(ea),0.0,1.0),t);
    }
    return {u,v};
}
struct Points { V<B> a,b; };
Points points(const Pair& p,const V<B>& cs,const V<B>& xy) {
    const auto approx=[](const V<B>& z){return V<double>{mid(z.x),mid(z.y)};};
    const auto [u,v]=parameters(approx(rot(p.a,cs)+xy-p.b),approx(rot(p.ea,cs)),approx(p.eb));
    return {p.a+scaled(p.ea,B(u)), p.b+scaled(p.eb,B(v))-xy};
}

// At this translation corner, (1+t²)(R²-|Rot(t)a-b|²) is quadratic.
// These are its three Bernstein coefficients on the entire chart interval.
// A negative middle coefficient is also safe if the discriminant is negative.
bool corner(const Pair& p,const V<B>& cs,const V<B>& xy,const std::array<Control,3>& controls) {
    const auto [a,b]=points(p,cs,xy);
    const B base=p.radius*p.radius-norm2(a)-norm2(b);
    const auto value=[&](const Control& c){ return c.d*base+B(2)*dot(b,rot(a,c.cs)); };
    const B left=value(controls[0]),right=value(controls[2]);
    if(!arb_is_positive(left.v) || !arb_is_positive(right.v)) return false;
    const B middle=value(controls[1]);
    return arb_is_nonnegative(middle.v) || middle*middle<left*right;
}

bool single(const Pair& p,Slab box,bool four_corners,unsigned& slabs_left) {
    if(slabs_left==0) return false;
    --slabs_left;
    const double t=(box.t0+box.t1)*0.5;
    const auto cs=rotation(B(t),box.chart);
    if(!four_corners) {
        const auto [a,b]=points(p,cs,{B(0),B(0)});
        // Bound the displacement of this material point under every rotation
        // and translation of the voxel by the exact half-angle chord formula.
        const B remaining=p.radius-sqrt_b(norm2(a))*chord(box,t)-sqrt_b(box.hx*box.hx+box.hy*box.hy);
        if(arb_is_positive(remaining.v) && norm2(rot(a,cs)-b)<remaining*remaining) return true;
    }
    const std::array<Control,3> controls{control(box.t0,box.t0,box.chart),
        control(box.t0,box.t1,box.chart),control(box.t1,box.t1,box.chart)};
    // For each fixed angle, two specified capsules have a convex open
    // exclusion body (segment difference plus an open disk). Barycentric
    // interpolation therefore covers all translations between the corners.
    if(corner(p,cs,{-box.hx,-box.hy},controls) && corner(p,cs,{box.hx,-box.hy},controls) &&
       corner(p,cs,{-box.hx,box.hy},controls) && corner(p,cs,{box.hx,box.hy},controls)) return true;
    if(t==box.t0 || t==box.t1) return false;
    auto right=box;
    right.t0=t;
    box.t1=t;
    return single(p,box,true,slabs_left) && single(p,right,true,slabs_left);
}

using Cut=std::array<B,4>; // constant, x, y, t on the normalized cube [-1,1]^3
std::optional<Cut> material_cut(const Pair& p,const Slab& box) {
    const double t=(box.t0+box.t1)*0.5;
    const auto cs=rotation(B(t),box.chart);
    const auto [a,b]=points(p,cs,{B(0),B(0)});
    const auto center=rot(a,cs),d=b-center;
    const B h=B((box.t1-box.t0)*0.5);
    const B speed=h*B(2)/(B(1)+B(t)*B(t));
    const V<B> v{-speed*center.y,speed*center.x};
    // |Rot''(t)a| = 4|a|/(1+t²)^(3/2). Subtract the uniform Taylor
    // remainder from the ball radius before squaring. The residual motion
    // is affine in x,y,t; its squared norm attains a maximum at a corner.
    const double near=std::clamp(0.0,box.t0,box.t1);
    const B base=B(1)+B(near)*B(near);
    const B r=p.radius-B(2)*h*h*sqrt_b(norm2(a))/(base*sqrt_b(base));
    if(!arb_is_positive(r.v)) return std::nullopt;
    const B extent=norm2(V<B>{box.hx+abs_b(v.x),box.hy+abs_b(v.y)});
    Cut cut{r*r-norm2(d)-extent,B(2)*d.x*box.hx,B(2)*d.y*box.hy,B(2)*dot(d,v)};
    B scale=abs_b(cut[1]);
    for(unsigned j=2;j<=3;++j) arb_max(scale.v,scale.v,abs_b(cut[j]).v,prec);
    if(arb_is_positive(scale.v)) for(B& c : cut) c=c/scale;
    return cut;
}

// General Farkas payloads may encode multiple cuts in other geometries.
// A capsule material ball has a single cut. Test infeasibility of all the
// closed failure halfspaces on the cube via exact Fourier-Motzkin elimination.
bool exclude_failures(const std::vector<Cut>& cuts) {
    using Row=std::array<Q,4>; // row[0] + sum(row[i]*u[i]) <= 0
    std::vector<Row> rows;
    for(const Cut& cut : cuts) {
        B lower=cut[0];
        Row row;
        for(unsigned i=1;i<=3;++i) {
            arf_get_fmpq(row[i].v,arb_midref(cut[i].v));
            B uncertainty;
            arb_get_rad_arb(uncertainty.v,cut[i].v);
            lower=lower-uncertainty;
        }
        arf_t bound;
        arf_init(bound);
        arb_get_lbound_arf(bound,lower.v,prec);
        arf_get_fmpq(row[0].v,bound);
        arf_clear(bound);
        rows.push_back(std::move(row));
    }
    for(unsigned i=1;i<=3;++i) for(double sign : {-1.0,1.0}) {
        Row bound{};
        bound[0]=Q(-1); bound[i]=Q(sign);
        rows.push_back(std::move(bound));
    }
    for(unsigned i=3;i>0;--i) {
        std::vector<Row> next;
        for(const auto& a : rows) {
            const int sign=fmpq_sgn(a[i].v);
            if(sign==0) next.push_back(a);
            if(sign<=0) continue;
            for(const auto& b : rows) if(fmpq_sgn(b[i].v)<0) {
                Row sum{};
                for(unsigned j=0;j<i;++j) sum[j]=a[i]*b[j]-b[i]*a[j];
                next.push_back(std::move(sum));
            }
        }
        rows=std::move(next);
    }
    return std::any_of(rows.begin(),rows.end(),[](const Row& r){return fmpq_sgn(r[0].v)>0;});
}

bool replay(const Shape& s,const Leaf& l,const Slab& box,const std::vector<Site>& sites) {
    if(l.kind!=1 && !(l.kind==3 && l.sub==2)) {
        // Limit the entire angular search tree of an unproved witness.
        // Exhaustion is inconclusive and follows the usual precision retries.
        unsigned slabs_left=256;
        return single(pair(s,l,0,box,sites.front()),box,l.kind==2 || (l.kind==3 && l.sub==1),slabs_left);
    }
    std::vector<Cut> cuts;
    Cut sum{};
    for(unsigned i=0;i<l.k;++i) {
        auto cut=material_cut(pair(s,l,i,box,sites[i]),box);
        if(!cut) return false;
        for(unsigned k=0;k<4;++k) sum[k]=sum[k]+B(l.weight[i])*(*cut)[k];
        cuts.push_back(std::move(*cut));
    }
    // Each positive cut guarantees strict overlap of its indexed primitive
    // pair. A strictly positive weighted sum forces at least one positive cut.
    if(sum[0]>abs_b(sum[1])+abs_b(sum[2])+abs_b(sum[3])) return true;
    // Rebuilding material points can change the slopes. For any Farkas
    // payload the named cuts still suffice if their joint failure is empty.
    return exclude_failures(cuts);
}
} // namespace capsule_leaf

// A multi-owner payload identifies a union of open exclusion bodies. Reprove
// coverage by this union using only the listed periodic images. The producer's
// selected cuts and dual weights are proof-search hints. Voronoi clipping,
// halfspace clipping or direct subbox coverage certifies the union independently.
bool replay(const Shape& s,const Leaf& l,double side,const std::vector<Pose>& poses,
            const Frame& local,const std::vector<Frame>& frames) {
    const B L(side);
    const double tx=std::ldexp(double(l.ix)+0.5,-l.lx),ty=std::ldexp(double(l.iy)+0.5,-l.ly);
    const auto idx=l.it % (1u<<l.lt);
    Slab box{L*B(tx),L*B(ty),L*B(std::ldexp(0.5,-l.lx)),L*B(std::ldexp(0.5,-l.ly)),
             std::ldexp(double(idx),1-l.lt)-1,std::ldexp(double(idx+1),1-l.lt)-1,
             (l.it>>l.lt)==0 ? 1 : -1};
    const B diam=B(2)*B(s.rin),diam2=diam*diam;
    std::vector<Site> sites;
    sites.reserve(l.k);
    for(unsigned i=0;i<l.k;++i) {
        const auto& p=poses[l.pid[i]];
        sites.push_back({B(p.x)+L*B(l.sx[i]),B(p.y)+L*B(l.sy[i]),&p,l.pid[i]});
        if(s.capsules.empty() && inball(sites.back(),box,diam2)) return true;
    }
    if(!s.capsules.empty()) return capsule_leaf::replay(s,l,box,sites);
    if(s.disk) return disk_union(l,side,poses,s.arcs[0].r);
    if(s.vertices.empty()) return arc_slab(s,sites,box,diam2,l.kind==2 || (l.kind==3 && l.sub==1),0);
    std::vector<const Frame*> selected;
    std::vector<Frame> refined;
    refined.reserve(l.k);
    for(const auto& p : sites) {
        if(prec==128) selected.push_back(&frames[p.pid]);
        else {
            refined.push_back(frame(s,p.pose->t,p.pose->chart));
            selected.push_back(&refined.back());
        }
    }
    return polygon_slab(local,selected,sites,box,0);
}
} // namespace leaf_proof

void coverage(const Shape& s,double L,const std::vector<Pose>& poses,
              const std::vector<Leaf>& leaves,unsigned threads) {
    using namespace leaf_proof;
    const Frame local=frame(s,0,1); // Local binary64 vertices and normals are exact at 128 bits.
    std::vector<Frame> frames;
    if(!s.vertices.empty()) {
        frames.reserve(poses.size());
        for(const auto& p : poses) frames.push_back(frame(s,p.t,p.chart));
    }
    std::atomic<size_t> cursor{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::string error;
    auto worker=[&] {
        size_t i=0;
        try {
            for(;;) {
                const size_t start=cursor.fetch_add(32);
                if(start>=leaves.size() || failed.load()) break;
                for(i=start;i<std::min(start+32,leaves.size());++i) {
                    const auto& l=leaves[i];
                    bool ok=false;
                    for(slong bits : {128,256,512}) {
                        prec=bits;
                        if(bits==256) ++leaf_retry256;
                        if(bits==512) ++leaf_retry512;
                        if(replay(s,l,L,poses,local,frames)) {ok=true;break;}
                    }
                    require(ok,"strict witness coverage unproved");
                }
            }
        } catch(const std::exception& e) {
            std::lock_guard guard(error_mutex);
            if(!failed.exchange(true)) error="leaf "+std::to_string(i)+": "+e.what();
        }
        arc_proof::cache.reset();
        flint_cleanup();
    };
    std::vector<std::thread> pool;
    try {
        for(size_t i=0;i<std::min<size_t>(threads,leaves.size());++i) pool.emplace_back(worker);
    } catch(...) {
        failed=true;
        for(auto& t : pool) t.join();
        throw;
    }
    for(auto& t : pool) t.join();
    require(!failed,error);
}

class Reader {
    Bytes rest;
public:
    explicit Reader(Bytes body) : rest(body) {}
    size_t remaining() const { return rest.size(); }
    Bytes take(size_t size) {
        require(size<=rest.size(),"truncated RSACERT2 record");
        Bytes record=rest.first(size);
        rest=rest.subspan(size);
        return record;
    }
};

Leaf read_leaf(Reader& reader,const Shape& s,uint32_t n) {
    const Bytes header=reader.take(16);
    Leaf l{};
    l.ix=u32at(header,0); l.iy=u32at(header,4); l.it=u32at(header,8);
    l.lx=header[12]; l.ly=header[13]; l.lt=header[14];
    uint8_t tag=header[15];
    require(tag<=3 || tag==0x83,"unknown leaf witness tag");
    l.kind=tag&0x7f;
    const bool multi=tag==1 || tag==0x83;
    if (multi) {
        Bytes p=reader.take(88);
        l.k=p[64]; l.sub=p[65];
        require(l.k>=1 && l.k<=4,"invalid witness owner count");
        require(tag==0x83 ? l.sub==2 : l.sub<=1,"invalid multi-owner witness subtype");
        bool positive_weight=false;
        for (uint8_t j=0;j<l.k;++j) {
            l.weight[j]=f64at(p,8*j);
            l.pid[j]=u32at(p,32+4*j);
            l.pa[j]=u16at(p,48+2*j); l.pb[j]=u16at(p,56+2*j);
            l.mode[j]=p[66+j]; l.cut[j]=p[70+j];
            l.sx[j]=std::bit_cast<int8_t>(p[74+j]); l.sy[j]=std::bit_cast<int8_t>(p[78+j]);
            require(std::isfinite(l.weight[j]) && l.weight[j]>=0,"invalid Farkas weight");
            positive_weight|=l.weight[j]>0;
            require(l.cut[j]<4,"invalid Farkas cut index");
        }
        require(positive_weight,"all active Farkas weights are zero");
    } else {
        Bytes p=reader.take(12);
        l.k=1; l.sub=p[6]; l.pid[0]=u32at(p,0);
        l.sx[0]=std::bit_cast<int8_t>(p[4]); l.sy[0]=std::bit_cast<int8_t>(p[5]);
        l.pa[0]=u16at(p,8); l.pb[0]=u16at(p,10);
        require(tag==3 ? l.sub<=1 : l.sub==0,"invalid single-owner witness subtype");
    }
    for (uint8_t j=0;j<l.k;++j) {
        require(l.pid[j]<n,"witness owner pid out of bounds");
        if (!s.capsules.empty()) {
            require(l.pa[j]<s.capsules.size() && l.pb[j]<s.capsules.size(),
                    "invalid capsule primitive reference");
            require(!multi || (l.mode[j]==0 && l.cut[j]==0),"invalid capsule material-ball cut");
            continue;
        }
        bool inscribed=l.pa[j]==UINT16_MAX && l.pb[j]==UINT16_MAX;
        bool poly=l.pa[j]==0 && l.pb[j]==0 && !s.vertices.empty();
        bool indexed_arc=l.pa[j]<s.arcs.size() && l.pb[j]<s.arcs.size();
        bool arc_pair=s.name=="ckk_hw140_r025" && indexed_arc;
        if (multi) {
            require((poly && l.mode[j]==1) ||
                    ((inscribed || arc_pair) && s.vertices.empty() && l.mode[j]==0) ||
                    (!s.disk && !s.arcs.empty() && (inscribed || indexed_arc) && l.mode[j]==2),
                    "invalid multi-owner primitive reference");
        } else require(inscribed || poly || arc_pair,"unknown owner primitive");
    }
    return l;
}

struct Options {
    std::string path,name;
    double side{};
    uint64_t seed{};
    unsigned threads{};
};
template<class T> T parse_number(const std::string& text) {
    T n{};
    auto end=text.data()+text.size();
    auto result=std::from_chars(text.data(),end,n);
    require(result.ec==std::errc{} && result.ptr==end,"invalid numeric argument: "+text);
    return n;
}
Options parse_options(int argc,char** argv) {
    require(argc==8 || argc==10,"usage: verify_cert_flint FILE --shape SPEC --L SIDE --seed UINT64 [--threads N]");
    Options o;
    o.path=argv[1];
    o.threads=std::min(16u,std::max(1u,std::thread::hardware_concurrency()));
    std::set<std::string> seen;
    for (int i=2;i<argc;i+=2) {
        const std::string opt=argv[i], value=argv[i+1];
        require(seen.insert(opt).second,"duplicate option: "+opt);
        if (opt=="--shape") o.name=value;
        else if (opt=="--L") o.side=parse_number<double>(value);
        else if (opt=="--seed") o.seed=parse_number<uint64_t>(value);
        else if (opt=="--threads") o.threads=parse_number<unsigned>(value);
        else throw std::runtime_error("unknown option: "+opt);
    }
    require(!o.name.empty() && seen.contains("--seed") && std::isfinite(o.side) && o.side>0 &&
            o.threads>0,"expected shape, positive finite L, uint64 seed and positive thread count");
    return o;
}

void verify(const Options& o) {
    auto start=std::chrono::steady_clock::now();
    std::ifstream file(o.path,std::ios::binary|std::ios::ate);
    require(bool(file),"cannot open certificate: "+o.path);
    const std::streamoff length=file.tellg();
    require(length>=96+26400+32,"truncated RSACERT2 header or shape");
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(bytes.data()),length)),"certificate read failed");
    Bytes raw(bytes), body=raw.first(raw.size()-32);
    const auto digest=sha256(body);
    require(std::equal(digest.begin(),digest.end(),raw.last(32).begin()),"SHA-256 footer mismatch");

    Reader reader(body);
    Bytes h=reader.take(96);
    require(std::memcmp(h.data(),"RSACERT2",8)==0,"invalid RSACERT2 magic");
    require(u32at(h,8)==1 && u32at(h,20)==26400,"unsupported certificate schema");
    require(f64at(h,24)==o.side && u64at(h,32)==o.seed,"certificate L or seed differs from requested task");
    Bytes geometry=reader.take(26400);
    Shape s=external_shape(o.name,geometry);
    if (!s.disk && !s.arcs.empty()) arc_bounds(s);
    require(u32at(h,12)==static_cast<unsigned>(s.charts),"n_charts differs from external symmetry");
    require(u32at(h,16)==static_cast<unsigned>(s.disk),"incorrect disk flag");
    const uint32_t n=u32at(h,40);
    const uint64_t count=u64at(h,48);
    require(n && n<=reader.remaining()/32,"invalid pose count");
    require(std::isfinite(f64at(h,88)) && f64at(h,88)==n*f64at(geometry,24)/(o.side*o.side),
            "incorrect nominal coverage metadata");
    std::vector<Pose> poses;
    poses.reserve(n);
    for (uint32_t i=0;i<n;++i) {
        Bytes data=reader.take(32);
        Pose p{f64at(data,0),f64at(data,8),f64at(data,16),std::bit_cast<int32_t>(u32at(data,24))};
        require(p.x>=0 && p.x<o.side && p.y>=0 && p.y<o.side && p.t>=-1 && p.t<=1 &&
                (p.chart==1 || p.chart==-1),"invalid placed pose at index "+std::to_string(i));
        poses.push_back(p);
    }
    require(count && count<=reader.remaining()/28,"invalid leaf count");
    std::vector<Leaf> leaves;
    leaves.reserve(count);
    std::array<uint64_t,4> kinds{};
    for (uint64_t i=0;i<count;++i) {
        leaves.push_back(read_leaf(reader,s,n));
        ++kinds[leaves.back().kind];
    }
    require(reader.remaining()==0,"trailing certificate data");
    for (unsigned i=0;i<4;++i) require(kinds[i]==u64at(h,56+8*i),"leaf kind histogram mismatch");
    partition(s,leaves);
    pairwise(s,o.side,poses);
    coverage(s,o.side,poses,leaves,o.threads);
    const auto file_sha=sha_hex(raw);
    auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout << "FLINT_ARB PASS shape=" << s.name << " L=" << std::setprecision(17) << o.side
              << " seed=" << o.seed << " N=" << n << " pairs=" << uint64_t(n)*(n-1)/2
              << " leaves=" << count << " sha256=" << file_sha << " wall_ms="
              << std::fixed << std::setprecision(3) << elapsed << '\n';
    std::cerr << "Arb retries (pairs/leaves) at 256 bits: " << pair_retry256 << '/' << leaf_retry256
              << ", at 512 bits: " << pair_retry512 << '/' << leaf_retry512 << '\n';
}

int main(int argc,char** argv) {
    try {
        verify(parse_options(argc,argv));
    } catch (const std::exception& err) {
        std::cerr << "FLINT_ARB REJECT: " << err.what() << '\n';
        arc_proof::cache.reset();
        flint_cleanup();
        return 1;
    }
    arc_proof::cache.reset();
    flint_cleanup();
    return 0;
}
