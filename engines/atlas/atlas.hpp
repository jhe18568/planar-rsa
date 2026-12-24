#pragma once

// C++20/OpenMP 3D voxel-elimination 2D RSA engine
// for Arbitrary Finite Unions of Convex Primitives (Disks, Capsules, Convex Spheropolygons).
//
// Represents any compact 2D shape S = U_{a=0}^{m-1} K_a (convex, smoothly nonconvex,
// concave-waisted, interlocking, holed / genus >= 1, or disconnected multi-component):
//   - Disk:          B_r(c)
//   - Capsule:       [p0, p1] (+) B_r
//   - Spheropolygon: conv(v_0, ..., v_{k-1}) (+) B_r  (r >= 0)
//
// Core Mathematical Foundations:
//   1. Analytic area and centroid: integrate exposed circular arcs and straight
//      segments with Green's theorem and verify normalization in floating point.
//   2. Strict collision predicates for compiled binary64 rotation templates:
//      S(p, theta) strictly overlaps S(q, phi) iff exists (a, b) with PD(K_a, K_b) > 0.
//   3. Conservative 3D voxel elimination with outward displacement bounds:
//      For voxel V = [x_c +- hx] x [y_c +- hy] x [theta_c +- ht], every point of the
//      convex core C_a of component K_a = C_a (+) B_{r_a} shifts from its center-pose
//      position by at most:
//          delta_core_a(V) = hypot(hx, hy) + 2 * R_core_a * sin(ht / 2),
//      where R_core_a = max_{u in C_a} ||u|| (strictly tighter than R_max_a = R_core_a + r_a!).
//      By Hahn-Banach / triangle inequality, if ANY placed particle B and component pair
//      (a, b) satisfy PD(K_a(x_c, y_c, theta_c), K_b(B)) > upper_bound(delta_core_a(V)), then
//      EVERY pose in V strictly overlaps B, so V is eliminated conservatively!
//   4. Distribution-Preserving Greedy-Optimal Single-Axis Equal-Volume Subdivision:
//      Splits whichever of {x, y, theta} gives maximum reduction in delta_sweep (2x fan-out)
//      Persistent sheets also use affine multi-owner certificates and private
//      depth-first proofs. Only certified whole global voxels leave the sampler.
//      An empty active set is reported as "voxel_eliminated_fp64".
//
// Hard Invariants:
//   - Independent per-task SplitMix64 streams and deterministic reductions.
//   - Strict endpoint labeling:
//       * "voxel_eliminated_fp64" iff voxel_finish && surviving_voxels == 0
//         (NEVER relabeled as FLINT exact rational "SATURATED" / "STRICT_SATURATED"!)
//       * "voxel_incomplete"      iff voxel_finish && surviving_voxels > 0
//       * "rejection_stall"       iff !voxel_finish
//   - Strict separation of gross_proposals_per_sec vs accepted_moves_per_sec.
//   - Exhaustive post-run exact pairwise overlap audit (overlap_pairs == 0).

#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <array>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 256;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
// Let S bound each local vertex radius. A candidate translation has length
// at most 2S. With u=2^-53, the two translated coordinate differences cost
// <= 8uS per axis. A two-product support dot costs <= 4uS for a unit axis;
// selecting extrema does not accumulate the vertex count. A clamped segment
// interpolation is a convex combination even when its parameter is inaccurate:
// the projection residual changes by O(uS) (interior projection |t| <= 1).
// The 256uS guard includes these errors, norm/normal construction and rotated
// vertex perturbations. The disk filter uses 256u*(16S²) for squared lengths.
// Divisions by poorly resolved GJK edges and uncertain signs use exact dyadics.
static constexpr double FP_GUARD = 128 * std::numeric_limits<double>::epsilon();
inline double roundoff(double scale) noexcept {
    return FP_GUARD * scale + 64 * std::numeric_limits<double>::denorm_min();
}
static constexpr int MAX_POLY_VERTS = 64;

inline int clamp_workers(int requested) noexcept {
    if (requested <= 0) return MAX_WORKERS_HARD_CAP;
    return std::min(MAX_WORKERS_HARD_CAP, std::max(1, requested));
}

// ============================================================================
// Minimal Self-Contained JSON Parser & Shortest-Roundtrip Writer
// ============================================================================

struct JsonValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_val = false;
    long long int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) { JsonValue v; v.kind = Kind::Bool; v.bool_val = b; return v; }
    static JsonValue make_int(long long x) { JsonValue v; v.kind = Kind::Int; v.int_val = x; return v; }
    static JsonValue make_double(double x) { JsonValue v; v.kind = Kind::Double; v.double_val = x; return v; }
    static JsonValue make_string(std::string s) { JsonValue v; v.kind = Kind::String; v.str_val = std::move(s); return v; }
    static JsonValue make_array(std::vector<JsonValue> a = {}) { JsonValue v; v.kind = Kind::Array; v.arr_val = std::move(a); return v; }
    static JsonValue make_object(std::map<std::string, JsonValue> o = {}) { JsonValue v; v.kind = Kind::Object; v.obj_val = std::move(o); return v; }

    bool as_bool() const {
        if (kind != Kind::Bool) throw std::runtime_error("JSON value is not a bool");
        return bool_val;
    }
    long long as_int64() const {
        if (kind == Kind::Int) return int_val;
        if (kind == Kind::Double) return static_cast<long long>(std::llround(double_val));
        throw std::runtime_error("JSON value is not an int");
    }
    double as_double() const {
        if (kind == Kind::Double) return double_val;
        if (kind == Kind::Int) return static_cast<double>(int_val);
        throw std::runtime_error("JSON value is not a number");
    }
    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("JSON value is not a string");
        return str_val;
    }
    const std::vector<JsonValue>& as_array() const {
        if (kind != Kind::Array) throw std::runtime_error("JSON value is not an array");
        return arr_val;
    }
    const JsonValue* find(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj_val.find(k);
        return (it == obj_val.end()) ? nullptr : &it->second;
    }
    const JsonValue& at(const std::string& k) const {
        const JsonValue* p = find(k);
        if (!p) throw std::runtime_error("missing JSON key: " + k);
        return *p;
    }
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }
    char peek() {
        skip_ws();
        if (pos >= s.size()) throw std::runtime_error("unexpected end of JSON");
        return s[pos];
    }
    char get() {
        char c = peek();
        ++pos;
        return c;
    }
    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("expected '\"'");
        std::string out;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= s.size()) throw std::runtime_error("unterminated escape");
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: throw std::runtime_error("unsupported JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string");
    }
    JsonValue parse_number() {
        skip_ws();
        size_t start = pos;
        if (s[pos] == '-') ++pos;
        bool is_float = false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos < s.size() && s[pos] == '.') {
            is_float = true;
            ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        }
        std::string tok = s.substr(start, pos - start);
        if (!is_float) {
            try { return JsonValue::make_int(std::stoll(tok)); }
            catch (...) { return JsonValue::make_double(std::stod(tok)); }
        }
        return JsonValue::make_double(std::stod(tok));
    }
    JsonValue parse_value() {
        char c = peek();
        if (c == '"') return JsonValue::make_string(parse_string());
        if (c == '{') {
            ++pos;
            std::map<std::string, JsonValue> obj;
            if (peek() == '}') { ++pos; return JsonValue::make_object(std::move(obj)); }
            while (true) {
                std::string k = parse_string();
                if (get() != ':') throw std::runtime_error("expected ':'");
                obj.emplace(std::move(k), parse_value());
                char nxt = get();
                if (nxt == '}') break;
                if (nxt != ',') throw std::runtime_error("expected ',' or '}'");
            }
            return JsonValue::make_object(std::move(obj));
        }
        if (c == '[') {
            ++pos;
            std::vector<JsonValue> arr;
            if (peek() == ']') { ++pos; return JsonValue::make_array(std::move(arr)); }
            while (true) {
                arr.push_back(parse_value());
                char nxt = get();
                if (nxt == ']') break;
                if (nxt != ',') throw std::runtime_error("expected ',' or ']'");
            }
            return JsonValue::make_array(std::move(arr));
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0) { pos += 4; return JsonValue::make_bool(true); }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; return JsonValue::make_bool(false); }
        if (c == 'n' && s.compare(pos, 4, "null") == 0) { pos += 4; return JsonValue::make_null(); }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("unexpected char in JSON: ") + c);
    }
};

inline void escape_json_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

inline void serialize_json(const JsonValue& v, std::string& out) {
    switch (v.kind) {
        case JsonValue::Kind::Null: out += "null"; break;
        case JsonValue::Kind::Bool: out += (v.bool_val ? "true" : "false"); break;
        case JsonValue::Kind::Int: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.int_val);
            out.append(buf, ptr);
            break;
        }
        case JsonValue::Kind::Double: {
            if (!std::isfinite(v.double_val)) {
                out += "null";
            } else {
                char buf[64];
                auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.double_val, std::chars_format::general, 17);
                out.append(buf, ptr);
            }
            break;
        }
        case JsonValue::Kind::String: escape_json_string(v.str_val, out); break;
        case JsonValue::Kind::Array: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                serialize_json(v.arr_val[i], out);
            }
            out.push_back(']');
            break;
        }
        case JsonValue::Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, val] : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                escape_json_string(k, out);
                out.push_back(':');
                serialize_json(val, out);
            }
            out.push_back('}');
            break;
        }
    }
}

inline JsonValue parse_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("cannot open JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    JsonParser p{content, 0};
    return p.parse_value();
}

inline void write_json_file(const std::string& path, const JsonValue& v) {
    std::string out;
    out.reserve(65536);
    serialize_json(v, out);
    out.push_back('\n');
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("cannot write JSON file: " + path);
    ofs.write(out.data(), static_cast<std::streamsize>(out.size()));
}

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

// ============================================================================
// 2D Geometry Helpers
// ============================================================================

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) noexcept { return std::hypot(a.x, a.y); }
inline Vec2 rot(Vec2 a, double ct, double st) noexcept { return {a.x * ct - a.y * st, a.x * st + a.y * ct}; }

// Sign of (b-a) x (c-a) for the actual binary64 vertices. Extended precision
// has enough exponent range for products of binary64 differences. Each
// product has at most three rounding errors; the filter also covers subtraction.
inline int orient2d(Vec2 a, Vec2 b, Vec2 c) {
    using boost::multiprecision::cpp_rational;
    const long double dx = (long double)b.x - a.x, dy = (long double)b.y - a.y;
    const long double ex = (long double)c.x - a.x, ey = (long double)c.y - a.y;
    const long double p = dx * ey, q = dy * ex, det = p - q;
    if (p == 0 && q == 0) return 0;
    if (std::abs(det) > 8 * std::numeric_limits<long double>::epsilon() * (std::abs(p) + std::abs(q)))
        return det > 0 ? 1 : -1;
    cpp_rational exact = (cpp_rational(b.x) - a.x) * (cpp_rational(c.y) - a.y)
                       - (cpp_rational(b.y) - a.y) * (cpp_rational(c.x) - a.x);
    return exact.sign();
}

inline double wrap_angle_0_2pi(double a) noexcept {
    a = std::fmod(a, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    return a;
}

inline double dist2_point_segment(Vec2 p, Vec2 a, Vec2 b) noexcept {
    Vec2 e = b - a;
    Vec2 w = p - a;
    double ee = norm2(e);
    if (ee == 0.0) return norm2(w);
    double t = dot(w, e) / ee;
    if (t <= 0.0) return norm2(w);
    if (t >= 1.0) return norm2(p - b);
    Vec2 d = w - t * e;
    return norm2(d);
}

inline double dist2_point_segment_pre(Vec2 p, Vec2 a, Vec2 e, double inv_ee) noexcept {
    Vec2 w = p - a;
    double t = dot(w, e) * inv_ee;
    if (t <= 0.0) return norm2(w);
    if (t >= 1.0) {
        Vec2 d = w - e;
        return norm2(d);
    }
    Vec2 d = w - t * e;
    return norm2(d);
}

// Strict interior crossing test (collinear / touching endpoints have dist2 == 0 via point-segment!)
inline bool segments_strictly_cross_2d(Vec2 a0, Vec2 da, Vec2 b0, Vec2 db) noexcept {
    double c1 = cross(da, b0 - a0);
    double c2 = cross(da, (b0 + db) - a0);
    if (!((c1 > 0.0 && c2 < 0.0) || (c1 < 0.0 && c2 > 0.0))) return false;
    double c3 = cross(db, a0 - b0);
    double c4 = cross(db, (a0 + da) - b0);
    return ((c3 > 0.0 && c4 < 0.0) || (c3 < 0.0 && c4 > 0.0));
}

inline double dist2_segment_segment(Vec2 a0, Vec2 a1, Vec2 b0, Vec2 b1) noexcept {
    Vec2 da = a1 - a0;
    Vec2 db = b1 - b0;
    if (std::max(a0.x, a1.x) >= std::min(b0.x, b1.x) &&
        std::max(b0.x, b1.x) >= std::min(a0.x, a1.x) &&
        std::max(a0.y, a1.y) >= std::min(b0.y, b1.y) &&
        std::max(b0.y, b1.y) >= std::min(a0.y, a1.y)) {
        if (segments_strictly_cross_2d(a0, da, b0, db)) return 0.0;
    }
    double d0 = dist2_point_segment(a0, b0, b1);
    double d1 = dist2_point_segment(a1, b0, b1);
    double d2 = dist2_point_segment(b0, a0, a1);
    double d3 = dist2_point_segment(b1, a0, a1);
    return std::min(std::min(d0, d1), std::min(d2, d3));
}

// ============================================================================
// Primitives & Union Shape Definition
// ============================================================================

enum class PrimKind : uint8_t {
    Disk = 0,
    Capsule = 1,
    Poly = 2,
};

struct Primitive {
    PrimKind kind = PrimKind::Disk;
    double r = 0.0;          // rounding radius (>0 for Disk/Capsule, >=0 for Poly)
    int nv = 0;              // 1 for Disk, 2 for Capsule, 3..MAX_POLY_VERTS for Poly
    std::array<Vec2, MAX_POLY_VERTS> v{};
    std::array<Vec2, MAX_POLY_VERTS> n{}; // outward unit edge normals (for Poly, and +-normal for Capsule)
    Vec2 bc{};               // component bounding circle center
    double br = 0.0;         // component bounding circle radius
    double r_in_bc = 0.0;    // conservative inscribed radius around bc (strictly <= true)
    double r_core = 0.0;     // max_{u in core} ||u|| (exact rotational lever arm!)
    double r_outer = 0.0;    // r_core + r

    void bound_radii() noexcept {
        // bc may itself be a rounded centroid. Reserve the absolute coordinate
        // scale as well as the local radius, also covering independent rotations.
        const double guard = roundoff(r_core + r);
        br += guard;
        r_in_bc = std::max(0.0, r_in_bc - guard);
        if (r_core != 0.0) r_core += roundoff(r_core);
        r_outer = r_core + r + guard;
    }

    void finalize() {
        if (kind == PrimKind::Disk) {
            nv = 1;
            if (r <= 0.0) throw std::runtime_error("Disk radius must be > 0");
            bc = v[0];
            br = r;
            r_in_bc = r;
            r_core = norm(v[0]);
        } else if (kind == PrimKind::Capsule) {
            nv = 2;
            if (r <= 0.0) throw std::runtime_error("Capsule radius must be > 0");
            Vec2 e = v[1] - v[0];
            double len = norm(e);
            if (len == 0.0) {
                kind = PrimKind::Disk;
                nv = 1;
                bc = v[0];
                br = r;
                r_in_bc = r;
                r_core = norm(v[0]);
                bound_radii();
                return;
            }
            // Outward normal to right of v0->v1, and opposite
            n[0] = {e.y / len, -e.x / len};
            n[1] = {-e.y / len, e.x / len};
            bc = 0.5 * (v[0] + v[1]);
            br = 0.5 * len + r;
            r_in_bc = r;
            r_core = std::max(norm(v[0]), norm(v[1]));
        } else {
            if (nv < 3 || nv > MAX_POLY_VERTS) throw std::runtime_error("Poly vertex count out of [3,64]");
            if (r < 0.0) throw std::runtime_error("Poly radius must be >= 0");
            // Every directed edge must support the whole polygon on the same
            // side. Together with distinct vertices and monotone collinear
            // chains this is a simple, once-traversed convex boundary (local
            // turn signs alone would admit a pentagram).
            int winding = 0;
            for (int i = 0; i < nv; ++i) {
                Vec2 a = v[i], b = v[(i + 1) % nv], c = v[(i + 2) % nv];
                for (int k = 0; k < nv; ++k) {
                    if (k != i && v[k].x == a.x && v[k].y == a.y)
                        throw std::runtime_error("Repeated vertex in Poly boundary");
                    if (k == i || k == (i + 1) % nv) continue;
                    int side = orient2d(a, b, v[k]);
                    if (side == 0) continue;
                    if (winding && winding != side)
                        throw std::runtime_error("Poly boundary must be simple and convex");
                    winding = side;
                }
                if (orient2d(a, b, c) == 0 &&
                    (b.x < std::min(a.x,c.x) || b.x > std::max(a.x,c.x) ||
                     b.y < std::min(a.y,c.y) || b.y > std::max(a.y,c.y)))
                    throw std::runtime_error("Backtracking edge in Poly boundary");
            }
            if (!winding) throw std::runtime_error("Degenerate zero-area Poly core");
            if (winding < 0) std::reverse(v.begin(), v.begin() + nv);
            Vec2 c{0.0, 0.0};
            r_core = 0.0;
            for (int i = 0; i < nv; ++i) {
                int j = (i + 1) % nv;
                Vec2 e = v[j] - v[i];
                double el = norm(e);
                n[i] = {e.y / el, -e.x / el};
                c = c + v[i];
                r_core = std::max(r_core, norm(v[i]));
            }
            bc = (1.0 / static_cast<double>(nv)) * c;
            double max_bc = 0.0;
            double min_in = 1e300;
            for (int i = 0; i < nv; ++i) {
                max_bc = std::max(max_bc, norm(v[i] - bc));
                double dist_edge = dot(v[i] - bc, n[i]);
                if (dist_edge < min_in) min_in = dist_edge;
            }
            br = max_bc + r;
            r_in_bc = min_in + r;
        }
        bound_radii();
    }
};

// Exact signed distance from point p to primitive K (< 0 strictly inside, > 0 outside)
inline double signed_dist_point_prim(Vec2 p, const Primitive& k) noexcept {
    if (k.kind == PrimKind::Disk) {
        return norm(p - k.v[0]) - k.r;
    } else if (k.kind == PrimKind::Capsule) {
        return std::sqrt(dist2_point_segment(p, k.v[0], k.v[1])) - k.r;
    } else {
        double max_s = -1e300;
        for (int i = 0; i < k.nv; ++i) {
            double s = dot(p - k.v[i], k.n[i]);
            if (s > max_s) max_s = s;
        }
        bool inside=max_s<=0.0;
        if (std::abs(max_s)<=roundoff(k.r_outer+norm(p))) {
            inside=true;
            for (int i=0;i<k.nv;++i)
                if (orient2d(k.v[i],k.v[(i+1)%k.nv],p)<0) { inside=false; break; }
        }
        if (inside) return max_s-k.r;
        double best_d2 = 1e300;
        for (int i = 0; i < k.nv; ++i) {
            int j = (i + 1) % k.nv;
            double d2 = dist2_point_segment(p, k.v[i], k.v[j]);
            if (d2 < best_d2) best_d2 = d2;
        }
        return std::sqrt(best_d2) - k.r;
    }
}

// ============================================================================
// Exact Analytical Boundary Arrangement & Green's Theorem Integration
// ============================================================================

struct BoundaryElem {
    bool is_arc = false;
    int owner = -1;
    // If segment: p0 -> p1, outward normal = nrm
    Vec2 p0{};
    Vec2 p1{};
    Vec2 nrm{};
    Vec2 core0{}, core1{}; // unrounded line endpoints, for constructed tangencies
    // If arc: center c, radius rad, CCW [a0, a1] with a1 > a0
    Vec2 c{};
    double rad = 0.0;
    double a0 = 0.0;
    double a1 = 0.0;
};

inline void emit_prim_boundary(const Primitive& k, int owner, std::vector<BoundaryElem>& out) {
    if (k.kind == PrimKind::Disk) {
        BoundaryElem e;
        e.is_arc = true;
        e.owner = owner;
        e.c = k.v[0];
        e.rad = k.r;
        e.a0 = 0.0;
        e.a1 = TWO_PI;
        out.push_back(e);
    } else if (k.kind == PrimKind::Capsule) {
        Vec2 d = k.v[1] - k.v[0];
        double alpha = std::atan2(d.y, d.x);
        double a_right = alpha - HALF_PI;
        double a_left = alpha + HALF_PI;
        Vec2 nr = k.n[0], nl = k.n[1];
        // Right straight edge
        {
            BoundaryElem e;
            e.is_arc = false;
            e.owner = owner;
            e.core0 = k.v[0]; e.core1 = k.v[1]; e.rad = k.r;
            e.p0 = k.v[0] + k.r * nr;
            e.p1 = k.v[1] + k.r * nr;
            e.nrm = nr;
            out.push_back(e);
        }
        // Cap at v1: [a_right, a_left]
        {
            BoundaryElem e;
            e.is_arc = true;
            e.owner = owner;
            e.c = k.v[1];
            e.rad = k.r;
            e.a0 = a_right;
            e.a1 = a_left;
            out.push_back(e);
        }
        // Left straight edge
        {
            BoundaryElem e;
            e.is_arc = false;
            e.owner = owner;
            e.core0 = k.v[1]; e.core1 = k.v[0]; e.rad = k.r;
            e.p0 = k.v[1] + k.r * nl;
            e.p1 = k.v[0] + k.r * nl;
            e.nrm = nl;
            out.push_back(e);
        }
        // Cap at v0: [a_left, a_right + TWO_PI]
        {
            BoundaryElem e;
            e.is_arc = true;
            e.owner = owner;
            e.c = k.v[0];
            e.rad = k.r;
            e.a0 = a_left;
            e.a1 = a_right + TWO_PI;
            out.push_back(e);
        }
    } else {
        for (int i = 0; i < k.nv; ++i) {
            int j = (i + 1) % k.nv;
            Vec2 ni = k.n[i];
            {
                BoundaryElem e;
                e.is_arc = false;
                e.owner = owner;
                e.core0 = k.v[i]; e.core1 = k.v[j]; e.rad = k.r;
                e.p0 = k.v[i] + k.r * ni;
                e.p1 = k.v[j] + k.r * ni;
                e.nrm = ni;
                out.push_back(e);
            }
            if (k.r > 0.0) {
                Vec2 nj = k.n[j];
                double a0 = std::atan2(ni.y, ni.x);
                double a1 = std::atan2(nj.y, nj.x);
                if (a1 < a0) a1 += TWO_PI;
                if (a1 > a0 && orient2d(k.v[i], k.v[j], k.v[(j+1)%k.nv]) > 0) {
                    BoundaryElem e;
                    e.is_arc = true;
                    e.owner = owner;
                    e.c = k.v[j];
                    e.rad = k.r;
                    e.a0 = a0;
                    e.a1 = a1;
                    out.push_back(e);
                }
            }
        }
    }
}

inline void add_angle_in_range(double ang, double a0, double a1, std::vector<double>& breaks) {
    // Shift ang by multiples of 2*pi to find any copy inside (a0, a1)
    double k_shift = std::floor((a0 - ang) / TWO_PI);
    for (int m = 0; m <= 2; ++m) {
        double a = ang + (k_shift + m) * TWO_PI;
        if (a > a0 && a < a1) {
            breaks.push_back(a);
        }
    }
}

// Both sides of a line/circle intersection use the same roots. Computing
// r² |d|² - cross(f,d)² in binary128 avoids spurious ~sqrt(epsilon) pieces
// at rounded tangent joins. The parameter is rounded only after division.
template <class Visit>
inline void line_circle_roots(const BoundaryElem& line, const BoundaryElem& arc, Visit visit) {
    if (line.rad == arc.rad) {
        if (line.core0.x == arc.c.x && line.core0.y == arc.c.y) { visit(0); return; }
        if (line.core1.x == arc.c.x && line.core1.y == arc.c.y) { visit(1); return; }
    }
    const __float128 dx = (__float128)line.p1.x - line.p0.x, dy = (__float128)line.p1.y - line.p0.y;
    const __float128 fx = (__float128)line.p0.x - arc.c.x, fy = (__float128)line.p0.y - arc.c.y;
    const __float128 dd = dx*dx + dy*dy, cr = fx*dy - fy*dx;
    const __float128 discr = (__float128)arc.rad * arc.rad * dd - cr*cr;
    if (dd == 0 || discr < 0) return;
    const __float128 root = std::sqrt((long double)discr), mid = -(fx*dx + fy*dy);
    for (__float128 t : {(mid-root)/dd, (mid+root)/dd}) {
        if (t >= 0 && t <= 1) visit(t);
    }
}

inline void intersect_seg_with_elem(const BoundaryElem& seg, const BoundaryElem& other, std::vector<double>& ts) {
    if (other.is_arc) {
        line_circle_roots(seg, other, [&](__float128 t) { ts.push_back((double)t); });
        return;
    }
    const long double dx = (long double)seg.p1.x - seg.p0.x, dy = (long double)seg.p1.y - seg.p0.y;
    const long double ex = (long double)other.p1.x - other.p0.x, ey = (long double)other.p1.y - other.p0.y;
    const long double fx = (long double)other.p0.x - seg.p0.x, fy = (long double)other.p0.y - seg.p0.y;
    const long double denom = dx*ey - dy*ex;
    auto add = [&](long double t) { if (t > 0 && t < 1) ts.push_back((double)t); };
    if (denom != 0) {
        long double u = (fx*dy-fy*dx)/denom;
        if (u >= 0 && u <= 1) add((fx*ey-fy*ex)/denom);
    } else if (dx != 0 || dy != 0) {
        if (std::abs(dx) >= std::abs(dy)) { add(fx/dx); add((fx+ex)/dx); }
        else { add(fy/dy); add((fy+ey)/dy); }
    }
}

inline void intersect_arc_with_elem(const BoundaryElem& arc, const BoundaryElem& other, std::vector<double>& angs) {
    if (!other.is_arc) {
        line_circle_roots(other, arc, [&](__float128 t) {
            const __float128 dx = (__float128)other.p1.x - other.p0.x, dy = (__float128)other.p1.y - other.p0.y;
            long double x = ((__float128)other.p0.x - arc.c.x) + t*dx;
            long double y = ((__float128)other.p0.y - arc.c.y) + t*dy;
            add_angle_in_range((double)std::atan2(y,x), arc.a0, arc.a1, angs);
        });
    } else {
        const __float128 dx = (__float128)other.c.x - arc.c.x, dy = (__float128)other.c.y - arc.c.y;
        const __float128 dd = dx*dx + dy*dy;
        if (dd == 0) {
            if (other.rad == arc.rad) {
                add_angle_in_range(other.a0, arc.a0, arc.a1, angs);
                add_angle_in_range(other.a1, arc.a0, arc.a1, angs);
            }
            return;
        }
        const __float128 sum = (__float128)arc.rad + other.rad, diff = (__float128)arc.rad - other.rad;
        const __float128 u = sum*sum - dd, v = dd - diff*diff;
        if (u < 0 || v < 0) return;
        const long double base = std::atan2((long double)dy, (long double)dx);
        const long double angle = std::atan2(std::sqrt((long double)(u*v)), (long double)(dd + sum*diff));
        add_angle_in_range((double)(base - angle), arc.a0, arc.a1, angs);
        add_angle_in_range((double)(base + angle), arc.a0, arc.a1, angs);
    }
}

inline bool boundary_midpoint_inside(const BoundaryElem& el, double t, const Primitive& body) {
    __float128 x, y;
    if (el.is_arc) {
        // Renormalization removes the radial error of the binary64 trig pair.
        __float128 c = std::cos(t), s = std::sin(t);
        __float128 r = el.rad * (1 - (c*c + s*s - 1)/2);
        x = el.c.x + r*c; y = el.c.y + r*s;
    } else {
        x = el.p0.x + (__float128)t * ((__float128)el.p1.x - el.p0.x);
        y = el.p0.y + (__float128)t * ((__float128)el.p1.y - el.p0.y);
    }
    const __float128 rr = (__float128)body.r * body.r;
    if (body.kind == PrimKind::Disk) {
        __float128 dx = x-body.v[0].x, dy = y-body.v[0].y;
        return dx*dx + dy*dy < rr;
    }
    bool in_core = body.kind == PrimKind::Poly;
    for (int i = 0; i < body.nv; ++i) {
        const Vec2 a = body.v[i], b = body.v[(i+1)%body.nv];
        __float128 wx = x-a.x, wy = y-a.y, dx = (__float128)b.x - a.x, dy = (__float128)b.y - a.y;
        __float128 cr = dx*wy - dy*wx, proj = dx*wx + dy*wy, dd = dx*dx + dy*dy;
        if (cr <= 0) in_core = false;
        bool shared = el.is_arc && el.rad == body.r && el.c.x == a.x && el.c.y == a.y;
        if ((!shared && wx*wx + wy*wy < rr) || (proj > 0 && proj < dd && cr*cr < dd*rr)) return true;
    }
    return in_core;
}

struct UnionMoments {
    double area = 0.0;
    double perimeter = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int exposed_pieces = 0;
};

inline UnionMoments compute_exact_union_moments(const std::vector<Primitive>& prims) {
    if (prims.size() == 1 && prims[0].kind != PrimKind::Poly) {
        const auto& p = prims[0];
        Vec2 a = p.v[0], b = p.v[p.nv - 1];
        double len = norm(b - a);
        double area = p.r * (PI * p.r + 2 * len);
        if (!(area > 0.0) || !std::isfinite(area))
            throw std::runtime_error("Primitive area outside binary64 range");
        return {area, TWO_PI * p.r + 2 * len,
                std::midpoint(a.x, b.x), std::midpoint(a.y, b.y), p.nv == 1 ? 1 : 4};
    }
    std::vector<BoundaryElem> elems;
    elems.reserve(prims.size() * 8);
    std::vector<size_t> start;
    for (int i = 0; i < static_cast<int>(prims.size()); ++i) {
        start.push_back(elems.size());
        emit_prim_boundary(prims[i], i, elems);
    }
    start.push_back(elems.size());

    long double area = 0.0L, perim = 0.0L, mx = 0.0L, my = 0.0L;
    int pieces = 0;

    std::vector<double> breaks;
    breaks.reserve(64);

    auto is_covered = [&](Vec2 p, const BoundaryElem& el, double param) -> bool {
        for (int b = 0; b < static_cast<int>(prims.size()); ++b) {
            if (b == el.owner) continue;
            double sd = signed_dist_point_prim(p, prims[b]);
            const double band = 64 * std::numeric_limits<double>::epsilon() *
                (std::abs(p.x) + std::abs(p.y) + prims[b].r_core + prims[b].r);
            if (sd < -band) return true;
            if (sd > band) continue;
            // Entire open pieces on the same carrier are coincident. Opposite
            // segment normals put material on both sides (an interior seam).
            // Equal outward normals contribute exactly once, by owner index.
            bool same = false;
            for (size_t j = start[b]; j < start[b + 1]; ++j) {
                const auto& q = elems[j];
                if (el.is_arc != q.is_arc) continue;
                if (el.is_arc) {
                    same = el.c.x == q.c.x && el.c.y == q.c.y && el.rad == q.rad &&
                           wrap_angle_0_2pi(param - q.a0) <= q.a1 - q.a0;
                } else if (p.x >= std::min(q.p0.x, q.p1.x) && p.x <= std::max(q.p0.x, q.p1.x) &&
                           p.y >= std::min(q.p0.y, q.p1.y) && p.y <= std::max(q.p0.y, q.p1.y) &&
                           orient2d(el.p0, el.p1, q.p0) == 0 && orient2d(el.p0, el.p1, q.p1) == 0) {
                    if (dot(el.nrm, q.nrm) < 0) return true;
                    same = true;
                }
                if (same) break;
            }
            if (same ? b < el.owner : boundary_midpoint_inside(el, param, prims[b])) return true;
        }
        return false;
    };

    for (size_t i = 0; i < elems.size(); ++i) {
        const auto& el = elems[i];
        breaks.clear();
        if (!el.is_arc) {
            breaks.push_back(0.0);
            breaks.push_back(1.0);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                intersect_seg_with_elem(el, elems[j], breaks);
            }
            std::sort(breaks.begin(), breaks.end());
            for (size_t k = 0; k + 1 < breaks.size(); ++k) {
                double t0 = breaks[k];
                double t1 = breaks[k + 1];
                if (t1 <= t0) continue;
                double tm = 0.5 * (t0 + t1);
                Vec2 pm = el.p0 + tm * (el.p1 - el.p0);
                if (is_covered(pm, el, tm)) continue;
                Vec2 q0 = el.p0 + t0 * (el.p1 - el.p0);
                Vec2 q1 = el.p0 + t1 * (el.p1 - el.p0);
                double cr = cross(q0, q1);
                area += 0.5 * cr;
                perim += norm(q1 - q0);
                // Same first-moment forms used on the arcs: x² dy/2 and -y² dx/2.
                mx += (q1.y - q0.y) * (q0.x*q0.x + q0.x*q1.x + q1.x*q1.x) / 6.0;
                my -= (q1.x - q0.x) * (q0.y*q0.y + q0.y*q1.y + q1.y*q1.y) / 6.0;
                ++pieces;
            }
        } else {
            breaks.push_back(el.a0);
            breaks.push_back(el.a1);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                intersect_arc_with_elem(el, elems[j], breaks);
            }
            std::sort(breaks.begin(), breaks.end());
            const double cx = el.c.x;
            const double cy = el.c.y;
            const double R = el.rad;
            for (size_t k = 0; k + 1 < breaks.size(); ++k) {
                double a0 = breaks[k];
                double a1 = breaks[k + 1];
                if (a1 <= a0) continue;
                double am = 0.5 * (a0 + a1);
                Vec2 n_out{std::cos(am), std::sin(am)};
                Vec2 pm = el.c + R * n_out;
                if (is_covered(pm, el, am)) continue;

                double s0 = std::sin(a0), c0 = std::cos(a0);
                double s1 = std::sin(a1), c1 = std::cos(a1);
                double da = a1 - a0;
                // Exact Green's theorem integrals over CCW circular arc [a0, a1]
                area += 0.5 * (R * R * da + R * cx * (s1 - s0) - R * cy * (c1 - c0));
                perim += R * da;

                // M_x = (1/2) int_{a0}^{a1} (cx + R cos a)^2 R cos a da
                auto Fx = [&](double a, double sa, double ca) -> double {
                    return cx * cx * sa
                         + 2.0 * cx * R * (0.5 * a + 0.5 * sa * ca)
                         + R * R * (sa - (1.0 / 3.0) * sa * sa * sa);
                };
                // M_y = (1/2) int_{a0}^{a1} (cy + R sin a)^2 R sin a da
                auto Fy = [&](double a, double sa, double ca) -> double {
                    return -cy * cy * ca
                         + 2.0 * cy * R * (0.5 * a - 0.5 * sa * ca)
                         + R * R * (-ca + (1.0 / 3.0) * ca * ca * ca);
                };
                mx += 0.5 * R * (Fx(a1, s1, c1) - Fx(a0, s0, c0));
                my += 0.5 * R * (Fy(a1, s1, c1) - Fy(a0, s0, c0));
                ++pieces;
            }
        }
    }

    if (!(area > 0.0) || !std::isfinite(area)) {
        throw std::runtime_error("Computed non-positive union area: " + std::to_string(area));
    }
    UnionMoments res;
    res.area = area;
    res.perimeter = perim;
    res.cx = mx / area;
    res.cy = my / area;
    res.exposed_pieces = pieces;
    return res;
}

// ============================================================================
// Compiled UnionShape
// ============================================================================

// Prove a permutation of the primitive multiset under rotation about center.
// Half and quarter turns on centered binary coordinates use only signs and
// coordinate permutations. A tolerance is used solely to recognize nominal
// input symmetries that must be sampled over the full circle.
inline bool rotation_matches(const std::vector<Primitive>& prims, Vec2 center,
                             double ct, double st, double tolerance = 0.0) {
    std::vector<bool> used(prims.size(), false);
    for (const auto& p : prims) {
        bool matched = false;
        for (size_t j = 0; j < prims.size() && !matched; ++j) {
            const auto& q = prims[j];
            if (used[j] || p.kind != q.kind || p.r != q.r || p.nv != q.nv) continue;
            for (int shift = 0; shift < p.nv && !matched; ++shift) {
                int k = 0;
                for (; k < p.nv; ++k) {
                    Vec2 u = rot(p.v[k] - center, ct, st);
                    Vec2 w = q.v[(k + shift) % q.nv] - center;
                    if (std::abs(u.x - w.x) > tolerance || std::abs(u.y - w.y) > tolerance) break;
                    if (tolerance == 0 && (center.x != 0 || center.y != 0)) {
                        // For the translated half-turn, rounded offsets can agree
                        // when the original points are not exactly antipodal.
                        using boost::multiprecision::cpp_rational;
                        const Vec2 v = p.v[k], partner = q.v[(k + shift) % q.nv];
                        if (cpp_rational(v.x) + partner.x != 2 * cpp_rational(center.x) ||
                            cpp_rational(v.y) + partner.y != 2 * cpp_rational(center.y)) break;
                    }
                }
                matched = (k == p.nv);
            }
            if (matched) used[j] = true;
        }
        if (!matched) return false;
    }
    return true;
}

struct PrimCluster {
    Vec2 c{};
    double R = 0.0;
    uint16_t start = 0;
    uint16_t count = 0;
};

struct UnionShape {
    std::string id;
    std::vector<Primitive> prims;
    bool all_disks = false;
    bool all_capsules = false;
    bool is_centered_disk = false;
    bool use_clusters = false;
    double area = 1.0;
    double perimeter = 0.0;
    double r_max = 0.0;
    double geom_guard = 0.0;
    double squared_guard = 0.0;
    bool extreme_scale = false;
    double r_core_max = 0.0;
    double r_in = 0.0;
    double theta_period = TWO_PI;
    double requested_theta_period = TWO_PI;
    int exposed_pieces = 0;

    // Spatial cluster hierarchy (for m >= 6 primitives) + cache-contiguous ordering
    std::vector<uint16_t> cluster_order; // maps ordered slot k -> prims index
    std::vector<PrimCluster> clusters;

    // Flat disk-only cache (in cluster_order) for ultra-fast pure-disk inner loops
    std::vector<double> d_cx;
    std::vector<double> d_cy;
    std::vector<double> d_r;
    std::vector<double> d_rcore;

    // Flat capsule/disk-only cache (in cluster_order) when shape has NO Poly primitives
    // (covers pure capsules AND mixed capsule+disk shapes like L5b ring+satellite!)
    std::vector<uint8_t> c_is_disk;
    std::vector<Vec2> c_v0;
    std::vector<Vec2> c_v1;
    std::vector<Vec2> c_bc;
    std::vector<double> c_r;
    std::vector<double> c_br;

    // General packed counts (in cluster_order)
    size_t total_verts = 0;
    size_t total_norms = 0;

    void compile(bool normalize_area = true, double pre_rotate_rad = 0.0, double req_theta_period = TWO_PI) {
        if (prims.empty()) throw std::runtime_error("UnionShape has zero primitives: " + id);
        for (auto& p : prims) p.finalize();

        // Compute exact union area & centroid
        UnionMoments m0 = compute_exact_union_moments(prims);
        // For a centrally symmetric core multiset the bounding-box center is
        // also the exact union centroid. Using it preserves antipodal coordinates
        // through normalization instead of injecting integration roundoff.
        Vec2 lo = prims[0].v[0], hi = lo;
        size_t n_core_points = 0;
        for (const auto& p : prims) {
            n_core_points += p.nv;
            for (int k = 0; k < p.nv; ++k) {
                lo.x = std::min(lo.x, p.v[k].x); hi.x = std::max(hi.x, p.v[k].x);
                lo.y = std::min(lo.y, p.v[k].y); hi.y = std::max(hi.y, p.v[k].y);
            }
        }
        const Vec2 center{std::midpoint(lo.x, hi.x), std::midpoint(lo.y, hi.y)};
        if (rotation_matches(prims, center, -1.0, 0.0)) {
            m0.cx = center.x;
            m0.cy = center.y;
        }
        double scale = normalize_area ? (1.0 / std::sqrt(m0.area)) : 1.0;
        double cr = std::cos(pre_rotate_rad);
        double sr = std::sin(pre_rotate_rad);

        for (auto& p : prims) {
            for (int i = 0; i < p.nv; ++i) {
                Vec2 shifted{ (p.v[i].x - m0.cx) * scale, (p.v[i].y - m0.cy) * scale };
                p.v[i] = rot(shifted, cr, sr);
            }
            p.r *= scale;
            p.finalize();
        }

        // Recompute exact moments on normalized shape to verify |A - 1.0| < 1e-12
        UnionMoments m1 = compute_exact_union_moments(prims);
        area = m1.area;
        perimeter = m1.perimeter;
        exposed_pieces = m1.exposed_pieces;
        if (normalize_area && std::abs(area - 1.0) > 1e-12) {
            throw std::runtime_error("Unit-area normalization failed for " + id + ": area=" + std::to_string(area));
        }

        all_disks = true;
        all_capsules = true; // true iff NO Poly primitives (all Disk or Capsule, and not all_disks)
        r_max = 0.0;
        r_core_max = 0.0;
        r_in = 0.0;
        for (const auto& p : prims) {
            if (p.kind != PrimKind::Disk) all_disks = false;
            if (p.kind == PrimKind::Poly) all_capsules = false;
            r_max = std::max(r_max, p.r_outer);
            r_core_max = std::max(r_core_max, p.r_core);
            // Conservative inscribed radius around origin from any single primitive covering (0,0)
            double sd0 = signed_dist_point_prim({0.0, 0.0}, p);
            if (-sd0 > r_in) r_in = -sd0;
        }
        // Squared distances and the GJK dual bound use powers through four.
        // Outside this normal-exponent envelope use unscaled exact predicates.
        extreme_scale = r_max < 0x1p-200 || r_max > 0x1p200;
        for (const auto& p : prims) {
            if (p.r>0 && p.r<0x1p-200) extreme_scale=true;
            for (int j=1;j<=p.nv && p.nv>1;++j) {
                if (norm(p.v[j%p.nv]-p.v[j-1])<0x1p-200) extreme_scale=true;
            }
        }
        geom_guard = roundoff(r_max);
        squared_guard = roundoff(16 * r_max * r_max);
        r_in = std::max(0.0, r_in - geom_guard);
        if (all_disks) all_capsules = false;
        is_centered_disk = (prims.size() == 1 && all_disks && prims[0].v[0].x == 0.0 && prims[0].v[0].y == 0.0);

        requested_theta_period = req_theta_period;
        theta_period = TWO_PI;
        if (req_theta_period != TWO_PI) {
            double order = std::round(TWO_PI / req_theta_period);
            bool circular = std::all_of(prims.begin(), prims.end(), [](const Primitive& p) {
                return p.kind == PrimKind::Disk && p.v[0].x == 0.0 && p.v[0].y == 0.0;
            });
            if (!(req_theta_period > 0.0 && std::isfinite(order) && order >= 2.0 &&
                  order <= 0x1p53 && req_theta_period == TWO_PI / order &&
                  (circular || order <= n_core_points)))
                throw std::runtime_error("Invalid finite-order theta_period for " + id);
            const double ct = order == 2 ? -1 : order == 4 ? 0 : std::cos(req_theta_period);
            const double st = order == 2 ? 0 : order == 4 ? 1 : std::sin(req_theta_period);
            // A nonzero dyadic vector and its dyadic image determine rational
            // sine and cosine. Among finite rotations these can both be rational
            // only for orders 1, 2 and 4. Trig-generated regular n-gons may
            // approximate higher orders; reducing their domain would be unsound.
            if (circular || ((order == 2 || order == 4) && rotation_matches(prims, {}, ct, st))) {
                theta_period = req_theta_period;
            } else if (!rotation_matches(prims, {}, ct, st, 1e-9 * r_max)) {
                throw std::runtime_error("Shape " + id + " lacks requested theta_period symmetry");
            }
        }

        // Build 2-level spatial cluster hierarchy for multi-primitive shapes (m >= 8)
        const size_t m = prims.size();
        cluster_order.clear();
        clusters.clear();
        use_clusters = (m >= 8);
        if (!use_clusters) {
            cluster_order.resize(m);
            for (size_t i = 0; i < m; ++i) cluster_order[i] = static_cast<uint16_t>(i);
        } else {
            const size_t target_sz = (m <= 16) ? 4 : 5;
            std::vector<uint8_t> used(m, 0);
            size_t placed_cnt = 0;
            while (placed_cnt < m) {
                // Pick unclustered primitive farthest from origin as seed (tight outer arc groups)
                int seed = -1;
                double best_r2 = -1.0;
                for (size_t i = 0; i < m; ++i) {
                    if (!used[i]) {
                        double r2 = norm2(prims[i].bc);
                        if (r2 > best_r2) { best_r2 = r2; seed = static_cast<int>(i); }
                    }
                }
                std::vector<std::pair<double, uint16_t>> dists;
                for (size_t i = 0; i < m; ++i) {
                    if (!used[i]) {
                        dists.push_back({norm2(prims[i].bc - prims[seed].bc), static_cast<uint16_t>(i)});
                    }
                }
                std::sort(dists.begin(), dists.end());
                size_t take = std::min(target_sz, dists.size());
                // Avoid leaving a tiny trailing 1-element cluster if possible
                if (dists.size() > target_sz && dists.size() - take == 1) {
                    take = dists.size();
                }
                PrimCluster cl;
                cl.start = static_cast<uint16_t>(cluster_order.size());
                cl.count = static_cast<uint16_t>(take);
                Vec2 csum{0.0, 0.0};
                for (size_t t = 0; t < take; ++t) {
                    uint16_t idx = dists[t].second;
                    used[idx] = 1;
                    cluster_order.push_back(idx);
                    csum = csum + prims[idx].bc;
                    ++placed_cnt;
                }
                cl.c = (1.0 / static_cast<double>(take)) * csum;
                double max_R = 0.0;
                for (size_t t = 0; t < take; ++t) {
                    const auto& p = prims[cluster_order[cl.start + t]];
                    double rad = std::sqrt(norm2(p.bc - cl.c)) + p.br;
                    if (rad > max_R) max_R = rad;
                }
                cl.R = max_R + geom_guard;
                clusters.push_back(cl);
            }
        }

        d_cx.clear(); d_cy.clear(); d_r.clear(); d_rcore.clear();
        if (all_disks) {
            d_cx.reserve(m); d_cy.reserve(m); d_r.reserve(m); d_rcore.reserve(m);
            for (size_t k = 0; k < m; ++k) {
                const auto& p = prims[cluster_order[k]];
                d_cx.push_back(p.v[0].x);
                d_cy.push_back(p.v[0].y);
                d_r.push_back(p.r);
                d_rcore.push_back(p.r_core);
            }
        }

        c_is_disk.clear(); c_v0.clear(); c_v1.clear(); c_bc.clear();
        c_r.clear(); c_br.clear();
        if (all_capsules) {
            c_is_disk.reserve(m); c_v0.reserve(m); c_v1.reserve(m); c_bc.reserve(m);
            c_r.reserve(m); c_br.reserve(m);
            for (size_t k = 0; k < m; ++k) {
                const auto& p = prims[cluster_order[k]];
                bool is_d = (p.kind == PrimKind::Disk);
                c_is_disk.push_back(is_d ? 1 : 0);
                c_v0.push_back(p.v[0]);
                c_v1.push_back(p.v[is_d ? 0 : 1]);
                c_bc.push_back(p.bc);
                c_r.push_back(p.r);
                c_br.push_back(p.br);
            }
        }

        total_verts = 0;
        total_norms = 0;
        for (size_t k = 0; k < m; ++k) {
            const auto& p = prims[cluster_order[k]];
            total_verts += static_cast<size_t>(p.nv);
            if (p.kind == PrimKind::Poly) total_norms += static_cast<size_t>(p.nv);
            else if (p.kind == PrimKind::Capsule) total_norms += 2;
        }
    }
};

inline UnionShape parse_union_shape(const JsonValue& sj) {
    UnionShape sh;
    sh.id = sj.at("id").as_string();
    for (const auto& pj : sj.at("primitives").as_array()) {
        std::string kind = pj.at("kind").as_string();
        Primitive p;
        if (kind == "disk") {
            p.kind = PrimKind::Disk;
            p.nv = 1;
            p.v[0] = {pj.at("x").as_double(), pj.at("y").as_double()};
            p.r = pj.at("r").as_double();
        } else if (kind == "capsule") {
            p.kind = PrimKind::Capsule;
            p.nv = 2;
            p.v[0] = {pj.at("x0").as_double(), pj.at("y0").as_double()};
            p.v[1] = {pj.at("x1").as_double(), pj.at("y1").as_double()};
            p.r = pj.at("r").as_double();
        } else if (kind == "poly" || kind == "spheropolygon") {
            p.kind = PrimKind::Poly;
            const auto& vj = pj.at("vertices").as_array();
            p.nv = static_cast<int>(vj.size());
            if (p.nv < 3 || p.nv > MAX_POLY_VERTS) {
                throw std::runtime_error("Poly vertices count invalid in " + sh.id);
            }
            for (int i = 0; i < p.nv; ++i) {
                const auto& pt = vj[i].as_array();
                p.v[i] = {pt[0].as_double(), pt[1].as_double()};
            }
            p.r = pj.find("r") ? pj.at("r").as_double() : 0.0;
        } else {
            throw std::runtime_error("Unknown primitive kind: " + kind);
        }
        sh.prims.push_back(p);
    }
    bool norm_area = sj.find("normalize_area") ? sj.at("normalize_area").as_bool() : true;
    double pre_rot = sj.find("pre_rotate_rad") ? sj.at("pre_rotate_rad").as_double() : 0.0;
    double tper = sj.find("theta_period") ? sj.at("theta_period").as_double() : TWO_PI;
    sh.compile(norm_area, pre_rot, tper);
    return sh;
}

// ============================================================================
// Compact Cache-Friendly Rotated Template & Placed Particle Cache
// ============================================================================

struct RotCapsule {
    Vec2 v0{}, v1{}, e{}, bc{};
    double inv_ee=0.0, inv_len=0.0;
    void cache_edge() noexcept {
        e=v1-v0;
        const double ee=norm2(e);
        inv_ee=ee==0.0 ? 0.0 : 1.0/ee;
        inv_len=std::sqrt(inv_ee);
    }
};

struct RotPrimMeta {
    PrimKind kind = PrimKind::Disk;
    uint16_t v_off = 0;
    uint16_t n_off = 0;
    uint16_t nv = 0;
    double r = 0.0;
    double br = 0.0;
    double r_in_bc = 0.0;
    Vec2 bc{};
};

// Rotated-only offsets of a shape at angle theta (for cheap translation shifts)
struct RotatedTemplate {
    std::vector<double> rx;        // for pure disks (in cluster_order)
    std::vector<double> ry;
    std::vector<RotCapsule> caps;  // for pure capsules (in cluster_order)
    std::vector<RotPrimMeta> meta; // for general shapes (in cluster_order)
    std::vector<Vec2> verts;       // packed vertices for general shapes
    std::vector<Vec2> norms;       // packed normals for general shapes
    std::vector<Vec2> cl_c;        // rotated cluster centers (when sh.use_clusters)
};

inline void build_rotated_template(const UnionShape& sh, double ct, double st, RotatedTemplate& tpl) {
    const size_t m = sh.prims.size();
    if (sh.use_clusters) {
        const size_t G = sh.clusters.size();
        tpl.cl_c.resize(G);
        for (size_t g = 0; g < G; ++g) {
            tpl.cl_c[g] = rot(sh.clusters[g].c, ct, st);
        }
    }
    if (sh.all_disks) {
        tpl.rx.resize(m);
        tpl.ry.resize(m);
        const double* dcx = sh.d_cx.data();
        const double* dcy = sh.d_cy.data();
        double* trx = tpl.rx.data();
        double* try_ = tpl.ry.data();
        for (size_t i = 0; i < m; ++i) {
            trx[i] = dcx[i] * ct - dcy[i] * st;
            try_[i] = dcx[i] * st + dcy[i] * ct;
        }
    } else if (sh.all_capsules) {
        tpl.caps.resize(m);
        for (size_t i = 0; i < m; ++i) {
            auto& rc = tpl.caps[i];
            rc.v0 = rot(sh.c_v0[i], ct, st);
            rc.v1 = rot(sh.c_v1[i], ct, st);
            rc.cache_edge();
            rc.bc = rot(sh.c_bc[i], ct, st);
        }
    } else {
        tpl.meta.resize(m);
        tpl.verts.resize(sh.total_verts);
        tpl.norms.resize(sh.total_norms);
        uint16_t v_cur = 0;
        uint16_t n_cur = 0;
        for (size_t i = 0; i < m; ++i) {
            const auto& sp = sh.prims[sh.cluster_order[i]];
            auto& wm = tpl.meta[i];
            wm.kind = sp.kind;
            wm.v_off = v_cur;
            wm.n_off = n_cur;
            wm.nv = static_cast<uint16_t>(sp.nv);
            wm.r = sp.r;
            wm.br = sp.br;
            wm.r_in_bc = sp.r_in_bc;
            wm.bc = rot(sp.bc, ct, st);
            for (int k = 0; k < sp.nv; ++k) {
                tpl.verts[v_cur++] = rot(sp.v[k], ct, st);
            }
            if (sp.kind == PrimKind::Poly) {
                for (int k = 0; k < sp.nv; ++k) {
                    tpl.norms[n_cur++] = rot(sp.n[k], ct, st);
                }
            } else if (sp.kind == PrimKind::Capsule) {
                tpl.norms[n_cur++] = rot(sp.n[0], ct, st);
                tpl.norms[n_cur++] = rot(sp.n[1], ct, st);
            }
        }
    }
}

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
    uint8_t species = 0; // 0 = primary / L, 1 = mirror / R (unused in monodisperse mode)
    // Cached rotated offsets (world coords = (x, y) + offset; keeping relative offsets
    // avoids periodic-image shifting bugs because we shift the whole particle by (dx, dy)!)
    RotatedTemplate rot_tpl;
};

// ============================================================================
// Exact Pairwise Collision & Penetration Depth Between Two Rotated Primitives
// Placed B is shifted relative to Probe A by (dx, dy) = min_img(B.pos, A.pos).
// ============================================================================

[[gnu::always_inline]] inline double support_val(const Vec2* v, int nv, Vec2 u) noexcept {
#if defined(__AVX2__)
    if (nv >= 8) {
        const __m256d vu = _mm256_set_pd(u.y, u.x, u.y, u.x);
        const double* p = &v[0].x;
        __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(p), vu);
        __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(p + 4), vu);
        __m256d vmax = _mm256_hadd_pd(p0, p1);
        int i = 4;
        for (; i + 4 <= nv; i += 4) {
            __m256d q0 = _mm256_mul_pd(_mm256_loadu_pd(p + 2 * i), vu);
            __m256d q1 = _mm256_mul_pd(_mm256_loadu_pd(p + 2 * i + 4), vu);
            vmax = _mm256_max_pd(vmax, _mm256_hadd_pd(q0, q1));
        }
        __m128d lo = _mm256_castpd256_pd128(vmax);
        __m128d hi = _mm256_extractf128_pd(vmax, 1);
        __m128d m2 = _mm_max_pd(lo, hi);
        __m128d m1 = _mm_max_sd(m2, _mm_unpackhi_pd(m2, m2));
        double best = _mm_cvtsd_f64(m1);
        for (; i < nv; ++i) {
            double val = v[i].x * u.x + v[i].y * u.y;
            if (val > best) best = val;
        }
        return best;
    }
#endif
    double best = v[0].x * u.x + v[0].y * u.y;
    for (int i = 1; i < nv; ++i) {
        double val = v[i].x * u.x + v[i].y * u.y;
        if (val > best) best = val;
    }
    return best;
}

inline Vec2 support_pt(const Vec2* v, int nv, Vec2 u) noexcept {
    double best = v[0].x * u.x + v[0].y * u.y;
    int bi = 0;
    for (int i = 1; i < nv; ++i) {
        double val = v[i].x * u.x + v[i].y * u.y;
        if (val > best) {
            best = val;
            bi = i;
        }
    }
    return v[bi];
}

// The fallback operates on exact dyadic values of all represented inputs.
using Dyad = boost::multiprecision::cpp_rational;
struct ExactPoint { Dyad x, y; };
// Keep the original coordinates until an ambiguous predicate needs the exact
// displacement. Adding a tiny origin to a tangent pair can change its sign.
struct PoseShift : Vec2 {
    Vec2 origin{};
    const PlacedParticle* placed = nullptr;
    double box = 0;
};

inline ExactPoint exact_shift(const PoseShift& s) {
    if (!s.placed) return {s.x, s.y};
    auto axis = [&](double a, double b, double approx) -> Dyad {
        Dyad d = Dyad(b) - a;
        if (s.box > 0) {
            // Simulation coordinates lie in [0,L] and image indices fit an int.
            // Within half a box the selected integer is therefore unambiguous.
            long double plain = static_cast<long double>(b) - a;
            auto image = std::llround((static_cast<long double>(approx) - plain) / s.box);
            d += Dyad(image) * s.box;
        }
        return d;
    };
    return {axis(s.origin.x, s.placed->x, s.x), axis(s.origin.y, s.placed->y, s.y)};
}
inline ExactPoint operator-(const ExactPoint& a, const ExactPoint& b) {
    return {a.x-b.x,a.y-b.y};
}
inline Dyad exact_dot(const ExactPoint& a, const ExactPoint& b) {
    return a.x*b.x + a.y*b.y;
}

[[gnu::noinline]] inline bool exact_disk_gt(Vec2 a, Vec2 b, const PoseShift& shift, double ra, double rb,
                                             double delta) {
    const ExactPoint t = exact_shift(shift);
    const Dyad x = t.x + b.x - a.x, y = t.y + b.y - a.y;
    const Dyad r = Dyad(ra) + rb - delta;
    return r > 0 && x*x + y*y < r*r;
}

// Squared-distance error is bounded by O(eps*S^2), including cancellation in
// (b+shift)-a. Shapes that reach this filter satisfy |shift| <= 2*r_max.
inline bool disk_gt(Vec2 a, Vec2 b, const PoseShift& shift, double ra, double rb, double delta,
                    double squared_guard) {
    const Vec2 d = (b + shift) - a;
    const double r = (ra + rb) - delta;
    if (r < 0) return false; // (ra+rb) correctly rounded, delta representable
    const double gap = r*r - norm2(d);
    if (std::abs(gap) > squared_guard) return gap > 0;
    return exact_disk_gt(a,b,shift,ra,rb,delta);
}

inline std::vector<ExactPoint> exact_difference_hull(const Vec2* va,int na,const Vec2* vb,int nb,
                                                     const PoseShift& shift) {
    const ExactPoint t = exact_shift(shift);
    std::vector<ExactPoint> a(na), b(nb);
    for (int i=0;i<na;++i) a[i] = {va[i].x,va[i].y};
    for (int i=0;i<nb;++i) b[i] = {t.x+vb[i].x,t.y+vb[i].y};
    // Convex hull removes repeated/collinear vertices and also handles a core
    // that loses its last bit of thickness in a rounded template rotation.
    std::vector<ExactPoint> points;
    for (const auto& x:a) for (const auto& y:b) points.push_back(x-y);
    std::sort(points.begin(), points.end(), [](const auto& x,const auto& y) {
        return x.x < y.x || (x.x == y.x && x.y < y.y);
    });
    points.erase(std::unique(points.begin(),points.end(),[](const auto& x,const auto& y) {
        return x.x==y.x && x.y==y.y;
    }),points.end());
    std::vector<ExactPoint> hull;
    auto append = [&](const ExactPoint& x, size_t floor) {
        while (hull.size() >= floor + 2) {
            const auto e=hull.back()-hull[hull.size()-2], f=x-hull.back();
            if (e.x*f.y > e.y*f.x) break;
            hull.pop_back();
        }
        hull.push_back(x);
    };
    for (const auto& x:points) append(x,0);
    const size_t pivot=hull.size()-1;
    for (auto i=points.rbegin()+1;i!=points.rend();++i) append(*i,pivot);
    if (hull.size()>1) hull.pop_back();
    return hull;
}

[[gnu::noinline]] inline bool exact_core_gt(const Vec2* va, int na, const Vec2* vb, int nb,
                                            const PoseShift& shift, double ra, double rb, double delta) {
    if (na == 1 && nb == 1) return exact_disk_gt(*va,*vb,shift,ra,rb,delta);
    const auto hull=exact_difference_hull(va,na,vb,nb,shift);
    const Dyad r=Dyad(ra)+rb-delta, rr=r*r;
    if (hull.size()==1) return r>0 && exact_dot(hull[0],hull[0])<rr;
    bool inside=hull.size()>2;
    for (size_t i=0;i<hull.size();++i) {
        const auto& p=hull[i];
        const auto& q=hull[(i+1)%hull.size()];
        const auto e=q-p;
        const Dyad ee=exact_dot(e,e), side=e.y*p.x-e.x*p.y;
        if (r<=0) {
            if (side<=0 || side*side<=rr*ee) return false;
        } else {
            if (side<0) inside=false;
            const Dyad proj=-exact_dot(e,p);
            if (proj<=0 ? exact_dot(p,p)<rr :
                proj>=ee ? exact_dot(q,q)<rr : side*side<rr*ee) return true;
        }
    }
    return inside;
}

// A supporting line can pass within roundoff of the origin even if the
// nearest point of its finite edge is far away (acute tips or parallel cores).
// Resolve the inside flag and closest edge before rounding the metric value.
[[gnu::noinline]] inline double exact_metric_pd(const Vec2* va,int na,const Vec2* vb,int nb,
                                                 const PoseShift& shift,double ra,double rb) {
    const auto hull=exact_difference_hull(va,na,vb,nb,shift);
    Dyad d2=exact_dot(hull[0],hull[0]);
    bool inside=hull.size()>2;
    for (size_t i=0;hull.size()>1 && i<hull.size();++i) {
        const auto& p=hull[i];
        const auto& q=hull[(i+1)%hull.size()];
        const auto e=q-p;
        const Dyad side=e.y*p.x-e.x*p.y, ee=exact_dot(e,e), t=-exact_dot(e,p);
        if (side<0) inside=false;
        const Dyad edge_distance=t<=0 ? exact_dot(p,p) :
                                 t>=ee ? exact_dot(q,q) : Dyad(side*side/ee);
        d2=std::min(d2,edge_distance);
    }
    const Dyad rad=Dyad(ra)+rb;
    const long double sum=rad.convert_to<long double>()+std::sqrt(d2.convert_to<long double>());
    if (inside || sum==0) return static_cast<double>(sum);
    const Dyad gap=rad*rad-d2;
    return static_cast<double>(gap.convert_to<long double>()/sum);
}

// Signed depth of the parallelogram formed by the Minkowski difference of
// two crossing segments. Its four facets have the two segment normals.
inline double cap_core_depth(Vec2 a, Vec2 ea, Vec2 b, Vec2 eb, double inv_a,double inv_b) {
    const Vec2 d=b-a;
    auto margin=[](Vec2 e, Vec2 v, Vec2 f, double inv_len) {
        const double h=cross(e,v), k=cross(e,f);
        return std::min(-std::min(h,h+k),std::max(h,h+k))*inv_len;
    };
    return std::min(margin(ea,d,eb,inv_a),margin(eb,{-d.x,-d.y},ea,inv_b));
}

inline bool cap_narrow_gt(const RotCapsule& a, const RotCapsule& b, bool a_disk, bool b_disk,
                          double ra, double rb, const PoseShift& shift, double delta, double guard) {
    const double thr=ra+rb-delta;
    if (thr < -guard && (a_disk || b_disk)) return false;
    const Vec2 b0=b.v0+shift, b1=b.v1+shift;
    double d2=std::numeric_limits<double>::infinity();
    auto fallback=[&] {
        const Vec2 av[]={a.v0,a.v1}, bv[]={b.v0,b.v1};
        return exact_core_gt(av,a_disk?1:2,bv,b_disk?1:2,shift,ra,rb,delta);
    };
    if ((!a_disk && !(a.inv_ee>0.0 && std::isfinite(a.inv_ee))) ||
        (!b_disk && !(b.inv_ee>0.0 && std::isfinite(b.inv_ee)))) return fallback();
    if (a_disk) d2=dist2_point_segment_pre(a.v0-shift,b.v0,b.e,b.inv_ee);
    else if (b_disk) d2=dist2_point_segment_pre(b0,a.v0,a.e,a.inv_ee);
    else {
        // First use the cheap separating box; then endpoint-distance witnesses.
        const double outer=std::max(0.0,thr)+guard;
        if (std::max(a.v0.x,a.v1.x)+outer<std::min(b0.x,b1.x) ||
            std::max(b0.x,b1.x)+outer<std::min(a.v0.x,a.v1.x) ||
            std::max(a.v0.y,a.v1.y)+outer<std::min(b0.y,b1.y) ||
            std::max(b0.y,b1.y)+outer<std::min(a.v0.y,a.v1.y)) return false;
        if (thr>guard) {
            const double inner=(thr-guard)*(thr-guard);
            d2=dist2_point_segment_pre(a.v0-shift,b.v0,b.e,b.inv_ee);
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(a.v1-shift,b.v0,b.e,b.inv_ee));
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(b0,a.v0,a.e,a.inv_ee));
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(b1,a.v0,a.e,a.inv_ee));
            if (d2<inner) return true;
        }
        double core=cap_core_depth(a.v0,a.e,b0,b.e,a.inv_len,b.inv_len);
        if (!std::isfinite(core)) return fallback();
        if (core>guard && core+thr>guard) return true;
        if (core>=-guard || thr<=guard) {
            if (core+thr < -guard) return false;
            return fallback();
        }
    }
    if (thr>guard && d2<(thr-guard)*(thr-guard)) return true;
    if (d2>(std::max(0.0,thr)+guard)*(std::max(0.0,thr)+guard)) return false;
    return fallback();
}

inline bool cap_gt(const RotCapsule& a, const RotCapsule& b, bool a_disk, bool b_disk,
                   double ra, double rb, double bra, double brb, const PoseShift& shift, double delta,
                   double guard, double squared_guard) {
    const double center_distance2 = norm2((b.bc + shift) - a.bc);
    const double outer = bra + brb - delta;
    if (outer <= 0 || center_distance2 >= outer * outer) return false;
    // Each segment midpoint contains a disk of the rounding radius. Reuse
    // the broad-phase distance for this sufficient strict-overlap witness.
    const double inner = (ra + rb - delta) - guard;
    if (inner > 0 && center_distance2 < inner * inner) return true;
    if (a_disk && b_disk) return disk_gt(a.v0,b.v0,shift,ra,rb,delta,squared_guard);
    return cap_narrow_gt(a,b,a_disk,b_disk,ra,rb,shift,delta,guard);
}

// Exact translational PD(A, B + shift_b) for general convex Polygon/Capsule cores + radii.
// Positive iff strict overlap, <= 0 iff disjoint. (Used for audit, test-pairs, and rare fallback.)
inline double poly_poly_exact_pd(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    Vec2 shift_b, double guard
) noexcept {
    const double rsum = a.r + b.r;
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    double d2_bc = norm2(dbc);
    double r_bc = a.br + b.br;
    if (d2_bc >= r_bc * r_bc) {
        return r_bc - std::sqrt(d2_bc); // <= 0
    }

    double min_core_pd = 1e300;
    const int na_n = (a.kind == PrimKind::Capsule) ? 2 : static_cast<int>(a.nv);
    for (int i = 0; i < na_n; ++i) {
        Vec2 u = na[i];
        double hA = (a.kind == PrimKind::Poly) ? dot(va[i], u) : support_val(va, a.nv, u);
        double hB_neg = support_val(vb, b.nv, {-u.x, -u.y}) - dot(shift_b, u);
        double pd_u = hA + hB_neg;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }
    const int nb_n = (b.kind == PrimKind::Capsule) ? 2 : static_cast<int>(b.nv);
    for (int i = 0; i < nb_n; ++i) {
        Vec2 m = nb[i];
        double hB = ((b.kind == PrimKind::Poly) ? dot(vb[i], m) : support_val(vb, b.nv, m)) + dot(shift_b, m);
        double hA_neg = support_val(va, a.nv, {-m.x, -m.y});
        double pd_u = hA_neg + hB;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }

    if (std::abs(min_core_pd)<=guard) return std::numeric_limits<double>::quiet_NaN();
    if (min_core_pd >= 0.0) {
        return min_core_pd + rsum;
    }
    if (rsum <= 0.0) {
        return min_core_pd;
    }

    double best_d2 = 1e300;
    const int ea_cnt = (a.kind == PrimKind::Capsule) ? 1 : static_cast<int>(a.nv);
    const int eb_cnt = (b.kind == PrimKind::Capsule) ? 1 : static_cast<int>(b.nv);
    for (int i = 0; i < static_cast<int>(a.nv); ++i) {
        Vec2 pa = va[i] - shift_b;
        for (int j = 0; j < eb_cnt; ++j) {
            int j2 = (j + 1 == static_cast<int>(b.nv)) ? 0 : (j + 1);
            double d2 = dist2_point_segment(pa, vb[j], vb[j2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    for (int j = 0; j < static_cast<int>(b.nv); ++j) {
        Vec2 pb = vb[j] + shift_b;
        for (int i = 0; i < ea_cnt; ++i) {
            int i2 = (i + 1 == static_cast<int>(a.nv)) ? 0 : (i + 1);
            double d2 = dist2_point_segment(pb, va[i], va[i2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    return rsum - std::sqrt(best_d2);
}

// Narrow-phase exact boolean predicate: PD(A, B + shift_b) > delta_safe
// Caller has already verified bounding/inscribed circles and computed (dbc, d2).
[[gnu::noinline]] inline bool poly_poly_pd_gt_narrow(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, Vec2 dbc, double d2,
    double delta_safe, double guard
) noexcept {
    const double rsum = a.r + b.r;
    const double need_core_pd = delta_safe - rsum;

    auto fallback = [&]() {
        return exact_core_gt(va,a.nv,vb,b.nv,shift_b,a.r,b.r,delta_safe);
    };

    // Step 1: Fast centroid-to-centroid separating axis reject for medium/large polygons
    // (skip for small triangles/quads where direct SAT is faster than sqrt+div!)
    if (static_cast<int>(a.nv) + static_cast<int>(b.nv) >= 12 && d2 > 1e-24) {
        if (need_core_pd == 0.0) {
            // Unnormalized u = dbc (exact sign invariance, ZERO sqrt/div!)
            const double hA = support_val(va, a.nv, dbc);
            const double hB_neg = support_val(vb, b.nv, {-dbc.x, -dbc.y}) - dot(shift_b, dbc);
            if (hA + hB_neg < -guard*(std::abs(dbc.x)+std::abs(dbc.y))) return false;
        } else {
            const double inv_d = 1.0 / std::sqrt(d2);
            const Vec2 u{dbc.x * inv_d, dbc.y * inv_d};
            const double hA = support_val(va, a.nv, u);
            const double hB_neg = support_val(vb, b.nv, {-u.x, -u.y}) - dot(shift_b, u);
            if (hA + hB_neg < need_core_pd-guard) return false;
        }
    }

    if (need_core_pd >= 0.0) {
        // Case A: Cores MUST intersect with min_core_pd > need_core_pd >= 0.
        // Every edge normal gives an exact upper bound pd_u >= min_core_pd -> immediate early exit!
        const int na_v = static_cast<int>(a.nv);
        const int nb_v = static_cast<int>(b.nv);
        if (a.kind == PrimKind::Poly && b.kind == PrimKind::Poly && na_v >= 8 && nb_v >= 8) {
            // O(Na + Nb) Rotating Calipers over A's edge normals
            int j = 0;
            {
                Vec2 u0 = na[0];
                Vec2 nu0{-u0.x, -u0.y};
                double best = dot(vb[0], nu0);
                for (int k = 1; k < nb_v; ++k) {
                    double val = dot(vb[k], nu0);
                    if (val > best) { best = val; j = k; }
                }
                const double margin = dot(va[0], u0) + best - dot(shift_b, u0) - need_core_pd;
                if (margin < -guard) return false;
                if (margin <= guard) return fallback();
            }
            for (int i = 1; i < na_v; ++i) {
                Vec2 u = na[i];
                Vec2 nu{-u.x, -u.y};
                double cur = dot(vb[j], nu);
                int steps = 0;
                while (steps < nb_v) {
                    int jn = (j + 1 == nb_v) ? 0 : (j + 1);
                    double nxt = dot(vb[jn], nu);
                    if (nxt >= cur) { cur = nxt; j = jn; ++steps; }
                    else break;
                }
                if (steps == 0) {
                    while (steps < nb_v) {
                        int jp = (j == 0) ? (nb_v - 1) : (j - 1);
                        double prv = dot(vb[jp], nu);
                        if (prv > cur) { cur = prv; j = jp; ++steps; }
                        else break;
                    }
                }
                double margin = dot(va[i], u) + cur - dot(shift_b, u) - need_core_pd;
                if (margin <= guard) {
                    // On a nearly flat chain a rounded neighbor comparison can
                    // stop early. Only an upper support bound can reject.
                    margin=dot(va[i],u)+support_val(vb,nb_v,nu)-dot(shift_b,u)-need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }

            // O(Na + Nb) Rotating Calipers over B's edge normals
            int ia = 0;
            {
                Vec2 m0 = nb[0];
                Vec2 nm0{-m0.x, -m0.y};
                double best = dot(va[0], nm0);
                for (int k = 1; k < na_v; ++k) {
                    double val = dot(va[k], nm0);
                    if (val > best) { best = val; ia = k; }
                }
                const double margin = best + dot(vb[0], m0) + dot(shift_b, m0) - need_core_pd;
                if (margin < -guard) return false;
                if (margin <= guard) return fallback();
            }
            for (int i = 1; i < nb_v; ++i) {
                Vec2 m = nb[i];
                Vec2 nm{-m.x, -m.y};
                double cur = dot(va[ia], nm);
                int steps = 0;
                while (steps < na_v) {
                    int ian = (ia + 1 == na_v) ? 0 : (ia + 1);
                    double nxt = dot(va[ian], nm);
                    if (nxt >= cur) { cur = nxt; ia = ian; ++steps; }
                    else break;
                }
                if (steps == 0) {
                    while (steps < na_v) {
                        int iap = (ia == 0) ? (na_v - 1) : (ia - 1);
                        double prv = dot(va[iap], nm);
                        if (prv > cur) { cur = prv; ia = iap; ++steps; }
                        else break;
                    }
                }
                double margin = cur + dot(vb[i], m) + dot(shift_b, m) - need_core_pd;
                if (margin <= guard) {
                    margin=support_val(va,na_v,nm)+dot(vb[i],m)+dot(shift_b,m)-need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            return true;
        } else {
            // Small polygons (nv < 8) or Capsule-Poly: direct SAT with immediate early exit
            const bool a_is_poly = (a.kind == PrimKind::Poly);
            const int na_n = (a.kind == PrimKind::Capsule) ? 2 : na_v;
            if (a_is_poly) {
                for (int i = 0; i < na_n; ++i) {
                    Vec2 u = na[i];
                    double hA = dot(va[i], u);
                    double hB_neg = support_val(vb, nb_v, {-u.x, -u.y}) - dot(shift_b, u);
                    const double margin = hA + hB_neg - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            } else {
                for (int i = 0; i < na_n; ++i) {
                    Vec2 u = na[i];
                    double hA = support_val(va, na_v, u);
                    double hB_neg = support_val(vb, nb_v, {-u.x, -u.y}) - dot(shift_b, u);
                    const double margin = hA + hB_neg - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            const bool b_is_poly = (b.kind == PrimKind::Poly);
            const int nb_n = (b.kind == PrimKind::Capsule) ? 2 : nb_v;
            if (b_is_poly) {
                for (int i = 0; i < nb_n; ++i) {
                    Vec2 m = nb[i];
                    double hB = dot(vb[i], m) + dot(shift_b, m);
                    double hA_neg = support_val(va, na_v, {-m.x, -m.y});
                    const double margin = hA_neg + hB - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            } else {
                for (int i = 0; i < nb_n; ++i) {
                    Vec2 m = nb[i];
                    double hB = support_val(vb, nb_v, m) + dot(shift_b, m);
                    double hA_neg = support_val(va, na_v, {-m.x, -m.y});
                    const double margin = hA_neg + hB - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            return true;
        }
    } else {
        // Case B: thr = rsum - delta_safe > 0.
        // PD > delta_safe iff dist2(core_A, core_B + shift_b) < thr^2 (including intersection dist2 == 0).
        // Exact 2D GJK Distance on Minkowski difference M = core_A - (core_B + shift_b).
        const double thr = -need_core_pd;
        const double upper = thr + guard, lower = std::max(0.0, thr - guard);
        const int na_v = static_cast<int>(a.nv);
        const int nb_v = static_cast<int>(b.nv);

        auto gjk_supp = [&](Vec2 dir) noexcept -> Vec2 {
            Vec2 pa = support_pt(va, na_v, dir);
            Vec2 pb = support_pt(vb, nb_v, {-dir.x, -dir.y});
            return {pa.x - pb.x - shift_b.x, pa.y - pb.y - shift_b.y};
        };

        Vec2 init_dir = (d2 > 1e-24) ? dbc : Vec2{1.0, 0.0};
        Vec2 s0 = gjk_supp(init_dir);
        Vec2 s1{};
        Vec2 v = s0;
        int n_simp = 1;

        for (int iter = 0; iter < 24; ++iter) {
            const double v2 = norm2(v);
            if (v2 < lower*lower) return true; // Exact upper bound: dist2(0, M) <= v2 < thr2

            Vec2 w = gjk_supp({-v.x, -v.y});
            const double wv = dot(w, v);
            // Exact dual lower bound: dist(0, M) >= wv / ||v||
            if (wv > 0.0 && wv * wv > upper*upper*v2) return false;

            if (v2 - wv <= 1e-13 * v2) return fallback();

            if (n_simp == 1) {
                Vec2 e = w - s0;
                double ee = norm2(e);
                if (ee <= 1e-28) return fallback();
                double t = -dot(s0, e) / ee;
                if (t <= 0.0) {
                    v = s0;
                    n_simp = 1;
                } else if (t >= 1.0) {
                    s0 = w;
                    v = w;
                    n_simp = 1;
                } else {
                    s1 = w;
                    v = s0 + t * e;
                    n_simp = 2;
                }
            } else {
                // Simplex triangle (s0, s1, w): check if origin lies inside/on triangle
                double cr = cross(s1 - s0, w - s0);
                if (std::abs(cr) > 1e-26) {
                    Vec2 t0 = s0, t1 = s1, t2 = w;
                    if (cr < 0.0) std::swap(t0, t1);
                    auto inside_edge = [&](Vec2 p, Vec2 q) {
                        // A positive determinant by more than the coordinate error
                        // times the input magnitudes certifies the simplex witness.
                        Vec2 e=q-p;
                        return cross(e,{-p.x,-p.y}) >
                            guard*(std::abs(e.x)+std::abs(e.y)+std::abs(p.x)+std::abs(p.y));
                    };
                    if (inside_edge(t0,t1) && inside_edge(t1,t2) && inside_edge(t2,t0))
                        return true;
                }
                // Origin outside triangle -> closest point lies on edge [s0, w] or [s1, w]
                if (norm2(w-s0)<=1e-28 || norm2(w-s1)<=1e-28) return fallback();
                auto proj_edge = [](Vec2 p0, Vec2 p1, Vec2& out_v, double& out_t) noexcept -> double {
                    Vec2 e = p1 - p0;
                    double ee = norm2(e);
                    double t = -dot(p0, e) / ee;
                    if (t <= 0.0) { out_t = 0.0; out_v = p0; return norm2(p0); }
                    if (t >= 1.0) { out_t = 1.0; out_v = p1; return norm2(p1); }
                    out_t = t;
                    out_v = p0 + t * e;
                    return norm2(out_v);
                };
                Vec2 vA, vB;
                double tA, tB;
                double d2A = proj_edge(s0, w, vA, tA);
                double d2B = proj_edge(s1, w, vB, tB);
                if (d2A <= d2B) {
                    v = vA;
                    if (tA <= 0.0) { n_simp = 1; }
                    else if (tA >= 1.0) { s0 = w; n_simp = 1; }
                    else { s1 = w; n_simp = 2; }
                } else {
                    v = vB;
                    if (tB <= 0.0) { s0 = s1; n_simp = 1; }
                    else if (tB >= 1.0) { s0 = w; n_simp = 1; }
                    else { s0 = s1; s1 = w; n_simp = 2; }
                }
            }
        }
        return fallback();
    }
}

inline double disk_poly_exact_pd(
    Vec2 p_disk, double r_disk,
    const RotPrimMeta& poly, const Vec2* vp, const Vec2* np,
    Vec2 poly_shift, double guard
) noexcept {
    Vec2 q = p_disk - poly_shift;
    double rsum = r_disk + poly.r;
    double max_s = -1e300;
    const int nv = static_cast<int>(poly.nv);
    for (int i = 0; i < nv; ++i) {
        double s = dot(q - vp[i], np[i]);
        if (s > max_s) max_s = s;
    }
    if (std::abs(max_s)<=guard) return std::numeric_limits<double>::quiet_NaN();
    if (max_s <= 0.0) {
        return (-max_s) + rsum;
    }
    double best_d2 = 1e300;
    for (int i = 0; i < nv; ++i) {
        int j = (i + 1 == nv) ? 0 : (i + 1);
        double d2 = dist2_point_segment(q, vp[i], vp[j]);
        if (d2 < best_d2) best_d2 = d2;
    }
    return rsum - std::sqrt(best_d2);
}

// Public header helper preserving the standalone poly_poly_pd_gt entry point.
inline bool poly_poly_pd_gt(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b,
    double delta_safe, double guard
) noexcept {
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    const double d2 = norm2(dbc);
    const double rbc_eff = (a.br + b.br) - delta_safe;
    if (rbc_eff <= 0.0 || d2 >= rbc_eff * rbc_eff) return false;
    const double rin_eff = (a.r_in_bc + b.r_in_bc) - delta_safe;
    if (rin_eff > 0.0 && d2 < rin_eff * rin_eff) return true;
    return poly_poly_pd_gt_narrow(a, va, na, b, vb, nb, shift_b, dbc, d2, delta_safe, guard);
}

// Cold mixed-primitive narrow-phase kept out-of-line so prim_pd_gt broad-phase
// inlines cleanly with zero stack canary and zero unused RotCapsule stack frame.
[[gnu::noinline]] inline bool prim_pd_gt_mixed(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, Vec2 dbc, double d2,
    double delta_safe, double guard, double squared_guard
) noexcept {
    if (a.kind != PrimKind::Poly && b.kind != PrimKind::Poly) {
        const bool ad = a.kind==PrimKind::Disk, bd=b.kind==PrimKind::Disk;
        RotCapsule ca{va[0],va[ad?0:1],va[ad?0:1]-va[0],a.bc};
        RotCapsule cb{vb[0],vb[bd?0:1],vb[bd?0:1]-vb[0],b.bc};
        ca.cache_edge(); cb.cache_edge();
        return cap_gt(ca,cb,ad,bd,a.r,b.r,a.br,b.br,shift_b,delta_safe,guard,squared_guard);
    }
    if (a.kind==PrimKind::Capsule || b.kind==PrimKind::Capsule)
        return poly_poly_pd_gt_narrow(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard);
    const bool ad=a.kind==PrimKind::Disk;
    // Signed distance to a polygon is 1-Lipschitz under vertex perturbations.
    double pd = ad ? disk_poly_exact_pd(va[0],a.r,b,vb,nb,shift_b,guard)
                   : disk_poly_exact_pd(vb[0],b.r,a,va,na,{-shift_b.x,-shift_b.y},guard);
    if (std::abs(pd-delta_safe)>guard) return pd>delta_safe;
    return exact_core_gt(va,a.nv,vb,b.nv,shift_b,a.r,b.r,delta_safe);
}

// Each broad-circle radius includes the error of compiling and rotating its
// center. An uncertain narrow comparison goes to exact dyadic Minkowski geometry.
[[gnu::always_inline]] inline bool prim_pd_gt(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, double delta_safe, double guard, double squared_guard
) noexcept {
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    const double d2 = norm2(dbc);
    const double outer = a.br + b.br - delta_safe;
    if (outer <= 0 || d2 >= outer*outer) return false;
    const double inner = a.r_in_bc + b.r_in_bc - delta_safe;
    if (inner > 0 && d2 < inner*inner) return true;
    if (a.kind == PrimKind::Poly && b.kind == PrimKind::Poly)
        return poly_poly_pd_gt_narrow(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard);
    return prim_pd_gt_mixed(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard,squared_guard);
}

// Exact penetration depth between two general rotated primitives (used for audit & test-pairs)
inline double prims_exact_pd(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    Vec2 shift_b, double guard
) noexcept {
    const double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk && b.kind == PrimKind::Disk) {
        return rsum - norm((vb[0] + shift_b) - va[0]);
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Capsule) {
        return rsum - std::sqrt(dist2_point_segment(va[0] - shift_b, vb[0], vb[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Disk) {
        return rsum - std::sqrt(dist2_point_segment(vb[0] + shift_b, va[0], va[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Capsule) {
        const double core=cap_core_depth(va[0],va[1]-va[0],vb[0]+shift_b,vb[1]-vb[0],
                                         1/norm(va[1]-va[0]),1/norm(vb[1]-vb[0]));
        if (std::abs(core)<=guard) return std::numeric_limits<double>::quiet_NaN();
        if (core>0.0) return rsum+core;
        return rsum - std::sqrt(dist2_segment_segment(va[0],va[1],vb[0]+shift_b,vb[1]+shift_b));
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Poly) {
        return disk_poly_exact_pd(va[0], a.r, b, vb, nb, shift_b,guard);
    } else if (a.kind == PrimKind::Poly && b.kind == PrimKind::Disk) {
        return disk_poly_exact_pd(vb[0] + shift_b, b.r, a, va, na, {0.0, 0.0},guard);
    } else {
        return poly_poly_exact_pd(a, va, na, b, vb, nb, shift_b,guard);
    }
}

[[gnu::noinline]] inline bool exact_shape_gt(const UnionShape& sh, const RotatedTemplate& a,
                         const PlacedParticle& b, const PoseShift& shift, const double* delta) {
    const size_t m=sh.prims.size();
    for (size_t i=0;i<m;++i) for (size_t j=0;j<m;++j) {
        const double threshold=delta ? delta[i] : 0.0;
        if (sh.all_disks) {
            if (exact_disk_gt({a.rx[i],a.ry[i]}, {b.rot_tpl.rx[j],b.rot_tpl.ry[j]},
                              shift, sh.d_r[i],sh.d_r[j],threshold)) return true;
        } else if (sh.all_capsules) {
            const auto& ca=a.caps[i];
            const auto& cb=b.rot_tpl.caps[j];
            const Vec2 va[]={ca.v0,ca.v1}, vb[]={cb.v0,cb.v1};
            if (exact_core_gt(va,sh.c_is_disk[i]?1:2,vb,sh.c_is_disk[j]?1:2,
                              shift,sh.c_r[i],sh.c_r[j],threshold)) return true;
        } else {
            const auto& ma=a.meta[i];
            const auto& mb=b.rot_tpl.meta[j];
            if (exact_core_gt(a.verts.data()+ma.v_off,ma.nv,b.rot_tpl.verts.data()+mb.v_off,
                              mb.nv,shift,ma.r,mb.r,threshold)) return true;
        }
    }
    return false;
}

// Whole-shape overlap check: probe template A at origin vs placed B shifted by (dx, dy)
inline bool shapes_overlap(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    const PoseShift& shift_b
) noexcept {
    if (sh.extreme_scale) return exact_shape_gt(sh,probe_tpl,pb,shift_b,nullptr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (d2 >= r2max) return false;
    if (sh.r_in > 0.0) {
        const double r2in = 4.0 * sh.r_in * sh.r_in;
        if (d2 < r2in) return true;
    }

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            for (size_t b = 0; b < m; ++b) {
                if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
            }
        }
        return false;
    } else if (sh.all_capsules) {
        const RotCapsule* ca_p = probe_tpl.caps.data();
        const RotCapsule* cb_p = pb.rot_tpl.caps.data();
        const uint8_t* cisd = sh.c_is_disk.data();
        const double* cr = sh.c_r.data();
        const double* cbr = sh.c_br.data();
        auto test_cap_pair = [&](size_t a, size_t b) noexcept -> bool {
            return cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],cbr[a],cbr[b],
                          shift_b,0.0,sh.geom_guard,sh.squared_guard);
        };
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (test_cap_pair(a, b)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                if (test_cap_pair(a, b)) return true;
            }
        }
        return false;
    } else {
        const RotPrimMeta* ma = probe_tpl.meta.data();
        const RotPrimMeta* mb = pb.rot_tpl.meta.data();
        const Vec2* va = probe_tpl.verts.data();
        const Vec2* na = probe_tpl.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const auto& pa = ma[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            const auto& q = mb[b];
                            if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b, 0.0,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = ma[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = mb[b];
                if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                               q, vb + q.v_off, nb + q.n_off, shift_b, 0.0,sh.geom_guard,sh.squared_guard)) return true;
            }
        }
        return false;
    }
}

// Whole-shape conservative voxel elimination check:
// returns true iff there exists component pair (a, b) with PD(K_a, K_b) > delta_safe[a]
// (delta_safe_arr is indexed in sh.cluster_order; cluster_min_delta has per-cluster min).
inline bool particle_eliminates_voxel(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    const PoseShift& shift_b,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double col_in_elim2
) noexcept {
    if (sh.extreme_scale) return exact_shape_gt(sh,probe_tpl,pb,shift_b,delta_safe_arr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (d2 >= r2max) return false;
    if (col_in_elim2 > 0.0 && d2 < col_in_elim2) return true;

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a], da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],da_safe,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],da_safe,sh.squared_guard)) return true;
            }
        }
        return false;
    } else if (sh.all_capsules) {
        const RotCapsule* ca_p = probe_tpl.caps.data();
        const RotCapsule* cb_p = pb.rot_tpl.caps.data();
        const uint8_t* cisd = sh.c_is_disk.data();
        const double* cr = sh.c_r.data();
        const double* cbr = sh.c_br.data();
        auto test_cap_elim = [&](size_t a, size_t b, double da_safe) noexcept -> bool {
            return cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],cbr[a],cbr[b],
                          shift_b,da_safe,sh.geom_guard,sh.squared_guard);
        };
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (test_cap_elim(a, b, da_safe)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                if (test_cap_elim(a, b, da_safe)) return true;
            }
        }
        return false;
    } else {
        const RotPrimMeta* ma = probe_tpl.meta.data();
        const RotPrimMeta* mb = pb.rot_tpl.meta.data();
        const Vec2* va = probe_tpl.verts.data();
        const Vec2* na = probe_tpl.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const auto& pa = ma[a];
                        const double da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            const auto& q = mb[b];
                            if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b, da_safe,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = ma[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = mb[b];
                if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                               q, vb + q.v_off, nb + q.n_off, shift_b, da_safe,sh.geom_guard,sh.squared_guard)) return true;
            }
        }
        return false;
    }
}

// Exact max pair PD over all component pairs (a, b) (independent audit / test-pairs path)
inline double shapes_max_pd(
    const UnionShape& sh,
    const RotatedTemplate& tpl_a,
    const PlacedParticle& pb,
    const PoseShift& shift_b
) noexcept {
    const double dx=shift_b.x, dy=shift_b.y;
    const size_t m = sh.prims.size();
    double best = -1e300;
    if (sh.all_disks) {
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                const double r=sh.d_r[a]+sh.d_r[b];
                const Vec2 diff={(pb.rot_tpl.rx[b]+dx)-tpl_a.rx[a],(pb.rot_tpl.ry[b]+dy)-tpl_a.ry[a]};
                const double reach=r-best+sh.geom_guard;
                const double dd=norm2(diff);
                if (reach<=0.0 || dd>reach*reach) continue;
                double pd = r-(sh.extreme_scale ? norm(diff) : std::sqrt(dd));
                if (std::abs(pd)<=sh.geom_guard) {
                    // Rationalize r-d to avoid rounding a positive grazing depth
                    // down to zero. The sign and numerator are exact dyadics.
                    const auto t=exact_shift(shift_b);
                    const Dyad x=t.x+pb.rot_tpl.rx[b]-tpl_a.rx[a];
                    const Dyad y=t.y+pb.rot_tpl.ry[b]-tpl_a.ry[a];
                    const Dyad rad=Dyad(sh.d_r[a])+sh.d_r[b];
                    const Dyad gap=rad*rad-x*x-y*y;
                    const long double sum=rad.convert_to<long double>()+
                        std::hypot(x.convert_to<long double>(),y.convert_to<long double>());
                    pd=static_cast<double>(gap.convert_to<long double>()/sum);
                }
                if (pd > best) best = pd;
            }
        }
    } else if (sh.all_capsules) {
        for (size_t a = 0; a < m; ++a) {
            const auto& ca = tpl_a.caps[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& cb = pb.rot_tpl.caps[b];
                // A pair of circumscribed circles bounds this component PD.
                // The bound can prune only when it cannot improve the maximum.
                const double reach=sh.c_br[a]+sh.c_br[b]-best;
                if (reach<=0.0 || norm2((cb.bc+shift_b)-ca.bc)>reach*reach) continue;
                const bool disks=sh.c_is_disk[a] || sh.c_is_disk[b];
                const double core=disks ? 0.0 : cap_core_depth(ca.v0,ca.e,cb.v0+shift_b,cb.e,
                                                               ca.inv_len,cb.inv_len);
                if ((!disks && std::abs(core)<=sh.geom_guard) || sh.extreme_scale) {
                    const Vec2 av[]={ca.v0,ca.v1}, bv[]={cb.v0,cb.v1};
                    best=std::max(best,exact_metric_pd(av,sh.c_is_disk[a]?1:2,bv,sh.c_is_disk[b]?1:2,
                                                       shift_b,sh.c_r[a],sh.c_r[b]));
                    continue;
                }
                double sd=core;
                if (!(core>0.0)) {
                    const double d0=dist2_point_segment_pre(cb.v0+shift_b,ca.v0,ca.e,ca.inv_ee);
                    const double d1=dist2_point_segment_pre(cb.v1+shift_b,ca.v0,ca.e,ca.inv_ee);
                    const double d2=dist2_point_segment_pre(ca.v0-shift_b,cb.v0,cb.e,cb.inv_ee);
                    const double d3=dist2_point_segment_pre(ca.v1-shift_b,cb.v0,cb.e,cb.inv_ee);
                    sd=-std::sqrt(std::min({d0,d1,d2,d3}));
                }
                const double pd=sh.c_r[a]+sh.c_r[b]+sd;
                if (pd > best) best = pd;
            }
        }
    } else {
        const Vec2* va = tpl_a.verts.data();
        const Vec2* na = tpl_a.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = tpl_a.meta[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = pb.rot_tpl.meta[b];
                const double reach=pa.br+q.br-best;
                if (reach<=0.0 || norm2((q.bc+shift_b)-pa.bc)>reach*reach) continue;
                double pd = prims_exact_pd(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b,sh.geom_guard);
                if (!std::isfinite(pd) || sh.extreme_scale)
                    pd=exact_metric_pd(va+pa.v_off,pa.nv,vb+q.v_off,q.nv,shift_b,pa.r,q.r);
                if (pd > best) best = pd;
            }
        }
    }
    return best;
}

// Audit the strict sign separately from the rounded diagnostic depth.
inline bool audit_overlap(const UnionShape& sh, const RotatedTemplate& a,
                         const PlacedParticle& b, const PoseShift& shift, double pd) {
    if (!sh.extreme_scale && std::abs(pd)>sh.geom_guard) return pd>0;
    return exact_shape_gt(sh,a,b,shift,nullptr);
}

// ============================================================================
// Periodic Torus Cell List
// ============================================================================

struct TorusCellList {
    double L = 1.0;
    double half_L = 0.5;
    double inv_cell = 1.0;
    int nc = 1;
    bool use_grid = true;
    int periodic_lim = 0;
    std::vector<int> head;
    std::vector<int> next;
    // Proposals vastly outnumber insertions. Cache the nine neighboring
    // cells in their existing visit order, with their periodic image centers.
    struct Neighbor { double x, y; int pid, slot; };
    std::vector<std::vector<Neighbor>> neighborhoods;

    void init(double box_L, double r_max, size_t max_particles_hint) {
        L = box_L;
        half_L = 0.5 * L;
        double diam = 2.0 * r_max;
        const double cell_sz = diam * 1.02;
        if (L >= 3.0 * cell_sz) {
            use_grid = true;
            nc = static_cast<int>(std::clamp(std::floor(L / cell_sz), 3.0, 256.0));
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc * nc), -1);
            if (nc >= 4) neighborhoods.resize(head.size());
            next.clear();
            next.reserve(max_particles_hint);
            periodic_lim = 0;
        } else {
            use_grid = false;
            nc = 1;
            inv_cell = 1.0 / L;
            head.clear();
            next.clear();
            // Centers lie in one fundamental box, so |k| > diam/L+1
            // cannot give an intersecting image. The bound is dimensionless.
            const double images = std::ceil(diam / L);
            if (!(images < std::numeric_limits<int>::max()-1))
                throw std::runtime_error("Periodic image count exceeds index range");
            periodic_lim = static_cast<int>(images) + 1;
        }
    }

    inline double min_img(double b, double a) const noexcept {
        const double d = b - a;
        if (d > half_L) return (b - L) - a;
        if (d < -half_L) return b + (L - a);
        return d;
    }

    inline double image_delta(double b, double a, int image) const noexcept {
        if (image == -1) return (b - L) - a;
        if (image == 1) return b + (L - a);
        return (b - a) + image * L;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix >= nc) ix = nc - 1;
        if (iy >= nc) iy = nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        int cell = iy * nc + ix;
        if (static_cast<int>(next.size()) <= pid) next.resize(pid + 1, -1);
        next[pid] = head[cell];
        head[cell] = pid;
        if (nc < 4) return;
        for (int slot = 0; slot < 9; ++slot) {
            const int qx = (ix - kCellDX[slot] + nc) % nc;
            const int qy = (iy - kCellDY[slot] + nc) % nc;
            // The last column/row uses a chart centered at the periodic seam.
            // Coordinates shifted by -L lie in [L/2,L] before subtraction,
            // so the cached difference is exact by Sterbenz's lemma.
            auto center = [&](double v, int from, int query) {
                return ((query == nc - 1 && from != 0) || (query == 0 && from == nc - 1))
                    ? v - L : v;
            };
            auto& neighbors = neighborhoods[qy * nc + qx];
            auto pos = std::lower_bound(neighbors.begin(), neighbors.end(), slot,
                [](const Neighbor& n, int value) { return n.slot < value; });
            neighbors.insert(pos, {center(x,ix,qx), center(y,iy,qy), pid, slot});
        }
    }

    inline int find_overlap(
        const UnionShape& sh,
        const std::vector<PlacedParticle>& placed,
        const RotatedTemplate& probe_tpl,
        double x, double y
    ) const noexcept {
        if (use_grid) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        const auto& p = placed[pid];
                        double dx = min_img(p.x, x);
                        double dy = min_img(p.y, y);
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
            }
            return -1;
        } else {
            const int n = static_cast<int>(placed.size());
            for (int pid = 0; pid < n; ++pid) {
                const auto& p = placed[pid];
                for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                    for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                        double dx = image_delta(p.x, x, sx);
                        double dy = image_delta(p.y, y, sy);
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
            }
            // Also check self-overlap with periodic images on tiny boxes!
            PlacedParticle self_p;
            self_p.x = x; self_p.y = y; self_p.rot_tpl = probe_tpl;
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (shapes_overlap(sh, probe_tpl, self_p, {{sx*L,sy*L}, {x,y}, &self_p, L})) return -2;
                }
            }
            return -1;
        }
    }

    // Center-first 3x3 cell visit order: cell (0,0) catches ~70% of overlaps on iteration 0!
    static constexpr int kCellDX[9] = {0, -1, 1, 0, 0, -1, 1, -1, 1};
    static constexpr int kCellDY[9] = {0, 0, 0, -1, 1, -1, -1, 1, 1};

    // Helper: on-demand rotation of a single cluster gA for all_disks / all_capsules
    static inline void build_cluster_slot(
        const UnionShape& sh, double ct, double st, size_t gA, RotatedTemplate& tpl
    ) noexcept {
        const auto& cl = sh.clusters[gA];
        const size_t end = cl.start + cl.count;
        if (sh.all_disks) {
            const double* dcx = sh.d_cx.data();
            const double* dcy = sh.d_cy.data();
            double* trx = tpl.rx.data();
            double* try_ = tpl.ry.data();
            for (size_t i = cl.start; i < end; ++i) {
                trx[i] = dcx[i] * ct - dcy[i] * st;
                try_[i] = dcx[i] * st + dcy[i] * ct;
            }
        } else {
            RotCapsule* dst = tpl.caps.data();
            for (size_t i = cl.start; i < end; ++i) {
                dst[i].v0 = rot(sh.c_v0[i], ct, st);
                dst[i].v1 = rot(sh.c_v1[i], ct, st);
                dst[i].cache_edge();
                dst[i].bc = rot(sh.c_bc[i], ct, st);
            }
        }
    }

    // Overlap check with on-demand lazy cluster rotation (rotates ONLY colliding clusters!)
    static inline bool shapes_overlap_lazy_clusters(
        const UnionShape& sh,
        RotatedTemplate& probe_tpl,
        double ct, double st,
        uint32_t& built_mask,
        const PlacedParticle& pb,
        const PoseShift& shift_b
    ) noexcept {
    const double dx = shift_b.x, dy = shift_b.y;
        const size_t G = sh.clusters.size();
        const Vec2* ca = probe_tpl.cl_c.data();
        const Vec2* cb = pb.rot_tpl.cl_c.data();
        if (sh.all_disks) {
            const double* ax = probe_tpl.rx.data();
            const double* ay = probe_tpl.ry.data();
            const double* bx = pb.rot_tpl.rx.data();
            const double* by = pb.rot_tpl.ry.data();
            const double* dr = sh.d_r.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const uint32_t bit = 1u << gA;
                    if (!(built_mask & bit)) {
                        build_cluster_slot(sh, ct, st, gA, probe_tpl);
                        built_mask |= bit;
                    }
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        } else {
            const RotCapsule* ca_p = probe_tpl.caps.data();
            const RotCapsule* cb_p = pb.rot_tpl.caps.data();
            const uint8_t* cisd = sh.c_is_disk.data();
            const double* cr = sh.c_r.data();
            const double* cbr = sh.c_br.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const uint32_t bit = 1u << gA;
                    if (!(built_mask & bit)) {
                        build_cluster_slot(sh, ct, st, gA, probe_tpl);
                        built_mask |= bit;
                    }
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],
                                       cbr[a],cbr[b],shift_b,0,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
    }

    // Lazy overlap search:
    //  - When r_in > 0: checks 3x3 center distances first (r_in instant reject, 0 cos/sin!)
    //  - When r_in == 0: center-first 3x3 scan with immediate early exit on first overlap!
    //  - For multi-primitive clustered Disk/Capsule shapes: rotates ONLY colliding clusters on demand!
    inline int find_overlap_lazy(
        const UnionShape& sh,
        const std::vector<PlacedParticle>& placed,
        RotatedTemplate& probe_tpl,
        double x, double y, double th,
        double& out_ct, double& out_st,
        bool& tpl_built
    ) const noexcept {
        if (sh.extreme_scale) {
            if (!tpl_built) {
                out_ct=std::cos(th); out_st=std::sin(th);
                build_rotated_template(sh,out_ct,out_st,probe_tpl);
                tpl_built=true;
            }
            return find_overlap(sh,placed,probe_tpl,x,y);
        }
        if (nc >= 4) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;

            const auto& neighborhood = neighborhoods[iy*nc + ix];
            const double probe_x = ix == nc-1 ? x-L : x;
            const double probe_y = iy == nc-1 ? y-L : y;
            const double r2max = 4.0 * sh.r_max * sh.r_max;
            const bool lazy_cl = (sh.use_clusters && (sh.all_disks || sh.all_capsules) &&
                                  sh.clusters.size() <= 32 && !sh.is_centered_disk);

            if (sh.r_in > 0.0) {
                const double r2in = 4.0 * sh.r_in * sh.r_in;
                int cands[64];
                double cdx[64];
                double cdy[64];
                int n_cands = 0;
                bool overflow = false;

                for (const auto& neighbor : neighborhood) {
                    const int pid = neighbor.pid;
                    const double dx = neighbor.x - probe_x;
                    const double dy = neighbor.y - probe_y;
                    double d2 = dx * dx + dy * dy;
                    if (d2 >= r2max) continue;
                    if (d2 < r2in) return pid; // Guaranteed overlap without cos/sin/rotation!
                    if (n_cands < 64) {
                        cands[n_cands] = pid;
                        cdx[n_cands] = dx;
                        cdy[n_cands] = dy;
                        ++n_cands;
                    } else {
                        overflow = true;
                    }
                }
                if (n_cands == 0 && !overflow) return -1;
                if (lazy_cl && !tpl_built && !overflow) {
                    out_ct = std::cos(th);
                    out_st = std::sin(th);
                    const size_t G = sh.clusters.size();
                    const size_t m = sh.prims.size();
                    probe_tpl.cl_c.resize(G);
                    for (size_t g = 0; g < G; ++g) probe_tpl.cl_c[g] = rot(sh.clusters[g].c, out_ct, out_st);
                    if (sh.all_disks) { probe_tpl.rx.resize(m); probe_tpl.ry.resize(m); }
                    else { probe_tpl.caps.resize(m); }
                    uint32_t built_mask = 0;
                    for (int i = 0; i < n_cands; ++i) {
                        if (shapes_overlap_lazy_clusters(
                                sh, probe_tpl, out_ct, out_st, built_mask, placed[cands[i]], {{cdx[i],cdy[i]}, {x,y}, &placed[cands[i]], L})) {
                            return cands[i];
                        }
                    }
                    // Accepted! Complete any remaining unbuilt clusters before returning -1.
                    for (size_t g = 0; g < G; ++g) {
                        if (!(built_mask & (1u << g))) build_cluster_slot(sh, out_ct, out_st, g, probe_tpl);
                    }
                    tpl_built = true;
                    return -1;
                }
                if (!tpl_built) {
                    if (!sh.is_centered_disk) {
                        out_ct = std::cos(th);
                        out_st = std::sin(th);
                        build_rotated_template(sh, out_ct, out_st, probe_tpl);
                    }
                    tpl_built = true;
                }
                for (int i = 0; i < n_cands; ++i) {
                    if (shapes_overlap(sh, probe_tpl, placed[cands[i]], {{cdx[i],cdy[i]}, {x,y}, &placed[cands[i]], L})) {
                        return cands[i];
                    }
                }
                if (!overflow) return -1;
                return find_overlap(sh, placed, probe_tpl, x, y);
            } else {
                // r_in == 0 (frames, C-rings, annuli, ring+satellite): center-first immediate early exit!
                bool cl_inited = false;
                uint32_t built_mask = 0;
                for (const auto& neighbor : neighborhood) {
                    const int pid = neighbor.pid;
                    const auto& p = placed[pid];
                    const double dx = neighbor.x - probe_x;
                    const double dy = neighbor.y - probe_y;
                    if (dx * dx + dy * dy >= r2max) continue;
                    if (lazy_cl && !tpl_built) {
                        if (!cl_inited) {
                            out_ct = std::cos(th);
                            out_st = std::sin(th);
                            const size_t G = sh.clusters.size();
                            const size_t m = sh.prims.size();
                            probe_tpl.cl_c.resize(G);
                            for (size_t g = 0; g < G; ++g) probe_tpl.cl_c[g] = rot(sh.clusters[g].c, out_ct, out_st);
                            if (sh.all_disks) { probe_tpl.rx.resize(m); probe_tpl.ry.resize(m); }
                            else { probe_tpl.caps.resize(m); }
                            cl_inited = true;
                        }
                        if (shapes_overlap_lazy_clusters(
                                sh, probe_tpl, out_ct, out_st, built_mask, p, {{dx,dy}, {x,y}, &p, L})) {
                            return pid;
                        }
                    } else {
                        if (!tpl_built) {
                            if (!sh.is_centered_disk) {
                                out_ct = std::cos(th);
                                out_st = std::sin(th);
                                build_rotated_template(sh, out_ct, out_st, probe_tpl);
                            }
                            tpl_built = true;
                        }
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
                if (cl_inited) {
                    const size_t G = sh.clusters.size();
                    for (size_t g = 0; g < G; ++g) {
                        if (!(built_mask & (1u << g))) build_cluster_slot(sh, out_ct, out_st, g, probe_tpl);
                    }
                    tpl_built = true;
                }
                return -1;
            }
        } else {
            if (!tpl_built) {
                if (!sh.is_centered_disk) {
                    out_ct = std::cos(th);
                    out_st = std::sin(th);
                    build_rotated_template(sh, out_ct, out_st, probe_tpl);
                }
                tpl_built = true;
            }
            return find_overlap(sh, placed, probe_tpl, x, y);
        }
    }

    inline void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y, double search_r,
        std::vector<int>& out_ids
    ) const {
        out_ids.clear();
        if (use_grid) {
            double sr2 = search_r * search_r;
            int rad_cells = static_cast<int>(std::ceil(search_r * inv_cell));
            if (2 * rad_cells + 1 >= nc) {
                const int n = static_cast<int>(placed.size());
                for (int pid = 0; pid < n; ++pid) {
                    double dx = min_img(placed[pid].x, x);
                    double dy = min_img(placed[pid].y, y);
                    if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                }
                return;
            }
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -rad_cells; dy_c <= rad_cells; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -rad_cells; dx_c <= rad_cells; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        double dx = min_img(placed[pid].x, x);
                        double dy = min_img(placed[pid].y, y);
                        if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                    }
                }
            }
        } else {
            const int n = static_cast<int>(placed.size());
            out_ids.reserve(n);
            for (int pid = 0; pid < n; ++pid) out_ids.push_back(pid);
        }
    }
};

// ============================================================================
// Task Definition, Exact 3D Voxel Elimination, and Post-Audit
// ============================================================================

enum class VoxelStrategy : uint8_t {
    Standard = 0,          // Uniform sampling over live cells (default and fallback)
    GlobalClock = 1,   // Global clock and joint cell elimination
    IndexedClock = 2,    // Immediate revisits using a spatial index
    SingleOwnerClock = 3,    // Global clock without mixed two-owner certificates
};

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 36.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 108;
    size_t max_active_voxels = 16000000;
    bool dump_poses = false;
    bool verify_overlap = true;
    VoxelStrategy voxel_strategy = VoxelStrategy::Standard;
};

struct Voxel {
    double xc;
    double yc;
    double tc;
};

struct SimResult {
    std::string label;
    std::string shape_id;
    double L = 0.0;
    uint64_t seed = 0;
    std::string endpoint_status;
    std::string requested_voxel_strategy = "standard";
    std::string actual_voxel_strategy = "standard";
    bool voxel_strategy_fallback = false;
    std::string voxel_strategy_fallback_reason;
    int prefill_accepted = 0;
    double prefill_coverage = 0.0;
    uint64_t prefill_proposals = 0;
    uint64_t prefill_cached_rejections = 0;
    double prefill_wall_s = 0.0;
    int voxel_inserted = 0;
    int final_accepted = 0;
    double final_coverage = 0.0;
    uint64_t voxel_proposals = 0;
    double voxel_wall_s = 0.0;
    double total_wall_s = 0.0;
    uint64_t surviving_voxels = 0;
    double residual_voxel_fraction = 0.0;
    uint64_t peak_voxels = 0;
    uint64_t cover_checks = 0, covered_voxels = 0;
    int final_voxel_level = 0;
    int overlap_pairs = -1;
    double max_pair_pd = 0.0;
    double tau_90 = 0.0;
    double tau_95 = 0.0;
    double tau_98 = 0.0;
    double tau_99 = 0.0;
    double tau_995 = 0.0;
    double tau_last = 0.0;
    std::vector<std::pair<double, double>> tau_curve;
    std::vector<std::array<double, 3>> poses;
    std::vector<double> arrival_taus;
    std::vector<int> pose_species;
    int n_L = 0;
    int n_R = 0;
};

inline double fill_delta_safe_array(
    const UnionShape& sh,
    double hx, double hy, double ht,
    std::vector<double>& out_delta,
    std::vector<double>& out_cluster_min, double center_guard = 0.0
) {
    const size_t m = sh.prims.size();
    out_delta.resize(m);
    double h_xy = std::hypot(hx, hy);
    h_xy += roundoff(h_xy) + center_guard;
    // On [0,pi/2], the Taylor polynomial ending at x^9 is an upper
    // bound on sin(x). At larger widths the chord never exceeds 2R.
    const double x=0.5*ht, x2=x*x;
    double chord=2.0;
    if (x < HALF_PI) {
        chord=2*x*(1+x2*(-1.0/6+x2*(1.0/120+x2*(-1.0/5040+x2/362880))));
        chord+=roundoff(chord);
    }
    for (size_t k = 0; k < m; ++k) {
        const double raw=h_xy+sh.prims[sh.cluster_order[k]].r_core*chord;
        out_delta[k]=raw+roundoff(raw)+sh.geom_guard;
    }
    if (sh.use_clusters) {
        const size_t G = sh.clusters.size();
        out_cluster_min.resize(G);
        for (size_t g = 0; g < G; ++g) {
            const auto& cl = sh.clusters[g];
            double mn = out_delta[cl.start];
            for (size_t t = 1; t < cl.count; ++t) {
                if (out_delta[cl.start + t] < mn) mn = out_delta[cl.start + t];
            }
            out_cluster_min[g] = mn;
        }
    } else {
        out_cluster_min.clear();
    }
    if (sh.extreme_scale) return -1.0;
    double col_in_elim = 2.0 * sh.r_in - h_xy - sh.geom_guard;
    return (col_in_elim > 0.0) ? (col_in_elim * col_in_elim) : -1.0;
}

inline bool check_voxel_killed_by_list(
    const UnionShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedTemplate& probe_tpl,
    double xc, double yc,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double col_in_elim2,
    int& hint_killer,
    int min_pid = 0
) noexcept {
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            double dx = grid.min_img(p.x, xc);
            double dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            double dx = grid.min_img(p.x, xc);
            double dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    } else {
        for (int pid : nbs) {
            if (pid < min_pid) continue;
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    double dx = grid.image_delta(p.x, xc, sx);
                    double dy = grid.image_delta(p.y, yc, sy);
                    if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                        hint_killer = pid;
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

// Independently enclose sin/cos of a represented angle. At |t|<=7/8
// the first omitted term after k=11 is <1/24!. Each term uses <=34
// long-double rounding steps including the recurrence, then <=12 additions
// with sum of absolute terms <2. Initial component error <100u_L.
// Three doublings give error <= 4E+8u_L per step, hence <6700u_L.
// For a 64-bit significand this is <2 binary64 epsilons. Allow one more
// epsilon for conversion, then require the supplied rotation within 8 eps.
inline bool cover_rotation_bound(double angle,const PlacedParticle* pose=nullptr) {
    if constexpr (std::numeric_limits<long double>::digits<64) return false;
    if (!(std::abs(angle)<=7)) return false;
    struct Entry { uint64_t bits=0; double c=0,s=0; bool set=false,libm_ok=false; };
    static thread_local std::array<Entry,1024> cache{};
    const auto bits=std::bit_cast<uint64_t>(angle);
    auto& e=cache[(bits^(bits>>17)^(bits>>37))&(cache.size()-1)];
    constexpr double eps=8*std::numeric_limits<double>::epsilon();
    if (!e.set || e.bits!=bits) {
        const long double t=static_cast<long double>(angle)/8, xx=-t*t;
        long double ct=1,st=t,c=ct,s=st;
        for (int k=1;k<=11;++k) {
            ct*=xx/((2*k-1)*(2*k)); st*=xx/((2*k)*(2*k+1));
            c+=ct; s+=st;
        }
        for (int k=0;k<3;++k) {
            const long double next_s=2*s*c;
            c=c*c-s*s; s=next_s;
        }
        e.bits=bits; e.set=true; e.c=static_cast<double>(c); e.s=static_cast<double>(s);
        e.libm_ok=std::abs(e.c-std::cos(angle))<=eps && std::abs(e.s-std::sin(angle))<=eps;
    }
    return pose ? (std::abs(e.c-pose->ct)<=eps && std::abs(e.s-pose->st)<=eps) : e.libm_ok;
}

// A strict affine lower bound m + n·z for one support margin, with normalized
// translation and angle z in [-1,1]^3. All facets of one owner must be positive.
struct CoverPlane {
    std::array<double,3> n;
    double m;
};
struct CoverOwner {
    std::array<CoverPlane,4> cuts;
    int count=0;
};

// For a particular choice of one failed facet per owner, a nonnegative
// combination that is positive on the entire box contradicts simultaneous
// failure. Only the final inequality certifies coverage: the cofactor weights
// below are merely floating-point suggestions and need not be accurate null
// vectors. A failed search always keeps the voxel.
inline bool positive_combination(const CoverPlane* const* p, const double* weights,int k) {
    const double sign=weights[0]>=0 ? 1 : -1;
    double m=0, x=0,y=0,t=0, scale=0;
    for (int i=0;i<k;++i) {
        const double w=sign*weights[i];
        if (!(w>=0)) return false;
        m+=w*p[i]->m; x+=w*p[i]->n[0]; y+=w*p[i]->n[1]; t+=w*p[i]->n[2];
        scale+=w; // Each normalized |n_j| <= 1 and |m| <= 4.
    }
    // k<=4 multiplies and additions per output: gamma_8<9u. The
    // componentwise absolute sum is <=7*sum(w), and the final L1
    // comparison adds at most 4u*sum(w). 8*256u exceeds this budget,
    // including the error in the computed scale and subnormal products.
    return m>std::abs(x)+std::abs(y)+std::abs(t)+roundoff(8*scale);
}

inline double det3(const CoverPlane& a,const CoverPlane& b,const CoverPlane& c) {
    return a.n[0]*(b.n[1]*c.n[2]-b.n[2]*c.n[1])+
           a.n[1]*(b.n[2]*c.n[0]-b.n[0]*c.n[2])+
           a.n[2]*(b.n[0]*c.n[1]-b.n[1]*c.n[0]);
}

inline bool cover_contradiction(const CoverPlane* const* selected,int depth) {
    const auto* d=selected[depth-1];
    for (int i=0;i+1<depth;++i) {
        const auto* a=selected[i];
        const CoverPlane* p2[]={a,d};
        for (int h=0;h<3;++h) {
            const double w[]={d->n[h],-a->n[h]};
            if (positive_combination(p2,w,2)) return true;
        }
        for (int j=i+1;j+1<depth;++j) {
            const auto* b=selected[j];
            const CoverPlane* p3[]={a,b,d};
            for (int u=0;u<3;++u) {
                const int v=(u+1)%3;
                const double w[]={b->n[u]*d->n[v]-b->n[v]*d->n[u],
                                  d->n[u]*a->n[v]-d->n[v]*a->n[u],
                                  a->n[u]*b->n[v]-a->n[v]*b->n[u]};
                if (positive_combination(p3,w,3)) return true;
            }
            for (int l=j+1;l+1<depth;++l) {
                const auto* c=selected[l];
                const CoverPlane* p4[]={a,b,c,d};
                const double w[]={det3(*b,*c,*d),-det3(*a,*c,*d),
                                  det3(*a,*b,*d),-det3(*a,*b,*c)};
                if (positive_combination(p4,w,4)) return true;
            }
        }
    }
    return false;
}

inline bool all_failures_excluded(const CoverOwner* owners,int n,int i,
                                  const CoverPlane** chosen,int& budget) {
    if (i==n || --budget<0) return false;
    for (int k=0;k<owners[i].count;++k) {
        chosen[i]=&owners[i].cuts[k];
        if (!cover_contradiction(chosen,i+1) &&
            !all_failures_excluded(owners,n,i+1,chosen,budget)) return false;
    }
    return true;
}

// Add one sufficient open halfspace. An empty list after successful
// insertion means every facet of this owner holds on the whole box.
inline bool add_cover_plane(CoverOwner& owner,double m,double x,double y,double z) {
    const double range=std::abs(x)+std::abs(y)+std::abs(z);
    if (!std::isfinite(m) || !std::isfinite(range)) return false;
    if (m>range) return true;
    if (!(m+range>0) || owner.count==static_cast<int>(owner.cuts.size())) return false;
    const double scale=std::max({std::abs(x),std::abs(y),std::abs(z)});
    if (!(scale>0)) return false;
    owner.cuts[owner.count++]={{x/scale,y/scale,z/scale},m/scale-roundoff(8.0)};
    return true;
}

// Forbidden relative translations form B + (-R_theta A) + disk(ra+rb).
// Replace the rounding disk by an inscribed diamond whose tip lies on the
// weakest core normal. Its facets and the edges of A and B give the COMPLETE
// normal list of this smaller Minkowski polygon, including at rounded corners.
// For each normal choose support vertices at the voxel midpoint. Keeping those
// vertices yields a lower bound even when the maximizing vertex changes.
inline bool polygon_cover_owner(const UnionShape& sh,
                                const RotPrimMeta& a,const Vec2* va,const Vec2* na,
                                const RotPrimMeta& b,const Vec2* vb,const Vec2* nb,
                                Vec2 shift,double hx,double hy,double ht,double center_guard,
                                CoverOwner& owner) {
    struct Facet { Vec2 n; double m,slope; bool rotates; };
    std::array<Facet,2*MAX_POLY_VERTS+4> facets;
    int count=0;
    Vec2 weakest{};
    double minimum=std::numeric_limits<double>::infinity();
    auto add=[&](Vec2 n,Vec2 pa,Vec2 pb,bool rotates) {
        const Vec2 target=shift+pb;
        const double m=dot(n,target-pa);
        // n(theta)·(-R_theta pa) is constant on a rotating probe facet.
        const double slope=rotates ? cross(n,target) : -cross(pa,n);
        facets[count++]={n,m,slope,rotates};
        if (m<minimum) { minimum=m; weakest=n; }
    };
    for (int i=0;i<a.nv;++i) {
        const Vec2 n{-na[i].x,-na[i].y};
        add(n,va[i],support_pt(vb,b.nv,n),true);
    }
    for (int i=0;i<b.nv;++i) {
        const Vec2 n=nb[i];
        add(n,support_pt(va,a.nv,{-n.x,-n.y}),vb[i],false);
    }
    const double rad=std::max(0.0,(a.r+b.r)-roundoff(a.r+b.r));
    const double tilt=ht*(std::abs(shift.x)+std::abs(shift.y)+2*sh.r_max+hx+hy);
    if (minimum+rad+hx+hy+tilt<0) return false; // Omitting an owner is always safe.
    Vec2 tip{},side{};
    if (rad>0) {
        const double nn=norm2(weakest);
        if (!(nn>0.99 && nn<1.01)) return false;
        tip=(rad/norm(weakest))*weakest;
        side={-tip.y,tip.x};
        // The two diagonals bound the diamond. Use unit normal directions;
        // the scale of tip is already smaller than the represented radius.
        constexpr double c=std::numbers::sqrt2_v<double>/2;
        const Vec2 u=(1/norm(weakest))*weakest;
        const Vec2 n0{c*(u.x-u.y),c*(u.x+u.y)}, n1{-n0.y,n0.x};
        for (Vec2 n : {n0,n1,Vec2{-n0.x,-n0.y},Vec2{-n1.x,-n1.y}})
            add(n,support_pt(va,a.nv,{-n.x,-n.y}),support_pt(vb,b.nv,n),false);
    }
    // Taylor's remainder for any rotated vector v is <= |v|*ht^2/2.
    // A rotating normal against variable translation costs an additional
    // ht*(hx+hy). The extra guard covers transformed vertices, normalized
    // normals, rounded center subtraction and summation at the represented scale.
    const double spatial=hx+hy;
    const double limit=std::abs(shift.x)+std::abs(shift.y)+2*sh.r_max;
    // Stored normals rotate the original (untranslated) body edges. This
    // avoids using normals of differences between nearly coincident rounded
    // world vertices. The ideal convex body and the stored vertex hull have
    // Hausdorff discrepancy <=32 eps * r_max by the checked trig bound,
    // two multiply-adds per vertex, and the same bound for every support.
    // A support evaluation is a maximum, so its error is independent of
    // vertex count. 8*256u covers rotation, normal and support errors plus
    // evaluation of the linear coefficients and Taylor remainder.
    const double slack=0.5*ht*ht*limit+ht*spatial+center_guard+
                       roundoff(8*(limit+spatial+center_guard)*(1+ht)*(1+ht));
    owner.count=0;
    for (int i=0;i<count;++i) {
        const auto& f=facets[i];
        const double t=dot(f.n,tip), v=dot(f.n,side);
        const Vec2 q=std::abs(t)>=std::abs(v) ? (t>=0 ? tip : -1.0*tip) :
                                                (v>=0 ? side : -1.0*side);
        const double m=f.m+dot(f.n,q)-slack;
        const double x=-f.n.x*hx, y=-f.n.y*hy;
        const double z=ht*(f.slope+(f.rotates ? cross(f.n,q) : 0.0));
        if (!add_cover_plane(owner,m,x,y,z)) return false;
    }
    return true;
}

struct CoverCore {
    const Vec2* vertices;
    int nv;
    Vec2 center;
    double bound,r;
};

inline CoverCore cover_core(const UnionShape& sh,const RotatedTemplate& tpl,size_t i,Vec2* buffer) {
    if (sh.all_disks) {
        buffer[0]={tpl.rx[i],tpl.ry[i]};
        return {buffer,1,buffer[0],sh.d_r[i],sh.d_r[i]};
    }
    if (sh.all_capsules) {
        const auto& k=tpl.caps[i];
        buffer[0]=k.v0; buffer[1]=k.v1;
        return {buffer,sh.c_is_disk[i]?1:2,k.bc,sh.c_br[i],sh.c_r[i]};
    }
    const auto& k=tpl.meta[i];
    return {tpl.verts.data()+k.v_off,k.nv,k.bc,k.br,k.r};
}

inline Vec2 projected_material_point(Vec2 point,Vec2 start,Vec2 end) {
    const Vec2 e=end-start;
    const double ee=norm2(e);
    const double t=ee>0 ? std::clamp(dot(point-start,e)/ee,0.0,1.0) : 0;
    // Whatever the quality of the projected parameter, a clamped convex
    // combination is an actual material point up to interpolation roundoff.
    return start+t*e;
}

// Choose material points of disk/segment/convex cores. Endpoints, projected
// edges and interior segment crossings are only witness proposals. The proof
// uses membership in the convex cores, irrespective of nearest-point accuracy.
inline bool material_ball_owner(const UnionShape& sh,const CoverCore& a,const CoverCore& b,
                                Vec2 shift,double hx,double hy,double ht,double guard,CoverOwner& owner) {
    const double r=a.r+b.r;
    if (!(r>0.0)) return false;
    Vec2 pa=a.vertices[0],pb=b.vertices[0];
    double best=norm2(shift+pb-pa);
    auto try_points=[&](Vec2 ap,Vec2 bp) {
        const double d2=norm2(shift+bp-ap);
        if (d2<best) { best=d2; pa=ap; pb=bp; }
    };
    const int ea=a.nv>2 ? a.nv : 1, eb=b.nv>2 ? b.nv : 1;
    if (a.nv+b.nv>2) for (int i=0;i<ea;++i) for (int j=0;j<eb;++j) {
        const Vec2 a0=a.vertices[i], a1=a.vertices[(i+1)%a.nv];
        const Vec2 b0=b.vertices[j], b1=b.vertices[(j+1)%b.nv];
        if (b.nv>1) {
            try_points(a0,projected_material_point(a0-shift,b0,b1));
            if (a.nv==2) try_points(a1,projected_material_point(a1-shift,b0,b1));
        }
        if (a.nv>1) {
            try_points(projected_material_point(shift+b0,a0,a1),b0);
            if (b.nv==2) try_points(projected_material_point(shift+b1,a0,a1),b1);
        }
        if (a.nv>1 && b.nv>1) {
            const Vec2 da=a1-a0, db=b1-b0, v=shift+b0-a0;
            const double det=cross(da,db);
            if (det!=0) {
                const double t=cross(v,db)/det, u=cross(v,da)/det;
                if (t>=0 && t<=1 && u>=0 && u<=1) try_points(a0+t*da,b0+u*db);
            }
        }
    }
    const Vec2 d=(shift+pb)-pa;
    const double lever=norm(pa), step=std::hypot(hx,hy)+ht*lever;
    const double L=std::abs(shift.x)+std::abs(shift.y)+4*sh.r_max+step;
    // For z=(dx,dy) and angle increment t, write
    // d_true = d - z - t*J*pa + e, with |e| <= ht²|pa|/2 + guard.
    // The guard also charges the interpolation and trig errors of both
    // material points. Shrink R first, then lower-bound R²-|d-z-tJpa|²
    // by its affine part minus the upper bound on |z+tJpa|².
    const double inner=r-0.5*ht*ht*lever-guard-roundoff(8*L*(1+ht)*(1+ht));
    if (!(inner>0)) return false;
    const double m=inner*inner-norm2(d)-step*step-roundoff(16*L*L);
    owner.count=0;
    return add_cover_plane(owner,m,2*d.x*hx,2*d.y*hy,2*cross(pa,d)*ht);
}

inline bool multi_owner_covers_voxel(const UnionShape& sh,const TorusCellList& grid,
                                    const std::vector<PlacedParticle>& placed,const std::vector<int>& nbs,
                                    const RotatedTemplate& probe,const Voxel& v,
                                    double hx,double hy,double ht,double center_guard) {
    if (sh.extreme_scale || !grid.use_grid) return false;
    if (!(hx>=0 && hy>=0 && ht>=0 && center_guard>=0 &&
          std::isfinite(hx+hy+ht+center_guard))) return false;
    if (!sh.is_centered_disk && !cover_rotation_bound(v.tc)) return false;
    std::array<CoverOwner,7> owners;
    int n=0, attempts=0;
    const size_t m=sh.prims.size(), groups=sh.use_clusters ? sh.clusters.size() : 1;
    const double sweep=hx+hy+ht*sh.r_core_max+center_guard;
    for (int pid:nbs) {
        const auto& b=placed[pid];
        if (!sh.is_centered_disk && !cover_rotation_bound(b.theta,&b)) continue;
        const Vec2 shift{grid.min_img(b.x,v.xc),grid.min_img(b.y,v.yc)};
        for (size_t g=0;g<groups;++g) for (size_t h=0;h<groups;++h) {
            size_t a0=0,a1=m,b0=0,b1=m;
            if (sh.use_clusters) {
                const auto& ca=sh.clusters[g]; const auto& cb=sh.clusters[h];
                const double reach=ca.R+cb.R+sweep;
                if (norm2(shift+b.rot_tpl.cl_c[h]-probe.cl_c[g])>reach*reach) continue;
                a0=ca.start; a1=a0+ca.count; b0=cb.start; b1=b0+cb.count;
            }
            for (size_t i=a0;i<a1;++i) {
                Vec2 abuf[2];
                const auto ca=cover_core(sh,probe,i,abuf);
                for (size_t j=b0;j<b1;++j) {
                    Vec2 bbuf[2];
                    const auto cb=cover_core(sh,b.rot_tpl,j,bbuf);
                    const double reach=ca.bound+cb.bound+sweep;
                    if (norm2(shift+cb.center-ca.center)>reach*reach) continue;
                    if (++attempts>128) goto finish;
                    CoverOwner owner{};
                    bool possible;
                    if (ca.nv>2 && cb.nv>2) {
                        const auto& ma=probe.meta[i]; const auto& mb=b.rot_tpl.meta[j];
                        possible=polygon_cover_owner(sh,ma,ca.vertices,probe.norms.data()+ma.n_off,
                            mb,cb.vertices,b.rot_tpl.norms.data()+mb.n_off,shift,hx,hy,ht,center_guard,owner);
                    } else {
                        possible=material_ball_owner(sh,ca,cb,shift,hx,hy,ht,center_guard,owner);
                    }
                    if (!possible) continue;
                    if (owner.count==0) return true;
                    owners[n++]=owner;
                    if (n==static_cast<int>(owners.size())) goto finish;
                }
            }
        }
    }
finish:
    if (n<2) return false;
    const CoverPlane* chosen[7];
    int budget=128;
    return all_failures_excluded(owners.data(),n,0,chosen,budget);
}

// For a fixed primitive pair and periodic image, translations with PD > d
// form the interior of a convex configuration obstacle eroded by B_d. If
// this set contains all four rectangle corners, it contains their convex
// hull. Rotation of the probe core then costs at most R_core * min(ht,2).
// The primitive pair and image must stay the same over all four tests.
inline bool corner_owner_covers(const UnionShape& sh, const TorusCellList& grid,
                                const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
                                const RotatedTemplate& probe, const Voxel& v,
                                double hx, double hy, double ht, double center_guard) {
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0)) return false;
    const double inf = std::numeric_limits<double>::infinity();
    const double x[] = {std::nextafter(v.xc-hx, -inf), std::nextafter(v.xc+hx, inf)};
    const double y[] = {std::nextafter(v.yc-hy, -inf), std::nextafter(v.yc+hy, inf)};
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) ||
        !std::isfinite(y[0]) || !std::isfinite(y[1])) return false;
    const size_t m = sh.prims.size();
    const double ht_clamped = std::min(ht, 2.0);
    double delta_buf[16];
    std::vector<double> delta_vec;
    double* prim_delta = delta_buf;
    if (m > 16) { delta_vec.resize(m); prim_delta = delta_vec.data(); }
    for (size_t i = 0; i < m; ++i) {
        const double sweep = sh.prims[sh.cluster_order[i]].r_core * ht_clamped;
        const double d = sweep + center_guard + sh.geom_guard;
        prim_delta[i] = d + roundoff(d);
    }
    const bool use_cl = (sh.use_clusters && !sh.extreme_scale);

    for (int pid : nbs) {
        const auto& p = placed[pid];
        const auto& b = p.rot_tpl;
        auto nearest = [&](double a) { return a > grid.half_L ? -1 : a < -grid.half_L ? 1 : 0; };
        const int ix = nearest(p.x-v.xc), iy = nearest(p.y-v.yc);
        const int lim = grid.periodic_lim;
        for (int sx = grid.use_grid ? ix : -lim; sx <= (grid.use_grid ? ix : lim); ++sx) {
            for (int sy = grid.use_grid ? iy : -lim; sy <= (grid.use_grid ? iy : lim); ++sy) {
                std::array<PoseShift, 4> corners;
                int k = 0;
                for (double xc : x) for (double yc : y)
                    corners[k++] = {{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)},
                                    {xc, yc}, &p, grid.L};
                auto pair_covers = [&](size_t i, size_t j, double delta) {
                    auto covered = [&](const PoseShift& shift) {
                        if (sh.all_disks) {
                            const Vec2 a0{probe.rx[i], probe.ry[i]}, b0{b.rx[j], b.ry[j]};
                            if (sh.extreme_scale)
                                return exact_disk_gt(a0,b0,shift,sh.d_r[i],sh.d_r[j],delta);
                            return disk_gt(a0,b0,shift,sh.d_r[i],sh.d_r[j],delta,sh.squared_guard);
                        }
                        if (sh.all_capsules) {
                            const auto& a0 = probe.caps[i];
                            const auto& b0 = b.caps[j];
                            if (sh.extreme_scale) {
                                const Vec2 va[]{a0.v0,a0.v1}, vb[]{b0.v0,b0.v1};
                                return exact_core_gt(va,sh.c_is_disk[i]?1:2,vb,sh.c_is_disk[j]?1:2,
                                                     shift,sh.c_r[i],sh.c_r[j],delta);
                            }
                            return cap_gt(a0,b0,sh.c_is_disk[i],sh.c_is_disk[j],sh.c_r[i],sh.c_r[j],
                                          sh.c_br[i],sh.c_br[j],shift,delta,sh.geom_guard,sh.squared_guard);
                        }
                        const auto& ma = probe.meta[i];
                        const auto& mb = b.meta[j];
                        const auto *va = probe.verts.data()+ma.v_off, *vb = b.verts.data()+mb.v_off;
                        if (sh.extreme_scale)
                            return exact_core_gt(va,ma.nv,vb,mb.nv,shift,ma.r,mb.r,delta);
                        return prim_pd_gt(ma,va,probe.norms.data()+ma.n_off,mb,vb,b.norms.data()+mb.n_off,
                                          shift,delta,sh.geom_guard,sh.squared_guard);
                    };
                    return std::all_of(corners.begin(), corners.end(), covered);
                };
                if (use_cl) {
                    const size_t G = sh.clusters.size();
                    for (size_t gA = 0; gA < G; ++gA) {
                        const auto& clA = sh.clusters[gA];
                        const double rA = clA.R;
                        const Vec2 cA = probe.cl_c[gA];
                        for (size_t gB = 0; gB < G; ++gB) {
                            const auto& clB = sh.clusters[gB];
                            const double cR = rA + clB.R;
                            const double cdx = (b.cl_c[gB].x + corners[0].x) - cA.x;
                            const double cdy = (b.cl_c[gB].y + corners[0].y) - cA.y;
                            if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                            const size_t a1 = clA.start + clA.count;
                            const size_t b1 = clB.start + clB.count;
                            for (size_t i = clA.start; i < a1; ++i) {
                                const double delta = prim_delta[i];
                                if (!std::isfinite(delta)) continue;
                                for (size_t j = clB.start; j < b1; ++j) {
                                    if (pair_covers(i, j, delta)) return true;
                                }
                            }
                        }
                    }
                } else {
                    for (size_t i = 0; i < m; ++i) {
                        const double delta = prim_delta[i];
                        if (!std::isfinite(delta)) continue;
                        for (size_t j = 0; j < m; ++j) {
                            if (pair_covers(i, j, delta)) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

struct ProofBox {
    Voxel center;
    std::array<double, 3> half;
};

inline double pose_coordinate(const Voxel& v, int axis) {
    if (axis == 0) return v.xc;
    if (axis == 1) return v.yc;
    return v.tc;
}

inline int longest_axis(const std::array<double,3>& half, double lever) {
    const int spatial = half[0] >= half[1] ? 0 : 1;
    return lever * half[2] > half[spatial] ? 2 : spatial;
}

struct LocalCover {
    const UnionShape& sh;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    std::vector<int> neighbors;
    std::vector<double> deltas, cluster_deltas;
    RotatedTemplate probe;
    uint64_t cached_tc_bits = ~0ULL;
    bool has_cached_tc = false;

    LocalCover(const UnionShape& shape, const TorusCellList& cells,
               const std::vector<PlacedParticle>& particles, double guard)
        : sh(shape), grid(cells), placed(particles), base_guard(guard) {}

    bool prove(const ProofBox& box, int& budget, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        // Enclose the displacement from rounding each private split center, in
        // addition to the error already carried by the global subdivision.
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI*sh.r_core_max);
        const double reach = 2*sh.r_max + std::hypot(hx, hy);
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (!sh.is_centered_disk) {
            if (!cover_rotation_bound(v.tc)) return false;
            std::erase_if(neighbors, [&](int pid) {
                return !cover_rotation_bound(placed[pid].theta, &placed[pid]);
            });
        }
        if (neighbors.empty()) return false;
        const uint64_t tc_bits = std::bit_cast<uint64_t>(v.tc);
        if (!has_cached_tc || tc_bits != cached_tc_bits) {
            build_rotated_template(sh, std::cos(v.tc), std::sin(v.tc), probe);
            cached_tc_bits = tc_bits;
            has_cached_tc = true;
        }
        const double col = fill_delta_safe_array(sh, hx, hy, ht, deltas, cluster_deltas, guard);
        int hint = -1;
        if (check_voxel_killed_by_list(sh, grid, placed, neighbors, probe, v.xc, v.yc,
                deltas.data(), cluster_deltas.data(), col, hint)) return true;
        if (multi_owner_covers_voxel(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (corner_owner_covers(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;
        const int axis = longest_axis(box.half, sh.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0 && center-step < center && center+step > center)) return false;
        double& coordinate = axis == 0 ? child.center.xc : axis == 1 ? child.center.yc : child.center.tc;
        coordinate = center - step;
        if (!prove(child, budget, depth+1)) return false;
        coordinate = center + step;
        return prove(child, budget, depth+1);
    }
};

// Neighboring live voxels often trace the same contact surface. Try a proof
// on their enclosing box first. An unresolved group splits by the spread of
// its centers. Only its original full-size voxels can enter the next sampler.
inline void prune_dead_groups(std::vector<Voxel>& active, std::array<double,3> half,
                              LocalCover& prover, SimResult& result) {
    result.cover_checks += active.size();
    // The sorting and marking workspace is bounded even when the caller has
    // millions of equal-volume voxels. Compaction preserves survivor order.
    const size_t tile_size = std::min<size_t>(active.size(), 65536);
    std::vector<size_t> indices(tile_size);
    std::vector<uint8_t> covered(tile_size);
    size_t base = 0;
    auto visit = [&](auto&& self, size_t start, size_t end) -> void {
        std::array<double,3> lo, hi, mid, radius, spread;
        for (int axis=0; axis<3; ++axis) {
            lo[axis] = hi[axis] = pose_coordinate(active[indices[start]], axis);
        }
        for (size_t k=start+1; k<end; ++k) {
            const auto& v = active[indices[k]];
            for (int axis=0; axis<3; ++axis) {
                double x = pose_coordinate(v, axis);
                lo[axis] = std::min(lo[axis], x);
                hi[axis] = std::max(hi[axis], x);
            }
        }
        for (int axis=0; axis<3; ++axis) {
            mid[axis] = std::midpoint(lo[axis], hi[axis]);
            spread[axis] = std::max(mid[axis]-lo[axis], hi[axis]-mid[axis]);
            double w = spread[axis] + half[axis];
            radius[axis] = w + roundoff(w);
        }
        int axis = longest_axis(spread, prover.sh.r_core_max);
        const bool one = end-start == 1;
        if (one || (spread[axis] * (axis==2 ? prover.sh.r_core_max : 1) <= prover.sh.r_max/2)) {
            // The budget limits proof effort only. A failed or unfinished
            // leaf stays in active; no private child is ever sampled.
            int budget = one ? 31 : 1;
            if (prover.prove({{mid[0],mid[1],mid[2]},radius}, budget)) {
                for (size_t k=start; k<end; ++k) covered[indices[k]-base] = 1;
                return;
            }
        }
        if (one) return;
        const size_t pivot = start + (end-start)/2;
        std::nth_element(indices.begin()+start, indices.begin()+pivot, indices.begin()+end,
            [&](size_t a, size_t b) {
                return pose_coordinate(active[a],axis) < pose_coordinate(active[b],axis);
            });
        self(self, start, pivot);
        self(self, pivot, end);
    };
    size_t kept = 0;
    for (; base<active.size(); base+=tile_size) {
        const size_t count = std::min(tile_size, active.size()-base);
        std::iota(indices.begin(), indices.begin()+count, base);
        std::fill_n(covered.begin(), count, uint8_t{0});
        visit(visit, 0, count);
        for (size_t i=0; i<count; ++i) {
            if (!covered[i]) active[kept++] = active[base+i];
        }
    }
    result.covered_voxels += active.size()-kept;
    active.resize(kept);
}

// A voxel certified dead during prefill stays dead after later insertions.
// Reuse the initial finisher grid so its proof serves both the ordinary
// prefill lookup and the first uniform active set. RNG draws are untouched.
struct InitialVoxelGrid {
    int nx, nt;
    double dx, dt, inv_dx, inv_dt;
    std::vector<uint32_t> masks;
    std::vector<RotatedTemplate> templates;

    InitialVoxelGrid(const UnionShape& sh, const SimTask& task)
        : nx(task.voxel_finish ? std::max(4, static_cast<int>(std::ceil(task.L / std::max(.05,task.init_voxel_dx)))) : 1),
          nt(task.voxel_finish && !sh.is_centered_disk
                ? std::max(8, static_cast<int>(std::round(task.init_voxel_nt*(sh.theta_period/TWO_PI)))) : 1),
          dx(task.L/nx), dt(sh.theta_period/nt), inv_dx(nx/task.L), inv_dt(nt/sh.theta_period) {}

    bool can_cache() const { return nt<=32 && nx<=1024; }

    bool excludes(double x, double y, double theta) const {
        if (masks.empty()) return false;
        const int ix = std::min(nx-1, static_cast<int>(x*inv_dx));
        const int iy = std::min(nx-1, static_cast<int>(y*inv_dx));
        const int it = std::min(nt-1, static_cast<int>(theta*inv_dt));
        return (masks[iy*nx+ix] & (uint32_t{1} << it)) != 0;
    }

    void scan(const UnionShape& sh, const TorusCellList& grid, const std::vector<PlacedParticle>& placed,
              double guard, std::vector<Voxel>* live) {
        if (!live) masks.assign(static_cast<size_t>(nx)*nx, 0);
        if (templates.empty()) {
            templates.resize(nt);
            for (int it=0; it<nt; ++it) {
                const double tc = (it+.5)*dt;
                build_rotated_template(sh,std::cos(tc),std::sin(tc),templates[it]);
            }
        }
        const uint32_t all_angles = nt>=32 ? UINT32_MAX : (uint32_t{1}<<nt)-1;
        std::vector<double> deltas, cluster_deltas;
        const double col = fill_delta_safe_array(sh, dx/2, dx/2, dt/2, deltas, cluster_deltas, guard);
        const double min_delta = deltas.empty() ? 0.0 : *std::min_element(deltas.begin(), deltas.end());
        const double col_r = (col > 0.0) ? std::sqrt(col) : 0.0;
        const double reach = sh.extreme_scale
            ? (2*sh.r_max + std::hypot(dx/2,dx/2))
            : std::max(std::max(0.0, 2.0 * sh.r_max - min_delta) + sh.geom_guard, col_r);
        std::vector<int> nbs;
        for (int iy=0; iy<nx; ++iy) for (int ix=0; ix<nx; ++ix) {
            const size_t index = static_cast<size_t>(iy)*nx+ix;
            const uint32_t known = masks.empty() ? 0 : masks[index];
            if (known==all_angles) continue;
            const double xc=(ix+.5)*dx, yc=(iy+.5)*dx;
            grid.gather_neighbors(placed,xc,yc,reach+roundoff(reach),nbs);
            if (grid.use_grid && col>0 && std::any_of(nbs.begin(), nbs.end(), [&](int pid) {
                return norm2({grid.min_img(placed[pid].x,xc),grid.min_img(placed[pid].y,yc)}) < col;
            })) {
                if (!live) masks[index]=all_angles;
                continue;
            }
            int hint=nbs.empty() ? -1 : nbs.front();
            for (int it=0; it<nt; ++it) {
                const uint32_t bit = masks.empty() ? 0 : uint32_t{1}<<it;
                if (known & bit) continue;
                if (check_voxel_killed_by_list(sh,grid,placed,nbs,templates[it],xc,yc,deltas.data(),
                                               cluster_deltas.data(),-1,hint)) {
                    if (!live) masks[index] |= bit;
                } else if (live) {
                    live->push_back({xc,yc,(it+.5)*dt});
                }
            }
        }
    }
};

// Commit only strictly advancing, finite arrivals. A failed draw must stop
// this box before reading a pose, without resampling or changing the rate.
inline bool advance_event_time(double& time, double u, double rate) noexcept {
    if (!(u > 0.0 && u < 1.0 && rate > 0.0 && std::isfinite(rate) && time >= 0.0))
        return false;
    const double next = time + (-std::log(1.0 - u)) / rate;
    if (!(next > time && std::isfinite(next))) return false;
    time = next;
    return true;
}

#include "atlas_global_clock.hpp"

inline SimResult run_single_task(const UnionShape& sh, const SimTask& task) {
    auto t_start = std::chrono::steady_clock::now();
    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = sh.theta_period;

    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
    Rng64 tau_rng(task.seed ^ 0x517CC1B727220A95ULL);

    std::vector<PlacedParticle> placed;
    size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, sh.r_max, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    InitialVoxelGrid initial(sh, task);
    // Covers rounded bin lookup, the initial center and subsequent splits
    // in physical length units, including angular drift at the core radius.
    auto center_guard = [&](int level) {
        return (4.0+level)*std::numeric_limits<double>::epsilon()*
               (4.0*L+4.0*TWO_PI*sh.r_core_max);
    };
    double mask_at = task.voxel_finish && initial.can_cache() && task.tau_prefill*sh.area>=128
                   ? 32/sh.area : std::numeric_limits<double>::infinity();
    RotatedTemplate probe_tpl;

    // ------------------------------------------------------------------------
    // Stage 1: Exact Continuous-Time Poisson RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t props = 0;
    double tau_phys = 0.0;
    bool unresolved_time = false;

    if (sh.is_centered_disk) {
        build_rotated_template(sh, 1.0, 0.0, probe_tpl);
    }

    while (true) {
        if (!advance_event_time(tau_phys, tau_rng.uniform01(), area_box)) {
            unresolved_time = true;
            break;
        }
        if (tau_phys > task.tau_prefill) {
            tau_phys = task.tau_prefill;
            break;
        }
        ++props;

        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * theta_per;
        double ct = 1.0, st = 0.0;
        if (tau_phys >= mask_at) {
            initial.scan(sh, grid, placed, center_guard(0), nullptr);
            mask_at = std::numeric_limits<double>::infinity();
        }
        if (initial.excludes(x,y,th)) {
            ++res.prefill_cached_rejections;
            continue;
        }
        bool tpl_built = sh.is_centered_disk;

        if (grid.find_overlap_lazy(sh, placed, probe_tpl, x, y, th, ct, st, tpl_built) == -1) {
            if (!tpl_built) {
                ct = std::cos(th);
                st = std::sin(th);
                build_rotated_template(sh, ct, st, probe_tpl);
            }
            int pid = static_cast<int>(placed.size());
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
            pp.rot_tpl = probe_tpl;
            placed.push_back(std::move(pp));
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact Conservative 3D Voxel-Elimination RSA Finisher
    // ------------------------------------------------------------------------
    res.requested_voxel_strategy = voxel_strategy_name(task.voxel_strategy);
    if (unresolved_time || !task.voxel_finish) {
        res.actual_voxel_strategy = "none";
        res.voxel_strategy_fallback = false;
        res.voxel_strategy_fallback_reason.clear();
        res.endpoint_status = unresolved_time ? "unresolved_event_time" : "rejection_stall";
        if (unresolved_time) res.residual_voxel_fraction = 1.0;
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();
        const char* inelig = (task.voxel_strategy != VoxelStrategy::Standard)
            ? global_clock_ineligible_reason(sh, task, grid, initial)
            : "";

        if (task.voxel_strategy != VoxelStrategy::Standard && inelig[0] == '\0') {
            res.actual_voxel_strategy = voxel_strategy_name(task.voxel_strategy);
            res.voxel_strategy_fallback = false;
            res.voxel_strategy_fallback_reason.clear();
            GlobalDirectSource reader{rng, tau_rng};
            run_global_clock_dispatch(task.voxel_strategy, sh, task, res, initial, grid, placed, insert_taus, reader);
            res.voxel_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vox_start).count();
        } else {
        res.actual_voxel_strategy = "standard";
        if (task.voxel_strategy != VoxelStrategy::Standard) {
            res.voxel_strategy_fallback = true;
            res.voxel_strategy_fallback_reason = inelig;
        } else {
            res.voxel_strategy_fallback = false;
            res.voxel_strategy_fallback_reason.clear();
        }
        double hx = initial.dx/2, hy = hx, ht = initial.dt/2;
        std::vector<double> delta_safe_arr, cluster_min_delta;
        double col_in_elim2 = fill_delta_safe_array(sh,hx,hy,ht,delta_safe_arr,cluster_min_delta,center_guard(0));
        double max_delta_sweep = std::hypot(hx,hy) + 2.0 * sh.r_core_max * std::sin(0.5 * ht);
        std::vector<Voxel> active;
        active.reserve(65536);
        initial.scan(sh, grid, placed, center_guard(0), &active);
        std::vector<int> nbs;
        nbs.reserve(64);

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        std::vector<Voxel> next_active;
        std::vector<double> new_delta_safe_arr, new_cluster_min_delta;
        RotatedTemplate vox_tpl, ch_tpl0, ch_tpl1;
        std::unordered_map<uint64_t, RotatedTemplate> parent_tpl_cache;
        std::unordered_map<uint64_t, RotatedTemplate> child_tpl_cache;
        bool aborted = false;

        while (!active.empty()) {
            // Late, persistent sheets merit a local cover search. Resource
            // limits never choose the schedule or perturb a replay prefix.
            if ((level >= 18 && active.size() >= 8192) || active.size() >= 131072) {
                LocalCover prover(sh, grid, placed, center_guard(level));
                prune_dead_groups(active, {hx,hy,ht}, prover, res);
                if (active.empty()) break;
            }
            // ----------------------------------------------------------------
            // Phase A: Uniform trial sampling over equal-volume active voxels
            // ----------------------------------------------------------------
            // Both rejection sampling and proof of a whole voxel use its center template.
            parent_tpl_cache.clear();
            child_tpl_cache.clear();
            auto get_tpl_cached = [&](
                double tc,
                std::unordered_map<uint64_t, RotatedTemplate>& cache,
                RotatedTemplate& scratch
            ) -> const RotatedTemplate* {
                if (sh.is_centered_disk) return &probe_tpl;
                uint64_t key = std::bit_cast<uint64_t>(tc);
                auto it = cache.find(key);
                if (it != cache.end()) return &it->second;
                if (cache.size() < 8192) {
                    auto& slot = cache[key];
                    build_rotated_template(sh, std::cos(tc), std::sin(tc), slot);
                    return &slot;
                }
                build_rotated_template(sh, std::cos(tc), std::sin(tc), scratch);
                return &scratch;
            };

            const int n_at_level_start = static_cast<int>(placed.size());
            const double* cur_cl_min = sh.use_clusters ? cluster_min_delta.data() : nullptr;

            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                double f_avail = (static_cast<double>(active.size()) * vox_vol_cur) / (area_box * theta_per);
                if (f_avail > 1.0) f_avail = 1.0;
                if (!advance_event_time(tau_phys, tau_rng.uniform01(), area_box * f_avail)) {
                    unresolved_time = true;
                    break;
                }

                uint64_t idx = rng.uniform_u64(active.size());
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                bool tpl_built = sh.is_centered_disk;
                ++vox_props;

                int killer = grid.find_overlap_lazy(sh, placed, probe_tpl, x, y, th, ct, st, tpl_built);
                if (killer == -1) {
                    if (!tpl_built) {
                        ct = std::cos(th);
                        st = std::sin(th);
                        build_rotated_template(sh, ct, st, probe_tpl);
                    }
                    int pid = static_cast<int>(placed.size());
                    PlacedParticle pp;
                    pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
                    pp.rot_tpl = probe_tpl;
                    placed.push_back(std::move(pp));
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* center_tpl = get_tpl_cached(v.tc, parent_tpl_cache, vox_tpl);
                        double dxp = grid.min_img(pnew.x, v.xc);
                        double dyp = grid.min_img(pnew.y, v.yc);
                        if (particle_eliminates_voxel(sh, *center_tpl, pnew, {{dxp,dyp}, {v.xc,v.yc}, &pnew, L},
                                                      delta_safe_arr.data(), cur_cl_min, col_in_elim2)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    ++streak;
                    // Exact soundness shortcut: every particle < n_at_level_start ALREADY failed to
                    // eliminate voxel v at delta_safe_arr when v entered active! Only newly added
                    // particles (killer >= n_at_level_start) can possibly eliminate v here!
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* center_tpl = get_tpl_cached(v.tc, parent_tpl_cache, vox_tpl);
                        double dxp = grid.min_img(pk.x, v.xc);
                        double dyp = grid.min_img(pk.y, v.yc);
                        if (particle_eliminates_voxel(sh, *center_tpl, pk, {{dxp,dyp}, {v.xc,v.yc}, &pk, L},
                                                      delta_safe_arr.data(), cur_cl_min, col_in_elim2)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (unresolved_time || active.empty()) break;

            // ----------------------------------------------------------------
            // Phase B: Greedy-Optimal Single-Axis Equal-Volume Subdivision (2x)
            // ----------------------------------------------------------------
            if (level >= task.max_voxel_levels || max_delta_sweep <= center_guard(level)) {
                aborted = true;
                break;
            }

            double cur_xy = std::hypot(hx, hy);
            double red_x = cur_xy - std::hypot(0.5 * hx, hy);
            double red_y = cur_xy - std::hypot(hx, 0.5 * hy);
            double red_t = sh.is_centered_disk
                ? -1.0
                : (2.0 * sh.r_core_max * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));

            int axis = 0; // 0=x, 1=y, 2=theta
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            double nhx = (axis == 0) ? (0.5 * hx) : hx;
            double nhy = (axis == 1) ? (0.5 * hy) : hy;
            double nht = (axis == 2) ? (0.5 * ht) : ht;
            double new_col_in_elim2 = fill_delta_safe_array(
                sh, nhx, nhy, nht, new_delta_safe_arr, new_cluster_min_delta,center_guard(level+1));
            const double* new_cl_min = sh.use_clusters ? new_cluster_min_delta.data() : nullptr;
            double new_max_delta = std::hypot(nhx, nhy) + 2.0 * sh.r_core_max * std::sin(0.5 * nht);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));

            const double min_new_d = new_delta_safe_arr.empty()
                ? 0.0 : *std::min_element(new_delta_safe_arr.begin(), new_delta_safe_arr.end());
            const double child_step = (axis == 0) ? nhx : (axis == 1 ? nhy : 0.0);
            const double col_r_cur = (col_in_elim2 > 0.0) ? std::sqrt(col_in_elim2) : 0.0;
            const double col_r_new = (new_col_in_elim2 > 0.0) ? (std::sqrt(new_col_in_elim2) + child_step) : 0.0;
            const double base_r = sh.extreme_scale
                ? (2.0 * sh.r_max + cur_xy)
                : std::max({std::max(0.0, 2.0 * sh.r_max - min_new_d) + child_step + sh.geom_guard,
                            col_r_cur, col_r_new});
            double parent_search_r = base_r + roundoff(base_r);
            bool cap_hit = false;
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);

            double last_qx = -1e300, last_qy = -1e300;
            uint64_t last_p_tc_bits = ~0ULL;
            const RotatedTemplate* last_p_tpl = nullptr;

            for (const auto& pv : active) {
                if (pv.xc != last_qx || pv.yc != last_qy) {
                    grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                    last_qx = pv.xc;
                    last_qy = pv.yc;
                }

                const RotatedTemplate* p_tpl = nullptr;
                if (axis != 2 || any_new_in_phase_a || !grid.use_grid) {
                    if (sh.is_centered_disk) {
                        p_tpl = &probe_tpl;
                    } else {
                        uint64_t bits = std::bit_cast<uint64_t>(pv.tc);
                        if (bits == last_p_tc_bits && last_p_tpl != nullptr) {
                            p_tpl = last_p_tpl;
                        } else {
                            p_tpl = get_tpl_cached(pv.tc, parent_tpl_cache, vox_tpl);
                            if (p_tpl != &vox_tpl) {
                                last_p_tc_bits = bits;
                                last_p_tpl = p_tpl;
                            }
                        }
                    }
                }

                // Re-check parent ONLY against newly landed particles (or full if !use_grid)
                int hint = nbs.empty() ? -1 : nbs[0];
                if (any_new_in_phase_a || !grid.use_grid) {
                    int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_by_list(
                            sh, grid, placed, nbs, *p_tpl,
                            pv.xc, pv.yc, delta_safe_arr.data(), cur_cl_min, col_in_elim2, hint, min_p)) {
                        continue;
                    }
                }

                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *p_tpl,
                                cx_arr[k], pv.yc, new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *p_tpl,
                                pv.xc, cy_arr[k], new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedTemplate* tpls[2] = {
                        get_tpl_cached(tc_arr[0], child_tpl_cache, ch_tpl0),
                        get_tpl_cached(tc_arr[1], child_tpl_cache, ch_tpl1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *tpls[k],
                                pv.xc, pv.yc, new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[k]});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                }
                if (cap_hit) break;
            }

            if (cap_hit) {
                aborted = true;
                break;
            }

            active.swap(next_active);
            delta_safe_arr.swap(new_delta_safe_arr);
            cluster_min_delta.swap(new_cluster_min_delta);
            col_in_elim2 = new_col_in_elim2;
            hx = nhx;
            hy = nhy;
            ht = nht;
            max_delta_sweep = new_max_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        double tot_vol = area_box * theta_per;
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / tot_vol);
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = unresolved_time ? "unresolved_event_time" :
            (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
        }
    }

    // Exact kinetic quantiles & full log-time curve across BOTH Stage 1 + Stage 2
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = insert_taus[nf - nf / 10 - 1]; // ceil(9N/10), without FP rounding
        res.tau_95 = qtau(0.95);
        res.tau_98 = qtau(0.98);
        res.tau_99 = qtau(0.99);
        res.tau_995 = qtau(0.995);
        res.tau_last = insert_taus.back();
        for (double tm : miles) {
            if (res.endpoint_status == "unresolved_event_time" && tm > insert_taus.back()) continue;
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_curve.push_back({tm, (static_cast<double>(cnt) * sh.area) / area_box});
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Exhaustive Exact Periodic Zero-Overlap Verification
    // ------------------------------------------------------------------------
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = 4.0 * sh.r_max * sh.r_max;
        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    double dx = grid.min_img(b.x, a.x);
                    double dy = grid.min_img(b.y, a.y);
                    if (!sh.extreme_scale && dx * dx + dy * dy >= rmax2_sq) continue;
                    double pd = shapes_max_pd(sh,a.rot_tpl,b,{{dx,dy},{a.x,a.y},&b,L});
                    if (audit_overlap(sh,a.rot_tpl,b,{{dx,dy}, {a.x,a.y}, &b, L},pd)) ++ov;
                    if (pd > max_pd) max_pd = pd;
                }
            }
        } else {
            const int plim = grid.periodic_lim;
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            double dx = grid.image_delta(b.x, a.x, sx);
                            double dy = grid.image_delta(b.y, a.y, sy);
                            if (!sh.extreme_scale && dx * dx + dy * dy >= rmax2_sq) continue;
                            double pd = shapes_max_pd(sh,a.rot_tpl,b,{{dx,dy},{a.x,a.y},&b,L});
                            if (audit_overlap(sh,a.rot_tpl,b,{{dx,dy}, {a.x,a.y}, &b, L},pd)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    }

    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) {
            res.poses.push_back({p.x, p.y, p.theta});
        }
        res.arrival_taus = insert_taus;
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

// ============================================================================
// CLI Subcommands: inspect-shapes, test-pairs, run-batch
// ============================================================================

inline JsonValue serialize_primitives_json(const UnionShape& sh) {
    std::vector<JsonValue> arr;
    for (const auto& p : sh.prims) {
        std::map<std::string, JsonValue> obj;
        if (p.kind == PrimKind::Disk) {
            obj["kind"] = JsonValue::make_string("disk");
            obj["x"] = JsonValue::make_double(p.v[0].x);
            obj["y"] = JsonValue::make_double(p.v[0].y);
            obj["r"] = JsonValue::make_double(p.r);
        } else if (p.kind == PrimKind::Capsule) {
            obj["kind"] = JsonValue::make_string("capsule");
            obj["x0"] = JsonValue::make_double(p.v[0].x);
            obj["y0"] = JsonValue::make_double(p.v[0].y);
            obj["x1"] = JsonValue::make_double(p.v[1].x);
            obj["y1"] = JsonValue::make_double(p.v[1].y);
            obj["r"] = JsonValue::make_double(p.r);
        } else {
            obj["kind"] = JsonValue::make_string("poly");
            std::vector<JsonValue> vs;
            for (int i = 0; i < p.nv; ++i) {
                vs.push_back(JsonValue::make_array({
                    JsonValue::make_double(p.v[i].x),
                    JsonValue::make_double(p.v[i].y),
                }));
            }
            obj["vertices"] = JsonValue::make_array(std::move(vs));
            obj["r"] = JsonValue::make_double(p.r);
        }
        obj["r_core"] = JsonValue::make_double(p.r_core);
        arr.push_back(JsonValue::make_object(std::move(obj)));
    }
    return JsonValue::make_array(std::move(arr));
}

inline JsonValue shape_meta_json(const UnionShape& sh, bool include_prims = false) {
    std::map<std::string, JsonValue> m;
    m["id"] = JsonValue::make_string(sh.id);
    m["n_primitives"] = JsonValue::make_int(static_cast<long long>(sh.prims.size()));
    m["all_disks"] = JsonValue::make_bool(sh.all_disks);
    m["area"] = JsonValue::make_double(sh.area);
    m["perimeter"] = JsonValue::make_double(sh.perimeter);
    m["r_max"] = JsonValue::make_double(sh.r_max);
    m["r_core_max"] = JsonValue::make_double(sh.r_core_max);
    m["r_in"] = JsonValue::make_double(sh.r_in);
    m["theta_period"] = JsonValue::make_double(sh.theta_period);
    m["requested_theta_period"] = JsonValue::make_double(sh.requested_theta_period);
    m["exposed_pieces"] = JsonValue::make_int(sh.exposed_pieces);
    if (include_prims) {
        m["normalized_primitives"] = serialize_primitives_json(sh);
    }
    return JsonValue::make_object(std::move(m));
}

inline int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::vector<JsonValue> results;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        results.push_back(shape_meta_json(sh, true));
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> out_pairs;
    for (const auto& pj : cfg.at("pairs").as_array()) {
        const auto& sh = smap.at(pj.at("shape_id").as_string());
        double x1 = pj.at("x1").as_double();
        double y1 = pj.at("y1").as_double();
        double t1 = pj.at("t1").as_double();
        double x2 = pj.at("x2").as_double();
        double y2 = pj.at("y2").as_double();
        double t2 = pj.at("t2").as_double();
        double dx = x2 - x1;
        double dy = y2 - y1;
        RotatedTemplate tpl1;
        build_rotated_template(sh, std::cos(t1), std::sin(t1), tpl1);
        PlacedParticle p2;
        p2.x = x2; p2.y = y2; p2.theta = t2; p2.ct = std::cos(t2); p2.st = std::sin(t2);
        build_rotated_template(sh, p2.ct, p2.st, p2.rot_tpl);
        const PoseShift shift{{dx,dy}, {x1,y1}, &p2};
        bool ov = shapes_overlap(sh, tpl1, p2, shift);
        double pd = shapes_max_pd(sh,tpl1,p2,shift);
        std::map<std::string, JsonValue> row;
        row["overlap"] = JsonValue::make_bool(ov);
        row["audit_overlap"] = JsonValue::make_bool(audit_overlap(sh,tpl1,p2,shift,pd));
        if (const auto* flag = pj.find("probe_grid"); flag && flag->as_bool()) {
            TorusCellList grid;
            const double box = pj.find("box") ? pj.at("box").as_double() : 8*(sh.r_max+1);
            grid.init(box, sh.r_max, 1);
            std::vector<PlacedParticle> placed{p2};
            grid.insert(0, x2, y2);
            row["grid_overlap"] = JsonValue::make_bool(grid.find_overlap(sh,placed,tpl1,x1,y1) == 0);
            double ct = 1.0, st = 0.0;
            bool built = sh.is_centered_disk;
            row["lazy_overlap"] = JsonValue::make_bool(
                grid.find_overlap_lazy(sh,placed,tpl1,x1,y1,t1,ct,st,built) == 0);
        }
        if (const auto* hx=pj.find("hx")) {
            std::vector<double> ds,mins;
            const double ht=pj.find("ht") ? pj.at("ht").as_double() : 0.0;
            const double col=fill_delta_safe_array(sh,hx->as_double(),pj.at("hy").as_double(),ht,ds,mins);
            row["column_eliminates"]=JsonValue::make_bool(col>0.0 && dx*dx+dy*dy<col);
        }
        row["pd"] = JsonValue::make_double(pd);
        if (const auto* dsj = pj.find("delta_safe")) {
            double ds = dsj->as_double();
            std::vector<double> d_arr(sh.prims.size(), ds);
            std::vector<double> cl_min(sh.clusters.size(), ds);
            double col2 = -1.0;
            bool elim = particle_eliminates_voxel(
                sh, tpl1, p2, shift, d_arr.data(), sh.use_clusters ? cl_min.data() : nullptr, col2);
            row["eliminates"] = JsonValue::make_bool(elim);
        }
        out_pairs.push_back(JsonValue::make_object(std::move(row)));
    }
    std::map<std::string, JsonValue> root;
    root["results"] = JsonValue::make_array(std::move(out_pairs));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_voxels(const std::string& cfg_path, const std::string& out_path) {
    const auto cfg = parse_json_file(cfg_path);
    std::map<std::string,UnionShape> shapes;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        auto sh = parse_union_shape(sj);
        shapes.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& j : cfg.at("voxels").as_array()) {
        const auto& sh = shapes.at(j.at("shape_id").as_string());
        auto number = [&](const char* key) { return j.at(key).as_double(); };
        const double L = number("L");
        ProofBox box{{number("xc"),number("yc"),number("tc")},
                     {number("hx"),number("hy"),number("ht")}};
        auto in_box = [&](double x) { return x >= 0 && x <= L; };
        if (!(L > 0 && std::isfinite(L)) || !in_box(box.center.xc) || !in_box(box.center.yc) ||
            box.half[0] > L/2 || box.half[1] > L/2 ||
            std::any_of(box.half.begin(),box.half.end(),[](double h){return !(h>=0 && std::isfinite(h));}))
            throw std::runtime_error("Invalid periodic test voxel");
        TorusCellList grid;
        std::vector<PlacedParticle> placed;
        grid.init(L,sh.r_max,j.at("placed").as_array().size());
        for (const auto& pose : j.at("placed").as_array()) {
            const auto& xyz = pose.as_array();
            PlacedParticle b;
            b.x=xyz.at(0).as_double(); b.y=xyz.at(1).as_double(); b.theta=xyz.at(2).as_double();
            if (!in_box(b.x) || !in_box(b.y)) throw std::runtime_error("Placed center outside test box");
            b.ct=std::cos(b.theta); b.st=std::sin(b.theta);
            build_rotated_template(sh,b.ct,b.st,b.rot_tpl);
            grid.insert(static_cast<int>(placed.size()),b.x,b.y);
            placed.push_back(std::move(b));
        }
        LocalCover prover(sh,grid,placed,roundoff(L+TWO_PI*sh.r_core_max));
        int budget = 31;
        if (const auto* b = j.find("node_budget")) {
            const auto n = b->as_int64();
            if (n < 0 || n > budget) throw std::runtime_error("Diagnostic node budget out of range");
            budget = static_cast<int>(n);
        }
        std::map<std::string,JsonValue> row;
        row["covered"] = JsonValue::make_bool(prover.prove(box,budget));
        if (const auto* w = j.find("witness")) {
            const auto& xyz=w->as_array();
            const double x=xyz.at(0).as_double(), y=xyz.at(1).as_double(), t=xyz.at(2).as_double();
            if (std::abs(x-box.center.xc)>box.half[0] || std::abs(y-box.center.yc)>box.half[1]
                || std::abs(t-box.center.tc)>box.half[2]) throw std::runtime_error("Witness outside test voxel");
            RotatedTemplate tpl;
            build_rotated_template(sh,std::cos(t),std::sin(t),tpl);
            row["witness_feasible"] = JsonValue::make_bool(grid.find_overlap(sh,placed,tpl,x,y)==-1);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path,JsonValue::make_object({{"results",JsonValue::make_array(std::move(rows))}}));
    return 0;
}

inline int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers,
                         const std::string& strategy_override = "") {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        shape_meta.push_back(shape_meta_json(sh, false));
        smap.emplace(sh.id, std::move(sh));
    }

    const VoxelStrategy default_strategy = cfg.find("voxel_strategy")
        ? parse_voxel_strategy(cfg.at("voxel_strategy").as_string())
        : VoxelStrategy::Standard;

    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 1024.0;
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        }
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        t.voxel_strategy = default_strategy;
        if (const auto* vsj = tj.find("voxel_strategy")) t.voxel_strategy = parse_voxel_strategy(vsj->as_string());
        if (!strategy_override.empty()) t.voxel_strategy = parse_voxel_strategy(strategy_override);
        tasks.push_back(std::move(t));
    }

    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(n_tasks);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        const auto& sh = smap.at(tasks[i].shape_id);
        results[i] = run_single_task(sh, tasks[i]);
    }
    auto t1 = std::chrono::steady_clock::now();
    double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    uint64_t tot_pre_props = 0, tot_vox_props = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0;
    int n_strategy_fallback = 0;
    int total_ov = 0;

    std::vector<JsonValue> runs_json;
    runs_json.reserve(n_tasks);
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete" || r.endpoint_status == "unresolved_event_time") ++n_vox_inc;
        else ++n_stall;
        if (r.voxel_strategy_fallback) ++n_strategy_fallback;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["requested_voxel_strategy"] = JsonValue::make_string(r.requested_voxel_strategy);
        obj["actual_voxel_strategy"] = JsonValue::make_string(r.actual_voxel_strategy);
        obj["voxel_strategy_fallback"] = JsonValue::make_bool(r.voxel_strategy_fallback);
        obj["voxel_strategy_fallback_reason"] = JsonValue::make_string(r.voxel_strategy_fallback_reason);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
        obj["prefill_cached_rejections"] = JsonValue::make_int(static_cast<long long>(r.prefill_cached_rejections));
        obj["prefill_wall_s"] = JsonValue::make_double(r.prefill_wall_s);
        obj["voxel_inserted"] = JsonValue::make_int(r.voxel_inserted);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["voxel_proposals"] = JsonValue::make_int(static_cast<long long>(r.voxel_proposals));
        obj["voxel_wall_s"] = JsonValue::make_double(r.voxel_wall_s);
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        double denom_t = std::max(1e-9, r.total_wall_s);
        obj["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(r.prefill_proposals + r.voxel_proposals) / denom_t);
        obj["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(r.final_accepted) / denom_t);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["cover_checks"] = JsonValue::make_int(static_cast<long long>(r.cover_checks));
        obj["covered_voxels"] = JsonValue::make_int(static_cast<long long>(r.covered_voxels));
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["tau_90"] = JsonValue::make_double(r.tau_90);
        obj["tau_95"] = JsonValue::make_double(r.tau_95);
        obj["tau_98"] = JsonValue::make_double(r.tau_98);
        obj["tau_99"] = JsonValue::make_double(r.tau_99);
        obj["tau_995"] = JsonValue::make_double(r.tau_995);
        obj["tau_last"] = JsonValue::make_double(r.tau_last);

        if (!r.tau_curve.empty()) {
            std::vector<JsonValue> tc;
            for (const auto& kv : r.tau_curve) {
                tc.push_back(JsonValue::make_array({
                    JsonValue::make_double(kv.first),
                    JsonValue::make_double(kv.second),
                }));
            }
            obj["tau_curve"] = JsonValue::make_array(std::move(tc));
        }
        if (!r.poses.empty()) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses) {
                ps.push_back(JsonValue::make_array({
                    JsonValue::make_double(p[0]),
                    JsonValue::make_double(p[1]),
                    JsonValue::make_double(p[2]),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        if (!r.arrival_taus.empty()) {
            std::vector<JsonValue> ats;
            ats.reserve(r.arrival_taus.size());
            for (double t : r.arrival_taus) ats.push_back(JsonValue::make_double(t));
            obj["arrival_taus"] = JsonValue::make_array(std::move(ats));
        }
        if (!r.pose_species.empty()) {
            std::vector<JsonValue> sps;
            sps.reserve(r.pose_species.size());
            for (int sp : r.pose_species) sps.push_back(JsonValue::make_int(sp));
            obj["pose_species"] = JsonValue::make_array(std::move(sps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("nonconvex_union_rsa_exact_voxel");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre_props));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox_props));
    root["total_accepted"] = JsonValue::make_int(tot_accepted);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["n_strategy_fallback"] = JsonValue::make_int(n_strategy_fallback);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["shapes_meta"] = JsonValue::make_array(std::move(shape_meta));
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));

    std::cout << "tasks=" << n_tasks
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " vox_zero=" << n_vox_zero
              << " vox_inc=" << n_vox_inc
              << " stall=" << n_stall
              << " ov=" << total_ov
              << " gross=" << (static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall / 1e6) << "M/s"
              << " acc=" << (static_cast<double>(tot_accepted) / batch_wall) << "/s\n";
    return 0;
}

inline int cmd_compute_virial(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    JsonValue cfg = parse_json_file(cfg_path);
    int64_t n_pairs = cfg.find("n_pairs") ? cfg.at("n_pairs").as_int64() : 500000;
    int64_t n_asym = cfg.find("n_asym") ? cfg.at("n_asym").as_int64() : 300000;
    if (n_pairs < 2 || n_pairs > INT64_MAX / 2 || n_asym < 2)
        throw std::runtime_error("compute-virial requires at least two pairs and two asymmetry draws");
    uint64_t seed_base = cfg.find("seed") ? static_cast<uint64_t>(cfg.at("seed").as_int64()) : 20261129ULL;

    std::vector<UnionShape> shapes;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        shapes.push_back(parse_union_shape(sj));
    }

    auto t0 = std::chrono::steady_clock::now();
    const size_t n_shapes = shapes.size();
    const int n_chunks = 32;
    const int64_t base_per = n_pairs / n_chunks;
    const int64_t rem = n_pairs % n_chunks;
    const int64_t base_a = n_asym / n_chunks;
    const int64_t rem_a = n_asym % n_chunks;

    std::vector<RotatedTemplate> tpl0_all(n_shapes);
    std::vector<PlacedParticle> p_ang0_all(n_shapes), p_angpi_all(n_shapes);
    for (size_t si = 0; si < n_shapes; ++si) {
        build_rotated_template(shapes[si], 1.0, 0.0, tpl0_all[si]);
        p_ang0_all[si].ct = 1.0; p_ang0_all[si].st = 0.0;
        build_rotated_template(shapes[si], 1.0, 0.0, p_ang0_all[si].rot_tpl);
        p_angpi_all[si].ct = -1.0; p_angpi_all[si].st = 0.0;
        build_rotated_template(shapes[si], -1.0, 0.0, p_angpi_all[si].rot_tpl);
    }

    const size_t total_jobs = n_shapes * static_cast<size_t>(n_chunks);
    std::vector<int64_t> ch_nonov(total_jobs, 0), ch_trials(total_jobs, 0), ch_pairs(total_jobs, 0);
    std::vector<int64_t> ch_both(total_jobs), ch_plus(total_jobs), ch_minus(total_jobs);

    // Parallel across ALL (shape, chunk) pairs (full 30-thread utilization, identical per-(si,ch) RNG!)
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (size_t job = 0; job < total_jobs; ++job) {
        const size_t si = job / static_cast<size_t>(n_chunks);
        const int ch = static_cast<int>(job % static_cast<size_t>(n_chunks));
        const auto& sh = shapes[si];
        const auto& tpl0 = tpl0_all[si];
        const double R_samp = 2.0 * sh.r_max + 1e-9;
        const double theta_per = sh.theta_period;

        // 1. 3-body exact overlap sampling
        {
            int64_t todo = base_per + (ch < rem ? 1 : 0);
            Rng64 rng((seed_base + si * 1000003ULL) ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(ch + 1)));
            int64_t nonov = 0, trials = 0;

            auto draw_in_N0 = [&](PlacedParticle& p) {
                while (true) {
                    ++trials;
                    double r = R_samp * std::sqrt(rng.uniform01());
                    double phi = TWO_PI * rng.uniform01();
                    double x = r * std::cos(phi);
                    double y = r * std::sin(phi);
                    double t = sh.is_centered_disk ? 0.0 : (theta_per * rng.uniform01());
                    double ct = sh.is_centered_disk ? 1.0 : std::cos(t);
                    double st = sh.is_centered_disk ? 0.0 : std::sin(t);
                    p.x = x; p.y = y; p.theta = t; p.ct = ct; p.st = st;
                    build_rotated_template(sh, ct, st, p.rot_tpl);
                    if (shapes_overlap(sh, tpl0, p, {{x,y}})) {
                        return;
                    }
                }
            };

            PlacedParticle p1, p2;
            for (int64_t k = 0; k < todo; ++k) {
                draw_in_N0(p1);
                draw_in_N0(p2);
                if (!shapes_overlap(sh, p1.rot_tpl, p2, {{p2.x-p1.x,p2.y-p1.y}, {p1.x,p1.y}, &p2})) {
                    ++nonov;
                }
            }
            ch_nonov[job] = nonov;
            ch_trials[job] = trials;
            ch_pairs[job] = todo;
        }

        // 2. V_ex(0) and V_ex(pi) -> generalized antiparallel asymmetry
        {
            int64_t todo = base_a + (ch < rem_a ? 1 : 0);
            Rng64 rng((seed_base + 777777ULL + si * 999983ULL) ^ (0x517CC1B727220A95ULL * static_cast<uint64_t>(ch + 1)));
            int64_t both = 0, plus = 0, minus = 0;
            const auto& p_ang0 = p_ang0_all[si];
            const auto& p_angpi = p_angpi_all[si];
            for (int64_t k = 0; k < todo; ++k) {
                double r = R_samp * std::sqrt(rng.uniform01());
                double phi = TWO_PI * rng.uniform01();
                double x = r * std::cos(phi);
                double y = r * std::sin(phi);
                bool h0 = shapes_overlap(sh, tpl0, p_ang0, {{x,y}});
                bool hpi = shapes_overlap(sh, tpl0, p_angpi, {{x,y}});
                both += h0 && hpi;
                plus += h0 && !hpi;
                minus += !h0 && hpi;
            }
            ch_both[job] = both;
            ch_plus[job] = plus;
            ch_minus[job] = minus;
        }
    }

    std::vector<JsonValue> out_rows(n_shapes);
    for (size_t si = 0; si < n_shapes; ++si) {
        const auto& sh = shapes[si];
        const double R_samp = 2.0 * sh.r_max + 1e-9;
        const double A_disk = PI * R_samp * R_samp;
        int64_t tot_nonov = 0, tot_trials = 0, tot_pairs = 0, both = 0, plus = 0, minus = 0;
        const size_t base_j = si * static_cast<size_t>(n_chunks);
        for (int ch = 0; ch < n_chunks; ++ch) {
            tot_nonov += ch_nonov[base_j + ch];
            tot_trials += ch_trials[base_j + ch];
            tot_pairs += ch_pairs[base_j + ch];
            both += ch_both[base_j + ch];
            plus += ch_plus[base_j + ch];
            minus += ch_minus[base_j + ch];
        }
        // Waiting times for the K hits are independent of the accepted configurations.
        // Negative-binomial factorial ratios estimate p^j without inverse-stopping bias.
        const long double K = 2 * tot_pairs, T = tot_trials, M = tot_pairs, H = tot_nonov;
        const long double p = (K - 1) / (T - 1);
        const long double p2 = p * ((K - 2) / (T - 2));
        const long double var_p = p * (T - K) / ((T - 1) * (T - 2)); // p_hat² - p2_hat
        const long double eta3 = H / M;
        const long double var_eta = eta3 * (1 - eta3) / (M - 1);
        const long double eta_sq = eta3 * ((H - 1) / (M - 1));
        // p2_hat² - p4_hat, factored to avoid cancellation. At T=K all trials hit.
        const long double var_p2 = T == K ? 0 : p2 * 2 * (T - K) *
            ((K - 2) / ((T - 2) * (T - 1) * (T - 3)) +
             (K - 3) / ((T - 3) * (T - 2) * (T - 4)));
        const double vex = A_disk * p;
        const double vex_se = A_disk * std::sqrt(var_p);
        const double eta3_se = std::sqrt(var_eta);
        const long double A2 = static_cast<long double>(A_disk) * A_disk;
        const double I3 = A2 * eta3 * p2;
        const double I3_se = A2 * std::sqrt(var_eta * p2 * p2 + eta_sq * var_p2);
        const double b3 = 0.5 * I3;
        const double C3 = A2 * p2 * (1 + eta3);

        const long double N = n_asym;
        const long double mean_diff = (plus - minus) / N;
        const double vex_0 = A_disk * ((both + plus) / N);
        const double vex_pi = A_disk * ((both + minus) / N);
        const double a_asym = A_disk * mean_diff;
        // Sum of squared deviations of the three possible values of h0-hpi.
        const long double ss = plus * (1 - mean_diff) * (1 - mean_diff) +
            minus * (1 + mean_diff) * (1 + mean_diff) +
            (n_asym - plus - minus) * mean_diff * mean_diff;
        const double a_asym_se = A_disk * std::sqrt(ss / (N * (N - 1)));

        std::map<std::string, JsonValue> row;
        row["trials"] = JsonValue::make_int(tot_trials);
        row["hits"] = JsonValue::make_int(2 * tot_pairs);
        row["nonoverlap_pairs"] = JsonValue::make_int(tot_nonov);
        row["asym_plus"] = JsonValue::make_int(plus);
        row["asym_minus"] = JsonValue::make_int(minus);
        row["sampling_area"] = JsonValue::make_double(A_disk);
        row["id"] = JsonValue::make_string(sh.id);
        row["area"] = JsonValue::make_double(sh.area);
        row["perimeter"] = JsonValue::make_double(sh.perimeter);
        row["r_max"] = JsonValue::make_double(sh.r_max);
        row["r_in"] = JsonValue::make_double(sh.r_in);
        row["vex"] = JsonValue::make_double(vex);
        row["vex_se"] = JsonValue::make_double(vex_se);
        row["vex_0"] = JsonValue::make_double(vex_0);
        row["vex_pi"] = JsonValue::make_double(vex_pi);
        row["A_asym"] = JsonValue::make_double(a_asym);
        row["A_asym_se"] = JsonValue::make_double(a_asym_se);
        row["eta3"] = JsonValue::make_double(eta3);
        row["eta3_se"] = JsonValue::make_double(eta3_se);
        row["I3"] = JsonValue::make_double(I3);
        row["I3_se"] = JsonValue::make_double(I3_se);
        row["b3"] = JsonValue::make_double(b3);
        row["C3"] = JsonValue::make_double(C3);
        out_rows[si] = JsonValue::make_object(std::move(row));
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::map<std::string, JsonValue> root;
    root["workers"] = JsonValue::make_int(workers);
    root["n_pairs"] = JsonValue::make_int(static_cast<long long>(n_pairs));
    root["n_asym"] = JsonValue::make_int(static_cast<long long>(n_asym));
    root["wall_seconds"] = JsonValue::make_double(wall);
    root["results"] = JsonValue::make_array(std::move(out_rows));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    std::cout << "virial shapes=" << shapes.size() << " n_pairs=" << n_pairs << " workers=" << workers << " wall=" << wall << "s\n";
    return 0;
}

// ============================================================================
// Atlas v2 Minimal Extensions:
//   1. Two-species (enantiomer L/R) exact collision & voxel-elimination helpers
//   2. `verify-poses`: independent cold periodic zero-overlap audit on saved poses
//   3. `run-racemic-batch`: coupled 3-arm (pure_L / pure_R / racemic_50_50) RSA
// (All monodisperse routines above remain completely untouched.)
// ============================================================================

[[gnu::noinline]] inline bool exact_shape_gt_hetero(
    const UnionShape& shA, const RotatedTemplate& a,
    const UnionShape& shB, const PlacedParticle& b,
    const PoseShift& shift, const double* deltaA
) {
    const size_t mA = shA.prims.size();
    const size_t mB = shB.prims.size();
    for (size_t i = 0; i < mA; ++i) {
        const double threshold = deltaA ? deltaA[i] : 0.0;
        Vec2 abuf[2];
        const CoverCore ca = cover_core(shA, a, i, abuf);
        for (size_t j = 0; j < mB; ++j) {
            Vec2 bbuf[2];
            const CoverCore cb = cover_core(shB, b.rot_tpl, j, bbuf);
            if (ca.nv == 1 && cb.nv == 1) {
                if (exact_disk_gt(ca.vertices[0], cb.vertices[0], shift, ca.r, cb.r, threshold)) return true;
            } else {
                if (exact_core_gt(ca.vertices, ca.nv, cb.vertices, cb.nv, shift, ca.r, cb.r, threshold)) return true;
            }
        }
    }
    return false;
}

inline bool shapes_overlap_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b
) noexcept {
    if (shA.extreme_scale || shB.extreme_scale)
        return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, nullptr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double rsum_max = shA.r_max + shB.r_max;
    if (d2 >= rsum_max * rsum_max) return false;
    const double rsum_in = shA.r_in + shB.r_in;
    if (shA.r_in > 0.0 && shB.r_in > 0.0 && d2 < rsum_in * rsum_in) return true;

    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const double sg = std::max(shA.squared_guard, shB.squared_guard);
    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    const bool use_cl = shA.use_clusters && shB.use_clusters;

    if (shA.all_disks && shB.all_disks) {
        const double* ax = tplA.rx.data(); const double* ay = tplA.ry.data(); const double* dra = shA.d_r.data();
        const double* bx = pB.rot_tpl.rx.data(); const double* by = pB.rot_tpl.ry.data(); const double* drb = shB.d_r.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], 0.0, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], 0.0, sg)) return true;
        return false;
    } else if (shA.all_capsules && shB.all_capsules) {
        const RotCapsule* ca_p = tplA.caps.data(); const RotCapsule* cb_p = pB.rot_tpl.caps.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                                       shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b], shift_b, 0.0, gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                           shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b], shift_b, 0.0, gg, sg)) return true;
        return false;
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const RotPrimMeta* ma = tplA.meta.data(); const RotPrimMeta* mb = pB.rot_tpl.meta.data();
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                                           mb[b], vb + mb[b].v_off, nb + mb[b].n_off, shift_b, 0.0, gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                               mb[b], vb + mb[b].v_off, nb + mb[b].n_off, shift_b, 0.0, gg, sg)) return true;
        return false;
    }
    return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, nullptr);
}

inline bool particle_eliminates_voxel_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double h_xy, double center_guard
) noexcept {
    if (shA.extreme_scale || shB.extreme_scale)
        return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, delta_safe_arr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double rsum_max = shA.r_max + shB.r_max;
    if (d2 >= rsum_max * rsum_max) return false;
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const double sg = std::max(shA.squared_guard, shB.squared_guard);
    const double col_in = (shA.r_in + shB.r_in) - h_xy - center_guard - gg;
    if (shA.r_in > 0.0 && shB.r_in > 0.0 && col_in > 0.0 && d2 < col_in * col_in) return true;

    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    const bool use_cl = shA.use_clusters && shB.use_clusters && cluster_min_delta != nullptr;

    if (shA.all_disks && shB.all_disks) {
        const double* ax = tplA.rx.data(); const double* ay = tplA.ry.data(); const double* dra = shA.d_r.data();
        const double* bx = pB.rot_tpl.rx.data(); const double* by = pB.rot_tpl.ry.data(); const double* drb = shB.d_r.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], delta_safe_arr[a], sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], delta_safe_arr[a], sg)) return true;
        return false;
    } else if (shA.all_capsules && shB.all_capsules) {
        const RotCapsule* ca_p = tplA.caps.data(); const RotCapsule* cb_p = pB.rot_tpl.caps.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                                       shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b],
                                       shift_b, delta_safe_arr[a], gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                           shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b],
                           shift_b, delta_safe_arr[a], gg, sg)) return true;
        return false;
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const RotPrimMeta* ma = tplA.meta.data(); const RotPrimMeta* mb = pB.rot_tpl.meta.data();
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                                           mb[b], vb + mb[b].v_off, nb + mb[b].n_off,
                                           shift_b, delta_safe_arr[a], gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                               mb[b], vb + mb[b].v_off, nb + mb[b].n_off,
                               shift_b, delta_safe_arr[a], gg, sg)) return true;
        return false;
    }
    return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, delta_safe_arr);
}

inline double shapes_max_pd_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b
) noexcept {
    if (&shA == &shB) return shapes_max_pd(shA, tplA, pB, shift_b);
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    double best = -1e300;
    if (shA.all_disks && shB.all_disks) {
        for (size_t a = 0; a < mA; ++a) {
            for (size_t b = 0; b < mB; ++b) {
                const double r = shA.d_r[a] + shB.d_r[b];
                const Vec2 diff{(pB.rot_tpl.rx[b] + shift_b.x) - tplA.rx[a],
                                (pB.rot_tpl.ry[b] + shift_b.y) - tplA.ry[a]};
                const double reach = r - best + gg;
                const double dd = norm2(diff);
                if (reach <= 0.0 || dd > reach * reach) continue;
                double pd = r - ((shA.extreme_scale || shB.extreme_scale) ? norm(diff) : std::sqrt(dd));
                if (std::abs(pd) <= gg) {
                    const auto t = exact_shift(shift_b);
                    const Dyad x = t.x + pB.rot_tpl.rx[b] - tplA.rx[a];
                    const Dyad y = t.y + pB.rot_tpl.ry[b] - tplA.ry[a];
                    const Dyad rad = Dyad(shA.d_r[a]) + shB.d_r[b];
                    const Dyad gap = rad * rad - x * x - y * y;
                    const long double sum = rad.convert_to<long double>() +
                        std::hypot(x.convert_to<long double>(), y.convert_to<long double>());
                    pd = static_cast<double>(gap.convert_to<long double>() / sum);
                }
                if (pd > best) best = pd;
            }
        }
    } else if (shA.all_capsules && shB.all_capsules) {
        for (size_t a = 0; a < mA; ++a) {
            const auto& ca = tplA.caps[a];
            for (size_t b = 0; b < mB; ++b) {
                const auto& cb = pB.rot_tpl.caps[b];
                const double reach = shA.c_br[a] + shB.c_br[b] - best;
                if (reach <= 0.0 || norm2((cb.bc + shift_b) - ca.bc) > reach * reach) continue;
                const bool disks = shA.c_is_disk[a] || shB.c_is_disk[b];
                const double core = disks ? 0.0 : cap_core_depth(ca.v0, ca.e, cb.v0 + shift_b, cb.e, ca.inv_len, cb.inv_len);
                if ((!disks && std::abs(core) <= gg) || shA.extreme_scale || shB.extreme_scale) {
                    const Vec2 av[] = {ca.v0, ca.v1}, bv[] = {cb.v0, cb.v1};
                    best = std::max(best, exact_metric_pd(av, shA.c_is_disk[a] ? 1 : 2, bv, shB.c_is_disk[b] ? 1 : 2,
                                                          shift_b, shA.c_r[a], shB.c_r[b]));
                    continue;
                }
                double sd = core;
                if (!(core > 0.0)) {
                    const double d0 = dist2_point_segment_pre(cb.v0 + shift_b, ca.v0, ca.e, ca.inv_ee);
                    const double d1 = dist2_point_segment_pre(cb.v1 + shift_b, ca.v0, ca.e, ca.inv_ee);
                    const double d2 = dist2_point_segment_pre(ca.v0 - shift_b, cb.v0, cb.e, cb.inv_ee);
                    const double d3 = dist2_point_segment_pre(ca.v1 - shift_b, cb.v0, cb.e, cb.inv_ee);
                    sd = -std::sqrt(std::min({d0, d1, d2, d3}));
                }
                const double pd = shA.c_r[a] + shB.c_r[b] + sd;
                if (pd > best) best = pd;
            }
        }
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        for (size_t a = 0; a < mA; ++a) {
            const auto& pa = tplA.meta[a];
            for (size_t b = 0; b < mB; ++b) {
                const auto& q = pB.rot_tpl.meta[b];
                const double reach = pa.br + q.br - best;
                if (reach <= 0.0 || norm2((q.bc + shift_b) - pa.bc) > reach * reach) continue;
                double pd = prims_exact_pd(pa, va + pa.v_off, na + pa.n_off, q, vb + q.v_off, nb + q.n_off, shift_b, gg);
                if (!std::isfinite(pd) || shA.extreme_scale || shB.extreme_scale)
                    pd = exact_metric_pd(va + pa.v_off, pa.nv, vb + q.v_off, q.nv, shift_b, pa.r, q.r);
                if (pd > best) best = pd;
            }
        }
    } else {
        for (size_t a = 0; a < mA; ++a) {
            Vec2 abuf[2]; const CoverCore ca = cover_core(shA, tplA, a, abuf);
            for (size_t b = 0; b < mB; ++b) {
                Vec2 bbuf[2]; const CoverCore cb = cover_core(shB, pB.rot_tpl, b, bbuf);
                double pd = exact_metric_pd(ca.vertices, ca.nv, cb.vertices, cb.nv, shift_b, ca.r, cb.r);
                if (pd > best) best = pd;
            }
        }
    }
    return best;
}

inline bool audit_overlap_hetero(
    const UnionShape& shA, const RotatedTemplate& a,
    const UnionShape& shB, const PlacedParticle& b,
    const PoseShift& shift, double pd
) {
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    if (!shA.extreme_scale && !shB.extreme_scale && std::abs(pd) > gg) return pd > 0.0;
    return exact_shape_gt_hetero(shA, a, shB, b, shift, nullptr);
}

inline int find_overlap_hetero(
    const UnionShape* shapes[2], int spA,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    RotatedTemplate& probe_tpl,
    double x, double y, double theta, double& ct, double& st, bool& tpl_built
) noexcept {
    const UnionShape& shA = *shapes[spA];
    const double rmax_eff = std::max(shapes[0]->r_max, shapes[1]->r_max);
    const double r2max = 4.0 * rmax_eff * rmax_eff;
    const bool extreme = shapes[0]->extreme_scale || shapes[1]->extreme_scale;
    auto ensure_tpl = [&]() noexcept {
        if (!tpl_built) {
            ct = std::cos(theta);
            st = std::sin(theta);
            build_rotated_template(shA, ct, st, probe_tpl);
            tpl_built = true;
        }
    };
    if (grid.use_grid) {
        int ix = static_cast<int>(x * grid.inv_cell);
        int iy = static_cast<int>(y * grid.inv_cell);
        if (ix >= grid.nc) ix = grid.nc - 1;
        if (iy >= grid.nc) iy = grid.nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        for (int slot = 0; slot < 9; ++slot) {
            int nx = ix + TorusCellList::kCellDX[slot];
            int ny = iy + TorusCellList::kCellDY[slot];
            if (nx < 0) nx += grid.nc; else if (nx >= grid.nc) nx -= grid.nc;
            if (ny < 0) ny += grid.nc; else if (ny >= grid.nc) ny -= grid.nc;
            for (int pid = grid.head[ny * grid.nc + nx]; pid != -1; pid = grid.next[pid]) {
                const auto& pb = placed[pid];
                const double dx = grid.min_img(pb.x, x);
                const double dy = grid.min_img(pb.y, y);
                if (!extreme && dx * dx + dy * dy >= r2max) continue;
                const UnionShape& shB = *shapes[pb.species];
                const double rsum_in = shA.r_in + shB.r_in;
                if (!extreme && shA.r_in > 0.0 && shB.r_in > 0.0 && dx * dx + dy * dy < rsum_in * rsum_in) return pid;
                ensure_tpl();
                if (shapes_overlap_hetero(shA, probe_tpl, shB, pb, {{dx, dy}, {x, y}, &pb, grid.L})) return pid;
            }
        }
        return -1;
    }
    const int n = static_cast<int>(placed.size());
    for (int pid = 0; pid < n; ++pid) {
        const auto& pb = placed[pid];
        const UnionShape& shB = *shapes[pb.species];
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const double dx = grid.image_delta(pb.x, x, sx);
                const double dy = grid.image_delta(pb.y, y, sy);
                if (!extreme && dx * dx + dy * dy >= r2max) continue;
                ensure_tpl();
                if (shapes_overlap_hetero(shA, probe_tpl, shB, pb, {{dx, dy}, {x, y}, &pb, grid.L})) return pid;
            }
        }
    }
    ensure_tpl();
    PlacedParticle self_p;
    self_p.x = x; self_p.y = y; self_p.theta = theta; self_p.ct = ct; self_p.st = st;
    self_p.species = static_cast<uint8_t>(spA);
    self_p.rot_tpl = probe_tpl;
    for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
        for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
            if (sx == 0 && sy == 0) continue;
            if (shapes_overlap_hetero(shA, probe_tpl, shA, self_p, {{sx * grid.L, sy * grid.L}, {x, y}, &self_p, grid.L})) return -2;
        }
    }
    return -1;
}

inline bool check_voxel_killed_hetero(
    const UnionShape* shapes[2], int spA,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedTemplate& probe_tpl,
    double xc, double yc,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double h_xy, double center_guard,
    int& hint_killer,
    int min_pid = 0
) noexcept {
    const UnionShape& shA = *shapes[spA];
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            const double dx = grid.min_img(p.x, xc), dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                    {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard))
                return true;
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            const double dx = grid.min_img(p.x, xc), dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                    {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    }
    for (int pid : nbs) {
        if (pid < min_pid) continue;
        const auto& p = placed[pid];
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const double dx = grid.image_delta(p.x, xc, sx);
                const double dy = grid.image_delta(p.y, yc, sy);
                if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                        {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard)) {
                    hint_killer = pid;
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool multi_owner_covers_voxel_hetero(
    const UnionShape* shapes[2], int spA, const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
    const RotatedTemplate& probe, const Voxel& v,
    double hx, double hy, double ht, double center_guard
) {
    const UnionShape& shA = *shapes[spA];
    if (shapes[0]->extreme_scale || shapes[1]->extreme_scale || !grid.use_grid) return false;
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0 && std::isfinite(hx + hy + ht + center_guard))) return false;
    if (!shA.is_centered_disk && !cover_rotation_bound(v.tc)) return false;
    std::array<CoverOwner, 7> owners;
    int n = 0, attempts = 0;
    const size_t mA = shA.prims.size();
    const double rmax_eff = std::max(shapes[0]->r_max, shapes[1]->r_max);
    UnionShape sh_scale = shA;
    sh_scale.r_max = rmax_eff;
    const double sweep = hx + hy + ht * shA.r_core_max + center_guard;
    for (int pid : nbs) {
        const auto& b = placed[pid];
        const UnionShape& shB = *shapes[b.species];
        if (!shB.is_centered_disk && !cover_rotation_bound(b.theta, &b)) continue;
        const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
        const size_t mB = shB.prims.size();
        const bool use_cl = shA.use_clusters && shB.use_clusters;
        const size_t gA_cnt = use_cl ? shA.clusters.size() : 1;
        const size_t gB_cnt = use_cl ? shB.clusters.size() : 1;
        for (size_t g = 0; g < gA_cnt; ++g) for (size_t h = 0; h < gB_cnt; ++h) {
            size_t a0 = 0, a1 = mA, b0 = 0, b1 = mB;
            if (use_cl) {
                const auto& ca = shA.clusters[g]; const auto& cb = shB.clusters[h];
                const double reach = ca.R + cb.R + sweep;
                if (norm2(shift + b.rot_tpl.cl_c[h] - probe.cl_c[g]) > reach * reach) continue;
                a0 = ca.start; a1 = a0 + ca.count; b0 = cb.start; b1 = b0 + cb.count;
            }
            for (size_t i = a0; i < a1; ++i) {
                Vec2 abuf[2]; const auto ca = cover_core(shA, probe, i, abuf);
                for (size_t j = b0; j < b1; ++j) {
                    Vec2 bbuf[2]; const auto cb = cover_core(shB, b.rot_tpl, j, bbuf);
                    const double reach = ca.bound + cb.bound + sweep;
                    if (norm2(shift + cb.center - ca.center) > reach * reach) continue;
                    if (++attempts > 128) goto finish;
                    CoverOwner owner{};
                    bool possible = false;
                    if (ca.nv > 2 && cb.nv > 2) {
                        const auto& ma = probe.meta[i]; const auto& mb = b.rot_tpl.meta[j];
                        possible = polygon_cover_owner(sh_scale, ma, ca.vertices, probe.norms.data() + ma.n_off,
                            mb, cb.vertices, b.rot_tpl.norms.data() + mb.n_off, shift, hx, hy, ht, center_guard, owner);
                    } else {
                        possible = material_ball_owner(sh_scale, ca, cb, shift, hx, hy, ht, center_guard, owner);
                    }
                    if (!possible) continue;
                    if (owner.count == 0) return true;
                    owners[n++] = owner;
                    if (n == static_cast<int>(owners.size())) goto finish;
                }
            }
        }
    }
finish:
    if (n < 2) return false;
    const CoverPlane* chosen[7];
    int budget = 128;
    return all_failures_excluded(owners.data(), n, 0, chosen, budget);
}

inline bool corner_owner_covers_hetero(
    const UnionShape* shapes[2], int spA, const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
    const RotatedTemplate& probe, const Voxel& v,
    double hx, double hy, double ht, double center_guard
) {
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0)) return false;
    const double inf = std::numeric_limits<double>::infinity();
    const double x[] = {std::nextafter(v.xc - hx, -inf), std::nextafter(v.xc + hx, inf)};
    const double y[] = {std::nextafter(v.yc - hy, -inf), std::nextafter(v.yc + hy, inf)};
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(y[0]) || !std::isfinite(y[1])) return false;
    const UnionShape& shA = *shapes[spA];
    const size_t mA = shA.prims.size();
    for (int pid : nbs) {
        const auto& p = placed[pid];
        const UnionShape& shB = *shapes[p.species];
        const auto& b = p.rot_tpl;
        const size_t mB = shB.prims.size();
        const double gg = std::max(shA.geom_guard, shB.geom_guard);
        const double sg = std::max(shA.squared_guard, shB.squared_guard);
        const bool extreme = shA.extreme_scale || shB.extreme_scale;
        auto nearest = [&](double a) { return a > grid.half_L ? -1 : a < -grid.half_L ? 1 : 0; };
        const int ix = nearest(p.x - v.xc), iy = nearest(p.y - v.yc);
        const int lim = grid.periodic_lim;
        for (int sx = grid.use_grid ? ix : -lim; sx <= (grid.use_grid ? ix : lim); ++sx) {
            for (int sy = grid.use_grid ? iy : -lim; sy <= (grid.use_grid ? iy : lim); ++sy) {
                std::array<PoseShift, 4> corners;
                int k = 0;
                for (double xc : x) for (double yc : y)
                    corners[k++] = {{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)}, {xc, yc}, &p, grid.L};
                for (size_t i = 0; i < mA; ++i) {
                    const double sweep = shA.prims[shA.cluster_order[i]].r_core * std::min(ht, 2.0);
                    const double d = sweep + center_guard + gg;
                    const double delta = d + roundoff(d);
                    if (!std::isfinite(delta)) continue;
                    for (size_t j = 0; j < mB; ++j) {
                        auto covered = [&](const PoseShift& shift) {
                            if (shA.all_disks && shB.all_disks) {
                                const Vec2 a0{probe.rx[i], probe.ry[i]}, b0{b.rx[j], b.ry[j]};
                                if (extreme) return exact_disk_gt(a0, b0, shift, shA.d_r[i], shB.d_r[j], delta);
                                return disk_gt(a0, b0, shift, shA.d_r[i], shB.d_r[j], delta, sg);
                            }
                            if (shA.all_capsules && shB.all_capsules) {
                                const auto& a0 = probe.caps[i]; const auto& b0 = b.caps[j];
                                if (extreme) {
                                    const Vec2 va[]{a0.v0, a0.v1}, vb[]{b0.v0, b0.v1};
                                    return exact_core_gt(va, shA.c_is_disk[i] ? 1 : 2, vb, shB.c_is_disk[j] ? 1 : 2,
                                                         shift, shA.c_r[i], shB.c_r[j], delta);
                                }
                                return cap_gt(a0, b0, shA.c_is_disk[i], shB.c_is_disk[j], shA.c_r[i], shB.c_r[j],
                                              shA.c_br[i], shB.c_br[j], shift, delta, gg, sg);
                            }
                            if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
                                const auto& ma = probe.meta[i]; const auto& mb = b.meta[j];
                                const auto *va = probe.verts.data() + ma.v_off, *vb = b.verts.data() + mb.v_off;
                                if (extreme) return exact_core_gt(va, ma.nv, vb, mb.nv, shift, ma.r, mb.r, delta);
                                return prim_pd_gt(ma, va, probe.norms.data() + ma.n_off, mb, vb, b.norms.data() + mb.n_off,
                                                  shift, delta, gg, sg);
                            }
                            Vec2 abuf[2], bbuf[2];
                            const auto ca = cover_core(shA, probe, i, abuf);
                            const auto cb = cover_core(shB, b, j, bbuf);
                            return exact_core_gt(ca.vertices, ca.nv, cb.vertices, cb.nv, shift, ca.r, cb.r, delta);
                        };
                        if (std::all_of(corners.begin(), corners.end(), covered)) return true;
                    }
                }
            }
        }
    }
    return false;
}

struct LocalCoverHetero {
    const UnionShape* shapes[2];
    int spA;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    const double rmax_eff;
    std::vector<int> neighbors;
    std::vector<double> deltas, cluster_deltas;
    RotatedTemplate probe;

    LocalCoverHetero(const UnionShape* s[2], int species_a, const TorusCellList& cells,
                     const std::vector<PlacedParticle>& particles, double guard)
        : shapes{s[0], s[1]}, spA(species_a), grid(cells), placed(particles), base_guard(guard),
          rmax_eff(std::max(s[0]->r_max, s[1]->r_max)) {}

    bool prove(const ProofBox& box, int& budget, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const UnionShape& shA = *shapes[spA];
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI * shA.r_core_max);
        const double reach = 2.0 * rmax_eff + std::hypot(hx, hy);
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (!shA.is_centered_disk) {
            if (!cover_rotation_bound(v.tc)) return false;
            std::erase_if(neighbors, [&](int pid) {
                return !shapes[placed[pid].species]->is_centered_disk &&
                       !cover_rotation_bound(placed[pid].theta, &placed[pid]);
            });
        }
        if (neighbors.empty()) return false;
        build_rotated_template(shA, std::cos(v.tc), std::sin(v.tc), probe);
        fill_delta_safe_array(shA, hx, hy, ht, deltas, cluster_deltas, guard);
        const double* cl_min = shA.use_clusters ? cluster_deltas.data() : nullptr;
        const double h_xy = std::hypot(hx, hy);
        int hint = -1;
        if (check_voxel_killed_hetero(shapes, spA, grid, placed, neighbors, probe, v.xc, v.yc,
                deltas.data(), cl_min, h_xy, guard, hint)) return true;
        if (multi_owner_covers_voxel_hetero(shapes, spA, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (corner_owner_covers_hetero(shapes, spA, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;
        const int axis = longest_axis(box.half, shA.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0 && center - step < center && center + step > center)) return false;
        double& coordinate = axis == 0 ? child.center.xc : axis == 1 ? child.center.yc : child.center.tc;
        coordinate = center - step;
        if (!prove(child, budget, depth + 1)) return false;
        coordinate = center + step;
        return prove(child, budget, depth + 1);
    }
};

struct RacemicVoxel {
    double xc;
    double yc;
    double tc;
    uint8_t sp;
};

struct RacemicTask {
    std::string label;
    std::string shape_L_id;
    std::string shape_R_id;
    std::string mode = "racemic_50_50"; // pure_L | pure_R | racemic_50_50
    double L = 48.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 120;
    size_t max_active_voxels = 96000000;
    bool dump_poses = false;
    bool verify_overlap = true;
};

inline SimResult run_racemic_task(const UnionShape& shL, const UnionShape& shR, const RacemicTask& task) {
    auto t_start = std::chrono::steady_clock::now();
    const UnionShape* shapes[2] = {&shL, &shR};
    const int mode_code = (task.mode == "pure_L") ? 0 : (task.mode == "pure_R" ? 1 : 2);
    if (task.mode != "pure_L" && task.mode != "pure_R" && task.mode != "racemic_50_50")
        throw std::runtime_error("Unknown racemic mode: " + task.mode);
    if (std::abs(shL.area - shR.area) > 1e-6)
        throw std::runtime_error("Enantiomer area mismatch between L and R");

    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_L_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = std::max(shL.theta_period, shR.theta_period);
    const double rmax_eff = std::max(shL.r_max, shR.r_max);
    const double rcore_eff = std::max(shL.r_core_max, shR.r_core_max);
    const double area_mean = 0.5 * (shL.area + shR.area);

    // Coupled RNG streams: pure_L, pure_R, and racemic_50_50 share identical Stage-1 (x, y, th, dt)
    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
    Rng64 tau_rng(task.seed ^ 0x517CC1B727220A95ULL);
    Rng64 sp_rng(task.seed ^ 0x55AA55AA12345678ULL);
    Rng64 vox_rng(task.seed ^ 0x9988776655443322ULL);
    Rng64 vox_tau_rng(task.seed ^ 0x243F6A8885A308D3ULL);

    std::vector<PlacedParticle> placed;
    const size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, rmax_eff, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    auto center_guard = [&](int level) {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() * (4.0 * L + 4.0 * TWO_PI * rcore_eff);
    };

    // Stage 1: Coupled Continuous-Time Poisson Prefill
    uint64_t props = 0;
    double tau_phys = 0.0;
    bool unresolved_time = false;
    RotatedTemplate probe_tpl;
    while (true) {
        if (!advance_event_time(tau_phys, tau_rng.uniform01(), area_box)) {
            unresolved_time = true;
            break;
        }
        if (tau_phys > task.tau_prefill) {
            tau_phys = task.tau_prefill;
            break;
        }
        ++props;

        const double x = rng.uniform01() * L;
        const double y = rng.uniform01() * L;
        const double th = rng.uniform01() * theta_per;
        const uint64_t sp_bit = sp_rng.next_u64() & 1ULL;
        const int sp = (mode_code < 2) ? mode_code : static_cast<int>(sp_bit);

        double ct = 1.0, st = 0.0;
        bool tpl_built = false;
        if (find_overlap_hetero(shapes, sp, grid, placed, probe_tpl, x, y, th, ct, st, tpl_built) == -1) {
            if (!tpl_built) {
                ct = std::cos(th); st = std::sin(th);
                build_rotated_template(*shapes[sp], ct, st, probe_tpl);
            }
            const int pid = static_cast<int>(placed.size());
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
            pp.species = static_cast<uint8_t>(sp);
            pp.rot_tpl = probe_tpl;
            placed.push_back(std::move(pp));
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = (static_cast<double>(placed.size()) * area_mean) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // Stage 2: Exact Measure-Preserving Multi-Species 3D Voxel Finisher
    if (unresolved_time || !task.voxel_finish) {
        res.endpoint_status = unresolved_time ? "unresolved_event_time" : "rejection_stall";
        if (unresolved_time) res.residual_voxel_fraction = 1.0;
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();
        const int nx = std::max(4, static_cast<int>(std::ceil(L / std::max(0.05, task.init_voxel_dx))));
        const int nt = (shL.is_centered_disk && shR.is_centered_disk)
            ? 1 : std::max(8, static_cast<int>(std::round(task.init_voxel_nt * (theta_per / TWO_PI))));
        const double dx0 = L / nx, dt0 = theta_per / nt;
        double hx = 0.5 * dx0, hy = 0.5 * dx0, ht = 0.5 * dt0;
        const double n_sheets = (mode_code == 2) ? 2.0 : 1.0;

        std::vector<double> delta_arr[2], cl_min_arr[2];
        for (int sp = 0; sp < 2; ++sp)
            fill_delta_safe_array(*shapes[sp], hx, hy, ht, delta_arr[sp], cl_min_arr[sp], center_guard(0));

        std::vector<RacemicVoxel> active;
        active.reserve(65536);
        std::vector<int> nbs;
        nbs.reserve(64);
        const double init_reach = 2.0 * rmax_eff + std::hypot(hx, hy);
        const double init_hxy = std::hypot(hx, hy);

        for (int sp = 0; sp < 2; ++sp) {
            if (mode_code != 2 && sp != mode_code) continue;
            std::vector<RotatedTemplate> init_tpls(nt);
            for (int it = 0; it < nt; ++it) {
                const double tc = (it + 0.5) * dt0;
                build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), init_tpls[it]);
            }
            const double* cl_ptr = shapes[sp]->use_clusters ? cl_min_arr[sp].data() : nullptr;
            for (int iy = 0; iy < nx; ++iy) for (int ix = 0; ix < nx; ++ix) {
                const double xc = (ix + 0.5) * dx0, yc = (iy + 0.5) * dx0;
                grid.gather_neighbors(placed, xc, yc, init_reach + roundoff(init_reach), nbs);
                int hint = nbs.empty() ? -1 : nbs.front();
                for (int it = 0; it < nt; ++it) {
                    if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, init_tpls[it], xc, yc,
                            delta_arr[sp].data(), cl_ptr, init_hxy, center_guard(0), hint)) {
                        active.push_back({xc, yc, (it + 0.5) * dt0, static_cast<uint8_t>(sp)});
                    }
                }
            }
        }

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        double max_delta_sweep = std::hypot(hx, hy) + 2.0 * rcore_eff * std::sin(0.5 * ht);
        std::vector<RacemicVoxel> next_active;
        std::vector<double> new_delta[2], new_cl_min[2];
        RotatedTemplate vox_tpl, ch_tpl0, ch_tpl1;
        std::unordered_map<uint64_t, RotatedTemplate> parent_cache[2], child_cache[2];
        bool aborted = false;

        auto get_tpl = [&](int sp, double tc, std::unordered_map<uint64_t, RotatedTemplate>& cache,
                           RotatedTemplate& scratch) -> const RotatedTemplate* {
            const uint64_t key = std::bit_cast<uint64_t>(tc);
            auto it = cache.find(key);
            if (it != cache.end()) return &it->second;
            if (cache.size() < 4096) {
                auto& slot = cache[key];
                build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), slot);
                return &slot;
            }
            build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), scratch);
            return &scratch;
        };

        while (!active.empty()) {
            // Optional local multi-owner cover pruning per species sheet on persistent late sheets
            if ((level >= 18 && active.size() >= 8192) || active.size() >= 131072) {
                std::vector<RacemicVoxel> kept;
                kept.reserve(active.size());
                for (int sp = 0; sp < 2; ++sp) {
                    if (mode_code != 2 && sp != mode_code) continue;
                    std::vector<Voxel> sheet;
                    for (const auto& rv : active) if (rv.sp == sp) sheet.push_back({rv.xc, rv.yc, rv.tc});
                    if (sheet.empty()) continue;
                    LocalCoverHetero prover(shapes, sp, grid, placed, center_guard(level));
                    res.cover_checks += sheet.size();
                    for (const auto& sv : sheet) {
                        int b = 31;
                        if (prover.prove({sv, {hx, hy, ht}}, b)) {
                            ++res.covered_voxels;
                        } else {
                            kept.push_back({sv.xc, sv.yc, sv.tc, static_cast<uint8_t>(sp)});
                        }
                    }
                }
                active.swap(kept);
                if (active.empty()) break;
            }

            parent_cache[0].clear(); parent_cache[1].clear();
            child_cache[0].clear(); child_cache[1].clear();
            const int n_at_level_start = static_cast<int>(placed.size());
            const double cur_hxy = std::hypot(hx, hy);
            const double cur_guard = center_guard(level);

            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                const double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                double f_avail = (static_cast<double>(active.size()) * vox_vol_cur) / (n_sheets * area_box * theta_per);
                if (f_avail > 1.0) f_avail = 1.0;
                if (!advance_event_time(tau_phys, vox_tau_rng.uniform01(), area_box * f_avail)) {
                    unresolved_time = true;
                    break;
                }

                const uint64_t idx = vox_rng.uniform_u64(active.size());
                const RacemicVoxel v = active[idx];
                double x = v.xc + (2.0 * vox_rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * vox_rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * vox_rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                bool tpl_built = false;
                ++vox_props;

                const int killer = find_overlap_hetero(shapes, v.sp, grid, placed, probe_tpl, x, y, th, ct, st, tpl_built);
                if (killer == -1) {
                    if (!tpl_built) {
                        ct = std::cos(th); st = std::sin(th);
                        build_rotated_template(*shapes[v.sp], ct, st, probe_tpl);
                    }
                    const int pid = static_cast<int>(placed.size());
                    PlacedParticle pp;
                    pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
                    pp.species = v.sp;
                    pp.rot_tpl = probe_tpl;
                    placed.push_back(std::move(pp));
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* c_tpl = get_tpl(v.sp, v.tc, parent_cache[v.sp], vox_tpl);
                        const double dxp = grid.min_img(pnew.x, v.xc), dyp = grid.min_img(pnew.y, v.yc);
                        const double* cl_ptr = shapes[v.sp]->use_clusters ? cl_min_arr[v.sp].data() : nullptr;
                        if (particle_eliminates_voxel_hetero(*shapes[v.sp], *c_tpl, *shapes[pnew.species], pnew,
                                {{dxp, dyp}, {v.xc, v.yc}, &pnew, L}, delta_arr[v.sp].data(), cl_ptr, cur_hxy, cur_guard)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    ++streak;
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* c_tpl = get_tpl(v.sp, v.tc, parent_cache[v.sp], vox_tpl);
                        const double dxp = grid.min_img(pk.x, v.xc), dyp = grid.min_img(pk.y, v.yc);
                        const double* cl_ptr = shapes[v.sp]->use_clusters ? cl_min_arr[v.sp].data() : nullptr;
                        if (particle_eliminates_voxel_hetero(*shapes[v.sp], *c_tpl, *shapes[pk.species], pk,
                                {{dxp, dyp}, {v.xc, v.yc}, &pk, L}, delta_arr[v.sp].data(), cl_ptr, cur_hxy, cur_guard)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (unresolved_time || active.empty()) break;
            if (level >= task.max_voxel_levels || max_delta_sweep <= cur_guard) {
                aborted = true;
                break;
            }

            const double red_x = cur_hxy - std::hypot(0.5 * hx, hy);
            const double red_y = cur_hxy - std::hypot(hx, 0.5 * hy);
            const double red_t = (shL.is_centered_disk && shR.is_centered_disk)
                ? -1.0 : (2.0 * rcore_eff * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));
            int axis = 0;
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * hx) : hx;
            const double nhy = (axis == 1) ? (0.5 * hy) : hy;
            const double nht = (axis == 2) ? (0.5 * ht) : ht;
            const double new_hxy = std::hypot(nhx, nhy);
            const double new_guard = center_guard(level + 1);
            for (int sp = 0; sp < 2; ++sp)
                fill_delta_safe_array(*shapes[sp], nhx, nhy, nht, new_delta[sp], new_cl_min[sp], new_guard);
            const double new_max_delta = new_hxy + 2.0 * rcore_eff * std::sin(0.5 * nht);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));
            const double parent_search_r = 2.0 * rmax_eff + cur_hxy + roundoff(2.0 * rmax_eff + cur_hxy);
            const bool any_new = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;

            for (const auto& pv : active) {
                grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                const int sp = pv.sp;
                const double* cur_cl = shapes[sp]->use_clusters ? cl_min_arr[sp].data() : nullptr;
                const double* nxt_cl = shapes[sp]->use_clusters ? new_cl_min[sp].data() : nullptr;
                int hint = nbs.empty() ? -1 : nbs[0];
                const RotatedTemplate* p_tpl = (axis != 2 || any_new || !grid.use_grid)
                    ? get_tpl(sp, pv.tc, parent_cache[sp], vox_tpl) : nullptr;

                if (any_new || !grid.use_grid) {
                    const int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                            pv.xc, pv.yc, delta_arr[sp].data(), cur_cl, cur_hxy, cur_guard, hint, min_p)) {
                        continue;
                    }
                }
                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                                cx_arr[k], pv.yc, new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc, pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                                pv.xc, cy_arr[k], new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc, pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedTemplate* tpls[2] = {
                        get_tpl(sp, tc_arr[0], child_cache[sp], ch_tpl0),
                        get_tpl(sp, tc_arr[1], child_cache[sp], ch_tpl1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *tpls[k],
                                pv.xc, pv.yc, new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[k], pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                }
                if (cap_hit) break;
            }
            if (cap_hit) { aborted = true; break; }

            active.swap(next_active);
            for (int sp = 0; sp < 2; ++sp) {
                delta_arr[sp].swap(new_delta[sp]);
                cl_min_arr[sp].swap(new_cl_min[sp]);
            }
            hx = nhx; hy = nhy; ht = nht;
            max_delta_sweep = new_max_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = (static_cast<double>(placed.size()) * area_mean) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        const double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / (n_sheets * area_box * theta_per));
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = unresolved_time ? "unresolved_event_time" :
            (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
    }

    // Kinetics
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = insert_taus[nf - nf / 10 - 1];
        res.tau_95 = qtau(0.95);
        res.tau_98 = qtau(0.98);
        res.tau_99 = qtau(0.99);
        res.tau_995 = qtau(0.995);
        res.tau_last = insert_taus.back();
        for (double tm : miles) {
            if (res.endpoint_status == "unresolved_event_time" && tm > insert_taus.back()) continue;
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            const size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_curve.push_back({tm, (static_cast<double>(cnt) * area_mean) / area_box});
        }
    }

    // Exhaustive periodic zero-overlap verification (homo + heterochiral)
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = 4.0 * rmax_eff * rmax_eff;
        const bool extreme = shL.extreme_scale || shR.extreme_scale;
        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    const double dx = grid.min_img(b.x, a.x), dy = grid.min_img(b.y, a.y);
                    if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                    const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                           {{dx, dy}, {a.x, a.y}, &b, L});
                    if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                             {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                    if (pd > max_pd) max_pd = pd;
                }
            }
        } else {
            const int plim = grid.periodic_lim;
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            const double dx = grid.image_delta(b.x, a.x, sx);
                            const double dy = grid.image_delta(b.y, a.y, sy);
                            if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                            const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                                   {{dx, dy}, {a.x, a.y}, &b, L});
                            if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                     {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    }

    res.n_L = 0;
    res.n_R = 0;
    for (const auto& p : placed) {
        if (p.species == 0) ++res.n_L; else ++res.n_R;
    }
    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        res.pose_species.reserve(placed.size());
        for (const auto& p : placed) {
            res.poses.push_back({p.x, p.y, p.theta});
            res.pose_species.push_back(static_cast<int>(p.species));
        }
        res.arrival_taus = insert_taus;
    }

    res.total_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

inline int cmd_run_racemic_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<RacemicTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        RacemicTask t;
        t.label = tj.at("label").as_string();
        t.shape_L_id = tj.at("shape_L_id").as_string();
        t.shape_R_id = tj.at("shape_R_id").as_string();
        t.mode = tj.at("mode").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 1024.0;
        if (const auto* mj = tj.find("tau_milestones"))
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        tasks.push_back(std::move(t));
    }
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(n_tasks);
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        results[i] = run_racemic_task(smap.at(tasks[i].shape_L_id), smap.at(tasks[i].shape_R_id), tasks[i]);
    }
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    uint64_t tot_pre = 0, tot_vox = 0;
    long long tot_acc = 0;
    int n_elim = 0, n_inc = 0, n_stall = 0, total_ov = 0;
    std::vector<JsonValue> runs_json;
    runs_json.reserve(n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
        const auto& r = results[i];
        tot_pre += r.prefill_proposals; tot_vox += r.voxel_proposals; tot_acc += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_elim;
        else if (r.endpoint_status == "voxel_incomplete" || r.endpoint_status == "unresolved_event_time") ++n_inc;
        else ++n_stall;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["shape_L_id"] = JsonValue::make_string(tasks[i].shape_L_id);
        obj["shape_R_id"] = JsonValue::make_string(tasks[i].shape_R_id);
        obj["mode"] = JsonValue::make_string(tasks[i].mode);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
        obj["voxel_inserted"] = JsonValue::make_int(r.voxel_inserted);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["voxel_proposals"] = JsonValue::make_int(static_cast<long long>(r.voxel_proposals));
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        const double denom = std::max(1e-9, r.total_wall_s);
        obj["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(r.prefill_proposals + r.voxel_proposals) / denom);
        obj["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(r.final_accepted) / denom);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["tau_90"] = JsonValue::make_double(r.tau_90);
        obj["tau_95"] = JsonValue::make_double(r.tau_95);
        obj["tau_98"] = JsonValue::make_double(r.tau_98);
        obj["tau_99"] = JsonValue::make_double(r.tau_99);
        obj["tau_995"] = JsonValue::make_double(r.tau_995);
        obj["tau_last"] = JsonValue::make_double(r.tau_last);
        obj["n_L"] = JsonValue::make_int(r.n_L);
        obj["n_R"] = JsonValue::make_int(r.n_R);
        if (!r.tau_curve.empty()) {
            std::vector<JsonValue> tc;
            for (const auto& kv : r.tau_curve)
                tc.push_back(JsonValue::make_array({JsonValue::make_double(kv.first), JsonValue::make_double(kv.second)}));
            obj["tau_curve"] = JsonValue::make_array(std::move(tc));
        }
        if (!r.poses.empty()) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses)
                ps.push_back(JsonValue::make_array({JsonValue::make_double(p[0]), JsonValue::make_double(p[1]), JsonValue::make_double(p[2])}));
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        if (!r.arrival_taus.empty()) {
            std::vector<JsonValue> ats;
            ats.reserve(r.arrival_taus.size());
            for (double t : r.arrival_taus) ats.push_back(JsonValue::make_double(t));
            obj["arrival_taus"] = JsonValue::make_array(std::move(ats));
        }
        if (!r.pose_species.empty()) {
            std::vector<JsonValue> sps;
            sps.reserve(r.pose_species.size());
            for (int sp : r.pose_species) sps.push_back(JsonValue::make_int(sp));
            obj["pose_species"] = JsonValue::make_array(std::move(sps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }
    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("atlas_racemic");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox));
    root["total_accepted"] = JsonValue::make_int(tot_acc);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre + tot_vox) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_acc) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_elim);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_inc);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_verify_poses(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    const auto& cfgs = cfg.at("configs").as_array();
    const int n_cfgs = static_cast<int>(cfgs.size());
    std::vector<JsonValue> results(n_cfgs);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int ci = 0; ci < n_cfgs; ++ci) {
        const auto& cj = cfgs[ci];
        const std::string label = cj.find("label") ? cj.at("label").as_string() : std::to_string(ci);
        const std::string sidL = cj.at("shape_id").as_string();
        const std::string sidR = cj.find("shape_R_id") ? cj.at("shape_R_id").as_string() : sidL;
        const UnionShape& shL = smap.at(sidL);
        const UnionShape& shR = smap.at(sidR);
        const UnionShape* shapes[2] = {&shL, &shR};
        const double L = cj.at("L").as_double();
        if (!std::isfinite(L) || L <= 0.0) {
            throw std::runtime_error("verify-poses: invalid box size L on " + label);
        }
        const double rmax_eff = std::max(shL.r_max, shR.r_max);
        const auto& poses_arr = cj.at("poses").as_array();
        const int n = static_cast<int>(poses_arr.size());
        std::vector<PlacedParticle> placed(n);
        for (int i = 0; i < n; ++i) {
            const auto& row = poses_arr[i].as_array();
            PlacedParticle& p = placed[i];
            p.x = row.at(0).as_double();
            p.y = row.at(1).as_double();
            p.theta = row.at(2).as_double();
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.theta)) {
                throw std::runtime_error("verify-poses: non-finite pose on " + label);
            }
            if (p.x < 0.0 || p.x >= L || p.y < 0.0 || p.y >= L) {
                throw std::runtime_error("verify-poses: out-of-box coordinate on " + label);
            }
            if (row.size() >= 4) {
                const double sp_d = row.at(3).as_double();
                if (sp_d != 0.0 && sp_d != 1.0) {
                    throw std::runtime_error("verify-poses: invalid species index (must be exact 0 or 1) on " + label);
                }
                p.species = static_cast<uint8_t>(sp_d == 1.0 ? 1 : 0);
            } else {
                p.species = 0;
            }
            p.ct = std::cos(p.theta);
            p.st = std::sin(p.theta);
            build_rotated_template(*shapes[p.species], p.ct, p.st, p.rot_tpl);
        }
        TorusCellList grid;
        grid.init(L, rmax_eff, std::max<size_t>(1, placed.size()));
        int ov = 0;
        double max_pd = -1e9;
        const double rmax2_sq = 4.0 * rmax_eff * rmax_eff;
        const bool extreme = shL.extreme_scale || shR.extreme_scale;
        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    const double dx = grid.min_img(b.x, a.x), dy = grid.min_img(b.y, a.y);
                    if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                    const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                           {{dx, dy}, {a.x, a.y}, &b, L});
                    if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                             {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                    if (pd > max_pd) max_pd = pd;
                }
            }
        } else {
            const int plim = grid.periodic_lim;
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            const double dx = grid.image_delta(b.x, a.x, sx);
                            const double dy = grid.image_delta(b.y, a.y, sy);
                            if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                            const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                                   {{dx, dy}, {a.x, a.y}, &b, L});
                            if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                     {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        double area_sum = 0.0;
        for (const auto& p : placed) area_sum += shapes[p.species]->area;
        std::map<std::string, JsonValue> row;
        row["label"] = JsonValue::make_string(label);
        row["shape_id"] = JsonValue::make_string(sidL);
        row["n_particles"] = JsonValue::make_int(n);
        row["L"] = JsonValue::make_double(L);
        row["area_L"] = JsonValue::make_double(shL.area);
        row["computed_coverage"] = JsonValue::make_double(area_sum / (L * L));
        row["overlap_pairs"] = JsonValue::make_int(ov);
        row["max_pair_pd"] = JsonValue::make_double((max_pd < -1e8) ? 0.0 : max_pd);
        results[ci] = JsonValue::make_object(std::move(row));
    }

    int total_ov = 0;
    for (const auto& r : results) total_ov += static_cast<int>(r.at("overlap_pairs").as_int64());
    std::map<std::string, JsonValue> root;
    root["n_configs"] = JsonValue::make_int(n_cfgs);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["results"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

} // namespace nonconvex_rsa
