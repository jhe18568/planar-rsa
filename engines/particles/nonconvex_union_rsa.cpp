// Exact Zero-Discretization C++20/OpenMP 3D Voxel-Elimination 2D RSA Engine
// for Arbitrary Finite Unions of Convex Primitives (Disks, Capsules, Convex Spheropolygons).
//
// Represents any compact 2D shape S = U_{a=0}^{m-1} K_a (convex, smoothly nonconvex,
// concave-waisted, interlocking, holed / genus >= 1, or disconnected multi-component):
//   - Disk:          B_r(c)
//   - Capsule:       [p0, p1] (+) B_r
//   - Spheropolygon: conv(v_0, ..., v_{k-1}) (+) B_r  (r >= 0)
//
// Core Mathematical Foundations:
//   1. Exact Analytical Unit-Area Normalization (|S| = 1.0, centroid = (0, 0)):
//      Computes exact boundary arrangement of circular arcs & straight segments of
//      partial(U_a K_a) via Green's theorem (automatically exact for concave, holed,
//      and disconnected unions with arbitrary genus and components).
//   2. Exact Collision Kernel:
//      S(p, theta) strictly overlaps S(q, phi) iff exists (a, b) with PD(K_a, K_b) > 0.
//   3. Floating-point 3D voxel elimination:
//      For voxel V = [x_c +- hx] x [y_c +- hy] x [theta_c +- ht], every point of the
//      convex core C_a of component K_a = C_a (+) B_{r_a} shifts from its center-pose
//      position by at most:
//          delta_core_a(V) = hypot(hx, hy) + 2 * R_core_a * sin(ht / 2),
//      where R_core_a = max_{u in C_a} ||u|| (strictly tighter than R_max_a = R_core_a + r_a!).
//      By Hahn-Banach / triangle inequality, if ANY placed particle B and component pair
//      (a, b) satisfy PD(K_a(x_c, y_c, theta_c), K_b(B)) > delta_core_a(V) + 1e-11, then
//      EVERY pose in V strictly overlaps B, so V is eliminated conservatively!
//   4. Distribution-Preserving Greedy-Optimal Single-Axis Equal-Volume Subdivision:
//      Splits whichever of {x, y, theta} gives maximum reduction in delta_sweep (2x fan-out)
//      with lazy killer pruning down to surviving_voxels == 0 ("voxel_eliminated_fp64").
//
// Hard Invariants:
//   - MAX_WORKERS_HARD_CAP = 4 (hard cap <= 4 OpenMP threads).
//   - Bitwise 1T == 4T determinism via per-task SplitMix64 streams.
//   - Strict endpoint labeling:
//       * "voxel_eliminated_fp64" iff voxel_finish && surviving_voxels == 0
//         (NEVER relabeled as FLINT exact rational "SATURATED" / "STRICT_SATURATED"!)
//       * "voxel_incomplete"      iff voxel_finish && surviving_voxels > 0
//       * "rejection_stall"       iff !voxel_finish
//   - Strict separation of gross_proposals_per_sec vs accepted_moves_per_sec.
//   - Exhaustive post-run exact pairwise overlap audit (overlap_pairs == 0).

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <limits>
#include <map>
#include <numbers>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 4;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
static constexpr double VOXEL_SAFE_EPS = 1e-11;
static constexpr int MAX_POLY_VERTS = 16;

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

static void escape_json_string(const std::string& s, std::string& out) {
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

static void serialize_json(const JsonValue& v, std::string& out) {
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

static JsonValue parse_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("cannot open JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    JsonParser p{content, 0};
    return p.parse_value();
}

static void write_json_file(const std::string& path, const JsonValue& v) {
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

inline double wrap_angle_0_2pi(double a) noexcept {
    a = std::fmod(a, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    return a;
}

inline double dist2_point_segment(Vec2 p, Vec2 a, Vec2 b) noexcept {
    Vec2 e = b - a;
    Vec2 w = p - a;
    double ee = norm2(e);
    if (ee <= 1e-28) return norm2(w);
    double t = dot(w, e) / ee;
    if (t <= 0.0) return norm2(w);
    if (t >= 1.0) return norm2(p - b);
    Vec2 d = w - t * e;
    return norm2(d);
}

inline bool segments_intersect_2d(Vec2 a0, Vec2 a1, Vec2 b0, Vec2 b1) noexcept {
    // Bounding box reject
    if (std::max(a0.x, a1.x) < std::min(b0.x, b1.x) ||
        std::max(b0.x, b1.x) < std::min(a0.x, a1.x) ||
        std::max(a0.y, a1.y) < std::min(b0.y, b1.y) ||
        std::max(b0.y, b1.y) < std::min(a0.y, a1.y)) {
        return false;
    }
    Vec2 da = a1 - a0;
    Vec2 db = b1 - b0;
    double c1 = cross(da, b0 - a0);
    double c2 = cross(da, b1 - a0);
    double c3 = cross(db, a0 - b0);
    double c4 = cross(db, a1 - b0);
    if (((c1 > 0.0 && c2 < 0.0) || (c1 < 0.0 && c2 > 0.0)) &&
        ((c3 > 0.0 && c4 < 0.0) || (c3 < 0.0 && c4 > 0.0))) {
        return true;
    }
    // Check touching / collinear endpoints
    const double eps = 1e-15;
    if (dist2_point_segment(b0, a0, a1) <= eps) return true;
    if (dist2_point_segment(b1, a0, a1) <= eps) return true;
    if (dist2_point_segment(a0, b0, b1) <= eps) return true;
    if (dist2_point_segment(a1, b0, b1) <= eps) return true;
    return false;
}

inline double dist2_segment_segment(Vec2 a0, Vec2 a1, Vec2 b0, Vec2 b1) noexcept {
    if (segments_intersect_2d(a0, a1, b0, b1)) return 0.0;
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
    double r_core = 0.0;     // max_{u in core} ||u|| (exact rotational lever arm!)
    double r_outer = 0.0;    // r_core + r

    void finalize() {
        if (kind == PrimKind::Disk) {
            nv = 1;
            if (r <= 0.0) throw std::runtime_error("Disk radius must be > 0");
            bc = v[0];
            br = r;
            r_core = norm(v[0]);
            r_outer = r_core + r;
        } else if (kind == PrimKind::Capsule) {
            nv = 2;
            if (r <= 0.0) throw std::runtime_error("Capsule radius must be > 0");
            Vec2 e = v[1] - v[0];
            double len = norm(e);
            if (len < 1e-12) {
                kind = PrimKind::Disk;
                nv = 1;
                bc = v[0];
                br = r;
                r_core = norm(v[0]);
                r_outer = r_core + r;
                return;
            }
            // Outward normal to right of v0->v1, and opposite
            n[0] = {e.y / len, -e.x / len};
            n[1] = {-e.y / len, e.x / len};
            bc = 0.5 * (v[0] + v[1]);
            br = 0.5 * len + r;
            r_core = std::max(norm(v[0]), norm(v[1]));
            r_outer = r_core + r;
        } else {
            if (nv < 3 || nv > MAX_POLY_VERTS) throw std::runtime_error("Poly vertex count out of [3,16]");
            if (r < 0.0) throw std::runtime_error("Poly radius must be >= 0");
            // Ensure CCW orientation
            double signed_a = 0.0;
            for (int i = 0; i < nv; ++i) {
                int j = (i + 1) % nv;
                signed_a += cross(v[i], v[j]);
            }
            if (signed_a < 0.0) {
                std::reverse(v.begin(), v.begin() + nv);
                signed_a = -signed_a;
            }
            if (signed_a <= 1e-14) throw std::runtime_error("Degenerate zero-area Poly core");
            // Verify convexity and compute outward unit normals
            Vec2 c{0.0, 0.0};
            r_core = 0.0;
            for (int i = 0; i < nv; ++i) {
                int j = (i + 1) % nv;
                int k = (i + 2) % nv;
                double turn = cross(v[j] - v[i], v[k] - v[j]);
                if (turn < -1e-11) throw std::runtime_error("Poly primitive core must be convex");
                Vec2 e = v[j] - v[i];
                double el = norm(e);
                if (el <= 1e-12) throw std::runtime_error("Zero-length edge in Poly primitive");
                n[i] = {e.y / el, -e.x / el};
                c = c + v[i];
                r_core = std::max(r_core, norm(v[i]));
            }
            bc = (1.0 / static_cast<double>(nv)) * c;
            double max_bc = 0.0;
            for (int i = 0; i < nv; ++i) max_bc = std::max(max_bc, norm(v[i] - bc));
            br = max_bc + r;
            r_outer = r_core + r;
        }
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
        if (max_s <= 0.0) {
            return max_s - k.r;
        }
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
    // If arc: center c, radius rad, CCW [a0, a1] with a1 > a0
    Vec2 c{};
    double rad = 0.0;
    double a0 = 0.0;
    double a1 = 0.0;
};

static void emit_prim_boundary(const Primitive& k, int owner, std::vector<BoundaryElem>& out) {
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
        Vec2 nr{std::cos(a_right), std::sin(a_right)};
        Vec2 nl{std::cos(a_left), std::sin(a_left)};
        // Right straight edge
        {
            BoundaryElem e;
            e.is_arc = false;
            e.owner = owner;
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
                e.p0 = k.v[i] + k.r * ni;
                e.p1 = k.v[j] + k.r * ni;
                e.nrm = ni;
                out.push_back(e);
            }
            if (k.r > 1e-13) {
                Vec2 nj = k.n[j];
                double a0 = std::atan2(ni.y, ni.x);
                double a1 = std::atan2(nj.y, nj.x);
                while (a1 <= a0 - 1e-12) a1 += TWO_PI;
                if (a1 - a0 > 1e-12) {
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

static void add_angle_in_range(double ang, double a0, double a1, std::vector<double>& breaks) {
    // Shift ang by multiples of 2*pi to find any copy inside (a0, a1)
    double k_shift = std::floor((a0 - ang) / TWO_PI);
    for (int m = 0; m <= 2; ++m) {
        double a = ang + (k_shift + m) * TWO_PI;
        if (a > a0 + 1e-13 && a < a1 - 1e-13) {
            breaks.push_back(a);
        }
    }
}

static void intersect_seg_with_elem(const BoundaryElem& seg, const BoundaryElem& other, std::vector<double>& ts) {
    Vec2 d = seg.p1 - seg.p0;
    double dd = norm2(d);
    if (dd < 1e-26) return;
    if (!other.is_arc) {
        Vec2 e = other.p1 - other.p0;
        double denom = cross(d, e);
        if (std::abs(denom) > 1e-14) {
            double t = cross(other.p0 - seg.p0, e) / denom;
            double u = cross(other.p0 - seg.p0, d) / denom;
            if (t > 1e-13 && t < 1.0 - 1e-13 && u >= -1e-9 && u <= 1.0 + 1e-9) {
                ts.push_back(t);
            }
        } else {
            // Possibly collinear: project endpoints of other onto seg
            double t0 = dot(other.p0 - seg.p0, d) / dd;
            double t1 = dot(other.p1 - seg.p0, d) / dd;
            if (t0 > 1e-13 && t0 < 1.0 - 1e-13) ts.push_back(t0);
            if (t1 > 1e-13 && t1 < 1.0 - 1e-13) ts.push_back(t1);
        }
    } else {
        // Line-circle intersection: ||p0 + t*d - c||^2 = R^2
        Vec2 f = seg.p0 - other.c;
        double B = 2.0 * dot(f, d);
        double C = norm2(f) - other.rad * other.rad;
        double disc = B * B - 4.0 * dd * C;
        if (disc >= -1e-14 * dd * dd) {
            double s = (disc > 0.0) ? std::sqrt(disc) : 0.0;
            double t1 = (-B - s) / (2.0 * dd);
            double t2 = (-B + s) / (2.0 * dd);
            if (t1 > 1e-13 && t1 < 1.0 - 1e-13) ts.push_back(t1);
            if (t2 > 1e-13 && t2 < 1.0 - 1e-13) ts.push_back(t2);
        }
    }
}

static void intersect_arc_with_elem(const BoundaryElem& arc, const BoundaryElem& other, std::vector<double>& angs) {
    if (!other.is_arc) {
        // Circle-line intersection
        Vec2 d = other.p1 - other.p0;
        double dd = norm2(d);
        if (dd < 1e-26) return;
        Vec2 f = other.p0 - arc.c;
        double B = 2.0 * dot(f, d);
        double C = norm2(f) - arc.rad * arc.rad;
        double disc = B * B - 4.0 * dd * C;
        if (disc >= -1e-14 * dd * dd) {
            double s = (disc > 0.0) ? std::sqrt(disc) : 0.0;
            double cand[2] = {(-B - s) / (2.0 * dd), (-B + s) / (2.0 * dd)};
            for (double u : cand) {
                if (u >= -1e-9 && u <= 1.0 + 1e-9) {
                    Vec2 pt = other.p0 + u * d;
                    double ang = std::atan2(pt.y - arc.c.y, pt.x - arc.c.x);
                    add_angle_in_range(ang, arc.a0, arc.a1, angs);
                }
            }
        }
    } else {
        // Circle-circle intersection
        Vec2 dc = other.c - arc.c;
        double dist = norm(dc);
        if (dist < 1e-12) {
            // Concentric: if equal radii, add other's arc endpoints as breaks!
            if (std::abs(other.rad - arc.rad) < 1e-11) {
                add_angle_in_range(other.a0, arc.a0, arc.a1, angs);
                add_angle_in_range(other.a1, arc.a0, arc.a1, angs);
            }
            return;
        }
        if (dist > arc.rad + other.rad + 1e-11) return;
        if (dist < std::abs(arc.rad - other.rad) - 1e-11) return;
        double base = std::atan2(dc.y, dc.x);
        double cos_d = (arc.rad * arc.rad + dist * dist - other.rad * other.rad) / (2.0 * arc.rad * dist);
        cos_d = std::clamp(cos_d, -1.0, 1.0);
        double delta = std::acos(cos_d);
        add_angle_in_range(base - delta, arc.a0, arc.a1, angs);
        add_angle_in_range(base + delta, arc.a0, arc.a1, angs);
    }
}

struct UnionMoments {
    double area = 0.0;
    double perimeter = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int exposed_pieces = 0;
};

static UnionMoments compute_exact_union_moments(const std::vector<Primitive>& prims) {
    std::vector<BoundaryElem> elems;
    elems.reserve(prims.size() * 8);
    for (int i = 0; i < static_cast<int>(prims.size()); ++i) {
        emit_prim_boundary(prims[i], i, elems);
    }

    double area = 0.0;
    double perim = 0.0;
    double mx = 0.0;
    double my = 0.0;
    int pieces = 0;

    std::vector<double> breaks;
    breaks.reserve(64);

    auto is_covered = [&](Vec2 p, Vec2 n_out, int owner) -> bool {
        for (int b = 0; b < static_cast<int>(prims.size()); ++b) {
            if (b == owner) continue;
            double sd = signed_dist_point_prim(p, prims[b]);
            if (sd < -1e-11) return true;
            if (sd <= 1e-11 && b < owner) {
                // Coincident boundary: check if interior of b lies on the same (-n_out) side
                Vec2 p_in = p - 1e-7 * n_out;
                if (signed_dist_point_prim(p_in, prims[b]) < -1e-10) {
                    return true;
                }
            }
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
                if (t1 - t0 < 1e-12) continue;
                double tm = 0.5 * (t0 + t1);
                Vec2 pm = el.p0 + tm * (el.p1 - el.p0);
                if (is_covered(pm, el.nrm, el.owner)) continue;
                Vec2 q0 = el.p0 + t0 * (el.p1 - el.p0);
                Vec2 q1 = el.p0 + t1 * (el.p1 - el.p0);
                double cr = cross(q0, q1);
                area += 0.5 * cr;
                perim += norm(q1 - q0);
                mx += (1.0 / 6.0) * (q0.x + q1.x) * cr;
                my += (1.0 / 6.0) * (q0.y + q1.y) * cr;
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
                if (a1 - a0 < 1e-12) continue;
                double am = 0.5 * (a0 + a1);
                Vec2 n_out{std::cos(am), std::sin(am)};
                Vec2 pm = el.c + R * n_out;
                if (is_covered(pm, n_out, el.owner)) continue;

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

    if (area <= 1e-12) {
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

struct UnionShape {
    std::string id;
    std::vector<Primitive> prims;
    bool all_disks = false;
    bool is_centered_disk = false;
    double area = 1.0;
    double perimeter = 0.0;
    double r_max = 0.0;
    double r_core_max = 0.0;
    double r_in = 0.0;
    double theta_period = TWO_PI;
    int exposed_pieces = 0;

    // Flat disk-only cache for ultra-fast pure-disk inner loops
    std::vector<double> d_cx;
    std::vector<double> d_cy;
    std::vector<double> d_r;
    std::vector<double> d_rcore;

    void compile(bool normalize_area = true, double pre_rotate_rad = 0.0, double req_theta_period = TWO_PI) {
        if (prims.empty()) throw std::runtime_error("UnionShape has zero primitives: " + id);
        for (auto& p : prims) p.finalize();

        // Compute exact union area & centroid (preserve exact midpoint if bit-exact C2 symmetric)
        UnionMoments m0 = compute_exact_union_moments(prims);
        auto exact_prim_rot_matches = [](const std::vector<Primitive>& ps, Vec2 center, int order) -> bool {
            if (order != 2 && order != 4) return false;
            auto rot_pt = [&](Vec2 p) -> Vec2 {
                const double dx = p.x - center.x, dy = p.y - center.y;
                return (order == 4) ? Vec2{center.x - dy, center.y + dx}
                                    : Vec2{center.x - dx, center.y - dy};
            };
            for (const auto& p : ps) {
                bool matched = false;
                for (const auto& q : ps) {
                    if (p.kind != q.kind || p.nv != q.nv || p.r != q.r) continue;
                    if (p.kind == PrimKind::Disk) {
                        const Vec2 rp = rot_pt(p.v[0]);
                        if (rp.x == q.v[0].x && rp.y == q.v[0].y) { matched = true; break; }
                    } else if (p.kind == PrimKind::Capsule) {
                        const Vec2 r0 = rot_pt(p.v[0]), r1 = rot_pt(p.v[1]);
                        if ((r0.x == q.v[0].x && r0.y == q.v[0].y && r1.x == q.v[1].x && r1.y == q.v[1].y) ||
                            (r0.x == q.v[1].x && r0.y == q.v[1].y && r1.x == q.v[0].x && r1.y == q.v[0].y)) {
                            matched = true; break;
                        }
                    } else {
                        for (int sh = 0; sh < p.nv; ++sh) {
                            bool ok = true;
                            for (int k = 0; k < p.nv; ++k) {
                                const Vec2 rk = rot_pt(p.v[k]);
                                const Vec2& qv = q.v[(k + sh) % p.nv];
                                if (rk.x != qv.x || rk.y != qv.y) { ok = false; break; }
                            }
                            if (ok) { matched = true; break; }
                        }
                        if (matched) break;
                    }
                }
                if (!matched) return false;
            }
            return true;
        };
        Vec2 lo = prims[0].v[0], hi = lo;
        for (const auto& p : prims) {
            for (int k = 0; k < p.nv; ++k) {
                lo.x = std::min(lo.x, p.v[k].x); hi.x = std::max(hi.x, p.v[k].x);
                lo.y = std::min(lo.y, p.v[k].y); hi.y = std::max(hi.y, p.v[k].y);
            }
        }
        const Vec2 bmid{std::midpoint(lo.x, hi.x), std::midpoint(lo.y, hi.y)};
        if (exact_prim_rot_matches(prims, bmid, 2)) {
            m0.cx = bmid.x;
            m0.cy = bmid.y;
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
        if (normalize_area && std::abs(area - 1.0) > 1e-9) {
            throw std::runtime_error("Unit-area normalization failed for " + id + ": area=" + std::to_string(area));
        }

        all_disks = true;
        r_max = 0.0;
        r_core_max = 0.0;
        r_in = 0.0;
        for (const auto& p : prims) {
            if (p.kind != PrimKind::Disk) all_disks = false;
            r_max = std::max(r_max, p.r_outer);
            r_core_max = std::max(r_core_max, p.r_core);
            // Conservative inscribed radius around origin from any single primitive covering (0,0)
            double sd0 = signed_dist_point_prim({0.0, 0.0}, p);
            if (-sd0 > r_in) r_in = -sd0;
        }
        is_centered_disk = (prims.size() == 1 && all_disks && prims[0].v[0].x == 0.0 && prims[0].v[0].y == 0.0);

        // Validate requested theta_period if < 2*pi (zero-tolerance exact invariance only!)
        theta_period = TWO_PI;
        if (req_theta_period != TWO_PI) {
            const double order_d = std::round(TWO_PI / req_theta_period);
            const bool circular = std::all_of(prims.begin(), prims.end(), [](const Primitive& p) {
                return p.kind == PrimKind::Disk && p.v[0].x == 0.0 && p.v[0].y == 0.0;
            });
            if (!(req_theta_period > 0.0 && std::isfinite(order_d) && order_d >= 2.0 &&
                  order_d <= 0x1p53 && req_theta_period == TWO_PI / order_d)) {
                throw std::runtime_error("Invalid finite-order theta_period for " + id);
            }
            const bool exact_ok = circular ||
                (order_d == 4.0 && exact_prim_rot_matches(prims, {0.0, 0.0}, 4)) ||
                (order_d == 2.0 && exact_prim_rot_matches(prims, {0.0, 0.0}, 2));
            if (!exact_ok) {
                throw std::runtime_error("Shape " + id + " does NOT possess exact requested theta_period symmetry!");
            }
            theta_period = req_theta_period;
        }

        d_cx.clear(); d_cy.clear(); d_r.clear(); d_rcore.clear();
        if (all_disks) {
            for (const auto& p : prims) {
                d_cx.push_back(p.v[0].x);
                d_cy.push_back(p.v[0].y);
                d_r.push_back(p.r);
                d_rcore.push_back(p.r_core);
            }
        }
    }
};

static UnionShape parse_union_shape(const JsonValue& sj) {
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
// World-Transformed Primitive & Placed Particle Cache
// ============================================================================

struct WorldPrim {
    PrimKind kind = PrimKind::Disk;
    double r = 0.0;
    int nv = 0;
    Vec2 bc{};
    double br = 0.0;
    std::array<Vec2, MAX_POLY_VERTS> v{};
    std::array<Vec2, MAX_POLY_VERTS> n{};
};

// Rotated-only offsets of a shape at angle theta (for cheap translation shifts)
struct RotatedTemplate {
    std::vector<WorldPrim> prims;
    std::vector<double> rx; // for pure disks
    std::vector<double> ry;
};

static void build_rotated_template(const UnionShape& sh, double ct, double st, RotatedTemplate& tpl) {
    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        tpl.rx.resize(m);
        tpl.ry.resize(m);
        for (size_t i = 0; i < m; ++i) {
            tpl.rx[i] = sh.d_cx[i] * ct - sh.d_cy[i] * st;
            tpl.ry[i] = sh.d_cx[i] * st + sh.d_cy[i] * ct;
        }
    } else {
        tpl.prims.resize(m);
        for (size_t i = 0; i < m; ++i) {
            const auto& sp = sh.prims[i];
            auto& wp = tpl.prims[i];
            wp.kind = sp.kind;
            wp.r = sp.r;
            wp.nv = sp.nv;
            wp.bc = rot(sp.bc, ct, st);
            wp.br = sp.br;
            for (int k = 0; k < sp.nv; ++k) {
                wp.v[k] = rot(sp.v[k], ct, st);
            }
            if (sp.kind == PrimKind::Poly) {
                for (int k = 0; k < sp.nv; ++k) wp.n[k] = rot(sp.n[k], ct, st);
            } else if (sp.kind == PrimKind::Capsule) {
                wp.n[0] = rot(sp.n[0], ct, st);
                wp.n[1] = rot(sp.n[1], ct, st);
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
    // Cached rotated offsets (world coords = (x, y) + offset; keeping relative offsets
    // avoids periodic-image shifting bugs because we shift the whole particle by (dx, dy)!)
    RotatedTemplate rot_tpl;
};

// ============================================================================
// Exact Pairwise Collision & Penetration Depth Between Two Rotated Primitives
// Placed B is shifted relative to Probe A by (dx, dy) = min_img(B.pos - A.pos).
// ============================================================================

// Exact translational PD(A, B + (dx, dy)) for general convex Polygon/Capsule cores + radii.
// Positive iff strict overlap, <= 0 iff disjoint.
inline double poly_poly_exact_pd(
    const WorldPrim& a,
    const WorldPrim& b,
    Vec2 shift_b
) noexcept {
    const double rsum = a.r + b.r;
    // Component bounding circle fast reject when cores are far apart
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    double d2_bc = norm2(dbc);
    double r_bc = a.br + b.br;
    if (d2_bc >= r_bc * r_bc) {
        return r_bc - std::sqrt(d2_bc); // <= 0
    }

    // SAT over normals of A (all edges of Poly, or 2 side normals of Capsule) and -normals of B
    auto support_max = [](const WorldPrim& p, Vec2 u) noexcept -> double {
        double best = dot(p.v[0], u);
        for (int i = 1; i < p.nv; ++i) {
            double val = dot(p.v[i], u);
            if (val > best) best = val;
        }
        return best;
    };

    double min_core_pd = 1e300;
    int na_n = (a.kind == PrimKind::Capsule) ? 2 : a.nv;
    for (int i = 0; i < na_n; ++i) {
        Vec2 u = a.n[i];
        double hA = (a.kind == PrimKind::Poly) ? dot(a.v[i], u) : support_max(a, u);
        // h_{B + shift_b}(-u) = h_B(-u) - dot(shift_b, u)
        double hB_neg = support_max(b, {-u.x, -u.y}) - dot(shift_b, u);
        double pd_u = hA + hB_neg;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }
    int nb_n = (b.kind == PrimKind::Capsule) ? 2 : b.nv;
    for (int i = 0; i < nb_n; ++i) {
        Vec2 m = b.n[i];
        // u = -m
        double hB = ((b.kind == PrimKind::Poly) ? dot(b.v[i], m) : support_max(b, m)) + dot(shift_b, m);
        double hA_neg = support_max(a, {-m.x, -m.y});
        double pd_u = hA_neg + hB;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }

    if (min_core_pd >= 0.0) {
        // Cores intersect! Exact translational PD = min_core_pd + r_a + r_b!
        return min_core_pd + rsum;
    }

    // Cores are disjoint!
    if (rsum <= 0.0) {
        return min_core_pd; // strictly negative
    }

    // Exact Euclidean distance between disjoint convex cores A and (B + shift_b)
    double best_d2 = 1e300;
    int ea_cnt = (a.kind == PrimKind::Capsule) ? 1 : a.nv;
    int eb_cnt = (b.kind == PrimKind::Capsule) ? 1 : b.nv;
    for (int i = 0; i < a.nv; ++i) {
        Vec2 pa = a.v[i] - shift_b;
        for (int j = 0; j < eb_cnt; ++j) {
            int j2 = (j + 1) % b.nv;
            double d2 = dist2_point_segment(pa, b.v[j], b.v[j2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    for (int j = 0; j < b.nv; ++j) {
        Vec2 pb = b.v[j] + shift_b;
        for (int i = 0; i < ea_cnt; ++i) {
            int i2 = (i + 1) % a.nv;
            double d2 = dist2_point_segment(pb, a.v[i], a.v[i2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    return rsum - std::sqrt(best_d2);
}

inline double disk_poly_exact_pd(Vec2 p_disk, double r_disk, const WorldPrim& poly, Vec2 poly_shift) noexcept {
    Vec2 q = p_disk - poly_shift;
    double rsum = r_disk + poly.r;
    double max_s = -1e300;
    for (int i = 0; i < poly.nv; ++i) {
        double s = dot(q - poly.v[i], poly.n[i]);
        if (s > max_s) max_s = s;
    }
    if (max_s <= 0.0) {
        return (-max_s) + rsum;
    }
    double best_d2 = 1e300;
    for (int i = 0; i < poly.nv; ++i) {
        int j = (i + 1) % poly.nv;
        double d2 = dist2_point_segment(q, poly.v[i], poly.v[j]);
        if (d2 < best_d2) best_d2 = d2;
    }
    return rsum - std::sqrt(best_d2);
}

// Fast exact overlap test between two primitives (A at origin, B shifted by shift_b)
inline bool prims_overlap(const WorldPrim& a, const WorldPrim& b, Vec2 shift_b) noexcept {
    // Bounding circle pre-filter
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    double rbc = a.br + b.br;
    if (norm2(dbc) >= rbc * rbc) return false;

    const double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk) {
        if (b.kind == PrimKind::Disk) {
            return true; // bc == v[0] and br == r for Disk, already tested!
        } else if (b.kind == PrimKind::Capsule) {
            double d2 = dist2_point_segment(a.v[0] - shift_b, b.v[0], b.v[1]);
            return d2 < rsum * rsum;
        } else {
            return disk_poly_exact_pd(a.v[0], a.r, b, shift_b) > 0.0;
        }
    } else if (a.kind == PrimKind::Capsule) {
        if (b.kind == PrimKind::Disk) {
            double d2 = dist2_point_segment(b.v[0] + shift_b, a.v[0], a.v[1]);
            return d2 < rsum * rsum;
        } else if (b.kind == PrimKind::Capsule) {
            double d2 = dist2_segment_segment(a.v[0], a.v[1], b.v[0] + shift_b, b.v[1] + shift_b);
            return d2 < rsum * rsum;
        } else {
            return poly_poly_exact_pd(a, b, shift_b) > 0.0;
        }
    } else {
        if (b.kind == PrimKind::Disk) {
            return disk_poly_exact_pd(b.v[0] + shift_b, b.r, a, {0.0, 0.0}) > 0.0;
        } else {
            return poly_poly_exact_pd(a, b, shift_b) > 0.0;
        }
    }
}

// Conservative exact PD lower bound (actually exact for all pairs except crossing capsules
// where it returns r_a + r_b <= true PD) for checking PD(A, B + shift_b) > delta_safe!
inline bool prim_eliminates(const WorldPrim& a, const WorldPrim& b, Vec2 shift_b, double delta_safe) noexcept {
    // Bounding circle quick reject: max possible PD <= (a.br + b.br) - dist(bc)
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    double rbc = a.br + b.br;
    if (norm2(dbc) >= rbc * rbc) return false;

    const double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk) {
        double thr = rsum - delta_safe;
        if (thr <= 0.0) return false;
        if (b.kind == PrimKind::Disk) {
            return norm2(dbc) < thr * thr;
        } else if (b.kind == PrimKind::Capsule) {
            return dist2_point_segment(a.v[0] - shift_b, b.v[0], b.v[1]) < thr * thr;
        } else {
            return disk_poly_exact_pd(a.v[0], a.r, b, shift_b) > delta_safe;
        }
    } else if (a.kind == PrimKind::Capsule) {
        if (b.kind == PrimKind::Disk) {
            double thr = rsum - delta_safe;
            if (thr <= 0.0) return false;
            return dist2_point_segment(b.v[0] + shift_b, a.v[0], a.v[1]) < thr * thr;
        } else if (b.kind == PrimKind::Capsule) {
            double thr = rsum - delta_safe;
            if (thr <= 0.0) return false;
            return dist2_segment_segment(a.v[0], a.v[1], b.v[0] + shift_b, b.v[1] + shift_b) < thr * thr;
        } else {
            return poly_poly_exact_pd(a, b, shift_b) > delta_safe;
        }
    } else {
        if (b.kind == PrimKind::Disk) {
            return disk_poly_exact_pd(b.v[0] + shift_b, b.r, a, {0.0, 0.0}) > delta_safe;
        } else {
            return poly_poly_exact_pd(a, b, shift_b) > delta_safe;
        }
    }
}

// Exact penetration depth between two primitives (used for audit & test-pairs)
inline double prims_exact_pd(const WorldPrim& a, const WorldPrim& b, Vec2 shift_b) noexcept {
    const double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk && b.kind == PrimKind::Disk) {
        return rsum - norm((b.v[0] + shift_b) - a.v[0]);
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Capsule) {
        return rsum - std::sqrt(dist2_point_segment(a.v[0] - shift_b, b.v[0], b.v[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Disk) {
        return rsum - std::sqrt(dist2_point_segment(b.v[0] + shift_b, a.v[0], a.v[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Capsule) {
        return rsum - std::sqrt(dist2_segment_segment(a.v[0], a.v[1], b.v[0] + shift_b, b.v[1] + shift_b));
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Poly) {
        return disk_poly_exact_pd(a.v[0], a.r, b, shift_b);
    } else if (a.kind == PrimKind::Poly && b.kind == PrimKind::Disk) {
        return disk_poly_exact_pd(b.v[0] + shift_b, b.r, a, {0.0, 0.0});
    } else {
        return poly_poly_exact_pd(a, b, shift_b);
    }
}

// Whole-shape overlap check: probe template A at origin vs placed B shifted by (dx, dy)
inline bool shapes_overlap(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    double dx,
    double dy
) noexcept {
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (dx * dx + dy * dy >= r2max) return false;

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            for (size_t b = 0; b < m; ++b) {
                double ddx = (bx[b] + dx) - pax;
                double ddy = (by[b] + dy) - pay;
                double rsum = ra + dr[b];
                if (ddx * ddx + ddy * ddy < rsum * rsum) return true;
            }
        }
        return false;
    } else {
        Vec2 shift_b{dx, dy};
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = probe_tpl.prims[a];
            for (size_t b = 0; b < m; ++b) {
                if (prims_overlap(pa, pb.rot_tpl.prims[b], shift_b)) return true;
            }
        }
        return false;
    }
}

// Whole-shape conservative voxel elimination check:
// returns true iff there exists component pair (a, b) with PD(K_a, K_b) > delta_safe[a]
inline bool particle_eliminates_voxel(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    double dx,
    double dy,
    const double* delta_safe_arr
) noexcept {
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (dx * dx + dy * dy >= r2max) return false;

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                double thr = (ra + dr[b]) - da_safe;
                if (thr <= 0.0) continue;
                double ddx = (bx[b] + dx) - pax;
                double ddy = (by[b] + dy) - pay;
                if (ddx * ddx + ddy * ddy < thr * thr) return true;
            }
        }
        return false;
    } else {
        Vec2 shift_b{dx, dy};
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = probe_tpl.prims[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                if (prim_eliminates(pa, pb.rot_tpl.prims[b], shift_b, da_safe)) return true;
            }
        }
        return false;
    }
}

// Exact max pair PD over all component pairs (a, b)
inline double shapes_max_pd(
    const UnionShape& sh,
    const RotatedTemplate& tpl_a,
    const PlacedParticle& pb,
    double dx,
    double dy
) noexcept {
    const size_t m = sh.prims.size();
    double best = -1e300;
    if (sh.all_disks) {
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                double d = std::hypot((pb.rot_tpl.rx[b] + dx) - tpl_a.rx[a],
                                      (pb.rot_tpl.ry[b] + dy) - tpl_a.ry[a]);
                double pd = (sh.d_r[a] + sh.d_r[b]) - d;
                if (pd > best) best = pd;
            }
        }
    } else {
        Vec2 shift_b{dx, dy};
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                double pd = prims_exact_pd(tpl_a.prims[a], pb.rot_tpl.prims[b], shift_b);
                if (pd > best) best = pd;
            }
        }
    }
    return best;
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

    void init(double box_L, double r_max, size_t max_particles_hint) {
        L = box_L;
        half_L = 0.5 * L;
        double diam = 2.0 * r_max;
        if (L > 2.0 * diam + 2.0) {
            use_grid = true;
            double cell_sz = std::max(diam * 1.02, 0.5);
            nc = std::max(3, static_cast<int>(std::floor(L / cell_sz)));
            if (nc > 256) nc = 256;
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc * nc), -1);
            next.clear();
            next.reserve(max_particles_hint);
            periodic_lim = 0;
        } else {
            use_grid = false;
            nc = 1;
            inv_cell = 1.0 / L;
            head.clear();
            next.clear();
            periodic_lim = static_cast<int>(std::ceil((diam + 1.0) / L)) + 1;
        }
    }

    inline double min_img(double d) const noexcept {
        if (d > half_L) d -= L;
        else if (d < -half_L) d += L;
        return d;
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
                        double dx = min_img(p.x - x);
                        double dy = min_img(p.y - y);
                        if (shapes_overlap(sh, probe_tpl, p, dx, dy)) return pid;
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
                        double dx = (p.x - x) + sx * L;
                        double dy = (p.y - y) + sy * L;
                        if (shapes_overlap(sh, probe_tpl, p, dx, dy)) return pid;
                    }
                }
            }
            // Also check self-overlap with periodic images on tiny boxes!
            PlacedParticle self_p;
            self_p.x = x; self_p.y = y; self_p.rot_tpl = probe_tpl;
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (shapes_overlap(sh, probe_tpl, self_p, sx * L, sy * L)) return -2;
                }
            }
            return -1;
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
                    double dx = min_img(placed[pid].x - x);
                    double dy = min_img(placed[pid].y - y);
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
                int ny = (iy + dy_c) % nc;
                if (ny < 0) ny += nc;
                int row = ny * nc;
                for (int dx_c = -rad_cells; dx_c <= rad_cells; ++dx_c) {
                    int nx = (ix + dx_c) % nc;
                    if (nx < 0) nx += nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        double dx = min_img(placed[pid].x - x);
                        double dy = min_img(placed[pid].y - y);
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
    int prefill_accepted = 0;
    double prefill_coverage = 0.0;
    uint64_t prefill_proposals = 0;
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
    int final_voxel_level = 0;
    int overlap_pairs = -1;
    double max_pair_pd = 0.0;
    std::vector<std::pair<double, double>> tau_curve;
    std::vector<std::array<double, 3>> poses;
};

inline void fill_delta_safe_array(
    const UnionShape& sh,
    double hx, double hy, double ht,
    std::vector<double>& out_delta
) {
    const size_t m = sh.prims.size();
    out_delta.resize(m);
    double h_xy = std::hypot(hx, hy);
    double s_ht = 2.0 * std::sin(0.5 * ht);
    for (size_t a = 0; a < m; ++a) {
        out_delta[a] = h_xy + sh.prims[a].r_core * s_ht + VOXEL_SAFE_EPS;
    }
}

inline bool check_voxel_killed_by_list(
    const UnionShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedTemplate& probe_tpl,
    double xc, double yc,
    const double* delta_safe_arr,
    int& hint_killer
) noexcept {
    if (grid.use_grid) {
        if (hint_killer >= 0 && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, dx, dy, delta_safe_arr)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid == hint_killer) continue;
            const auto& p = placed[pid];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, dx, dy, delta_safe_arr)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    } else {
        for (int pid : nbs) {
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    double dx = (p.x - xc) + sx * grid.L;
                    double dy = (p.y - yc) + sy * grid.L;
                    if (particle_eliminates_voxel(sh, probe_tpl, p, dx, dy, delta_safe_arr)) {
                        hint_killer = pid;
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

static SimResult run_single_task(const UnionShape& sh, const SimTask& task) {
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

    std::vector<PlacedParticle> placed;
    size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);

    TorusCellList grid;
    grid.init(L, sh.r_max, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());
    size_t next_mile = 0;

    RotatedTemplate probe_tpl;

    // ------------------------------------------------------------------------
    // Stage 1: Exact Uniform RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t target_props = static_cast<uint64_t>(std::llround(task.tau_prefill * area_box));
    uint64_t props = 0;

    if (sh.is_centered_disk) {
        build_rotated_template(sh, 1.0, 0.0, probe_tpl);
    }

    for (; props < target_props; ++props) {
        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * theta_per;
        double ct = 1.0, st = 0.0;
        if (!sh.is_centered_disk) {
            ct = std::cos(th);
            st = std::sin(th);
            build_rotated_template(sh, ct, st, probe_tpl);
        }

        if (grid.find_overlap(sh, placed, probe_tpl, x, y) == -1) {
            int pid = static_cast<int>(placed.size());
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
            pp.rot_tpl = probe_tpl;
            placed.push_back(std::move(pp));
            grid.insert(pid, x, y);
        }

        if (next_mile < miles.size()) {
            uint64_t m_props = static_cast<uint64_t>(std::llround(miles[next_mile] * area_box));
            if (props + 1 >= m_props) {
                res.tau_curve.push_back({miles[next_mile], static_cast<double>(placed.size()) / area_box});
                ++next_mile;
            }
        }
    }
    while (next_mile < miles.size()) {
        res.tau_curve.push_back({miles[next_mile], static_cast<double>(placed.size()) / area_box});
        ++next_mile;
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = static_cast<double>(placed.size()) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact Conservative 3D Voxel-Elimination RSA Finisher
    // ------------------------------------------------------------------------
    if (!task.voxel_finish) {
        res.endpoint_status = "rejection_stall";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();

        int nx = std::max(4, static_cast<int>(std::ceil(L / std::max(0.05, task.init_voxel_dx))));
        int ny = nx;
        int nt = sh.is_centered_disk
            ? 1
            : std::max(8, static_cast<int>(std::round(task.init_voxel_nt * (theta_per / TWO_PI))));

        double dx_v = L / static_cast<double>(nx);
        double dy_v = L / static_cast<double>(ny);
        double dt_v = theta_per / static_cast<double>(nt);
        double hx = 0.5 * dx_v;
        double hy = 0.5 * dy_v;
        double ht = 0.5 * dt_v;

        std::vector<double> delta_safe_arr;
        fill_delta_safe_array(sh, hx, hy, ht, delta_safe_arr);
        double h_xy = std::hypot(hx, hy);
        double max_delta_sweep = h_xy + 2.0 * sh.r_core_max * std::sin(0.5 * ht);

        // Precompute rotated probe templates for all initial theta slices
        std::vector<double> t_centers(nt);
        std::vector<RotatedTemplate> t_tpls(nt);
        for (int it = 0; it < nt; ++it) {
            double tc = (it + 0.5) * dt_v;
            t_centers[it] = tc;
            build_rotated_template(sh, std::cos(tc), std::sin(tc), t_tpls[it]);
        }

        std::vector<Voxel> active;
        active.reserve(65536);
        std::vector<int> nbs;
        nbs.reserve(64);
        double search_r = 2.0 * sh.r_max + h_xy + 1e-6;
        double col_in_elim = 2.0 * sh.r_in - h_xy - VOXEL_SAFE_EPS;
        double col_in_elim2 = (col_in_elim > 0.0) ? (col_in_elim * col_in_elim) : -1.0;

        for (int iy = 0; iy < ny; ++iy) {
            double yc = (iy + 0.5) * dy_v;
            for (int ix = 0; ix < nx; ++ix) {
                double xc = (ix + 0.5) * dx_v;
                grid.gather_neighbors(placed, xc, yc, search_r, nbs);

                bool col_dead = false;
                if (col_in_elim2 > 0.0 && grid.use_grid) {
                    for (int pid : nbs) {
                        double dxp = grid.min_img(placed[pid].x - xc);
                        double dyp = grid.min_img(placed[pid].y - yc);
                        if (dxp * dxp + dyp * dyp < col_in_elim2) {
                            col_dead = true;
                            break;
                        }
                    }
                }
                if (col_dead) continue;

                int hint = nbs.empty() ? -1 : nbs[0];
                for (int it = 0; it < nt; ++it) {
                    if (!check_voxel_killed_by_list(
                            sh, grid, placed, nbs, t_tpls[it],
                            xc, yc, delta_safe_arr.data(), hint)) {
                        active.push_back({xc, yc, t_centers[it]});
                    }
                }
            }
        }

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        std::vector<Voxel> next_active;
        std::vector<double> new_delta_safe_arr;
        RotatedTemplate vox_tpl, ch_tpl0, ch_tpl1;
        bool aborted = false;

        while (!active.empty()) {
            // ----------------------------------------------------------------
            // Phase A: Uniform trial sampling over equal-volume active voxels
            // ----------------------------------------------------------------
            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                uint64_t idx = rng.uniform_u64(active.size());
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                if (!sh.is_centered_disk) {
                    ct = std::cos(th);
                    st = std::sin(th);
                    build_rotated_template(sh, ct, st, probe_tpl);
                }
                ++vox_props;

                int killer = grid.find_overlap(sh, placed, probe_tpl, x, y);
                if (killer == -1) {
                    int pid = static_cast<int>(placed.size());
                    PlacedParticle pp;
                    pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
                    pp.rot_tpl = probe_tpl;
                    placed.push_back(std::move(pp));
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        if (sh.is_centered_disk) {
                            vox_tpl = probe_tpl;
                        } else {
                            build_rotated_template(sh, std::cos(v.tc), std::sin(v.tc), vox_tpl);
                        }
                        double dxp = grid.min_img(pnew.x - v.xc);
                        double dyp = grid.min_img(pnew.y - v.yc);
                        if (particle_eliminates_voxel(sh, vox_tpl, pnew, dxp, dyp, delta_safe_arr.data())) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    ++streak;
                    if (killer >= 0 && grid.use_grid) {
                        const auto& pk = placed[killer];
                        if (sh.is_centered_disk) {
                            vox_tpl = probe_tpl;
                        } else {
                            build_rotated_template(sh, std::cos(v.tc), std::sin(v.tc), vox_tpl);
                        }
                        double dxp = grid.min_img(pk.x - v.xc);
                        double dyp = grid.min_img(pk.y - v.yc);
                        if (particle_eliminates_voxel(sh, vox_tpl, pk, dxp, dyp, delta_safe_arr.data())) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (active.empty()) break;

            // ----------------------------------------------------------------
            // Phase B: Greedy-Optimal Single-Axis Equal-Volume Subdivision (2x)
            // ----------------------------------------------------------------
            if (level >= task.max_voxel_levels || max_delta_sweep < 5e-12) {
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
            fill_delta_safe_array(sh, nhx, nhy, nht, new_delta_safe_arr);
            double new_max_delta = std::hypot(nhx, nhy) + 2.0 * sh.r_core_max * std::sin(0.5 * nht);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));

            double parent_search_r = 2.0 * sh.r_max + cur_xy + 1e-6;
            bool cap_hit = false;

            for (const auto& pv : active) {
                grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);

                if (sh.is_centered_disk) {
                    vox_tpl = probe_tpl;
                } else {
                    build_rotated_template(sh, std::cos(pv.tc), std::sin(pv.tc), vox_tpl);
                }

                // Re-check parent itself first (new particles may have landed since last split!)
                int hint = nbs.empty() ? -1 : nbs[0];
                if (check_voxel_killed_by_list(
                        sh, grid, placed, nbs, vox_tpl,
                        pv.xc, pv.yc, delta_safe_arr.data(), hint)) {
                    continue;
                }

                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, vox_tpl,
                                cx_arr[k], pv.yc, new_delta_safe_arr.data(), hint)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, vox_tpl,
                                pv.xc, cy_arr[k], new_delta_safe_arr.data(), hint)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    build_rotated_template(sh, std::cos(tc_arr[0]), std::sin(tc_arr[0]), ch_tpl0);
                    build_rotated_template(sh, std::cos(tc_arr[1]), std::sin(tc_arr[1]), ch_tpl1);
                    const RotatedTemplate* tpls[2] = {&ch_tpl0, &ch_tpl1};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *tpls[k],
                                pv.xc, pv.yc, new_delta_safe_arr.data(), hint)) {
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
        res.final_coverage = static_cast<double>(placed.size()) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        double tot_vol = area_box * theta_per;
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / tot_vol);
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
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
                    double dx = grid.min_img(b.x - a.x);
                    double dy = grid.min_img(b.y - a.y);
                    if (dx * dx + dy * dy >= rmax2_sq) continue;
                    double pd = shapes_max_pd(sh, a.rot_tpl, b, dx, dy);
                    if (pd > 1e-11) ++ov;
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
                            double dx = (b.x - a.x) + sx * L;
                            double dy = (b.y - a.y) + sy * L;
                            if (dx * dx + dy * dy >= rmax2_sq) continue;
                            double pd = shapes_max_pd(sh, a.rot_tpl, b, dx, dy);
                            if (pd > 1e-11) ++ov;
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
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

// ============================================================================
// CLI Subcommands: inspect-shapes, test-pairs, run-batch
// ============================================================================

static JsonValue serialize_primitives_json(const UnionShape& sh) {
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

static JsonValue shape_meta_json(const UnionShape& sh, bool include_prims = false) {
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
    m["exposed_pieces"] = JsonValue::make_int(sh.exposed_pieces);
    if (include_prims) {
        m["normalized_primitives"] = serialize_primitives_json(sh);
    }
    return JsonValue::make_object(std::move(m));
}

static int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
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

static int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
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
        bool ov = shapes_overlap(sh, tpl1, p2, dx, dy);
        double pd = shapes_max_pd(sh, tpl1, p2, dx, dy);
        std::map<std::string, JsonValue> row;
        row["overlap"] = JsonValue::make_bool(ov);
        row["pd"] = JsonValue::make_double(pd);
        out_pairs.push_back(JsonValue::make_object(std::move(row)));
    }
    std::map<std::string, JsonValue> root;
    root["results"] = JsonValue::make_array(std::move(out_pairs));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

static int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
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
    int total_ov = 0;

    std::vector<JsonValue> runs_json;
    runs_json.reserve(n_tasks);
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete") ++n_vox_inc;
        else ++n_stall;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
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
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);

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

} // namespace nonconvex_rsa

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage:\n"
                      << "  nonconvex_union_rsa inspect-shapes <cfg.json> <out.json>\n"
                      << "  nonconvex_union_rsa test-pairs <cfg.json> <out.json>\n"
                      << "  nonconvex_union_rsa run-batch <cfg.json> <out.json> [--workers N]\n";
            return 2;
        }
        std::string cmd = argv[1];
        if (cmd == "inspect-shapes") {
            if (argc < 4) throw std::runtime_error("inspect-shapes requires <cfg.json> <out.json>");
            return nonconvex_rsa::cmd_inspect_shapes(argv[2], argv[3]);
        } else if (cmd == "test-pairs") {
            if (argc < 4) throw std::runtime_error("test-pairs requires <cfg.json> <out.json>");
            return nonconvex_rsa::cmd_test_pairs(argv[2], argv[3]);
        } else if (cmd == "run-batch") {
            if (argc < 4) throw std::runtime_error("run-batch requires <cfg.json> <out.json>");
            int workers = nonconvex_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--workers" && i + 1 < argc) {
                    workers = std::stoi(argv[++i]);
                }
            }
            return nonconvex_rsa::cmd_run_batch(argv[2], argv[3], workers);
        } else {
            throw std::runtime_error("Unknown command: " + cmd);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
