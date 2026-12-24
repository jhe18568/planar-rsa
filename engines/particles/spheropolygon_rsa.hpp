#pragma once

// Exact Smooth Spheropolygon, Unequal-Radius k-Disk Convex Hull, Curved-Flank
// Convex Arc-Spline, & Smooth Ellipse 2D RSA Engine with Exact 3D Voxel Elimination.
//
// Core Mathematical Foundations:
//   1. Exact zero-discretization Gauss-map support-function representation for ANY
//      compact convex body whose boundary consists of circular arcs (radii R_i >= 0)
//      and connecting line segments:
//        - Uniform-radius spheropolygons: K = P (+) B_r (k >= 1 vertices)
//        - Unequal-radius k-disk convex hulls: K = conv(U_i B_{r_i}(v_i)) (k >= 1)
//        - Curved-flank / bowed-edge C^1 arc-splines (arbitrary finite flank radii R_i)
//        - Exact convex polygons (R_i = 0)
//        - Exact smooth ellipses via Perram-Wertheim contact function + homothetic inner bound
//   2. Exact O(M) merged-Gauss-map translational penetration depth:
//        PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u))
//      with ZERO trig calls inside the pair loop:
//        - Exact overlap iff PD(A, B) > 0 (disjoint iff PD(A, B) <= 0).
//        - Floating-point single-owner 3D voxel elimination:
//          For voxel [x_c +- hx] x [y_c +- hy] x [theta_c +- ht], every point of
//          the probe shifts by at most delta = hypot(hx, hy) + 2*R_max*sin(ht/2).
//          By Hahn-Banach, PD(A_c, B) > delta + eps_safe implies EVERY pose in the
//          entire 3D voxel strictly overlaps placed particle B!
//   3. Exact distribution-preserving Zhang-Torquato / Ciesla 3D voxel-elimination RSA
//      finisher with anisotropic equal-volume voxel splitting, lazy killer pruning,
//      and explicit transparent reporting of surviving_voxels and residual_voxel_fraction.
//
// Scientific & Engineering Invariants:
//   - Hard cap <= 8 OpenMP worker threads everywhere.
//   - Bitwise 1T == 8T determinism via per-task SplitMix64 streams.
//   - Strict endpoint labeling:
//       * prefill-only MC -> "rejection_stall"
//       * voxel-eliminated with 0 surviving voxels -> "voxel_eliminated_fp64"
//         (NEVER conflated with FLINT exact rational "SATURATED"/"STRICT_SATURATED"!)
//       * voxel-eliminated with >0 surviving voxels -> "voxel_incomplete"
//   - Strict separation of gross_proposals_per_sec vs accepted_moves_per_sec.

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
#include <limits>
#include <map>
#include <numeric>
#include <numbers>
#include <optional>
#include <type_traits>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sphero_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 8;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
static constexpr double VOXEL_SAFE_EPS = 1e-11;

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

inline void dump_json_rec(const JsonValue& v, std::string& out) {
    switch (v.kind) {
        case JsonValue::Kind::Null: out += "null"; break;
        case JsonValue::Kind::Bool: out += (v.bool_val ? "true" : "false"); break;
        case JsonValue::Kind::Int: out += std::to_string(v.int_val); break;
        case JsonValue::Kind::Double: {
            if (!std::isfinite(v.double_val)) {
                out += "null";
            } else {
                double d = (v.double_val == 0.0) ? 0.0 : v.double_val;
                char buf[64];
                auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d);
                if (ec == std::errc()) {
                    out.append(buf, ptr);
                } else {
                    std::ostringstream oss;
                    oss.precision(17);
                    oss << d;
                    out += oss.str();
                }
            }
            break;
        }
        case JsonValue::Kind::String: escape_json_string(v.str_val, out); break;
        case JsonValue::Kind::Array: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_json_rec(v.arr_val[i], out);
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
                dump_json_rec(val, out);
            }
            out.push_back('}');
            break;
        }
    }
}

inline JsonValue parse_json_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string content = ss.str();
    JsonParser p{content};
    return p.parse_value();
}

inline void write_json_file(const std::string& path, const JsonValue& v) {
    std::string out;
    out.reserve(1 << 18);
    dump_json_rec(v, out);
    out.push_back('\n');
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write file: " + path);
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
}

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

// ============================================================================
// 2D Geometry Primitives & ConvexArcBody
// ============================================================================

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline Vec2 operator*(Vec2 a, double s) noexcept { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y); }

inline double wrap_angle_0_2pi(double a) noexcept {
    double r = std::fmod(a, TWO_PI);
    if (r < 0.0) r += TWO_PI;
    if (r >= TWO_PI) r = 0.0;
    return r;
}

struct ArcPiece {
    double cx = 0.0;
    double cy = 0.0;
    double R = 0.0;        // >= 0 (0 = sharp vertex, >0 = circular arc)
    double a0 = 0.0;       // start normal angle in [0, 2*pi)
    double a1 = 0.0;       // end normal angle in (0, 2*pi], with a1 - a0 <= pi/2
    double u0x = 1.0, u0y = 0.0; // (cos a0, sin a0)
    double u1x = 1.0, u1y = 0.0; // (cos a1, sin a1)
};

enum class BodyKind {
    ArcBody,
    Ellipse
};

struct ShapeDef {
    std::string id;
    BodyKind kind = BodyKind::ArcBody;
    double area = 1.0;
    double perimeter = 0.0;
    double vex_exact = 4.0;
    double r_max = 1.0;        // exact circumradius around centroid (0,0)
    double r_in = 0.5;         // exact inradius around centroid (0,0)
    double theta_period = TWO_PI; // provably exact rotational period (2*pi by default)
    bool is_centered_disk = false; // true iff exact disk centered at (0,0)

    // For ArcBody: M pieces partitioning [0, 2*pi] starting strictly at a0=0, ending at a1=2*pi
    // Every piece has angular width <= pi/2 + 1e-12.
    static constexpr int MAX_ARCS = 128;
    std::vector<ArcPiece> arcs;
    // Fast flat arrays for hot collision / PD loop
    int M = 0;
    std::array<double, MAX_ARCS> cx{};
    std::array<double, MAX_ARCS> cy{};
    std::array<double, MAX_ARCS> rad{};
    std::array<double, MAX_ARCS + 1> ang{}; // ang[0] = 0, ang[M] = TWO_PI
    std::array<double, MAX_ARCS + 1> ux{};
    std::array<double, MAX_ARCS + 1> uy{};

    // For Ellipse: semiaxes a >= b, pi * a * b = 1
    double ell_a = 1.0;
    double ell_b = 1.0;
    double ell_a2 = 1.0;
    double ell_b2 = 1.0;
};

struct RawArc {
    double cx, cy, R;
    double a0, a1; // a1 > a0, continuous range covering 2*pi total
};

// Compute exact area, centroid, perimeter of a closed cyclic list of RawArcs
// (where arc i ends at b_i = c_i + R_i u(a1_i) and connects via straight segment to a_{i+1} = c_{i+1} + R_{i+1} u(a0_{i+1})).
inline void compute_arc_body_moments(
    const std::vector<RawArc>& raw,
    double& out_area,
    Vec2& out_centroid,
    double& out_perim
) {
    double A = 0.0;
    double Mx = 0.0;
    double My = 0.0;
    double P = 0.0;
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& ar = raw[i];
        const auto& nxt = raw[(i + 1) % n];
        double da = ar.a1 - ar.a0;
        if (da < -1e-12) throw std::runtime_error("Invalid negative arc span");
        if (da < 0.0) da = 0.0;

        Vec2 p0{ar.cx + ar.R * std::cos(ar.a0), ar.cy + ar.R * std::sin(ar.a0)};
        Vec2 p1{ar.cx + ar.R * std::cos(ar.a1), ar.cy + ar.R * std::sin(ar.a1)};
        Vec2 q0{nxt.cx + nxt.R * std::cos(nxt.a0), nxt.cy + nxt.R * std::sin(nxt.a0)};

        // 1. Arc triangle (0, p0, p1) + circular cap (split if da > pi to keep cap formula simple)
        if (da > 1e-15 && ar.R > 0.0) {
            int splits = std::max(1, static_cast<int>(std::ceil(da / (0.5 * PI))));
            double step = da / splits;
            for (int s = 0; s < splits; ++s) {
                double t0 = ar.a0 + s * step;
                double t1 = ar.a0 + (s + 1) * step;
                double dt = t1 - t0;
                Vec2 s0{ar.cx + ar.R * std::cos(t0), ar.cy + ar.R * std::sin(t0)};
                Vec2 s1{ar.cx + ar.R * std::cos(t1), ar.cy + ar.R * std::sin(t1)};
                double cr = cross(s0, s1);
                A += 0.5 * cr;
                Mx += (1.0 / 6.0) * cr * (s0.x + s1.x);
                My += (1.0 / 6.0) * cr * (s0.y + s1.y);

                double a_cap = 0.5 * ar.R * ar.R * (dt - std::sin(dt));
                double sh = std::sin(0.5 * dt);
                double m_rad = (2.0 / 3.0) * ar.R * ar.R * ar.R * sh * sh * sh;
                double mid = 0.5 * (t0 + t1);
                A += a_cap;
                Mx += a_cap * ar.cx + m_rad * std::cos(mid);
                My += a_cap * ar.cy + m_rad * std::sin(mid);
                P += ar.R * dt;
            }
        } else {
            double cr = cross(p0, p1);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p0.x + p1.x);
            My += (1.0 / 6.0) * cr * (p0.y + p1.y);
        }

        // 2. Straight connecting segment p1 -> q0
        double seg_len = norm(q0 - p1);
        if (seg_len > 1e-15) {
            double cr = cross(p1, q0);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p1.x + q0.x);
            My += (1.0 / 6.0) * cr * (p1.y + q0.y);
            P += seg_len;
        }
    }
    if (A <= 1e-14) throw std::runtime_error("Degenerate non-positive body area");
    out_area = A;
    out_centroid = {Mx / A, My / A};
    out_perim = P;
}

// Exact zero-tolerance rotational symmetry proof directly on a compiled ArcBody.
// In binary64, non-circular finite arc sets can be bit-exact invariant only under C2 (-x,-y) or C4 (-y,x).
inline bool arc_body_exact_symmetry(const ShapeDef& sh, int order) noexcept {
    if (sh.kind != BodyKind::ArcBody || sh.M <= 0) return false;
    if (sh.is_centered_disk) return order >= 2;
    if (order != 2 && order != 4) return false;
    if (sh.M < order || (sh.M % order) != 0) return false;
    const int q = sh.M / order;
    for (int i = 0; i < sh.M; ++i) {
        const int j = (i + q) % sh.M;
        if (sh.rad[j] != sh.rad[i]) return false;
        if (order == 4) {
            if (sh.cx[j] != -sh.cy[i] || sh.cy[j] != sh.cx[i]) return false;
            if (sh.ux[j] != -sh.uy[i] || sh.uy[j] != sh.ux[i]) return false;
        } else {
            if (sh.cx[j] != -sh.cx[i] || sh.cy[j] != -sh.cy[i]) return false;
            if (sh.ux[j] != -sh.ux[i] || sh.uy[j] != -sh.uy[i]) return false;
        }
    }
    return true;
}

// Re-partition cyclic RawArcs cleanly onto [0, 2*pi] with ang[0]=0, ang[M]=2*pi,
// every piece span <= pi/2, normalized to unit area & centered at origin.
inline ShapeDef finalize_arc_body(
    const std::string& id,
    std::vector<RawArc> raw,
    double requested_period = TWO_PI,
    int exact_origin_sym_order = 0
) {
    if (raw.empty()) throw std::runtime_error("Empty arc list for " + id);

    // Exact single-disk fast path (known centroid & unit-area radius, zero numerical drift)
    const bool single_full_disk = (raw.size() == 1 && raw[0].R > 0.0 &&
                                   std::abs((raw[0].a1 - raw[0].a0) - TWO_PI) <= 1e-13);
    double A1 = 1.0, P1 = 0.0;
    Vec2 C1{0.0, 0.0};
    if (single_full_disk) {
        const double r_unit = 1.0 / std::sqrt(PI);
        raw[0] = {0.0, 0.0, r_unit, 0.0, TWO_PI};
        A1 = 1.0;
        P1 = TWO_PI * r_unit;
    } else {
        // Compute exact area & centroid, then center and scale to exact area = 1.0.
        // If exact C2/C4 symmetry around (0,0) was proven on input disks, preserve exact origin (0,0).
        double A0 = 0.0, P0 = 0.0;
        Vec2 C0{};
        compute_arc_body_moments(raw, A0, C0, P0);
        if (exact_origin_sym_order >= 2) {
            C0 = {0.0, 0.0};
        }
        double sc = 1.0 / std::sqrt(A0);
        for (auto& ar : raw) {
            ar.cx = (ar.cx - C0.x) * sc;
            ar.cy = (ar.cy - C0.y) * sc;
            ar.R *= sc;
        }

        // Re-verify unit area & centroid after scaling
        compute_arc_body_moments(raw, A1, C1, P1);
        if (std::abs(A1 - 1.0) > 1e-11 || (exact_origin_sym_order < 2 && norm(C1) > 1e-11)) {
            // One Newton polish step if needed (preserving exact origin when centrally symmetric)
            if (exact_origin_sym_order >= 2) C1 = {0.0, 0.0};
            double sc2 = 1.0 / std::sqrt(A1);
            for (auto& ar : raw) {
                ar.cx = (ar.cx - C1.x) * sc2;
                ar.cy = (ar.cy - C1.y) * sc2;
                ar.R *= sc2;
            }
            compute_arc_body_moments(raw, A1, C1, P1);
        }
    }

    // Validate requested rotational period (if < 2*pi) up front so exact symmetric sector
    // compilation can be applied only when explicitly requested and provably exact.
    int req_order = 1;
    if (requested_period != TWO_PI) {
        const double order_d = std::round(TWO_PI / requested_period);
        if (!(requested_period > 0.0 && std::isfinite(order_d) && order_d >= 2.0 &&
              order_d <= 0x1p53 && requested_period == TWO_PI / order_d)) {
            throw std::runtime_error("Invalid finite-order theta_period for " + id);
        }
        if (order_d == 4.0) req_order = 4;
        else if (order_d == 2.0) req_order = 2;
        else req_order = -1; // only exact centered disks admit arbitrary finite order
    }

    // Map every RawArc onto [0, 2*pi], splitting any arc that straddles 0/2*pi
    // and splitting any arc with span > pi/2 so EVERY piece has span <= pi/2.
    struct Piece0 {
        double cx, cy, R, a0, a1;
    };
    std::vector<Piece0> pieces;
    for (const auto& ar : raw) {
        double a0 = ar.a0;
        double a1 = ar.a1;
        while (a0 < 0.0) { a0 += TWO_PI; a1 += TWO_PI; }
        while (a0 >= TWO_PI) { a0 -= TWO_PI; a1 -= TWO_PI; }
        if (a1 - a0 <= 1e-13) continue;
        if (a1 <= TWO_PI + 1e-13) {
            pieces.push_back({ar.cx, ar.cy, ar.R, a0, std::min(a1, TWO_PI)});
        } else {
            if (TWO_PI - a0 > 1e-13) {
                pieces.push_back({ar.cx, ar.cy, ar.R, a0, TWO_PI});
            }
            double rem = a1 - TWO_PI;
            while (rem > TWO_PI) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, TWO_PI});
                rem -= TWO_PI;
            }
            if (rem > 1e-13) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, rem});
            }
        }
    }

    std::sort(pieces.begin(), pieces.end(), [](const Piece0& p, const Piece0& q) {
        return p.a0 < q.a0;
    });

    // Snap adjacent endpoints cleanly and verify complete [0, 2*pi] coverage
    if (pieces.empty()) throw std::runtime_error("No pieces after normalization for " + id);
    pieces.front().a0 = 0.0;
    pieces.back().a1 = TWO_PI;
    for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        double gap = pieces[i + 1].a0 - pieces[i].a1;
        if (std::abs(gap) > 1e-7) {
            throw std::runtime_error("Gauss-map gap in " + id + ": " + std::to_string(gap));
        }
        double mid = 0.5 * (pieces[i].a1 + pieces[i + 1].a0);
        pieces[i].a1 = mid;
        pieces[i + 1].a0 = mid;
    }

    // Subdivide any piece with span > pi/2 - 1e-4 (keep strictly < pi/2 for clean cone test).
    // If exact C4/C2 folding is requested AND proven on input disks around origin, slice the
    // fundamental sector [0, 2*pi/req_order] and replicate the remaining sectors by exact
    // signed swap (-cy, cx) or negation (-cx, -cy) so the compiled ShapeDef is bit-exact symmetric.
    std::vector<ArcPiece> final_arcs;
    constexpr double MAX_SPAN = 0.5 * PI - 1e-4;
    if (!single_full_disk && (req_order == 4 || req_order == 2) &&
        exact_origin_sym_order >= 2 && (exact_origin_sym_order % req_order == 0)) {
        const double sector_end = (req_order == 4) ? HALF_PI : PI;
        std::vector<ArcPiece> base;
        for (const auto& p : pieces) {
            if (p.a0 >= sector_end - 1e-13) break;
            const double seg_a0 = std::max(0.0, p.a0);
            const double seg_a1 = std::min(sector_end, p.a1);
            const double span = seg_a1 - seg_a0;
            if (span <= 1e-13) continue;
            int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
            for (int k = 0; k < nsub; ++k) {
                double t0 = (k == 0) ? seg_a0 : (seg_a0 + span * k / nsub);
                double t1 = (k + 1 == nsub) ? seg_a1 : (seg_a0 + span * (k + 1) / nsub);
                ArcPiece ap;
                ap.cx = p.cx;
                ap.cy = p.cy;
                ap.R = p.R;
                ap.a0 = t0;
                ap.a1 = t1;
                ap.u0x = (t0 == 0.0) ? 1.0 : std::cos(t0);
                ap.u0y = (t0 == 0.0) ? 0.0 : std::sin(t0);
                if (t1 == sector_end) {
                    ap.u1x = (req_order == 4) ? 0.0 : -1.0;
                    ap.u1y = (req_order == 4) ? 1.0 : 0.0;
                } else {
                    ap.u1x = std::cos(t1);
                    ap.u1y = std::sin(t1);
                }
                base.push_back(ap);
            }
        }
        if (!base.empty()) {
            base.front().a0 = 0.0;
            base.front().u0x = 1.0;
            base.front().u0y = 0.0;
            base.back().a1 = sector_end;
            base.back().u1x = (req_order == 4) ? 0.0 : -1.0;
            base.back().u1y = (req_order == 4) ? 1.0 : 0.0;
            final_arcs.reserve(base.size() * static_cast<size_t>(req_order));
            for (int s = 0; s < req_order; ++s) {
                const double a_off = s * sector_end;
                for (const auto& b : base) {
                    ArcPiece ap = b;
                    double cx_r = b.cx, cy_r = b.cy;
                    double u0x_r = b.u0x, u0y_r = b.u0y;
                    double u1x_r = b.u1x, u1y_r = b.u1y;
                    if (req_order == 4) {
                        for (int r = 0; r < s; ++r) {
                            double nx = -cy_r, ny = cx_r; cx_r = nx; cy_r = ny;
                            nx = -u0y_r; ny = u0x_r; u0x_r = nx; u0y_r = ny;
                            nx = -u1y_r; ny = u1x_r; u1x_r = nx; u1y_r = ny;
                        }
                    } else if (s == 1) {
                        cx_r = -cx_r; cy_r = -cy_r;
                        u0x_r = -u0x_r; u0y_r = -u0y_r;
                        u1x_r = -u1x_r; u1y_r = -u1y_r;
                    }
                    ap.cx = cx_r;
                    ap.cy = cy_r;
                    ap.a0 = b.a0 + a_off;
                    ap.a1 = (s + 1 == req_order && &b == &base.back()) ? TWO_PI : (b.a1 + a_off);
                    ap.u0x = u0x_r;
                    ap.u0y = u0y_r;
                    ap.u1x = u1x_r;
                    ap.u1y = u1y_r;
                    final_arcs.push_back(ap);
                }
            }
        }
    } else {
        for (const auto& p : pieces) {
            double span = p.a1 - p.a0;
            if (span <= 1e-13) continue;
            int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
            for (int k = 0; k < nsub; ++k) {
                double t0 = (k == 0) ? p.a0 : (p.a0 + span * k / nsub);
                double t1 = (k + 1 == nsub) ? p.a1 : (p.a0 + span * (k + 1) / nsub);
                ArcPiece ap;
                ap.cx = p.cx;
                ap.cy = p.cy;
                ap.R = p.R;
                ap.a0 = t0;
                ap.a1 = t1;
                ap.u0x = std::cos(t0);
                ap.u0y = std::sin(t0);
                ap.u1x = std::cos(t1);
                ap.u1y = std::sin(t1);
                final_arcs.push_back(ap);
            }
        }
    }
    if (final_arcs.empty() || static_cast<int>(final_arcs.size()) > ShapeDef::MAX_ARCS) {
        throw std::runtime_error("Arc count out of bounds (" + std::to_string(final_arcs.size()) + ") for " + id);
    }

    // Verify continuity of support function h(u) across every junction!
    const int M = static_cast<int>(final_arcs.size());
    for (int i = 0; i < M; ++i) {
        const auto& a = final_arcs[i];
        const auto& b = final_arcs[(i + 1) % M];
        Vec2 u{a.u1x, a.u1y};
        double h1 = u.x * a.cx + u.y * a.cy + a.R;
        double h2 = u.x * b.cx + u.y * b.cy + b.R;
        if (std::abs(h1 - h2) > 1e-6) {
            throw std::runtime_error(
                "Support function discontinuity in " + id + " at junction " +
                std::to_string(i) + ": diff=" + std::to_string(std::abs(h1 - h2))
            );
        }
    }

    ShapeDef sh;
    sh.id = id;
    sh.kind = BodyKind::ArcBody;
    sh.area = A1;
    sh.perimeter = P1;
    sh.vex_exact = 2.0 * A1 + (P1 * P1) / TWO_PI;
    sh.arcs = final_arcs;
    sh.M = M;
    bool all_centered_disk = (M > 0 && final_arcs[0].R > 0.0);
    for (int i = 0; i < M; ++i) {
        sh.cx[i] = final_arcs[i].cx;
        sh.cy[i] = final_arcs[i].cy;
        sh.rad[i] = final_arcs[i].R;
        sh.ang[i] = final_arcs[i].a0;
        sh.ux[i] = final_arcs[i].u0x;
        sh.uy[i] = final_arcs[i].u0y;
        if (!(sh.cx[i] == 0.0 && sh.cy[i] == 0.0 && sh.rad[i] == sh.rad[0])) {
            all_centered_disk = false;
        }
    }
    sh.ang[M] = TWO_PI;
    sh.ux[M] = 1.0;
    sh.uy[M] = 0.0;
    sh.is_centered_disk = all_centered_disk;

    // Exact r_max and r_in about centroid (0,0)
    double rmax = 0.0;
    double rin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < M; ++i) {
        const auto& a = final_arcs[i];
        Vec2 c{a.cx, a.cy};
        Vec2 u0{a.u0x, a.u0y};
        Vec2 u1{a.u1x, a.u1y};

        // Boundary endpoints
        Vec2 p0 = c + a.R * u0;
        Vec2 p1 = c + a.R * u1;
        rmax = std::max(rmax, std::max(norm(p0), norm(p1)));

        // Interior max of ||c + R u|| along arc: direction u = c / ||c||
        double cn = norm(c);
        if (cn > 1e-14) {
            if (cross(u0, c) > 0.0 && cross(c, u1) > 0.0) {
                rmax = std::max(rmax, cn + a.R);
            }
        } else {
            rmax = std::max(rmax, a.R);
        }

        // Exact inradius = min_{u in S^1} h_K(u)
        double h0 = dot(u0, c) + a.R;
        double h1 = dot(u1, c) + a.R;
        rin = std::min(rin, std::min(h0, h1));
        if (cn > 1e-14) {
            // min of u.c + R is at u = -c/||c||
            if (cross(c, u0) > 0.0 && cross(u1, c) > 0.0) {
                rin = std::min(rin, a.R - cn);
            }
        }
    }
    sh.r_max = rmax;
    sh.r_in = std::max(0.0, rin);

    // Exact rotational period policy (zero tolerance, unified with Atlas/VoxelStrict):
    // Keep full [0, 2*pi) by default; fold ONLY when explicitly requested AND proven
    // bit-exact on the actual compiled ShapeDef (exact centered disk, or exact C4/C2).
    sh.theta_period = TWO_PI;
    if (requested_period != TWO_PI) {
        if (sh.is_centered_disk) {
            sh.theta_period = requested_period;
        } else if ((req_order == 4 && arc_body_exact_symmetry(sh, 4)) ||
                   (req_order == 2 && arc_body_exact_symmetry(sh, 2))) {
            sh.theta_period = requested_period;
        } else {
            throw std::runtime_error(
                "Shape " + id + " lacks exact compiled rotational symmetry for requested theta_period");
        }
    }

    return sh;
}

// Build exact ConvexArcBody from unequal-radius k-disk convex hull: conv(U_i B_{r_i}(v_i)).
// Handles arbitrary k >= 1, r_i >= 0, redundant disks, collinear disks, and multi-appearance disks!
inline ShapeDef build_disk_hull_shape(
    const std::string& id,
    const std::vector<std::array<double, 3>>& input_disks,
    double requested_period = TWO_PI
) {
    if (input_disks.empty()) throw std::runtime_error("Empty disk list for " + id);

    // 1. Prune strictly contained / duplicate disks
    struct Disk { double x, y, r; };
    std::vector<Disk> disks;
    for (const auto& d : input_disks) {
        if (d[2] < -1e-12) throw std::runtime_error("Negative disk radius in " + id);
        disks.push_back({d[0], d[1], std::max(0.0, d[2])});
    }
    std::vector<bool> keep(disks.size(), true);
    for (size_t i = 0; i < disks.size(); ++i) {
        if (!keep[i]) continue;
        for (size_t j = 0; j < disks.size(); ++j) {
            if (i == j || !keep[j]) continue;
            double dist = std::hypot(disks[i].x - disks[j].x, disks[i].y - disks[j].y);
            if (dist + disks[i].r <= disks[j].r + 1e-12) {
                if (dist < 1e-12 && std::abs(disks[i].r - disks[j].r) < 1e-12 && i < j) {
                    continue; // keep lower index on exact tie
                }
                keep[i] = false;
                break;
            }
        }
    }
    std::vector<Disk> active;
    for (size_t i = 0; i < disks.size(); ++i) {
        if (keep[i]) active.push_back(disks[i]);
    }
    if (active.empty()) throw std::runtime_error("All disks pruned in " + id);

    // Single disk case (exact circle)
    if (active.size() == 1) {
        if (!(active[0].r > 0.0)) throw std::runtime_error("Degenerate zero-radius single disk in " + id);
        std::vector<RawArc> raw = {{active[0].x, active[0].y, active[0].r, 0.0, TWO_PI}};
        return finalize_arc_body(id, std::move(raw), requested_period);
    }

    // Check bit-exact (tol = 0.0) C4 / C2 symmetry of active disks around bounding-box midpoint
    double lo_x = active[0].x, hi_x = active[0].x, lo_y = active[0].y, hi_y = active[0].y;
    for (const auto& d : active) {
        lo_x = std::min(lo_x, d.x); hi_x = std::max(hi_x, d.x);
        lo_y = std::min(lo_y, d.y); hi_y = std::max(hi_y, d.y);
    }
    const Vec2 bmid{std::midpoint(lo_x, hi_x), std::midpoint(lo_y, hi_y)};
    auto disks_exact_rot = [&](int order) -> bool {
        for (const auto& d : active) {
            const double dx = d.x - bmid.x;
            const double dy = d.y - bmid.y;
            const double rx = (order == 4) ? (bmid.x - dy) : (bmid.x - dx);
            const double ry = (order == 4) ? (bmid.y + dx) : (bmid.y - dy);
            bool found = false;
            for (const auto& q : active) {
                if (q.x == rx && q.y == ry && q.r == d.r) { found = true; break; }
            }
            if (!found) return false;
        }
        return true;
    };
    int exact_sym = 0;
    if (disks_exact_rot(4)) exact_sym = 4;
    else if (disks_exact_rot(2)) exact_sym = 2;
    if (exact_sym >= 2 && (bmid.x != 0.0 || bmid.y != 0.0)) {
        for (auto& d : active) {
            d.x -= bmid.x;
            d.y -= bmid.y;
        }
    }

    // 2. Find ALL supporting directed outer common bitangent edges (i -> j)
    struct BitangentEdge {
        int from;
        int to;
        double psi; // outward normal angle in [0, 2*pi)
    };
    std::vector<BitangentEdge> edges;
    const int n = static_cast<int>(active.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = active[j].x - active[i].x;
            double dy = active[j].y - active[i].y;
            double L = std::hypot(dx, dy);
            double dr = active[i].r - active[j].r;
            if (L <= std::abs(dr) + 1e-12) continue;

            double ex = dx / L, ey = dy / L;
            double epx = ey, epy = -ex; // right-hand normal of (i -> j)
            double c = dr / L;
            double s = std::sqrt(std::max(0.0, 1.0 - c * c));
            double nx = c * ex + s * epx;
            double ny = c * ey + s * epy;
            // CCW boundary tangent along outer bitangent: t = (-ny, nx)
            double tx = -ny, ty = nx;

            double H = nx * active[i].x + ny * active[i].y + active[i].r;
            // Check supporting property against ALL disks
            bool supporting = true;
            double ti_proj = tx * (active[i].x + active[i].r * nx) + ty * (active[i].y + active[i].r * ny);
            double tj_proj = tx * (active[j].x + active[j].r * nx) + ty * (active[j].y + active[j].r * ny);
            if (tj_proj < ti_proj - 1e-11) {
                supporting = false;
            }
            for (int m = 0; m < n && supporting; ++m) {
                if (m == i || m == j) continue;
                double hm = nx * active[m].x + ny * active[m].y + active[m].r;
                if (hm > H + 1e-10) {
                    supporting = false;
                } else if (hm >= H - 1e-10) {
                    // Co-tangent disk on the same outer tangent line: keep ONLY maximal span [i -> j]
                    double tm_proj = tx * (active[m].x + active[m].r * nx) + ty * (active[m].y + active[m].r * ny);
                    if (tm_proj < ti_proj - 1e-10 || tm_proj > tj_proj + 1e-10) {
                        supporting = false;
                    }
                }
            }
            if (supporting) {
                double psi = wrap_angle_0_2pi(std::atan2(ny, nx));
                edges.push_back({i, j, psi});
            }
        }
    }

    if (edges.size() < 2) {
        throw std::runtime_error("Failed to build disk convex hull bitangents for " + id);
    }

    // Sort supporting edges by outward normal angle psi in [0, 2*pi)
    std::sort(edges.begin(), edges.end(), [](const BitangentEdge& a, const BitangentEdge& b) {
        return a.psi < b.psi;
    });

    // Deduplicate near-identical angles (in case of exact co-tangency ties)
    std::vector<BitangentEdge> clean_edges;
    for (const auto& e : edges) {
        if (!clean_edges.empty() && std::abs(e.psi - clean_edges.back().psi) < 1e-9) {
            continue;
        }
        clean_edges.push_back(e);
    }
    if (clean_edges.size() >= 2 && (TWO_PI - clean_edges.back().psi + clean_edges.front().psi) < 1e-9) {
        clean_edges.pop_back();
    }

    // Build closed cycle of RawArcs: between edge q-1 (normal psi_{q-1}) and edge q (normal psi_q),
    // disk d = edge[q].from owns the arc [psi_{q-1}, psi_q]!
    const size_t E = clean_edges.size();
    std::vector<RawArc> raw;
    raw.reserve(E);
    for (size_t q = 0; q < E; ++q) {
        const auto& prev = clean_edges[(q + E - 1) % E];
        const auto& curr = clean_edges[q];
        if (prev.to != curr.from) {
            throw std::runtime_error(
                "Disk hull topology mismatch in " + id + ": prev.to=" +
                std::to_string(prev.to) + " vs curr.from=" + std::to_string(curr.from)
            );
        }
        double a0 = prev.psi;
        double a1 = curr.psi;
        if (a1 <= a0 + 1e-12) a1 += TWO_PI;
        const auto& dk = active[curr.from];
        raw.push_back({dk.x, dk.y, dk.r, a0, a1});
    }

    return finalize_arc_body(id, std::move(raw), requested_period, exact_sym);
}

inline ShapeDef build_ellipse_shape(
    const std::string& id,
    double ar,
    std::optional<double> requested_period = std::nullopt
) {
    if (!std::isfinite(ar) || ar <= 0.0) throw std::runtime_error("Invalid ellipse AR");
    if (ar < 1.0) ar = 1.0 / ar;
    // Exact unit area: pi * a * b = 1, a / b = ar => b = 1/sqrt(pi * ar), a = ar * b
    double b = 1.0 / std::sqrt(PI * ar);
    double a = ar * b;
    ShapeDef sh;
    sh.id = id;
    sh.kind = BodyKind::Ellipse;
    sh.area = 1.0;
    sh.ell_a = a;
    sh.ell_b = b;
    sh.ell_a2 = a * a;
    sh.ell_b2 = b * b;
    sh.r_max = a;
    sh.r_in = b;
    // Ramanujan exact-to-1e-10 perimeter for reporting
    double h = ((a - b) * (a - b)) / ((a + b) * (a + b));
    sh.perimeter = PI * (a + b) * (1.0 + 3.0 * h / (10.0 + std::sqrt(4.0 - 3.0 * h)));
    sh.vex_exact = 2.0 + (sh.perimeter * sh.perimeter) / TWO_PI;
    // Exact circle ONLY when ar == 1.0 (never fold ar = 1 + eps as a disk!).
    // Non-circular ellipse has algebraically exact C2 symmetry (period PI).
    sh.is_centered_disk = (ar == 1.0);
    if (!requested_period.has_value()) {
        sh.theta_period = sh.is_centered_disk ? TWO_PI : PI;
    } else {
        const double rp = *requested_period;
        if (!std::isfinite(rp) || !(rp > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for ellipse " + id);
        }
        if (rp == TWO_PI) {
            sh.theta_period = TWO_PI;
        } else if (rp == PI) {
            sh.theta_period = PI;
        } else if (sh.is_centered_disk) {
            const double order_d = std::round(TWO_PI / rp);
            if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
                  rp == TWO_PI / order_d)) {
                throw std::runtime_error("Invalid finite-order theta_period for circular ellipse " + id);
            }
            sh.theta_period = TWO_PI / order_d;
        } else {
            throw std::runtime_error("Non-circular ellipse " + id + " only admits exact theta_period PI or TWO_PI");
        }
    }
    return sh;
}

inline ShapeDef parse_shape(const JsonValue& j) {
    std::string id = j.at("id").as_string();
    std::string kind = j.at("kind").as_string();
    double req_period = TWO_PI;
    if (const auto* pp = j.find("theta_period")) req_period = pp->as_double();

    if (kind == "spheropolygon") {
        double r = j.at("radius").as_double();
        std::vector<std::array<double, 3>> disks;
        for (const auto& vp : j.at("vertices").as_array()) {
            const auto& arr = vp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), r});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "polygon") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& vp : j.at("vertices").as_array()) {
            const auto& arr = vp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), 0.0});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "disk_hull") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& dp : j.at("disks").as_array()) {
            const auto& arr = dp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), arr[2].as_double()});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "arc_spline") {
        std::vector<RawArc> raw;
        for (const auto& ap : j.at("arcs").as_array()) {
            const auto& arr = ap.as_array();
            raw.push_back({
                arr[0].as_double(), arr[1].as_double(), arr[2].as_double(),
                arr[3].as_double(), arr[4].as_double()
            });
        }
        return finalize_arc_body(id, std::move(raw), req_period);
    }
    if (kind == "ellipse") {
        std::optional<double> ell_req = std::nullopt;
        if (const auto* pp = j.find("theta_period")) ell_req = pp->as_double();
        return build_ellipse_shape(id, j.at("ar").as_double(), ell_req);
    }
    throw std::runtime_error("Unknown shape kind: " + kind);
}

// ============================================================================
// Exact Pairwise Collision & Exact Penetration Depth (Zero Trig in Hot Loop!)
// ============================================================================

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
};

// Exact Perram-Wertheim contact function F_PW(dx, dy, c1, s1, c2, s2; a^2, b^2).
// Returns F_PW < 1 iff ellipses overlap; returns F_PW < s^2 iff homothetically scaled
// ellipses (s*a, s*b) overlap!
inline double ellipse_pw_contact(
    double dx, double dy,
    double c1, double s1,
    double c2, double s2,
    double a2, double b2
) noexcept {
    // Transform into frame of ellipse 1: r = R_{-theta1} (dx, dy)
    double rx = c1 * dx + s1 * dy;
    double ry = -s1 * dx + c1 * dy;
    double cr = c1 * c2 + s1 * s2;
    double sr = c1 * s2 - s1 * c2;

    // A = diag(a2, b2); B = R(theta_rel) diag(a2, b2) R(-theta_rel)
    double diff = a2 - b2;
    double bxx = b2 + diff * cr * cr;
    double byy = b2 + diff * sr * sr;
    double bxy = diff * cr * sr;

    // Maximize g(lam) = lam*(1-lam) * r^T [ (1-lam)*A + lam*B ]^{-1} r over lam in (0, 1)
    auto eval_g = [&](double lam, double& dg, double& d2g) -> double {
        double om = 1.0 - lam;
        double mxx = om * a2 + lam * bxx;
        double myy = om * b2 + lam * byy;
        double mxy = lam * bxy;
        double det = mxx * myy - mxy * mxy;
        double inv_det = 1.0 / det;
        double qx = (myy * rx - mxy * ry) * inv_det;
        double qy = (-mxy * rx + mxx * ry) * inv_det;
        double quad = rx * qx + ry * qy;
        double g = lam * om * quad;

        // Exact first and second derivatives for rapid Newton convergence
        double dmxx = bxx - a2;
        double dmyy = byy - b2;
        double dmxy = bxy;
        // M' q
        double pqx = dmxx * qx + dmxy * qy;
        double pqy = dmxy * qx + dmyy * qy;
        double dquad = -(qx * pqx + qy * pqy);
        dg = (1.0 - 2.0 * lam) * quad + lam * om * dquad;

        // M^{-1} (M' q)
        double rqx = (myy * pqx - mxy * pqy) * inv_det;
        double rqy = (-mxy * pqx + mxx * pqy) * inv_det;
        double d2quad = 2.0 * (pqx * rqx + pqy * rqy);
        d2g = -2.0 * quad + 2.0 * (1.0 - 2.0 * lam) * dquad + lam * om * d2quad;
        return g;
    };

    // Concave function on (0, 1): safeguarded Newton-bisection
    double lo = 1e-12, hi = 1.0 - 1e-12;
    double lam = 0.5;
    double g = 0.0, dg = 0.0, d2g = 0.0;
    for (int it = 0; it < 12; ++it) {
        g = eval_g(lam, dg, d2g);
        if (dg > 0.0) lo = lam;
        else hi = lam;
        if (std::abs(dg) < 1e-13 || (hi - lo) < 1e-13) break;
        double nxt = (d2g < -1e-20) ? (lam - dg / d2g) : 0.5 * (lo + hi);
        if (nxt <= lo || nxt >= hi) nxt = 0.5 * (lo + hi);
        lam = nxt;
    }
    return g;
}

// Exact closed-form boolean decision for identical-ellipse Perram-Wertheim contact:
//   returns true iff F_PW(dx, dy, t1, t2) < thresh (with thresh > 0).
// Algebraic identity: det((1-lam)*A + lam*B) = P0 + lam*(1-lam)*K > 0, where
//   P0 = a^2*b^2, K = (a^2 - b^2)^2 * sin^2(t2 - t1),
//   Q0 = b^2*rx1^2 + a^2*ry1^2, Q1 = b^2*rx2^2 + a^2*ry2^2.
// Thus g(lam) >= T <=> h(lam) = lam*(1-lam)*((1-lam)*A0 + lam*A1) - T*P0 >= 0
// with A0 = Q0 - T*K, A1 = Q1 - T*K. The unique local maximum of cubic h on (0,1)
// solves quadratic h'(lam) = 0 in closed form (Citardauq root, 0 cancellation).
// Falls back to safeguarded Newton inside |hmax| <= 1e-8 * scale.
inline bool ellipse_pw_lt(
    double dx, double dy,
    double c1, double s1,
    double c2, double s2,
    double a2, double b2,
    double thresh
) noexcept {
    const double rx1 = c1 * dx + s1 * dy;
    const double ry1 = -s1 * dx + c1 * dy;
    const double rx2 = c2 * dx + s2 * dy;
    const double ry2 = -s2 * dx + c2 * dy;

    const double sr = c1 * s2 - s1 * c2;
    const double dsr = (a2 - b2) * sr;
    const double P0 = a2 * b2;
    const double K = dsr * dsr;
    const double Q0 = b2 * rx1 * rx1 + a2 * ry1 * ry1;
    const double Q1 = b2 * rx2 * rx2 + a2 * ry2 * ry2;

    const double A0 = Q0 - thresh * K;
    const double A1 = Q1 - thresh * K;
    const double TP0 = thresh * P0;
    const double qmax = (Q0 > Q1) ? Q0 : Q1;
    const double guard = 1e-8 * (qmax + thresh * (P0 + K));

    // 0-sqrt, 0-div fast reject at lam = 0.5
    if (0.125 * (A0 + A1) - TP0 > guard) return false;
    // 0-sqrt, 0-div fast accept (includes A0 <= 0 && A1 <= 0)
    const double amax = (A0 > A1) ? A0 : A1;
    if (0.25 * amax - TP0 < -guard) return true;

    // Exact cubic local maximum on (0, 1)
    const double D = A1 - A0;
    const double B = A1 - 2.0 * A0;
    const double disc4 = A0 * A0 - A0 * A1 + A1 * A1;
    const double S = std::sqrt(disc4);
    const double lam = (B >= 0.0) ? ((B + S) / (3.0 * D)) : (A0 / (S - B));
    const double om = 1.0 - lam;
    const double hmax = (lam * om) * (om * A0 + lam * A1) - TP0;
    if (hmax > guard) return false;
    if (hmax < -guard) return true;

    return ellipse_pw_contact(dx, dy, c1, s1, c2, s2, a2, b2) < thresh;
}

// Cross-product binary search for active arc containing direction (vx, vy) != (0,0).
// ZERO atan2, ZERO sqrt, ZERO div.
inline int find_arc_by_dir(const ShapeDef& sh, double vx, double vy) noexcept {
    const int M = sh.M;
    const bool v_upper = (vy > 0.0) || (vy == 0.0 && vx >= 0.0);
    int lo = 0, hi = M;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        const double ux = sh.ux[mid], uy = sh.uy[mid];
        const bool u_upper = (uy > 0.0) || (uy == 0.0 && ux >= 0.0);
        const bool v_ge_u = (v_upper != u_upper) ? !v_upper : ((ux * vy - uy * vx) >= 0.0);
        if (v_ge_u) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Exact merged-Gauss-map minimum of f(u) = h_{A}(u) + h_{B}(-u) over u in S^1.
// Returns PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u)):
//   - PD > 0  <=> strict interior overlap
//   - PD <= 0 <=> disjoint (|PD| = exact Euclidean distance between bodies)
// If early_exit_thresh is finite, stops and returns <= early_exit_thresh as soon as
// ANY separating/non-eliminating direction u with f(u) <= early_exit_thresh is found!
inline double arc_body_min_support_sum(
    const ShapeDef& sh,
    double dx, double dy, // x2 - x1
    double t1, double c1, double s1,
    double t2, double c2, double s2,
    double early_exit_thresh
) noexcept {
    // Work in frame of particle 1 (at origin, angle 0):
    // Particle 2 center in frame 1: d = R_{-t1} (dx, dy)
    const double d_x = c1 * dx + s1 * dy;
    const double d_y = -s1 * dx + c1 * dy;

    // Anisotropy-gated 1-shot zero-trig/zero-sqrt/zero-div center-to-center separating axis
    // (disabled when early_exit_thresh < 0, e.g., Stage 3 exact max_pair_pd computation,
    // and gated to elongated bodies r_max > 1.25*r_in in the outer annulus).
    if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9 && sh.r_max > 1.25 * sh.r_in) {
        const double d2 = dx * dx + dy * dy;
        const double r_mid = std::max(0.0, (sh.r_in + sh.r_max) - early_exit_thresh);
        if (d2 > r_mid * r_mid && d2 > 1e-24) {
            const double d2x = c2 * dx + s2 * dy;
            const double d2y = -s2 * dx + c2 * dy;
            const int ia0 = find_arc_by_dir(sh, d_x, d_y);
            const int ib0 = find_arc_by_dir(sh, -d2x, -d2y);
            const double num = (d_x * sh.cx[ia0] + d_y * sh.cy[ia0])
                             - (d2x * sh.cx[ib0] + d2y * sh.cy[ib0]) - d2;
            const double rhs = (sh.rad[ia0] + sh.rad[ib0]) - early_exit_thresh + 1e-11 * (1.0 + sh.r_max);
            if (num <= 0.0 && (rhs <= 0.0 || (num * num >= (rhs * rhs) * d2))) {
                return early_exit_thresh;
            }
        }
    }

    // Relative rotation R_{t2 - t1}
    const double cr = c1 * c2 + s1 * s2;
    const double sr = c1 * s2 - s1 * c2;

    // Negated relative normal shift psi = (t2 - t1 + pi) mod 2*pi (no x87 fprem / libm fmod)
    double psi = t2 - t1 + PI;
    if (psi < 0.0) {
        psi += TWO_PI;
        if (psi < 0.0) psi -= TWO_PI * std::floor(psi * (1.0 / TWO_PI));
    } else if (psi >= TWO_PI) {
        psi -= TWO_PI;
        if (psi >= TWO_PI) psi -= TWO_PI * std::floor(psi * (1.0 / TWO_PI));
    }
    if (psi >= TWO_PI) psi = 0.0;

    const int M = sh.M;
    // Smallest wrapped b_ang[j] >= 0 corresponds to the first sh.ang[j] + psi >= TWO_PI.
    // Avoids allocating 5.2KB stack arrays and avoids rotating all M arcs upfront.
    int j0 = 0;
    if (psi > 0.0) {
        int lo = 0, hi = M;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sh.ang[mid] + psi < TWO_PI) lo = mid + 1;
            else hi = mid;
        }
        j0 = (lo < M) ? lo : 0;
    }
    double ba_j0 = sh.ang[j0] + psi;
    if (ba_j0 >= TWO_PI) ba_j0 -= TWO_PI;
    if (ba_j0 >= TWO_PI) ba_j0 = 0.0;

    int ib = (ba_j0 <= 1e-14) ? j0 : ((j0 == 0) ? (M - 1) : (j0 - 1));
    int kb = (ba_j0 <= 1e-14) ? 1 : 0;
    int b_idx = j0 + kb;
    if (b_idx >= M) b_idx -= M;

    int ia = 0; // active arc of A at angle 0
    int ka = 1; // next breakpoint of A is sh.ang[ka]

    double cur_ang = 0.0;
    double cur_ux = 1.0;
    double cur_uy = 0.0;
    double min_f = std::numeric_limits<double>::infinity();

    // Rotate active arc center of -B' on demand (only when ib advances)
    double cur_c2x = -d_x - (cr * sh.cx[ib] - sr * sh.cy[ib]);
    double cur_c2y = -d_y - (sr * sh.cx[ib] + cr * sh.cy[ib]);

    // Evaluate at phi = 0 first (cur_ux = 1, cur_uy = 0)
    {
        const double wx = sh.cx[ia] + cur_c2x;
        const double rho = sh.rad[ia] + sh.rad[ib];
        const double f0 = wx + rho;
        if (f0 < min_f) min_f = f0;
        if (min_f <= early_exit_thresh) return min_f;
    }

    double next_b = TWO_PI;
    if (kb < M) {
        next_b = sh.ang[b_idx] + psi;
        if (next_b >= TWO_PI) next_b -= TWO_PI;
        if (next_b >= TWO_PI) next_b = 0.0;
    }

    while (cur_ang < TWO_PI - 1e-13) {
        const double next_a = (ka <= M) ? sh.ang[ka] : TWO_PI;
        double nxt_ang;
        double nxt_ux, nxt_uy;
        bool adv_a = false, adv_b = false;

        if (next_a < next_b - 1e-13) {
            nxt_ang = next_a;
            nxt_ux = sh.ux[ka];
            nxt_uy = sh.uy[ka];
            adv_a = true;
        } else if (next_b < next_a - 1e-13) {
            nxt_ang = next_b;
            nxt_ux = -(cr * sh.ux[b_idx] - sr * sh.uy[b_idx]);
            nxt_uy = -(sr * sh.ux[b_idx] + cr * sh.uy[b_idx]);
            adv_b = true;
        } else {
            nxt_ang = next_a;
            nxt_ux = sh.ux[ka];
            nxt_uy = sh.uy[ka];
            adv_a = true;
            adv_b = (kb < M);
        }

        // Check active merged interval [cur_ang, nxt_ang] with active (ia, ib)
        const double wx = sh.cx[ia] + cur_c2x;
        const double wy = sh.cy[ia] + cur_c2y;
        const double rho = sh.rad[ia] + sh.rad[ib];

        // 1. Right endpoint value
        const double f_hi = nxt_ux * wx + nxt_uy * wy + rho;
        if (f_hi < min_f) min_f = f_hi;
        if (min_f <= early_exit_thresh) return min_f;

        // 2. Unique interior stationary minimum at u = -w / ||w|| if strictly inside cone (u_lo, u_hi)
        if (nxt_ang - cur_ang > 1e-13) {
            const double c_lo = wx * cur_uy - wy * cur_ux;
            const double c_hi = nxt_ux * wy - nxt_uy * wx;
            if (c_lo > 0.0 && c_hi > 0.0) {
                const double w2 = wx * wx + wy * wy;
                if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9) {
                    const double margin = rho - early_exit_thresh;
                    if (margin <= 0.0 || w2 >= margin * margin) {
                        const double f_int = rho - std::sqrt(w2);
                        if (f_int < min_f) min_f = f_int;
                        if (min_f <= early_exit_thresh) return min_f;
                    }
                } else {
                    const double f_int = rho - std::sqrt(w2);
                    if (f_int < min_f) min_f = f_int;
                    if (min_f <= early_exit_thresh) return min_f;
                }
            }
        }

        cur_ang = nxt_ang;
        cur_ux = nxt_ux;
        cur_uy = nxt_uy;
        if (adv_a) {
            ia = (ka < M) ? ka : 0;
            ++ka;
        }
        if (adv_b) {
            ib = b_idx;
            ++kb;
            ++b_idx;
            if (b_idx == M) b_idx = 0;
            cur_c2x = -d_x - (cr * sh.cx[ib] - sr * sh.cy[ib]);
            cur_c2y = -d_y - (sr * sh.cx[ib] + cr * sh.cy[ib]);
            if (kb < M) {
                next_b = sh.ang[b_idx] + psi;
                if (next_b >= TWO_PI) next_b -= TWO_PI;
                if (next_b >= TWO_PI) next_b = 0.0;
            } else {
                next_b = TWO_PI;
            }
        }
    }
    return min_f;
}

// Fast exact overlap test: returns true iff particles strictly overlap (PD > 0).
inline bool shapes_overlap(
    const ShapeDef& sh,
    double dx, double dy,
    double t1, double c1, double s1,
    double t2, double c2, double s2
) noexcept {
    double dist2 = dx * dx + dy * dy;
    double rmax2 = 2.0 * sh.r_max;
    if (dist2 >= rmax2 * rmax2) return false;
    double rin2 = 2.0 * sh.r_in;
    if (dist2 < rin2 * rin2) return true;

    if (sh.kind == BodyKind::Ellipse) {
        return ellipse_pw_lt(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2, 1.0);
    }
    double pd = arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, 0.0);
    return pd > 0.0;
}

// Conservative single-owner voxel elimination test:
// Returns true ONLY IF proven that EVERY pose in the voxel (with sweep bound delta)
// strictly overlaps the placed particle!
inline bool particle_eliminates_voxel(
    const ShapeDef& sh,
    double dx, double dy, // placed - voxel_center
    double t_vox, double c_vox, double s_vox,
    double t_pl, double c_pl, double s_pl,
    double delta_safe // delta_sweep + VOXEL_SAFE_EPS
) noexcept {
    double dist2 = dx * dx + dy * dy;
    // Fast bounding-circle rejection: cannot eliminate if distance >= 2*R_max - delta_safe
    double max_elim = 2.0 * sh.r_max - delta_safe;
    if (max_elim <= 0.0 || dist2 >= max_elim * max_elim) return false;

    // Fast inscribed-circle elimination: if dist < 2*R_in - delta_safe, GUARANTEED eliminated!
    double min_elim = 2.0 * sh.r_in - delta_safe;
    if (min_elim > 0.0 && dist2 < min_elim * min_elim) return true;

    if (sh.kind == BodyKind::Ellipse) {
        // Exact homothetic inner bound: (1 - delta_safe / (2 * b))^2
        double s_inner = 1.0 - delta_safe / (2.0 * sh.ell_b);
        if (s_inner <= 0.0) return false;
        return ellipse_pw_lt(dx, dy, c_vox, s_vox, c_pl, s_pl, sh.ell_a2, sh.ell_b2, s_inner * s_inner);
    }

    double pd = arc_body_min_support_sum(
        sh, dx, dy, t_vox, c_vox, s_vox, t_pl, c_pl, s_pl, delta_safe
    );
    return pd > delta_safe;
}

// ============================================================================
// Reusable 3-Valued Geometry Predicate Interface for Generic RSA Engine
// ============================================================================

enum class PairVerdict : uint8_t {
    Disjoint = 0,
    Overlap = 1,
    Undecided = 2,
};

struct PairAuditResult {
    PairVerdict verdict = PairVerdict::Disjoint;
    double metric = 0.0;
};

struct TrialEval {
    PairVerdict verdict = PairVerdict::Disjoint;
    int killer_pid = -1;
};

struct VoxelKillInfo {
    uint8_t cert_kind = 0; // 0=unspecified, 1=InnerDisk, 2=CenterInPlaced, 3=PlacedInCandidate, 4=PlacedWitnessInCandidate, 5=CandidateWitnessInPlaced
    double dx_p = 0.0;     // exact unwrapped periodic offset p.x - vc.x
    double dy_p = 0.0;     // exact unwrapped periodic offset p.y - vc.y
    double w_x = 0.0;      // fixed witness relative to vc (cert_kind == 4)
    double w_y = 0.0;
    double w_phi2 = 0.0;   // candidate local witness angle (cert_kind == 5)
    double w_r2 = 0.0;     // candidate local witness radius (cert_kind == 5)
};

struct NoopObserver {
    void on_stage1_trial(uint64_t, double, double, double, PairVerdict, int, int) const noexcept {}
    void on_stage2_trial(uint64_t, int, uint64_t, uint64_t,
                         double, double, double, double, double, double,
                         double, double, double, PairVerdict, int, int) const noexcept {}
    void on_stage2_voxel_deleted(int, uint8_t, double, double, double,
                                 double, double, double, int, int,
                                 const VoxelKillInfo&) const noexcept {}
};

template <class Geom>
inline bool invoke_voxel_killed(
    const Geom& geom,
    double dx, double dy,
    double vc_t, double vc_ct, double vc_st,
    double p_t, double p_ct, double p_st,
    double hx, double hy, double ht,
    double delta_safe,
    VoxelKillInfo* out_kill
) {
    if constexpr (requires {
        geom.voxel_killed_by_particle_cert(dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe, out_kill);
    }) {
        if (out_kill != nullptr) {
            return geom.voxel_killed_by_particle_cert(
                dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe, out_kill);
        }
    }
    const bool killed = geom.voxel_killed_by_particle(
        dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe);
    if (killed && out_kill != nullptr) {
        out_kill->cert_kind = 0;
        out_kill->dx_p = dx;
        out_kill->dy_p = dy;
    }
    return killed;
}

// Zero-overhead geometry adapter for native ShapeDef (ArcBody & Ellipse).
struct ShapeDefGeom {
    const ShapeDef& sh;

    double r_max() const noexcept { return sh.r_max; }
    double r_in() const noexcept { return sh.r_in; }
    double theta_period() const noexcept { return sh.theta_period; }
    bool is_centered_disk() const noexcept { return sh.is_centered_disk; }

    PairVerdict collide_pair(
        double dx, double dy,
        double t1, double c1, double s1,
        double t2, double c2, double s2
    ) const noexcept {
        return shapes_overlap(sh, dx, dy, t1, c1, s1, t2, c2, s2)
            ? PairVerdict::Overlap
            : PairVerdict::Disjoint;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double vc_t, double vc_ct, double vc_st,
        double p_t, double p_ct, double p_st,
        double /*hx*/, double /*hy*/, double /*ht*/,
        double delta_safe
    ) const noexcept {
        return particle_eliminates_voxel(sh, dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, delta_safe);
    }

    double init_voxel_search_r(double h_xy, double /*delta_safe*/) const noexcept {
        return std::max(0.0, 2.0 * sh.r_max - h_xy) + 1e-6;
    }

    double parent_voxel_search_r(double /*h_xy*/, double nht) const noexcept {
        return std::max(0.0, 2.0 * sh.r_max - (sh.is_centered_disk ? 0.0 : 2.0 * sh.r_max * std::sin(0.5 * nht))) + 1e-6;
    }

    PairAuditResult audit_pair(
        double dx, double dy,
        double t1, double c1, double s1,
        double t2, double c2, double s2
    ) const noexcept {
        if (sh.kind == BodyKind::Ellipse) {
            double f = ellipse_pw_contact(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2);
            return { (f < 1.0 - 1e-12) ? PairVerdict::Overlap : PairVerdict::Disjoint, 1.0 - f };
        }
        double pd = arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, -1e9);
        return { (pd > 1e-11) ? PairVerdict::Overlap : PairVerdict::Disjoint, pd };
    }
};

// ============================================================================
// Periodic Torus Spatial Cell List
// ============================================================================

struct TorusCellList {
    double L = 10.0;
    double half_L = 5.0;
    double inv_cell = 1.0;
    int nc = 1;
    bool use_grid = false;
    int periodic_lim = 1;
    std::vector<int> head;
    std::vector<int> next;

    void init(double box_L, double r_max, size_t reserve_n) {
        L = box_L;
        half_L = 0.5 * L;
        double min_cell = 2.0 * r_max + 1e-6;
        if (L > 3.5 * min_cell) {
            use_grid = true;
            nc = std::max(3, static_cast<int>(std::floor(L / min_cell)));
            if (nc > 512) nc = 512;
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc * nc), -1);
            periodic_lim = 1;
        } else {
            use_grid = false;
            nc = 1;
            head.clear();
            periodic_lim = static_cast<int>(std::ceil((2.0 * r_max + 0.5) / L));
        }
        next.clear();
        next.reserve(reserve_n);
    }

    inline int cell_idx(double x, double y) const noexcept {
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix >= nc) ix = nc - 1;
        if (iy >= nc) iy = nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        return iy * nc + ix;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        int c = cell_idx(x, y);
        if (static_cast<int>(next.size()) <= pid) next.resize(pid + 1, -1);
        next[pid] = head[c];
        head[c] = pid;
    }

    inline double min_img(double d) const noexcept {
        if (d > half_L) d -= L;
        else if (d < -half_L) d += L;
        return d;
    }

    // Generic 3-valued overlap check of candidate (x, y, t, ct, st) against all placed particles.
    // Certified Overlap with ANY neighbor immediately returns {Overlap, pid}.
    // If no neighbor certifies Overlap but at least one returns Undecided, returns {Undecided, -1}
    // so the RSA engine NEVER silently converts Undecided into accept or reject!
    template <class Geom>
    TrialEval evaluate_trial(
        const Geom& geom,
        const std::vector<PlacedParticle>& placed,
        double x, double y, double t, double ct, double st
    ) const {
        bool saw_undecided = false;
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
                        const PairVerdict v = geom.collide_pair(dx, dy, t, ct, st, p.theta, p.ct, p.st);
                        if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, pid};
                        if (v == PairVerdict::Undecided) saw_undecided = true;
                    }
                }
            }
            return {saw_undecided ? PairVerdict::Undecided : PairVerdict::Disjoint, -1};
        }
        // Small-box exact multi-image fallback (including self-image overlap!)
        for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
            for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                if (sx != 0 || sy != 0) {
                    const PairVerdict v = geom.collide_pair(sx * L, sy * L, t, ct, st, t, ct, st);
                    if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, -2};
                    if (v == PairVerdict::Undecided) saw_undecided = true;
                }
            }
        }
        const int n = static_cast<int>(placed.size());
        for (int pid = 0; pid < n; ++pid) {
            const auto& p = placed[pid];
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    double dx = (p.x - x) + sx * L;
                    double dy = (p.y - y) + sy * L;
                    const PairVerdict v = geom.collide_pair(dx, dy, t, ct, st, p.theta, p.ct, p.st);
                    if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, pid};
                    if (v == PairVerdict::Undecided) saw_undecided = true;
                }
            }
        }
        return {saw_undecided ? PairVerdict::Undecided : PairVerdict::Disjoint, -1};
    }

    // Convenience wrapper for ShapeDef
    int find_overlap(
        const ShapeDef& sh,
        const std::vector<PlacedParticle>& placed,
        double x, double y, double t, double ct, double st
    ) const noexcept {
        const TrialEval ev = evaluate_trial(ShapeDefGeom{sh}, placed, x, y, t, ct, st);
        return (ev.verdict == PairVerdict::Overlap) ? ev.killer_pid : -1;
    }

    // Gather all neighbor particle indices within radius `search_r` of (x, y)
    void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y,
        double search_r,
        std::vector<int>& out_ids
    ) const {
        out_ids.clear();
        double sr2 = search_r * search_r;
        if (use_grid && search_r < half_L - 1e-6) {
            int rad_cells = std::max(1, static_cast<int>(std::ceil(search_r * inv_cell)));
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
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -rad_cells; dx_c <= rad_cells; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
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
// Task Definition, Voxel-Elimination Finisher, and Exact Post-Verifier
// ============================================================================

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 30.0;
    uint64_t seed = 0;
    double tau_prefill = 4096.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 48;
    size_t max_active_voxels = 12000000;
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
    int undecided_pairs = 0;
    uint64_t undecided_trials = 0;
    double max_pair_pd = 0.0;
    std::vector<std::pair<double, double>> tau_curve;
    std::vector<PlacedParticle> poses;
};

// Generic conservative check: returns true ONLY when a single neighbor in `nbs` certifies
// that EVERY pose in [xc +- hx] x [yc +- hy] x [tc +- ht] strictly overlaps that neighbor.
// Uncertain / Undecided checks MUST return false so voxels are NEVER falsely deleted.
template <class Geom>
inline bool check_voxel_killed_by_list_geom(
    const Geom& geom,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_vox, double s_vox,
    double hx, double hy, double ht,
    double delta_safe,
    int& hint_killer,
    VoxelKillInfo* out_kill = nullptr
) {
    if (grid.use_grid) {
        if (hint_killer >= 0 && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid == hint_killer) continue;
            const auto& p = placed[pid];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    } else {
        // Small-box multi-image conservative elimination
        for (int pid : nbs) {
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    double dx = (p.x - xc) + sx * grid.L;
                    double dy = (p.y - yc) + sy * grid.L;
                    if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                        hint_killer = pid;
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

inline bool check_voxel_killed_by_list(
    const ShapeDef& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_vox, double s_vox,
    double delta_safe,
    int& hint_killer
) noexcept {
    return check_voxel_killed_by_list_geom(
        ShapeDefGeom{sh}, grid, placed, nbs, xc, yc, tc, c_vox, s_vox, 0.0, 0.0, 0.0, delta_safe, hint_killer, nullptr);
}

// ============================================================================
// Single Reusable Pure-RSA Monte Carlo + 3D Voxel-Elimination Engine
// ============================================================================
template <class Geom, class Observer = NoopObserver>
inline SimResult run_rsa_engine(const Geom& geom, const SimTask& task, Observer&& obs = NoopObserver{}) {
    constexpr bool kObserve = !std::is_same_v<std::decay_t<Observer>, NoopObserver>;
    auto t_start = std::chrono::steady_clock::now();
    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = geom.theta_period();
    const double r_max = geom.r_max();
    const double r_in = geom.r_in();
    const bool is_disk = geom.is_centered_disk();

    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);

    std::vector<PlacedParticle> placed;
    size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);

    TorusCellList grid;
    grid.init(L, r_max, est_n);

    // Prepare sorted tau milestones
    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());
    size_t next_mile = 0;

    // ------------------------------------------------------------------------
    // Stage 1: Fast Uniform RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t target_props = static_cast<uint64_t>(std::llround(task.tau_prefill * area_box));
    uint64_t props = 0;
    bool hit_undecided = false;

    for (; props < target_props; ++props) {
        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * theta_per;
        double ct = std::cos(th);
        double st = std::sin(th);

        const TrialEval ev = grid.evaluate_trial(geom, placed, x, y, th, ct, st);
        if (ev.verdict == PairVerdict::Undecided) {
            if constexpr (kObserve) obs.on_stage1_trial(props, x, y, th, ev.verdict, -1, -1);
            ++res.undecided_trials;
            hit_undecided = true;
            ++props;
            break;
        }
        int acc_pid = -1;
        if (ev.verdict == PairVerdict::Disjoint) {
            acc_pid = static_cast<int>(placed.size());
            placed.push_back({x, y, th, ct, st});
            grid.insert(acc_pid, x, y);
        }
        if constexpr (kObserve) obs.on_stage1_trial(props, x, y, th, ev.verdict, ev.killer_pid, acc_pid);

        if (next_mile < miles.size()) {
            uint64_t m_props = static_cast<uint64_t>(std::llround(miles[next_mile] * area_box));
            if (props + 1 >= m_props) {
                res.tau_curve.push_back({miles[next_mile], static_cast<double>(placed.size()) / area_box});
                ++next_mile;
            }
        }
    }
    if (!hit_undecided) {
        while (next_mile < miles.size()) {
            res.tau_curve.push_back({miles[next_mile], static_cast<double>(placed.size()) / area_box});
            ++next_mile;
        }
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = static_cast<double>(placed.size()) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact 3D Voxel-Elimination RSA Finisher (if enabled)
    // ------------------------------------------------------------------------
    if (hit_undecided) {
        res.endpoint_status = "undecided_geometry";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else if (!task.voxel_finish) {
        res.endpoint_status = "rejection_stall";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();

        // Determine initial equal-volume voxel grid covering [0, L)^2 x [0, theta_per)
        int nx = std::max(4, static_cast<int>(std::ceil(L / std::max(0.05, task.init_voxel_dx))));
        int ny = nx;
        // Scale init_voxel_nt proportionally to theta_period / (2*pi) (1 slice for exact centered disk)
        int nt = is_disk
            ? 1
            : std::max(8, static_cast<int>(std::round(task.init_voxel_nt * (theta_per / TWO_PI))));

        double dx_v = L / static_cast<double>(nx);
        double dy_v = L / static_cast<double>(ny);
        double dt_v = theta_per / static_cast<double>(nt);
        double hx = 0.5 * dx_v;
        double hy = 0.5 * dy_v;
        double ht = is_disk ? 0.0 : (0.5 * dt_v);

        double h_xy = std::hypot(hx, hy);
        double delta_sweep = h_xy + (is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * ht)));
        double delta_safe = delta_sweep + VOXEL_SAFE_EPS;

        // Precompute cos/sin for all initial theta slices
        std::vector<double> t_centers(nt), t_cos(nt), t_sin(nt);
        for (int it = 0; it < nt; ++it) {
            double tc = (it + 0.5) * dt_v;
            t_centers[it] = tc;
            t_cos[it] = std::cos(tc);
            t_sin[it] = std::sin(tc);
        }

        // Build initial active voxel list with column-level inscribed-circle pruning
        std::vector<Voxel> active;
        active.reserve(65536);
        std::vector<int> nbs;
        nbs.reserve(64);
        double search_r = 2.0 * r_max + h_xy + 1e-6;
        if constexpr (requires(const Geom& g) { g.init_voxel_search_r(h_xy, delta_safe); }) {
            search_r = geom.init_voxel_search_r(h_xy, delta_safe);
        }
        double col_in_elim = 2.0 * r_in - h_xy - VOXEL_SAFE_EPS;
        double col_in_elim2 = (col_in_elim > 0.0) ? (col_in_elim * col_in_elim) : -1.0;

        for (int iy = 0; iy < ny; ++iy) {
            double yc = (iy + 0.5) * dy_v;
            for (int ix = 0; ix < nx; ++ix) {
                double xc = (ix + 0.5) * dx_v;
                grid.gather_neighbors(placed, xc, yc, search_r, nbs);

                // Fast theta-independent column elimination via inscribed circle!
                bool col_dead = false;
                int col_killer = -1;
                double col_dxp = 0.0, col_dyp = 0.0;
                if (col_in_elim2 > 0.0 && grid.use_grid) {
                    for (int pid : nbs) {
                        double dxp = grid.min_img(placed[pid].x - xc);
                        double dyp = grid.min_img(placed[pid].y - yc);
                        if (dxp * dxp + dyp * dyp < col_in_elim2) {
                            col_dead = true;
                            col_killer = pid;
                            col_dxp = dxp;
                            col_dyp = dyp;
                            break;
                        }
                    }
                }
                if (col_dead) {
                    if constexpr (kObserve) {
                        VoxelKillInfo ki;
                        ki.cert_kind = 1; // InnerDisk across entire [0, theta_per] column
                        ki.dx_p = col_dxp;
                        ki.dy_p = col_dyp;
                        obs.on_stage2_voxel_deleted(
                            0, 0, xc, yc, 0.5 * theta_per, hx, hy, 0.5 * theta_per,
                            col_killer, static_cast<int>(placed.size()), ki);
                    }
                    continue;
                }

                int hint = nbs.empty() ? -1 : nbs[0];
                for (int it = 0; it < nt; ++it) {
                    VoxelKillInfo ki;
                    VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                    if (!check_voxel_killed_by_list_geom(
                            geom, grid, placed, nbs,
                            xc, yc, t_centers[it], t_cos[it], t_sin[it],
                            hx, hy, ht, delta_safe, hint, ki_ptr)) {
                        active.push_back({xc, yc, t_centers[it]});
                    } else if constexpr (kObserve) {
                        obs.on_stage2_voxel_deleted(
                            0, 1, xc, yc, t_centers[it], hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            hint, static_cast<int>(placed.size()), ki);
                    }
                }
            }
        }

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        std::vector<Voxel> next_active;
        bool aborted = false;

        while (!active.empty()) {
            // ----------------------------------------------------------------
            // Phase A: Uniform trial sampling over equal-volume active voxels
            // ----------------------------------------------------------------
            const int n_at_level_start = static_cast<int>(placed.size());
            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                const uint64_t active_before = active.size();
                uint64_t idx = rng.uniform_u64(active_before);
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = std::cos(th);
                double st = std::sin(th);
                const uint64_t cur_vox_prop = vox_props;
                ++vox_props;

                const TrialEval ev = grid.evaluate_trial(geom, placed, x, y, th, ct, st);
                if (ev.verdict == PairVerdict::Undecided) {
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, -1, -1);
                    }
                    ++res.undecided_trials;
                    hit_undecided = true;
                    break;
                }
                if (ev.verdict == PairVerdict::Disjoint) {
                    // ACCEPT!
                    int pid = static_cast<int>(placed.size());
                    placed.push_back({x, y, th, ct, st});
                    grid.insert(pid, x, y);
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, -1, pid);
                    }
                    streak = 0;
                    double dxp = grid.min_img(x - v.xc);
                    double dyp = grid.min_img(y - v.yc);
                    VoxelKillInfo ki;
                    VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                    if (invoke_voxel_killed(
                            geom, dxp, dyp,
                            v.tc, std::cos(v.tc), std::sin(v.tc),
                            th, ct, st, hx, hy, ht, delta_safe, ki_ptr)) {
                        if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level, 2, v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                pid, static_cast<int>(placed.size()), ki);
                        }
                        active[idx] = active.back();
                        active.pop_back();
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, ev.killer_pid, -1);
                    }
                    ++streak;
                    const int killer = ev.killer_pid;
                    // Every pid < n_at_level_start already failed to eliminate voxel `v`
                    // at the current level's (hx, hy, ht, delta_safe) when `v` entered `active`.
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        double dxp = grid.min_img(pk.x - v.xc);
                        double dyp = grid.min_img(pk.y - v.yc);
                        VoxelKillInfo ki;
                        VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                        if (invoke_voxel_killed(
                                geom, dxp, dyp,
                                v.tc, std::cos(v.tc), std::sin(v.tc),
                                pk.theta, pk.ct, pk.st, hx, hy, ht, delta_safe, ki_ptr)) {
                            if constexpr (kObserve) {
                                obs.on_stage2_voxel_deleted(
                                    level, 3, v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                    killer, static_cast<int>(placed.size()), ki);
                            }
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (hit_undecided || active.empty()) break;

            // ----------------------------------------------------------------
            // Phase B: Anisotropic Equal-Volume Subdivision & Elimination
            // ----------------------------------------------------------------
            if (level >= task.max_voxel_levels || delta_sweep < 5e-12) {
                aborted = true;
                break;
            }

            double d_xy = std::hypot(hx, hy);
            double d_th = is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * ht));
            bool split_xy = true;
            bool split_t = !is_disk;
            if (is_disk || d_xy > 1.5 * d_th) {
                split_xy = true;
                split_t = false;
            } else if (d_th > 1.5 * d_xy) {
                split_xy = false;
                split_t = true;
            }

            double nhx = split_xy ? (0.5 * hx) : hx;
            double nhy = split_xy ? (0.5 * hy) : hy;
            double nht = split_t ? (0.5 * ht) : ht;
            double new_h_xy = std::hypot(nhx, nhy);
            double new_delta = new_h_xy + (is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * nht)));
            double new_delta_safe = new_delta + VOXEL_SAFE_EPS;

            int mult = (split_xy ? 4 : 1) * (split_t ? 2 : 1);
            next_active.clear();
            if (active.size() * static_cast<size_t>(mult) > task.max_active_voxels) {
                next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));
            } else {
                next_active.reserve(active.size() * static_cast<size_t>(mult));
            }

            double parent_search_r = 2.0 * r_max + std::hypot(hx, hy) + 1e-6;
            if constexpr (requires(const Geom& g) { g.parent_voxel_search_r(std::hypot(hx, hy), nht); }) {
                parent_search_r = geom.parent_voxel_search_r(std::hypot(hx, hy), nht);
            }
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;

            for (const auto& pv : active) {
                grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);

                // Re-check parent itself ONLY against newly landed particles (pid >= n_at_level_start).
                bool have_pv_trig = false;
                double c_pv = 0.0, s_pv = 0.0;
                if (any_new_in_phase_a) {
                    bool p_dead = false;
                    int killer_par = -1;
                    VoxelKillInfo ki_par;
                    VoxelKillInfo* ki_par_ptr = kObserve ? &ki_par : nullptr;
                    if (grid.use_grid) {
                        for (int pid : nbs) {
                            if (pid < n_at_level_start) continue;
                            if (!have_pv_trig) {
                                c_pv = std::cos(pv.tc);
                                s_pv = std::sin(pv.tc);
                                have_pv_trig = true;
                            }
                            const auto& p = placed[pid];
                            double dx = grid.min_img(p.x - pv.xc);
                            double dy = grid.min_img(p.y - pv.yc);
                            if (invoke_voxel_killed(
                                    geom, dx, dy, pv.tc, c_pv, s_pv, p.theta, p.ct, p.st,
                                    hx, hy, ht, delta_safe, ki_par_ptr)) {
                                p_dead = true;
                                killer_par = pid;
                                break;
                            }
                        }
                    } else {
                        for (int pid : nbs) {
                            if (pid < n_at_level_start) continue;
                            if (!have_pv_trig) {
                                c_pv = std::cos(pv.tc);
                                s_pv = std::sin(pv.tc);
                                have_pv_trig = true;
                            }
                            const auto& p = placed[pid];
                            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim && !p_dead; ++sx) {
                                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                                    double dx = (p.x - pv.xc) + sx * grid.L;
                                    double dy = (p.y - pv.yc) + sy * grid.L;
                                    if (invoke_voxel_killed(
                                            geom, dx, dy, pv.tc, c_pv, s_pv, p.theta, p.ct, p.st,
                                            hx, hy, ht, delta_safe, ki_par_ptr)) {
                                        p_dead = true;
                                        killer_par = pid;
                                        break;
                                    }
                                }
                            }
                            if (p_dead) break;
                        }
                    }
                    if (p_dead) {
                        if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level, 4, pv.xc, pv.yc, pv.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                killer_par, static_cast<int>(placed.size()), ki_par);
                        }
                        continue;
                    }
                }
                int hint = nbs.empty() ? -1 : nbs[0];

                const int n_t_ch = split_t ? 2 : 1;
                double tc_arr[2], tcos_arr[2], tsin_arr[2];
                if (split_t) {
                    tc_arr[0] = pv.tc - nht;
                    tc_arr[1] = pv.tc + nht;
                    for (int kt = 0; kt < 2; ++kt) {
                        tcos_arr[kt] = std::cos(tc_arr[kt]);
                        tsin_arr[kt] = std::sin(tc_arr[kt]);
                    }
                } else {
                    tc_arr[0] = pv.tc;
                    if (have_pv_trig) {
                        tcos_arr[0] = c_pv;
                        tsin_arr[0] = s_pv;
                    } else {
                        tcos_arr[0] = std::cos(pv.tc);
                        tsin_arr[0] = std::sin(pv.tc);
                    }
                }

                if (split_xy) {
                    const double ox[2] = {-nhx, nhx};
                    const double oy[2] = {-nhy, nhy};
                    for (int iy = 0; iy < 2; ++iy) {
                        double cy = pv.yc + oy[iy];
                        for (int ix = 0; ix < 2; ++ix) {
                            double cx = pv.xc + ox[ix];
                            for (int kt = 0; kt < n_t_ch; ++kt) {
                                VoxelKillInfo ki_ch;
                                VoxelKillInfo* ki_ch_ptr = kObserve ? &ki_ch : nullptr;
                                if (!check_voxel_killed_by_list_geom(
                                        geom, grid, placed, nbs,
                                        cx, cy, tc_arr[kt], tcos_arr[kt], tsin_arr[kt],
                                        nhx, nhy, nht, new_delta_safe, hint, ki_ch_ptr)) {
                                    next_active.push_back({cx, cy, tc_arr[kt]});
                                    if (next_active.size() > task.max_active_voxels) {
                                        cap_hit = true;
                                        break;
                                    }
                                } else if constexpr (kObserve) {
                                    obs.on_stage2_voxel_deleted(
                                        level + 1, 5, cx, cy, tc_arr[kt], nhx, nhy,
                                        is_disk ? (0.5 * theta_per) : nht,
                                        hint, static_cast<int>(placed.size()), ki_ch);
                                }
                            }
                            if (cap_hit) break;
                        }
                        if (cap_hit) break;
                    }
                } else {
                    for (int kt = 0; kt < n_t_ch; ++kt) {
                        VoxelKillInfo ki_ch;
                        VoxelKillInfo* ki_ch_ptr = kObserve ? &ki_ch : nullptr;
                        if (!check_voxel_killed_by_list_geom(
                                geom, grid, placed, nbs,
                                pv.xc, pv.yc, tc_arr[kt], tcos_arr[kt], tsin_arr[kt],
                                nhx, nhy, nht, new_delta_safe, hint, ki_ch_ptr)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[kt]});
                            if (next_active.size() > task.max_active_voxels) {
                                cap_hit = true;
                                break;
                            }
                        } else if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level + 1, 5, pv.xc, pv.yc, tc_arr[kt], nhx, nhy,
                                is_disk ? (0.5 * theta_per) : nht,
                                hint, static_cast<int>(placed.size()), ki_ch);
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
            hx = nhx;
            hy = nhy;
            ht = nht;
            delta_sweep = new_delta;
            delta_safe = new_delta_safe;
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
        double vox_vol = (2.0 * hx) * (2.0 * hy) * (is_disk ? theta_per : (2.0 * ht));
        double tot_vol = area_box * theta_per;
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / tot_vol);
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        if (hit_undecided) {
            res.endpoint_status = "undecided_geometry";
        } else {
            res.endpoint_status = (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Exact O(N^2) Periodic Zero-Overlap Verification (same geometry!)
    // ------------------------------------------------------------------------
    if (task.verify_overlap) {
        int ov = 0;
        int und = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = (2.0 * r_max) * (2.0 * r_max);
        const int plim = grid.use_grid ? 0 : grid.periodic_lim;

        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    double dx = grid.min_img(b.x - a.x);
                    double dy = grid.min_img(b.y - a.y);
                    if (dx * dx + dy * dy >= rmax2_sq) continue;
                    const PairAuditResult ar = geom.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
                    if (ar.verdict == PairVerdict::Overlap) ++ov;
                    else if (ar.verdict == PairVerdict::Undecided) ++und;
                    if (ar.metric > max_pd) max_pd = ar.metric;
                }
            }
        } else {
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
                            const PairAuditResult ar = geom.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
                            if (ar.verdict == PairVerdict::Overlap) ++ov;
                            else if (ar.verdict == PairVerdict::Undecided) ++und;
                            if (ar.metric > max_pd) max_pd = ar.metric;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.undecided_pairs = und;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
        if (und > 0 && res.endpoint_status == "voxel_eliminated_fp64") {
            res.endpoint_status = "undecided_geometry";
        }
    }

    if (task.dump_poses) {
        res.poses = std::move(placed);
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

inline SimResult run_single_task(const ShapeDef& sh, const SimTask& task) {
    return run_rsa_engine(ShapeDefGeom{sh}, task);
}

// ============================================================================
// Shape Inspection & Pairwise Collision Test CLI Subcommands
// ============================================================================

inline JsonValue sample_shape_boundary_json(const ShapeDef& sh, int n_pts) {
    std::vector<JsonValue> pts;
    if (sh.kind == BodyKind::Ellipse) {
        for (int k = 0; k < n_pts; ++k) {
            double phi = TWO_PI * k / n_pts;
            pts.push_back(JsonValue::make_array({
                JsonValue::make_double(sh.ell_a * std::cos(phi)),
                JsonValue::make_double(sh.ell_b * std::sin(phi)),
            }));
        }
        return JsonValue::make_array(std::move(pts));
    }
    // Sample uniformly in normal angle + exact arc endpoints
    for (int i = 0; i < sh.M; ++i) {
        const auto& a = sh.arcs[i];
        int n_arc = std::max(2, static_cast<int>(std::round(n_pts * (a.a1 - a.a0) / TWO_PI)));
        for (int k = 0; k < n_arc; ++k) {
            double phi = a.a0 + (a.a1 - a.a0) * k / n_arc;
            double x = a.cx + a.R * std::cos(phi);
            double y = a.cy + a.R * std::sin(phi);
            pts.push_back(JsonValue::make_array({JsonValue::make_double(x), JsonValue::make_double(y)}));
        }
        // Include exact arc end point before any straight bitangent segment
        double ex = a.cx + a.R * a.u1x;
        double ey = a.cy + a.R * a.u1y;
        pts.push_back(JsonValue::make_array({JsonValue::make_double(ex), JsonValue::make_double(ey)}));
    }
    return JsonValue::make_array(std::move(pts));
}

inline int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    int n_pts = cfg.find("n_boundary_pts") ? static_cast<int>(cfg.at("n_boundary_pts").as_int64()) : 360;
    std::vector<JsonValue> results;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
        std::map<std::string, JsonValue> obj;
        obj["id"] = JsonValue::make_string(sh.id);
        obj["area"] = JsonValue::make_double(sh.area);
        obj["perimeter"] = JsonValue::make_double(sh.perimeter);
        obj["vex_exact"] = JsonValue::make_double(sh.vex_exact);
        obj["r_max"] = JsonValue::make_double(sh.r_max);
        obj["r_in"] = JsonValue::make_double(sh.r_in);
        obj["theta_period"] = JsonValue::make_double(sh.theta_period);
        obj["n_arcs"] = JsonValue::make_int(sh.M);
        obj["boundary"] = sample_shape_boundary_json(sh, n_pts);
        results.push_back(JsonValue::make_object(std::move(obj)));
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, ShapeDef> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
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
        double c1 = std::cos(t1), s1 = std::sin(t1);
        double c2 = std::cos(t2), s2 = std::sin(t2);
        bool ov = shapes_overlap(sh, dx, dy, t1, c1, s1, t2, c2, s2);
        double pd = (sh.kind == BodyKind::Ellipse)
            ? (1.0 - ellipse_pw_contact(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2))
            : arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, -1e9);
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

inline std::vector<SimTask> parse_tasks_json(const JsonValue& cfg) {
    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 4096.0;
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
    return tasks;
}

inline JsonValue write_batch_report_json(
    const std::string& out_path,
    int workers,
    double batch_wall,
    std::vector<JsonValue> shape_meta,
    const std::vector<SimResult>& results
) {
    uint64_t tot_pre_props = 0, tot_vox_props = 0, tot_und_trials = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0, n_und_geom = 0;
    int total_ov = 0, total_und_pairs = 0;

    std::vector<JsonValue> runs_json;
    runs_json.reserve(results.size());
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_und_trials += r.undecided_trials;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete") ++n_vox_inc;
        else if (r.endpoint_status == "undecided_geometry") ++n_und_geom;
        else ++n_stall;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;
        if (r.undecided_pairs > 0) total_und_pairs += r.undecided_pairs;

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
        obj["undecided_pairs"] = JsonValue::make_int(r.undecided_pairs);
        obj["undecided_trials"] = JsonValue::make_int(static_cast<long long>(r.undecided_trials));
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
                    JsonValue::make_double(p.x),
                    JsonValue::make_double(p.y),
                    JsonValue::make_double(p.theta),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("spheropolygon_rsa_exact_voxel");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(static_cast<long long>(results.size()));
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre_props));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox_props));
    root["total_accepted"] = JsonValue::make_int(tot_accepted);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    root["n_undecided_geometry"] = JsonValue::make_int(n_und_geom);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["total_undecided_pairs"] = JsonValue::make_int(total_und_pairs);
    root["total_undecided_trials"] = JsonValue::make_int(static_cast<long long>(tot_und_trials));
    root["shapes_meta"] = JsonValue::make_array(std::move(shape_meta));
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    JsonValue doc = JsonValue::make_object(std::move(root));
    write_json_file(out_path, doc);

    std::cout << "tasks=" << results.size()
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " vox_zero=" << n_vox_zero
              << " vox_inc=" << n_vox_inc
              << " und_geom=" << n_und_geom
              << " stall=" << n_stall
              << " ov=" << total_ov
              << " gross=" << (static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall / 1e6) << "M/s"
              << " acc=" << (static_cast<double>(tot_accepted) / batch_wall) << "/s\n";
    return doc;
}

inline int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, ShapeDef> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
        std::map<std::string, JsonValue> m;
        m["id"] = JsonValue::make_string(sh.id);
        m["area"] = JsonValue::make_double(sh.area);
        m["perimeter"] = JsonValue::make_double(sh.perimeter);
        m["vex_exact"] = JsonValue::make_double(sh.vex_exact);
        m["r_max"] = JsonValue::make_double(sh.r_max);
        m["r_in"] = JsonValue::make_double(sh.r_in);
        m["theta_period"] = JsonValue::make_double(sh.theta_period);
        m["n_arcs"] = JsonValue::make_int(sh.M);
        shape_meta.push_back(JsonValue::make_object(std::move(m)));
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<SimTask> tasks = parse_tasks_json(cfg);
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

    (void)write_batch_report_json(out_path, workers, batch_wall, std::move(shape_meta), results);
    return 0;
}

} // namespace sphero_rsa
