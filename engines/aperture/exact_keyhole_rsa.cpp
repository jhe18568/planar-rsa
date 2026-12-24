// Zero-Discretization C++20/OpenMP 3D Voxel-Elimination Continuous-Time 2D RSA Engine
// for the Keyhole Critical Law Universality Program:
//   1. `continuous_c_arc`: Exact circular-arc swept body Gamma_{rho,alpha} (+) B(0, r)
//      (zero polygonal discretization; exact O(1) trig-free arc-arc Euclidean distance,
//      exact coaxial-lens analytical keyhole pruner, multi-owner Farkas ball cover).
//   2. `square_c_frame`: Exact 5-rectangle flat-throat square C-frame C_w (H=3, t=1,
//      0 < w <= 4; exact 4-axis OBB SAT penetration depth, exact w <= 1 Trapezoid Slice
//      Lemma throat pruner, multi-owner affine OBB cover & 4-corner convexity cover).
//
// Both geometries are normalized strictly to unit area |S| = 1.
// Hard invariants:
//   - Hard OpenMP worker cap <= 6.
//   - Independent per-task SplitMix64 + xoshiro256** PRNG streams (CRN-exact across q / w).
//   - 100% conservative 3D voxel elimination (never eliminates a valid non-overlapping pose).
//   - Exact continuous-time Poisson clock (unit intensity dx dy dtheta/(2pi) dtau).
//   - Exhaustive post-run exact periodic pairwise overlap audit (overlap_pairs == 0).
//   - Strict endpoint labeling: "voxel_eliminated_fp64" iff voxel_finish && surviving_voxels == 0.

#include <algorithm>
#include <array>
#include <bit>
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

namespace keyhole_rsa {

static constexpr int MAX_WORKERS_HARD_CAP = 6;
static constexpr double PI = std::numbers::pi_v<double>;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr double HALF_PI = 0.5 * PI;
static constexpr double FP_GUARD = 128.0 * std::numeric_limits<double>::epsilon();

inline double roundoff(double scale) noexcept {
    return FP_GUARD * scale + 64.0 * std::numeric_limits<double>::denorm_min();
}

inline int clamp_workers(int requested) noexcept {
    if (requested <= 0) return MAX_WORKERS_HARD_CAP;
    return std::min(MAX_WORKERS_HARD_CAP, std::max(1, requested));
}

// Conservative upper bound on 2 * sin(ht / 2) for ht >= 0
inline double chord_upper(double ht) noexcept {
    const double x = 0.5 * ht;
    if (x >= HALF_PI) return 2.0;
    const double x2 = x * x;
    // Truncated Taylor series ending at +x^9/9! is a strict upper bound on sin(x) on [0, pi/2]
    double c = 2.0 * x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 / 362880.0))));
    c += roundoff(c);
    return std::min(2.0, c);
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
            (void)ec;
            out.append(buf, ptr);
            break;
        }
        case JsonValue::Kind::Double: {
            if (!std::isfinite(v.double_val)) {
                out += "null";
            } else {
                char buf[64];
                auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.double_val, std::chars_format::general, 17);
                (void)ec;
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
// Deterministic Per-Task SplitMix64 + xoshiro256** PRNG (Bitwise 1T == 6T)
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
// 2D Geometry Primitives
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
inline Vec2 rot_inv(Vec2 a, double ct, double st) noexcept { return {a.x * ct + a.y * st, -a.x * st + a.y * ct}; }

// ============================================================================
// Shape Specification: `continuous_c_arc` & `square_c_frame`
// ============================================================================

enum class ShapeKind : uint8_t {
    ContinuousCArc = 0,
    SquareCFrame = 1,
};

struct LocalRect {
    Vec2 c{};       // local center (scaled)
    double hx = 0;  // local half-width along x (scaled)
    double hy = 0;  // local half-height along y (scaled)
    double br = 0;  // bounding radius around c
    double r_core = 0; // max ||v|| over 4 corners
    Vec2 trim0{};   // trimmed centerline endpoint 0 (inward by 0.5*scale)
    Vec2 trim1{};   // trimmed centerline endpoint 1 (inward by 0.5*scale)
};

struct KeyholeShape {
    std::string id;
    ShapeKind kind = ShapeKind::ContinuousCArc;

    // Common normalized parameters (area == 1.0)
    double area_unscaled = 0.0;
    double scale = 1.0;
    double area = 1.0;
    double r_max = 0.0;
    double r_max_safe = 0.0;    // outward-guarded circumradius (strictly >= exact)
    double r_pair_safe = 0.0;   // outward-guarded 2*r_max_safe for fast-reject
    double r_pair_safe2 = 0.0;  // r_pair_safe^2 (use strict > for fast-reject!)
    double r_core_max = 0.0;
    double geom_guard = 0.0;
    double theta_period = TWO_PI;
    bool is_isotropic = false;

    // Continuous C-Arc fields (binary64 + 80-bit long double for exact borderline/near-concentric fallback)
    double rho = 3.5;
    double q = 1.0;
    bool closed = false;
    double alpha = 0.0;
    double cos_alpha = 1.0;
    double sin_alpha = 0.0;
    double r_phys = 0.0;      // = scale
    double R_phys = 0.0;      // = rho * scale
    double two_r = 0.0;
    double four_r2 = 0.0;
    double xm = 0.0;          // R_phys * cos(alpha)
    double e1y = 0.0;         // R_phys * sin(alpha) = (1+q)*r_phys
    long double r_phys_ld = 0.0L;
    long double R_phys_ld = 0.0L;
    long double two_r_ld = 0.0L;
    long double cos_alpha_ld = 1.0L;
    long double xm_ld = 0.0L;
    long double e1y_ld = 0.0L;
    double lens_r_plus = 0.0; // R_phys + 2*r_phys
    double lens_r_minus = 0.0;// R_phys - 2*r_phys
    double lens_rad = 0.0;    // exact radius of coaxial keyhole disk (0 for q <= 1)
    double lens_ox = 0.0;     // = xm
    double lens_oy = 0.0;     // = R_phys * (1 + q) / 2.0 (magnitude of y-coord of O*)
    bool lens_subcritical = false;

    // Square C-Frame fields
    double w = 1.0;
    std::array<LocalRect, 5> rects{};
    double throat_x = 0.0;    // 2.5 * scale
    double throat_half_t = 0.0; // 0.5 * scale
    double throat_half_h = 0.0; // 3.0 * scale

    void finalize() {
        constexpr long double PI_LD = std::numbers::pi_v<long double>;
        if (kind == ShapeKind::ContinuousCArc) {
            if (!(rho > 2.0)) throw std::runtime_error("continuous_c_arc requires rho > 2.0");
            const long double rho_ld = static_cast<long double>(rho);
            if (closed) {
                is_isotropic = true;
                q = 0.0;
                alpha = 0.0;
                cos_alpha = 1.0;
                sin_alpha = 0.0;
                const long double area1_ld = 4.0L * PI_LD * rho_ld;
                const long double scale_ld = 1.0L / std::sqrt(area1_ld);
                area_unscaled = static_cast<double>(area1_ld);
                scale = static_cast<double>(scale_ld);
                r_phys_ld = scale_ld;
                R_phys_ld = rho_ld * scale_ld;
                two_r_ld = 2.0L * scale_ld;
                cos_alpha_ld = 1.0L;
                xm_ld = R_phys_ld;
                e1y_ld = 0.0L;
                r_phys = scale;
                R_phys = static_cast<double>(R_phys_ld);
                two_r = static_cast<double>(two_r_ld);
                four_r2 = two_r * two_r;
                xm = R_phys;
                e1y = 0.0;
                r_max = static_cast<double>((rho_ld + 1.0L) * scale_ld);
                r_core_max = 0.0;
                lens_r_plus = static_cast<double>((rho_ld + 2.0L) * scale_ld);
                lens_r_minus = static_cast<double>((rho_ld - 2.0L) * scale_ld);
                lens_subcritical = true;
                lens_rad = 0.0;
            } else {
                const long double q_ld = static_cast<long double>(q);
                const long double one_plus_q_ld = 1.0L + q_ld;
                if (!(q >= 0.0 && one_plus_q_ld < rho_ld))
                    throw std::runtime_error("continuous_c_arc requires 0 <= q < rho - 1");
                is_isotropic = false;
                const long double sin_a_ld = one_plus_q_ld / rho_ld;
                const long double alpha_ld = std::asin(sin_a_ld);
                const long double cos_a_ld = std::cos(alpha_ld);
                const long double area1_ld = 4.0L * rho_ld * (PI_LD - alpha_ld) + PI_LD;
                const long double scale_ld = 1.0L / std::sqrt(area1_ld);
                const long double r_ld = scale_ld;
                const long double R_ld = rho_ld * scale_ld;

                r_phys_ld = r_ld;
                R_phys_ld = R_ld;
                two_r_ld = 2.0L * r_ld;
                cos_alpha_ld = cos_a_ld;
                xm_ld = R_ld * cos_a_ld;
                e1y_ld = one_plus_q_ld * r_ld;

                sin_alpha = static_cast<double>(sin_a_ld);
                alpha = static_cast<double>(alpha_ld);
                cos_alpha = static_cast<double>(cos_a_ld);
                area_unscaled = static_cast<double>(area1_ld);
                scale = static_cast<double>(scale_ld);
                r_phys = static_cast<double>(r_ld);
                R_phys = static_cast<double>(R_ld);
                two_r = static_cast<double>(two_r_ld);
                four_r2 = two_r * two_r;
                xm = static_cast<double>(xm_ld);
                e1y = static_cast<double>(e1y_ld);
                r_max = static_cast<double>((rho_ld + 1.0L) * r_ld);
                r_core_max = R_phys;
                lens_r_plus = static_cast<double>((rho_ld + 2.0L) * r_ld);
                lens_r_minus = static_cast<double>((rho_ld - 2.0L) * r_ld);
                lens_ox = xm;
                lens_oy = static_cast<double>(0.5L * R_ld * one_plus_q_ld);
                lens_subcritical = (q <= 1.0);
                if (q > 1.0) {
                    // Cancellation-free exact algebraic form:
                    //   R_lens = (r / 2) * sqrt((rho - 2) * (rho + 2) * (q - 1) * (q + 3))
                    // Avoids binary64 rounding of (1 + q) -> 2.0 at q = 1 + 2^-52, plus
                    // outward FP safety cushion so R_lens NEVER underestimates!
                    const long double eps_ld = q_ld - 1.0L;
                    const long double disc_ld = 0.25L * (rho_ld - 2.0L) * (rho_ld + 2.0L) * eps_ld * (4.0L + eps_ld);
                    lens_rad = static_cast<double>(r_ld * std::sqrt(std::max(0.0L, disc_ld))) + roundoff(16.0 * r_max);
                } else {
                    lens_rad = 0.0;
                }
            }
            area = 1.0;
            geom_guard = roundoff(64.0 * r_max);
            r_max_safe = r_max + geom_guard;
            r_pair_safe = 2.0 * r_max_safe + geom_guard;
            r_pair_safe2 = r_pair_safe * r_pair_safe;
        } else {
            if (!(w > 0.0 && w <= 4.0)) throw std::runtime_error("square_c_frame requires 0 < w <= 4");
            is_isotropic = false;
            const long double w_ld = static_cast<long double>(w);
            const long double area1_ld = 20.0L - w_ld;
            const long double s_ld = 1.0L / std::sqrt(area1_ld);
            area_unscaled = static_cast<double>(area1_ld);
            scale = static_cast<double>(s_ld);
            area = 1.0;
            const double s = scale;
            const long double hw_ld = 0.5L * w_ld;
            const double lip_cy_s = static_cast<double>(0.5L * (3.0L + hw_ld) * s_ld);
            const double lip_hy_s = static_cast<double>(0.5L * (3.0L - hw_ld) * s_ld);
            const double trim_lip_s = static_cast<double>((hw_ld + 0.5L) * s_ld);

            // R0: [-3,-2] x [-3,3]
            rects[0] = {{-2.5 * s, 0.0}, 0.5 * s, 3.0 * s, 0.0, 0.0, {-2.5 * s, -2.5 * s}, {-2.5 * s, 2.5 * s}};
            // R1: [-3,3] x [2,3]
            rects[1] = {{0.0, 2.5 * s}, 3.0 * s, 0.5 * s, 0.0, 0.0, {-2.5 * s, 2.5 * s}, {2.5 * s, 2.5 * s}};
            // R2: [-3,3] x [-3,-2]
            rects[2] = {{0.0, -2.5 * s}, 3.0 * s, 0.5 * s, 0.0, 0.0, {-2.5 * s, -2.5 * s}, {2.5 * s, -2.5 * s}};
            // R3: [2,3] x [w/2, 3]
            rects[3] = {{2.5 * s, lip_cy_s}, 0.5 * s, lip_hy_s, 0.0, 0.0, {2.5 * s, trim_lip_s}, {2.5 * s, 2.5 * s}};
            // R4: [2,3] x [-3, -w/2]
            rects[4] = {{2.5 * s, -lip_cy_s}, 0.5 * s, lip_hy_s, 0.0, 0.0, {2.5 * s, -2.5 * s}, {2.5 * s, -trim_lip_s}};

            r_max = 0.0;
            r_core_max = 0.0;
            for (auto& r : rects) {
                r.br = std::hypot(r.hx, r.hy);
                r.r_core = std::hypot(std::abs(r.c.x) + r.hx, std::abs(r.c.y) + r.hy);
                r_max = std::max(r_max, r.r_core);
                r_core_max = std::max(r_core_max, r.r_core);
            }
            throat_x = 2.5 * s;
            throat_half_t = 0.5 * s;
            throat_half_h = 3.0 * s;
            geom_guard = roundoff(64.0 * r_max);
            r_max_safe = r_max + geom_guard;
            r_pair_safe = 2.0 * r_max_safe + geom_guard;
            r_pair_safe2 = r_pair_safe * r_pair_safe;
        }
    }
};

static KeyholeShape parse_shape(const JsonValue& sj) {
    KeyholeShape sh;
    sh.id = sj.at("id").as_string();
    const std::string kind_str = sj.at("kind").as_string();
    if (kind_str == "continuous_c_arc") {
        sh.kind = ShapeKind::ContinuousCArc;
        sh.rho = sj.at("rho").as_double();
        sh.closed = sj.find("closed") ? sj.at("closed").as_bool() : false;
        sh.q = sj.find("q") ? sj.at("q").as_double() : 0.0;
    } else if (kind_str == "square_c_frame") {
        sh.kind = ShapeKind::SquareCFrame;
        sh.w = sj.at("w").as_double();
    } else {
        throw std::runtime_error("unsupported shape kind: " + kind_str);
    }
    sh.finalize();
    return sh;
}

// ============================================================================
// Compact Stack-Allocated Rotated Pose & Placed Particle (Zero Heap Allocs!)
// ============================================================================

struct RotatedPose {
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
    // Continuous C-Arc rotated relative geometry:
    Vec2 e0{}; // R*(cos(th+alpha), sin(th+alpha)) = rot((xm, +e1y), ct, st)
    Vec2 e1{}; // R*(cos(th-alpha), sin(th-alpha)) = rot((xm, -e1y), ct, st)
    // Square C-Frame rotated relative centers (axes are simply u0=(ct,st), u1=(-st,ct)):
    std::array<Vec2, 5> rc{};
};

inline void build_rotated_pose(const KeyholeShape& sh, double theta, RotatedPose& out) noexcept {
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    out.theta = theta;
    out.ct = ct;
    out.st = st;
    if (sh.kind == ShapeKind::ContinuousCArc) {
        out.e0 = {sh.xm * ct - sh.e1y * st, sh.xm * st + sh.e1y * ct};
        out.e1 = {sh.xm * ct + sh.e1y * st, sh.xm * st - sh.e1y * ct};
    } else {
        for (int i = 0; i < 5; ++i) {
            out.rc[i] = rot(sh.rects[i].c, ct, st);
        }
    }
}

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    RotatedPose pose{};
};

// ============================================================================
// Exact O(1) Trig-Free Circular-Arc Euclidean Distance & Collision Kernel
// (with 80-bit long double cancellation-free fallback for borderline & small-d)
// ============================================================================

struct Vec2L {
    long double x = 0.0L;
    long double y = 0.0L;
};

inline long double dot_ld(Vec2L a, Vec2L b) noexcept { return a.x * b.x + a.y * b.y; }
inline long double norm2_ld(Vec2L a) noexcept { return a.x * a.x + a.y * a.y; }

// Cancellation-free 80-bit endpoint-to-arc squared distance:
// a_pt lies on source circle (||a_pt|| == R), s_vec is target_center - source_center,
// so point relative to target center is w = a_pt - s_vec, and
// ||w|| - R = (||s_vec||^2 - 2*(a_pt . s_vec)) / (||w|| + R) (ZERO R^2 - R^2 cancellation!).
inline long double point_to_arc_dist2_ld(
    Vec2L a_pt, Vec2L s_vec, Vec2L m_other, Vec2L e0_other, Vec2L e1_other,
    long double R, long double ca, Vec2L* out_closest = nullptr
) noexcept {
    const Vec2L d0v{(a_pt.x - e0_other.x) - s_vec.x, (a_pt.y - e0_other.y) - s_vec.y};
    const Vec2L d1v{(a_pt.x - e1_other.x) - s_vec.x, (a_pt.y - e1_other.y) - s_vec.y};
    long double best = norm2_ld(d0v);
    Vec2L best_pt = e0_other;
    const long double d1 = norm2_ld(d1v);
    if (d1 < best) {
        best = d1;
        best_pt = e1_other;
    }
    const Vec2L w{a_pt.x - s_vec.x, a_pt.y - s_vec.y};
    const long double rw = std::hypot(w.x, w.y);
    if (rw > 0.0L) {
        if (dot_ld(w, m_other) <= rw * ca) {
            const long double num = norm2_ld(s_vec) - 2.0L * dot_ld(a_pt, s_vec);
            const long double diff = num / (rw + R);
            const long double dr2 = diff * diff;
            if (dr2 < best) {
                best = dr2;
                best_pt = {(R / rw) * w.x, (R / rw) * w.y};
            }
        }
    }
    if (out_closest) *out_closest = best_pt;
    return best;
}

// 80-bit long double exact arc-arc distance (handles borderline grazing & arbitrarily small d > 0 stably)
inline long double exact_arc_arc_dist_ld(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2L sh_l,
    long double* out_pd_ld = nullptr,
    Vec2* out_pa = nullptr,
    Vec2* out_pb = nullptr
) noexcept {
    const long double R = sh.R_phys_ld;
    const long double sx = sh_l.x;
    const long double sy = sh_l.y;
    const bool is_zero = (sx == 0.0L && sy == 0.0L);
    const long double d = is_zero ? 0.0L : std::hypot(sx, sy);
    const long double d2 = d * d;

    if (sh.closed) {
        if (d <= 2.0L * R) {
            if (out_pa && out_pb) {
                if (!is_zero) {
                    const long double ux = sx / d, uy = sy / d;
                    const long double h = 0.5L * std::sqrt(std::max(0.0L, (2.0L * R - d) * (2.0L * R + d)));
                    const Vec2 p{static_cast<double>(0.5L * sx - h * uy), static_cast<double>(0.5L * sy + h * ux)};
                    *out_pa = p;
                    *out_pb = p;
                } else {
                    *out_pa = {sh.R_phys, 0.0};
                    *out_pb = {sh.R_phys, 0.0};
                }
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
        const long double dist = d - 2.0L * R;
        if (out_pa && out_pb) {
            const long double ux = sx / d, uy = sy / d;
            *out_pa = {static_cast<double>(R * ux), static_cast<double>(R * uy)};
            *out_pb = {static_cast<double>(sx - R * ux), static_cast<double>(sy - R * uy)};
        }
        if (out_pd_ld) *out_pd_ld = sh.two_r_ld - dist;
        return dist;
    }

    const long double t1 = static_cast<long double>(a.theta);
    const long double t2 = static_cast<long double>(b.theta);
    const long double ct1 = std::cos(t1), st1 = std::sin(t1);
    const long double ct2 = std::cos(t2), st2 = std::sin(t2);
    const Vec2L m1{ct1, st1};
    const Vec2L m2{ct2, st2};
    const long double ca = sh.cos_alpha_ld;
    const long double xm = sh.xm_ld;
    const long double e1y = sh.e1y_ld;
    const Vec2L a_e0{xm * ct1 - e1y * st1, xm * st1 + e1y * ct1};
    const Vec2L a_e1{xm * ct1 + e1y * st1, xm * st1 - e1y * ct1};
    const Vec2L b_e0{xm * ct2 - e1y * st2, xm * st2 + e1y * ct2};
    const Vec2L b_e1{xm * ct2 + e1y * st2, xm * st2 - e1y * ct2};

    // 1. Circle-circle intersections: concentric branch ONLY when literally sx == 0 && sy == 0!
    if (is_zero) {
        if (dot_ld(a_e0, m2) <= xm) {
            if (out_pa && out_pb) {
                *out_pa = {static_cast<double>(a_e0.x), static_cast<double>(a_e0.y)};
                *out_pb = *out_pa;
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
        if (dot_ld(b_e0, m1) <= xm) {
            if (out_pa && out_pb) {
                *out_pa = {static_cast<double>(b_e0.x), static_cast<double>(b_e0.y)};
                *out_pb = *out_pa;
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
    } else if (d <= 2.0L * R) {
        const long double ux = sx / d, uy = sy / d;
        const long double h = 0.5L * std::sqrt(std::max(0.0L, (2.0L * R - d) * (2.0L * R + d)));
        const long double px_perp = -h * uy, py_perp = h * ux;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const long double s = static_cast<long double>(sgn);
            const Vec2L p{0.5L * sx + s * px_perp, 0.5L * sy + s * py_perp};
            const Vec2L q{-0.5L * sx + s * px_perp, -0.5L * sy + s * py_perp};
            if (dot_ld(p, m1) <= xm && dot_ld(q, m2) <= xm) {
                if (out_pa && out_pb) {
                    const Vec2 pt{static_cast<double>(p.x), static_cast<double>(p.y)};
                    *out_pa = pt;
                    *out_pb = pt;
                }
                if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
                return 0.0L;
            }
        }
    }

    // 2. Four endpoint-to-arc distances (zero R^2 - R^2 cancellation!)
    long double best = std::numeric_limits<long double>::infinity();
    Vec2L best_pa = a_e0;
    Vec2L best_pb{sx + b_e0.x, sy + b_e0.y};
    auto try_ep = [&](Vec2L pa_c, Vec2L pb_c, long double cand) noexcept {
        if (cand < best) { best = cand; best_pa = pa_c; best_pb = pb_c; }
    };

    Vec2L tmp{};
    const Vec2L neg_sh{-sx, -sy};
    long double dd = point_to_arc_dist2_ld(a_e0, sh_l, m2, b_e0, b_e1, R, ca, &tmp);
    try_ep(a_e0, {sx + tmp.x, sy + tmp.y}, dd);

    dd = point_to_arc_dist2_ld(a_e1, sh_l, m2, b_e0, b_e1, R, ca, &tmp);
    try_ep(a_e1, {sx + tmp.x, sy + tmp.y}, dd);

    dd = point_to_arc_dist2_ld(b_e0, neg_sh, m1, a_e0, a_e1, R, ca, &tmp);
    try_ep(tmp, {sx + b_e0.x, sy + b_e0.y}, dd);

    dd = point_to_arc_dist2_ld(b_e1, neg_sh, m1, a_e0, a_e1, R, ca, &tmp);
    try_ep(tmp, {sx + b_e1.x, sy + b_e1.y}, dd);

    // 3. Collinear interior-interior critical points for ANY nonzero shift
    if (!is_zero) {
        const Vec2L u{sx / d, sy / d};
        const long double u_m1 = dot_ld(u, m1);
        const long double u_m2 = dot_ld(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);

        if (a_pos && b_neg) {
            const long double diff = d - 2.0L * R;
            try_ep({R * u.x, R * u.y}, {sx - R * u.x, sy - R * u.y}, diff * diff);
        }
        if (a_pos && b_pos) {
            try_ep({R * u.x, R * u.y}, {sx + R * u.x, sy + R * u.y}, d2);
        }
        if (a_neg && b_neg) {
            try_ep({-R * u.x, -R * u.y}, {sx - R * u.x, sy - R * u.y}, d2);
        }
    }

    if (out_pa && out_pb) {
        *out_pa = {static_cast<double>(best_pa.x), static_cast<double>(best_pa.y)};
        *out_pb = {static_cast<double>(best_pb.x), static_cast<double>(best_pb.y)};
    }
    const long double dist = std::sqrt(std::max(0.0L, best));
    if (out_pd_ld) *out_pd_ld = sh.two_r_ld - dist;
    return dist;
}

// Closest squared distance from point w (relative to arc center) to arc (m, e0, e1, R, cos_alpha)
inline double point_to_arc_dist2(
    Vec2 w, Vec2 m, Vec2 e0, Vec2 e1, double R, double cos_alpha, Vec2* out_closest = nullptr
) noexcept {
    const double d0 = norm2(w - e0);
    const double d1 = norm2(w - e1);
    double best = d0;
    Vec2 best_pt = e0;
    if (d1 < best) {
        best = d1;
        best_pt = e1;
    }
    const double rw2 = norm2(w);
    if (rw2 > 0.0) {
        const double rw = std::sqrt(rw2);
        if (dot(w, m) <= rw * cos_alpha) {
            const double diff = rw - R;
            const double dr2 = diff * diff;
            if (dr2 < best) {
                best = dr2;
                best_pt = (R / rw) * w;
            }
        }
    }
    if (out_closest) *out_closest = best_pt;
    return best;
}

// Exact O(1) Euclidean distance between Arc A (center (0,0), pose a) and Arc B (center shift, pose b).
// Optionally accepts exact unsubtracted long-double shift `exact_shift_ld` so borderline/small-d
// fallbacks NEVER lose sub-ULP coordinate differences from double subtraction!
inline double exact_arc_arc_dist(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    Vec2* out_pa = nullptr,
    Vec2* out_pb = nullptr,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    const double R = sh.R_phys;
    const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
    auto get_sh_l = [&]() noexcept -> Vec2L {
        return exact_shift_ld ? *exact_shift_ld
                              : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
    };

    // Route concentric, subnormal, and near-concentric displacements (< 1e-5*R) straight to 80-bit
    // long double using std::hypot — completely immune to double d^2 underflow (e.g. dx = 1e-162)!
    if (max_abs < 1e-5 * R) {
        return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
    }

    const double d2 = norm2(shift);
    const double d = std::sqrt(d2);

    if (sh.closed) {
        if (d <= 2.0 * R) {
            if (out_pa && out_pb) {
                const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
                const Vec2 p{0.5 * shift.x - (h / d) * shift.y, 0.5 * shift.y + (h / d) * shift.x};
                *out_pa = p;
                *out_pb = p;
            }
            return 0.0;
        }
        const double dist = d - 2.0 * R;
        if (std::abs(dist - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
            return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
        }
        if (out_pa && out_pb) {
            const Vec2 u = (1.0 / d) * shift;
            *out_pa = R * u;
            *out_pb = shift - R * u;
        }
        return dist;
    }

    const Vec2 m1{a.ct, a.st};
    const Vec2 m2{b.ct, b.st};
    const double ca = sh.cos_alpha;
    const double xm = sh.xm;

    // 1. Circle-circle intersections (d >= 1e-5*R > 0 guaranteed here)
    if (d <= 2.0 * R) {
        const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
        const double k = h / d;
        const Vec2 perp{-k * shift.y, k * shift.x};
        const Vec2 mid = 0.5 * shift;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q = p - shift;
            if (dot(p, m1) <= xm && dot(q, m2) <= xm) {
                if (out_pa && out_pb) { *out_pa = p; *out_pb = p; }
                return 0.0;
            }
        }
    }

    // 2. Four endpoint-to-arc distances
    double best = std::numeric_limits<double>::infinity();
    Vec2 best_pa = a.e0;
    Vec2 best_pb = shift + b.e0;

    auto try_ep = [&](Vec2 pa_cand, Vec2 pb_cand, double cand_d2) noexcept {
        if (cand_d2 < best) {
            best = cand_d2;
            best_pa = pa_cand;
            best_pb = pb_cand;
        }
    };

    Vec2 tmp{};
    double dd = point_to_arc_dist2(a.e0 - shift, m2, b.e0, b.e1, R, ca, &tmp);
    try_ep(a.e0, shift + tmp, dd);

    dd = point_to_arc_dist2(a.e1 - shift, m2, b.e0, b.e1, R, ca, &tmp);
    try_ep(a.e1, shift + tmp, dd);

    dd = point_to_arc_dist2(shift + b.e0, m1, a.e0, a.e1, R, ca, &tmp);
    try_ep(tmp, shift + b.e0, dd);

    dd = point_to_arc_dist2(shift + b.e1, m1, a.e0, a.e1, R, ca, &tmp);
    try_ep(tmp, shift + b.e1, dd);

    // 3. Collinear interior-interior critical points along line O1-O2
    {
        const Vec2 u = (1.0 / d) * shift;
        const double u_m1 = dot(u, m1);
        const double u_m2 = dot(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);

        if (a_pos && b_neg) {
            const double diff = d - 2.0 * R;
            try_ep(R * u, shift - R * u, diff * diff);
        }
        if (a_pos && b_pos) {
            try_ep(R * u, shift + R * u, d2);
        }
        if (a_neg && b_neg) {
            try_ep(-R * u, shift - R * u, d2);
        }
    }

    const double dist = std::sqrt(std::max(0.0, best));
    if (std::abs(dist - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
        return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
    }
    if (out_pa && out_pb) {
        *out_pa = best_pa;
        *out_pb = best_pb;
    }
    return dist;
}

// Fast boolean overlap test for continuous_c_arc (outward-guarded fast-reject + 80-bit exact fallback!)
inline bool arcs_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    const double d2 = norm2(shift);
    if (d2 > sh.r_pair_safe2) return false;
    const double R = sh.R_phys;
    const double border_tol = roundoff(128.0 * sh.r_max);
    auto get_sh_l = [&]() noexcept -> Vec2L {
        return exact_shift_ld ? *exact_shift_ld
                              : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
    };

    if (sh.closed) {
        const double d_lo = std::max(0.0, 2.0 * sh.r_max - border_tol);
        if (d2 < d_lo * d_lo) return true;
        const Vec2L sh_l = get_sh_l();
        return std::hypot(sh_l.x, sh_l.y) < 2.0L * (sh.R_phys_ld + sh.r_phys_ld);
    }

    const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
    if (max_abs < 1e-5 * R) {
        return exact_arc_arc_dist_ld(sh, a, b, get_sh_l()) < sh.two_r_ld;
    }

    const double d = std::sqrt(d2);
    const Vec2 m1{a.ct, a.st};
    const Vec2 m2{b.ct, b.st};
    const double ca = sh.cos_alpha;
    const double xm = sh.xm;
    const double r_hi = sh.two_r + border_tol;
    const double r_lo = std::max(0.0, sh.two_r - border_tol);
    const double thr_hi2 = r_hi * r_hi;
    const double thr_lo2 = r_lo * r_lo;

    // 1. Circle-circle intersection (d >= 1e-5*R > 0 guaranteed here)
    if (d <= 2.0 * R) {
        const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
        const double k = h / d;
        const Vec2 perp{-k * shift.y, k * shift.x};
        const Vec2 mid = 0.5 * shift;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q = p - shift;
            if (dot(p, m1) <= xm && dot(q, m2) <= xm) return true;
        }
    }

    // 2. Endpoints (certify clear overlap immediately; defer borderline band to 80-bit long double!)
    bool borderline = false;
    auto check_d2 = [&](double val2) noexcept -> bool {
        if (val2 < thr_lo2) return true;
        if (val2 <= thr_hi2) borderline = true;
        return false;
    };
    if (check_d2(point_to_arc_dist2(a.e0 - shift, m2, b.e0, b.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(a.e1 - shift, m2, b.e0, b.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(shift + b.e0, m1, a.e0, a.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(shift + b.e1, m1, a.e0, a.e1, R, ca))) return true;

    // 3. Collinear interior-interior critical points
    {
        const Vec2 u = (1.0 / d) * shift;
        const double u_m1 = dot(u, m1);
        const double u_m2 = dot(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);
        if (a_pos && b_neg) {
            const double cd = std::abs(d - 2.0 * R);
            if (cd < r_lo) return true;
            if (cd <= r_hi) borderline = true;
        }
        if ((a_pos && b_pos) || (a_neg && b_neg)) {
            if (d < r_lo) return true;
            if (d <= r_hi) borderline = true;
        }
    }
    if (borderline) {
        return exact_arc_arc_dist_ld(sh, a, b, get_sh_l()) < sh.two_r_ld;
    }
    return false;
}

// ============================================================================
// Exact O(1) OBB SAT Penetration Depth & Collision Kernel (`square_c_frame`)
// ============================================================================

// Exact signed penetration depth of two oriented rectangles (>0 strictly overlapping,
// <=0 disjoint with -ret being a conservative lower bound on Euclidean distance).
inline double rect_rect_pd(
    Vec2 ca, double ha0, double ha1, Vec2 u0, Vec2 u1,
    Vec2 cb, double hb0, double hb1, Vec2 v0, Vec2 v1,
    double abs_c, double abs_s
) noexcept {
    const Vec2 d = cb - ca;
    const double m0 = (ha0 + hb0 * abs_c + hb1 * abs_s) - std::abs(dot(d, u0));
    const double m1 = (ha1 + hb0 * abs_s + hb1 * abs_c) - std::abs(dot(d, u1));
    const double m2 = (hb0 + ha0 * abs_c + ha1 * abs_s) - std::abs(dot(d, v0));
    const double m3 = (hb1 + ha0 * abs_s + ha1 * abs_c) - std::abs(dot(d, v1));
    return std::min(std::min(m0, m1), std::min(m2, m3));
}

inline double square_max_pd(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    double best = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const double pd = rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s);
            if (pd > best) best = pd;
        }
    }
    return best;
}

// Conservative anisotropic OBB elimination check for voxel [xc +- hx] x [yc +- hy] x [tc +- ht]:
// Along each fixed SAT unit axis n in {u0(tc), u1(tc), v0, v1}, a translation in [-hx, hx] x [-hy, hy]
// shifts the margin by at most min(hypot(hx, hy), |n.x|*hx + |n.y|*hy), and rotation by <= delta_rot.
inline bool square_aniso_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    double hx, double hy, double h_xy,
    double delta_rot
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    const double t0 = std::min(h_xy, std::abs(u0.x) * hx + std::abs(u0.y) * hy) + delta_rot;
    const double t1 = std::min(h_xy, std::abs(u1.x) * hx + std::abs(u1.y) * hy) + delta_rot;
    const double t2 = std::min(h_xy, std::abs(v0.x) * hx + std::abs(v0.y) * hy) + delta_rot;
    const double t3 = std::min(h_xy, std::abs(v1.x) * hx + std::abs(v1.y) * hy) + delta_rot;

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const Vec2 d = cb - ca;
            const double m0 = (ra.hx + rb.hx * abs_c + rb.hy * abs_s) - std::abs(dot(d, u0));
            if (m0 <= t0) continue;
            const double m1 = (ra.hy + rb.hx * abs_s + rb.hy * abs_c) - std::abs(dot(d, u1));
            if (m1 <= t1) continue;
            const double m2 = (rb.hx + ra.hx * abs_c + ra.hy * abs_s) - std::abs(dot(d, v0));
            if (m2 <= t2) continue;
            const double m3 = (rb.hy + ra.hx * abs_s + ra.hy * abs_c) - std::abs(dot(d, v1));
            if (m3 > t3) return true;
        }
    }
    return false;
}

// Conservative anisotropic OBB certified-valid check (all 25 rectangle pairs strictly separated on all of V)
inline bool square_aniso_certified_valid(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    double hx, double hy, double h_xy,
    double delta_rot
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    const double t0 = std::min(h_xy, std::abs(u0.x) * hx + std::abs(u0.y) * hy) + delta_rot;
    const double t1 = std::min(h_xy, std::abs(u1.x) * hx + std::abs(u1.y) * hy) + delta_rot;
    const double t2 = std::min(h_xy, std::abs(v0.x) * hx + std::abs(v0.y) * hy) + delta_rot;
    const double t3 = std::min(h_xy, std::abs(v1.x) * hx + std::abs(v1.y) * hy) + delta_rot;

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const Vec2 d = cb - ca;
            const double m0 = (ra.hx + rb.hx * abs_c + rb.hy * abs_s) - std::abs(dot(d, u0));
            if (m0 < -t0) continue;
            const double m1 = (ra.hy + rb.hx * abs_s + rb.hy * abs_c) - std::abs(dot(d, u1));
            if (m1 < -t1) continue;
            const double m2 = (rb.hx + ra.hx * abs_c + ra.hy * abs_s) - std::abs(dot(d, v0));
            if (m2 < -t2) continue;
            const double m3 = (rb.hy + ra.hx * abs_s + ra.hy * abs_c) - std::abs(dot(d, v1));
            if (m3 < -t3) continue;
            return false;
        }
    }
    return true;
}

inline bool squares_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift
) noexcept {
    if (norm2(shift) > sh.r_pair_safe2) return false;
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);
    const double br_guard = roundoff(16.0 * sh.r_max);

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const double br_sum = ra.br + rb.br + br_guard;
            if (norm2(cb - ca) > br_sum * br_sum) continue;
            if (rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s) > 0.0)
                return true;
        }
    }
    return false;
}

// Unified pair interface
inline bool shapes_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    if (sh.kind == ShapeKind::ContinuousCArc) {
        return arcs_strictly_overlap(sh, a, b, shift, exact_shift_ld);
    }
    return squares_strictly_overlap(sh, a, b, shift);
}

inline double shapes_max_pd(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    if (sh.kind == ShapeKind::ContinuousCArc) {
        const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
        auto get_sh_l = [&]() noexcept -> Vec2L {
            return exact_shift_ld ? *exact_shift_ld
                                  : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
        };
        if (max_abs < 1e-5 * sh.R_phys) {
            long double pd_ld = 0.0L;
            (void)exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), &pd_ld);
            return static_cast<double>(pd_ld);
        }
        const double d = exact_arc_arc_dist(sh, a, b, shift, nullptr, nullptr, exact_shift_ld);
        if (std::abs(d - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
            long double pd_ld = 0.0L;
            (void)exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), &pd_ld);
            return static_cast<double>(pd_ld);
        }
        return sh.two_r - d;
    }
    return square_max_pd(sh, a, b, shift);
}

inline bool is_exact_critical_threshold(const KeyholeShape& sh) noexcept {
    return (sh.kind == ShapeKind::ContinuousCArc && !sh.closed && sh.q == 1.0) ||
           (sh.kind == ShapeKind::SquareCFrame && sh.w == 1.0);
}

// ============================================================================
// Exact Analytical O(1) Conservative Keyhole Pruners
// ============================================================================

// 1. Continuous C-Arc Coaxial-Lens Keyhole Pruner (100% Conservative for ALL q >= 0, rho > 2):
//    Given fixed arc B (at offset `shift` from voxel center A) and moving arc A in ball
//    ||O_A - O_Ac|| <= h_xy, |theta_A - theta_Ac| <= ht:
//    If BOTH endpoints E_{B0}, E_{B1} of B project strictly onto moving Arc A for EVERY pose in V,
//    AND one endpoint stays strictly outside B(O_A, R-2r) while the other stays inside B(O_A, R+2r),
//    then any strictly non-overlapping pose MUST lie in the open keyhole disk B(O*, lens_rad)!
//    - At q <= 1.0: lens_rad == 0 => ZERO strictly disjoint poses exist in V => ELIMINATE!
//    - At q > 1.0: if ||O_Ac - O*|| - h_xy >= lens_rad + guard => ELIMINATE!
//    Tested in BOTH directions (B's endpoints vs Arc A, AND A's endpoints vs Arc B) and BOTH pockets.
inline bool check_lens_one_dir(
    const KeyholeShape& sh,
    Vec2 o_c,        // center of moving circle relative to fixed host frame
    Vec2 m_c,        // mouth unit vector of moving circle at center pose (in fixed host frame)
    double h_pos,    // max displacement of o around o_c
    double h_ang,    // max angular change of m around m_c
    double guard
) noexcept {
    // Fixed host has endpoints E_+ = (xm, +e1y) and E_- = (xm, -e1y).
    const Vec2 ep{sh.xm, sh.e1y};
    const Vec2 em{sh.xm, -sh.e1y};
    const Vec2 wp = ep - o_c;
    const Vec2 wm = em - o_c;
    const double dp2 = norm2(wp);
    const double dm2 = norm2(wm);
    if (!(dp2 > h_pos * h_pos && dm2 > h_pos * h_pos)) return false;
    const double dp = std::sqrt(dp2);
    const double dm = std::sqrt(dm2);

    // Certify u_+ and u_- lie on the moving arc for ALL poses in V
    const double ang_p = h_pos / std::sqrt(dp2 - h_pos * h_pos) + h_ang + guard / sh.R_phys;
    const double ang_m = h_pos / std::sqrt(dm2 - h_pos * h_pos) + h_ang + guard / sh.R_phys;
    const double dot_p = (wp.x * m_c.x + wp.y * m_c.y) / dp;
    const double dot_m = (wm.x * m_c.x + wm.y * m_c.y) / dm;
    if (!(dot_p + ang_p <= sh.cos_alpha && dot_m + ang_m <= sh.cos_alpha)) return false;

    // Case A (lower pocket): E_+ outside B(o, R-2r) AND E_- inside B(o, R+2r)
    if (dp - h_pos > sh.lens_r_minus + guard && dm + h_pos < sh.lens_r_plus - guard) {
        if (sh.lens_subcritical) return true;
        const double dist_star = std::hypot(o_c.x - sh.lens_ox, o_c.y + sh.lens_oy);
        if (dist_star - h_pos >= sh.lens_rad + guard) return true;
    }
    // Case B (upper pocket): E_- outside B(o, R-2r) AND E_+ inside B(o, R+2r)
    if (dm - h_pos > sh.lens_r_minus + guard && dp + h_pos < sh.lens_r_plus - guard) {
        if (sh.lens_subcritical) return true;
        const double dist_star = std::hypot(o_c.x - sh.lens_ox, o_c.y - sh.lens_oy);
        if (dist_star - h_pos >= sh.lens_rad + guard) return true;
    }
    return false;
}

inline bool arc_lens_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const RotatedPose& fixed_b,
    Vec2 shift,     // fixed_b_center - probe_center
    double h_xy,
    double ht,
    double guard
) noexcept {
    if (sh.closed) return false;
    // Direction 1: fixed_b is host; probe center relative to fixed_b is -shift.
    // Transform into fixed_b's local frame by R_{-theta_b}:
    const Vec2 o_in_b = rot_inv({-shift.x, -shift.y}, fixed_b.ct, fixed_b.st);
    const Vec2 m_in_b = rot_inv({probe.ct, probe.st}, fixed_b.ct, fixed_b.st);
    if (check_lens_one_dir(sh, o_in_b, m_in_b, h_xy + guard, ht, guard)) return true;

    // Direction 2: probe is host; fixed_b center in probe's local frame is R_{-theta_a}(shift).
    // As probe varies in V, R_{-theta_a}(shift - dO) varies around R_{-theta_c}(shift) by at most
    // h_xy + ||shift|| * chord_upper(ht) + guard!
    const double d_shift = norm(shift);
    const double h_rel = h_xy + d_shift * chord_upper(ht) + guard;
    const Vec2 b_in_a = rot_inv(shift, probe.ct, probe.st);
    const Vec2 mb_in_a = rot_inv({fixed_b.ct, fixed_b.st}, probe.ct, probe.st);
    if (check_lens_one_dir(sh, b_in_a, mb_in_a, h_rel, ht, guard)) return true;

    return false;
}

// 2. Square C-Frame Exact Trapezoid Slice Lemma Pruner (STRICTLY for w <= 1.0 ONLY!):
//    When w <= 1, if any component rectangle R_b of one body
//    has an open disk B(q, 0.5*s) strictly inside R_b intersecting {2.5*s} x (-3*s, 3*s)
//    in the partner's frame for EVERY pose in V, then ZERO strictly disjoint poses exist in V.
inline bool check_square_throat_one_dir(
    const KeyholeShape& sh,
    const RotatedPose& moving_in_host, // relative rotation of moving body in host frame
    Vec2 moving_origin_in_host,
    double delta_pt
) noexcept {
    if (delta_pt >= sh.throat_half_t) return false;
    const double x_lim = sh.throat_half_t - delta_pt;
    const double y_lim = sh.throat_half_h - delta_pt;
    if (!(x_lim > 0.0 && y_lim > 0.0)) return false;

    for (int i = 0; i < 5; ++i) {
        const Vec2 q0 = moving_origin_in_host + rot(sh.rects[i].trim0, moving_in_host.ct, moving_in_host.st);
        const Vec2 q1 = moving_origin_in_host + rot(sh.rects[i].trim1, moving_in_host.ct, moving_in_host.st);
        const double dx = q1.x - q0.x;
        double t = 0.5;
        if (dx != 0.0) {
            t = std::clamp((sh.throat_x - q0.x) / dx, 0.0, 1.0);
        }
        const Vec2 q{q0.x + t * dx, q0.y + t * (q1.y - q0.y)};
        if (std::abs(q.x - sh.throat_x) < x_lim && std::abs(q.y) < y_lim) {
            return true;
        }
    }
    return false;
}

inline bool square_throat_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const RotatedPose& fixed_b,
    Vec2 shift, // fixed_b_center - probe_center
    double h_xy,
    double ht,
    double delta_core,
    double guard
) noexcept {
    if (sh.w > 1.0) return false;
    // Direction 1: probe moves in fixed_b's local frame (origin = R_{-th_b}(-shift), rel rot = th_a - th_b)
    RotatedPose rel1;
    rel1.ct = probe.ct * fixed_b.ct + probe.st * fixed_b.st;
    rel1.st = probe.st * fixed_b.ct - probe.ct * fixed_b.st;
    const Vec2 orig1 = rot_inv({-shift.x, -shift.y}, fixed_b.ct, fixed_b.st);
    if (check_square_throat_one_dir(sh, rel1, orig1, delta_core + guard)) return true;

    // Direction 2: fixed_b in probe's moving frame; every point of fixed_b at distance <= d_shift + r_core_max
    // shifts by at most h_xy + (d_shift + r_core_max) * chord_upper(ht) + guard
    RotatedPose rel2;
    rel2.ct = rel1.ct;
    rel2.st = -rel1.st;
    const Vec2 orig2 = rot_inv(shift, probe.ct, probe.st);
    const double delta2 = h_xy + (norm(shift) + sh.r_core_max) * chord_upper(ht) + guard;
    if (check_square_throat_one_dir(sh, rel2, orig2, delta2)) return true;

    return false;
}

// Unified single-particle voxel elimination check (single-body + exact analytical keyhole pruner)
inline bool particle_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const PlacedParticle& fixed_p,
    Vec2 shift,
    double h_xy,
    double ht,
    double delta_safe,
    double guard,
    bool* out_used_analytical = nullptr
) noexcept {
    const double reach = sh.r_pair_safe + h_xy + guard;
    if (norm2(shift) > reach * reach) return false;

    if (sh.kind == ShapeKind::ContinuousCArc) {
        const double d = exact_arc_arc_dist(sh, probe, fixed_p.pose, shift);
        if (d < sh.two_r - delta_safe) {
            if (out_used_analytical) *out_used_analytical = false;
            return true;
        }
        if (arc_lens_eliminates_voxel(sh, probe, fixed_p.pose, shift, h_xy, ht, guard)) {
            if (out_used_analytical) *out_used_analytical = true;
            return true;
        }
        return false;
    } else {
        if (square_max_pd(sh, probe, fixed_p.pose, shift) > delta_safe) {
            if (out_used_analytical) *out_used_analytical = false;
            return true;
        }
        if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, probe, fixed_p.pose, shift, h_xy, ht, delta_safe, guard)) {
            if (out_used_analytical) *out_used_analytical = true;
            return true;
        }
        return false;
    }
}

// ============================================================================
// Periodic Torus Spatial Hash Grid
// ============================================================================

struct TorusCellList {
    double L = 1.0;
    double half_L = 0.5;
    int nc = 1;
    double cell_size = 1.0;
    double inv_cell = 1.0;
    bool use_grid = true;
    int periodic_lim = 0;
    std::vector<int> head;
    std::vector<int> next;

    void init(double box_L, double r_max_safe, size_t max_particles) {
        if (!(box_L > 0.0 && std::isfinite(box_L))) throw std::runtime_error("box L must be finite and > 0");
        L = box_L;
        half_L = 0.5 * L;
        double min_cell = 2.0 * r_max_safe + 1e-5;
        nc = static_cast<int>(std::floor(L / min_cell));
        if (nc >= 3) {
            use_grid = true;
            periodic_lim = 0;
            cell_size = L / static_cast<double>(nc);
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc) * nc, -1);
            next.reserve(max_particles + 128);
            next.clear();
        } else {
            use_grid = false;
            nc = 1;
            cell_size = L;
            inv_cell = 1.0 / L;
            periodic_lim = static_cast<int>(std::ceil((2.0 * r_max_safe) / L)) + 1;
            head.clear();
            next.clear();
        }
    }

    inline double min_img(double b, double a) const noexcept {
        double d = b - a;
        if (d > half_L) d = (b - L) - a;
        else if (d < -half_L) d = b - (a - L);
        return d;
    }

    inline long double min_img_ld(double b, double a) const noexcept {
        const long double b_ld = static_cast<long double>(b);
        const long double a_ld = static_cast<long double>(a);
        const long double L_ld = static_cast<long double>(L);
        const long double half_L_ld = 0.5L * L_ld;
        long double d = b_ld - a_ld;
        if (d > half_L_ld) d = (b_ld - L_ld) - a_ld;
        else if (d < -half_L_ld) d = b_ld - (a_ld - L_ld);
        return d;
    }

    inline double image_delta(double b, double a, int s) const noexcept {
        return (b + static_cast<double>(s) * L) - a;
    }

    inline long double image_delta_ld(double b, double a, int s) const noexcept {
        return (static_cast<long double>(b) + static_cast<long double>(s) * static_cast<long double>(L))
               - static_cast<long double>(a);
    }

    inline int cell_index(double x, double y) const noexcept {
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
        if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
        return iy * nc + ix;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        if (static_cast<int>(next.size()) <= pid) next.resize(static_cast<size_t>(pid) + 1, -1);
        int c = cell_index(x, y);
        next[pid] = head[c];
        head[c] = pid;
    }

    void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y, double search_r,
        std::vector<int>& out
    ) const {
        out.clear();
        if (!use_grid) {
            out.resize(placed.size());
            std::iota(out.begin(), out.end(), 0);
            return;
        }
        const double r2 = search_r * search_r;
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
        if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
        const int span = std::min(nc / 2, static_cast<int>(std::ceil(search_r * inv_cell)));
        for (int dy_c = -span; dy_c <= span; ++dy_c) {
            int ny = iy + dy_c;
            if (ny < 0) ny += nc; else if (ny >= nc) ny -= nc;
            const int row = ny * nc;
            for (int dx_c = -span; dx_c <= span; ++dx_c) {
                int nx = ix + dx_c;
                if (nx < 0) nx += nc; else if (nx >= nc) nx -= nc;
                for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                    const auto& p = placed[pid];
                    const double dx = min_img(p.x, x);
                    const double dy = min_img(p.y, y);
                    if (dx * dx + dy * dy <= r2) {
                        out.push_back(pid);
                    }
                }
            }
        }
    }

    // Returns: -1 if valid, -2 if candidate overlaps its own periodic image, or pid >= 0 if overlapping placed[pid].
    int find_overlap(
        const KeyholeShape& sh,
        const std::vector<PlacedParticle>& placed,
        const RotatedPose& probe,
        double x, double y
    ) const noexcept {
        const double r2 = sh.r_pair_safe2;
        if (use_grid) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
            if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
            for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc; else if (ny >= nc) ny -= nc;
                const int row = ny * nc;
                for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc; else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        const auto& p = placed[pid];
                        const Vec2 shift{min_img(p.x, x), min_img(p.y, y)};
                        if (norm2(shift) > r2) continue;
                        const Vec2L shift_ld{min_img_ld(p.x, x), min_img_ld(p.y, y)};
                        if (shapes_strictly_overlap(sh, probe, p.pose, shift, &shift_ld)) return pid;
                    }
                }
            }
            return -1;
        } else {
            // Check candidate periodic self-images first!
            const long double L_ld = static_cast<long double>(L);
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    const Vec2 shift{static_cast<double>(sx) * L, static_cast<double>(sy) * L};
                    if (norm2(shift) > r2) continue;
                    const Vec2L shift_ld{static_cast<long double>(sx) * L_ld, static_cast<long double>(sy) * L_ld};
                    if (shapes_strictly_overlap(sh, probe, probe, shift, &shift_ld)) return -2;
                }
            }
            const int n = static_cast<int>(placed.size());
            for (int pid = 0; pid < n; ++pid) {
                const auto& p = placed[pid];
                for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                    for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                        const Vec2 shift{image_delta(p.x, x, sx), image_delta(p.y, y, sy)};
                        if (norm2(shift) > r2) continue;
                        const Vec2L shift_ld{image_delta_ld(p.x, x, sx), image_delta_ld(p.y, y, sy)};
                        if (shapes_strictly_overlap(sh, probe, p.pose, shift, &shift_ld)) return pid;
                    }
                }
            }
            return -1;
        }
    }
};

// ============================================================================
// Multi-Owner Conservative Affine Cover & Private Local DFS Prover
// ============================================================================

struct Voxel {
    double xc = 0.0;
    double yc = 0.0;
    double tc = 0.0;
};

struct ProofBox {
    Voxel center;
    std::array<double, 3> half;
};

struct CoverPlane {
    std::array<double, 3> n{};
    double m = 0.0;
};

struct CoverOwner {
    std::array<CoverPlane, 4> cuts{};
    int count = 0;
};

inline bool positive_combination(const CoverPlane* const* p, const double* weights, int k) noexcept {
    const double sign = weights[0] >= 0.0 ? 1.0 : -1.0;
    double m = 0.0, x = 0.0, y = 0.0, t = 0.0, scale = 0.0;
    for (int i = 0; i < k; ++i) {
        const double w = sign * weights[i];
        if (!(w >= 0.0)) return false;
        m += w * p[i]->m;
        x += w * p[i]->n[0];
        y += w * p[i]->n[1];
        t += w * p[i]->n[2];
        scale += w;
    }
    return m > std::abs(x) + std::abs(y) + std::abs(t) + roundoff(8.0 * scale);
}

inline double det3(const CoverPlane& a, const CoverPlane& b, const CoverPlane& c) noexcept {
    return a.n[0] * (b.n[1] * c.n[2] - b.n[2] * c.n[1]) +
           a.n[1] * (b.n[2] * c.n[0] - b.n[0] * c.n[2]) +
           a.n[2] * (b.n[0] * c.n[1] - b.n[1] * c.n[0]);
}

static bool cover_contradiction(const CoverPlane* const* selected, int depth) noexcept {
    const auto* d = selected[depth - 1];
    for (int i = 0; i + 1 < depth; ++i) {
        const auto* a = selected[i];
        const CoverPlane* p2[] = {a, d};
        for (int h = 0; h < 3; ++h) {
            const double w[] = {d->n[h], -a->n[h]};
            if (positive_combination(p2, w, 2)) return true;
        }
        for (int j = i + 1; j + 1 < depth; ++j) {
            const auto* b = selected[j];
            const CoverPlane* p3[] = {a, b, d};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[] = {
                    b->n[u] * d->n[v] - b->n[v] * d->n[u],
                    d->n[u] * a->n[v] - d->n[v] * a->n[u],
                    a->n[u] * b->n[v] - a->n[v] * b->n[u]
                };
                if (positive_combination(p3, w, 3)) return true;
            }
            for (int l = j + 1; l + 1 < depth; ++l) {
                const auto* c = selected[l];
                const CoverPlane* p4[] = {a, b, c, d};
                const double w[] = {
                    det3(*b, *c, *d), -det3(*a, *c, *d),
                    det3(*a, *b, *d), -det3(*a, *b, *c)
                };
                if (positive_combination(p4, w, 4)) return true;
            }
        }
    }
    return false;
}

static bool all_failures_excluded(
    const CoverOwner* owners, int n, int i, const CoverPlane** chosen, int& budget
) noexcept {
    if (i == n || --budget < 0) return false;
    for (int k = 0; k < owners[i].count; ++k) {
        chosen[i] = &owners[i].cuts[k];
        if (!cover_contradiction(chosen, i + 1) &&
            !all_failures_excluded(owners, n, i + 1, chosen, budget))
            return false;
    }
    return true;
}

// Fast contradiction search for a flat array of 1-facet owners (continuous_c_arc material balls)
static bool flat_planes_contradiction(const CoverPlane* planes, int n) noexcept {
    if (n < 2) return false;
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            const CoverPlane* p2[] = {a, b};
            for (int h = 0; h < 3; ++h) {
                const double w[] = {b->n[h], -a->n[h]};
                if (positive_combination(p2, w, 2)) return true;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            for (int k = j + 1; k < n; ++k) {
                const auto* c = &planes[k];
                const CoverPlane* p3[] = {a, b, c};
                for (int u = 0; u < 3; ++u) {
                    const int v = (u + 1) % 3;
                    const double w[] = {
                        b->n[u] * c->n[v] - b->n[v] * c->n[u],
                        c->n[u] * a->n[v] - c->n[v] * a->n[u],
                        a->n[u] * b->n[v] - a->n[v] * b->n[u]
                    };
                    if (positive_combination(p3, w, 3)) return true;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            for (int k = j + 1; k < n; ++k) {
                const auto* c = &planes[k];
                for (int l = k + 1; l < n; ++l) {
                    const auto* d = &planes[l];
                    const CoverPlane* p4[] = {a, b, c, d};
                    const double w[] = {
                        det3(*b, *c, *d), -det3(*a, *c, *d),
                        det3(*a, *b, *d), -det3(*a, *b, *c)
                    };
                    if (positive_combination(p4, w, 4)) return true;
                }
            }
        }
    }
    return false;
}

static bool add_cover_plane(CoverOwner& owner, double m, double x, double y, double z) noexcept {
    const double range = std::abs(x) + std::abs(y) + std::abs(z);
    if (!std::isfinite(m) || !std::isfinite(range)) return false;
    if (m > range) return true; // always satisfied on [-1,1]^3
    if (!(m + range > 0.0) || owner.count == static_cast<int>(owner.cuts.size())) return false;
    const double scale = std::max({std::abs(x), std::abs(y), std::abs(z)});
    if (!(scale > 0.0)) return false;
    owner.cuts[owner.count++] = {{x / scale, y / scale, z / scale}, m / scale - roundoff(8.0)};
    return true;
}

// Single material-point ball affine cover for continuous_c_arc:
// pa_rel lies on moving centerline arc A (relative to A's center, ||pa_rel|| == R_phys),
// pb_rel lies on fixed centerline arc B (relative to A's center).
// Returns: 1 if entire box is covered immediately, 0 if added plane to `out_plane`, -1 if unusable.
static int arc_ball_plane(
    const KeyholeShape& sh,
    Vec2 pa_rel,
    Vec2 pb_rel,
    double hx, double hy, double ht, double center_guard,
    CoverPlane& out_plane
) noexcept {
    const Vec2 d = pb_rel - pa_rel;
    const double lever = sh.R_phys;
    const double step = std::hypot(hx, hy) + ht * lever;
    const double L_scale = std::abs(d.x) + std::abs(d.y) + 4.0 * sh.r_max + step;
    const double r_inner = sh.two_r - 0.5 * ht * ht * lever - center_guard - roundoff(16.0 * L_scale * (1.0 + ht) * (1.0 + ht));
    if (!(r_inner > 0.0)) return -1;
    const double m = r_inner * r_inner - norm2(d) - step * step - roundoff(32.0 * L_scale * L_scale);
    const double nx = 2.0 * d.x * hx;
    const double ny = 2.0 * d.y * hy;
    const double nt = 2.0 * cross(pa_rel, d) * ht;
    const double range = std::abs(nx) + std::abs(ny) + std::abs(nt);
    if (!std::isfinite(m) || !std::isfinite(range)) return -1;
    if (m > range) return 1;
    if (!(m + range > 0.0)) return -1;
    const double scale = std::max({std::abs(nx), std::abs(ny), std::abs(nt)});
    if (!(scale > 0.0)) return -1;
    out_plane = {{nx / scale, ny / scale, nt / scale}, m / scale - roundoff(8.0)};
    return 0;
}

// OBB-OBB exact 8-facet affine cover owner for square_c_frame
static bool obb_cover_owner(
    const KeyholeShape& sh,
    const LocalRect& ra, Vec2 ca, Vec2 u0, Vec2 u1,
    const LocalRect& rb, Vec2 cb, Vec2 v0, Vec2 v1,
    Vec2 shift, double hx, double hy, double ht, double center_guard,
    CoverOwner& owner
) noexcept {
    // 4 corners of moving rect A (relative to A's center) and fixed rect B (relative to A's center)
    const Vec2 da0 = ra.hx * u0, da1 = ra.hy * u1;
    const std::array<Vec2, 4> va = {
        ca - da0 - da1, ca + da0 - da1, ca + da0 + da1, ca - da0 + da1
    };
    const Vec2 db0 = rb.hx * v0, db1 = rb.hy * v1;
    const std::array<Vec2, 4> vb = {
        cb - db0 - db1, cb + db0 - db1, cb + db0 + db1, cb - db0 + db1
    };

    auto support_max = [](const std::array<Vec2, 4>& pts, Vec2 dir) noexcept -> Vec2 {
        Vec2 best = pts[0];
        double bv = dot(pts[0], dir);
        for (int k = 1; k < 4; ++k) {
            const double val = dot(pts[k], dir);
            if (val > bv) { bv = val; best = pts[k]; }
        }
        return best;
    };

    const double spatial = hx + hy;
    const double limit = std::abs(shift.x) + std::abs(shift.y) + 2.0 * sh.r_max;
    const double slack = 0.5 * ht * ht * limit + ht * spatial + center_guard +
                         roundoff(16.0 * (limit + spatial + center_guard) * (1.0 + ht) * (1.0 + ht));

    owner.count = 0;
    // 4 rotating normals of A: +-u0, +-u1
    const std::array<Vec2, 4> rot_normals = {u0, {-u0.x, -u0.y}, u1, {-u1.x, -u1.y}};
    for (int k = 0; k < 4; ++k) {
        const Vec2 n = rot_normals[k];
        const Vec2 qb = support_max(vb, n);
        const double ea = (k < 2) ? ra.hx : ra.hy;
        const double m = dot(n, qb - ca) + ea - slack;
        const double x = -n.x * hx;
        const double y = -n.y * hy;
        const double z = ht * cross(n, qb);
        if (!add_cover_plane(owner, m, x, y, z)) return false;
    }
    // 4 fixed normals of B: +-v0, +-v1
    const std::array<Vec2, 4> fix_normals = {v0, {-v0.x, -v0.y}, v1, {-v1.x, -v1.y}};
    for (int k = 0; k < 4; ++k) {
        const Vec2 n = fix_normals[k];
        const Vec2 pa = support_max(va, {-n.x, -n.y}); // minimizes n.pa
        const double eb = (k < 2) ? rb.hx : rb.hy;
        const double m = dot(n, cb - pa) + eb - slack;
        const double x = -n.x * hx;
        const double y = -n.y * hy;
        const double z = -ht * cross(pa, n);
        if (!add_cover_plane(owner, m, x, y, z)) return false;
    }
    return true;
}

static bool multi_owner_covers_voxel(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    const Voxel& v,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (!grid.use_grid) return false;
    if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
          std::isfinite(hx + hy + ht + center_guard)))
        return false;

    const double sweep = hx + hy + ht * sh.r_core_max + center_guard;
    if (sh.kind == ShapeKind::ContinuousCArc) {
        if (sh.closed) return false;
        std::array<CoverPlane, 14> planes{};
        int n_planes = 0;
        const Vec2 m1{probe.ct, probe.st};
        const double R = sh.R_phys;
        const double ca = sh.cos_alpha;

        auto push_witness = [&](Vec2 pa_rel, Vec2 pb_rel) noexcept -> int {
            if (n_planes >= static_cast<int>(planes.size())) return 0;
            CoverPlane pl{};
            const int rc = arc_ball_plane(sh, pa_rel, pb_rel, hx, hy, ht, center_guard, pl);
            if (rc == 1) return 1;
            if (rc == 0) {
                // Skip near-duplicate directions to keep the plane set diverse
                bool dup = false;
                for (int k = 0; k < n_planes; ++k) {
                    if (std::abs(planes[k].n[0] - pl.n[0]) < 1e-4 &&
                        std::abs(planes[k].n[1] - pl.n[1]) < 1e-4 &&
                        std::abs(planes[k].n[2] - pl.n[2]) < 1e-4) {
                        if (pl.m > planes[k].m) planes[k] = pl;
                        dup = true;
                        break;
                    }
                }
                if (!dup) planes[n_planes++] = pl;
            }
            return 0;
        };

        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
            const double reach = 2.0 * sh.r_max + sweep;
            if (norm2(shift) > reach * reach) continue;

            // 1. Exact closest pair
            Vec2 pa{}, pb{};
            const double d = exact_arc_arc_dist(sh, probe, b.pose, shift, &pa, &pb);
            if (d < sh.two_r + sweep) {
                if (push_witness(pa, pb) == 1) return true;
            }

            // 2. All 4 endpoint-to-arc witnesses (captures opposing E1+/E1- & E2+/E2- keyhole walls!)
            const Vec2 m2{b.pose.ct, b.pose.st};
            Vec2 tmp{};
            if (point_to_arc_dist2(probe.e0 - shift, m2, b.pose.e0, b.pose.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(probe.e0, shift + tmp) == 1) return true;
            }
            if (point_to_arc_dist2(probe.e1 - shift, m2, b.pose.e0, b.pose.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(probe.e1, shift + tmp) == 1) return true;
            }
            if (point_to_arc_dist2(shift + b.pose.e0, m1, probe.e0, probe.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(tmp, shift + b.pose.e0) == 1) return true;
            }
            if (point_to_arc_dist2(shift + b.pose.e1, m1, probe.e0, probe.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(tmp, shift + b.pose.e1) == 1) return true;
            }
            if (n_planes >= static_cast<int>(planes.size())) break;
        }
        return flat_planes_contradiction(planes.data(), n_planes);
    } else {
        std::array<CoverOwner, 7> owners{};
        int n = 0;
        const Vec2 u0{probe.ct, probe.st};
        const Vec2 u1{-probe.st, probe.ct};

        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
            const double reach_shape = 2.0 * sh.r_max + sweep;
            if (norm2(shift) > reach_shape * reach_shape) continue;
            const Vec2 v0{b.pose.ct, b.pose.st};
            const Vec2 v1{-b.pose.st, b.pose.ct};

            for (int i = 0; i < 5; ++i) {
                const auto& ra = sh.rects[i];
                const Vec2 ca = probe.rc[i];
                for (int j = 0; j < 5; ++j) {
                    const auto& rb = sh.rects[j];
                    const Vec2 cb = shift + b.pose.rc[j];
                    const double reach = ra.br + rb.br + sweep;
                    if (norm2(cb - ca) > reach * reach) continue;
                    CoverOwner owner{};
                    if (!obb_cover_owner(sh, ra, ca, u0, u1, rb, cb, v0, v1, shift, hx, hy, ht, center_guard, owner))
                        continue;
                    if (owner.count == 0) return true;
                    owners[n++] = owner;
                    if (n == static_cast<int>(owners.size())) goto done_sq;
                }
            }
        }
    done_sq:
        if (n < 2) return false;
        const CoverPlane* chosen[7];
        int budget = 128;
        return all_failures_excluded(owners.data(), n, 0, chosen, budget);
    }
}

// 4-corner translation convexity cover for square_c_frame:
// For a fixed rectangle pair (ra, rb) and fixed angle theta_c, the set of translations with
// PD(ra, rb) > delta_rot is convex! So if all 4 corners of [xc +- hx] x [yc +- hy] satisfy
// PD(ra, rb) > delta_rot, EVERY pose in V strictly overlaps fixed particle b!
static bool corner_owner_covers_square(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    const Voxel& v,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (sh.kind != ShapeKind::SquareCFrame || !grid.use_grid) return false;
    const double delta_rot = sh.r_core_max * chord_upper(ht) + center_guard + sh.geom_guard;
    const double delta = delta_rot + roundoff(delta_rot);
    const Vec2 u0{probe.ct, probe.st};
    const Vec2 u1{-probe.st, probe.ct};

    const double inf = std::numeric_limits<double>::infinity();
    const double xs[2] = {std::nextafter(v.xc - hx, -inf), std::nextafter(v.xc + hx, inf)};
    const double ys[2] = {std::nextafter(v.yc - hy, -inf), std::nextafter(v.yc + hy, inf)};

    for (int pid : nbs) {
        const auto& b = placed[pid];
        const Vec2 shift_c{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
        const double reach = 2.0 * sh.r_max + std::hypot(hx, hy) + delta;
        if (norm2(shift_c) > reach * reach) continue;
        // Use the SAME periodic image across all 4 corners!
        const Vec2 b_img{v.xc + shift_c.x, v.yc + shift_c.y};
        std::array<Vec2, 4> shifts = {
            Vec2{b_img.x - xs[0], b_img.y - ys[0]},
            Vec2{b_img.x - xs[1], b_img.y - ys[0]},
            Vec2{b_img.x - xs[0], b_img.y - ys[1]},
            Vec2{b_img.x - xs[1], b_img.y - ys[1]}
        };
        const Vec2 v0{b.pose.ct, b.pose.st};
        const Vec2 v1{-b.pose.st, b.pose.ct};
        const double abs_c = std::abs(probe.ct * b.pose.ct + probe.st * b.pose.st);
        const double abs_s = std::abs(probe.ct * b.pose.st - probe.st * b.pose.ct);

        for (int i = 0; i < 5; ++i) {
            const auto& ra = sh.rects[i];
            const Vec2 ca = probe.rc[i];
            for (int j = 0; j < 5; ++j) {
                const auto& rb = sh.rects[j];
                bool all_ok = true;
                for (int k = 0; k < 4; ++k) {
                    const Vec2 cb = shifts[k] + b.pose.rc[j];
                    if (rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s) <= delta) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) return true;
            }
        }
    }
    return false;
}

inline double compute_delta_safe(const KeyholeShape& sh, double hx, double hy, double ht, double center_guard) noexcept {
    double h_xy = std::hypot(hx, hy);
    h_xy += roundoff(h_xy) + center_guard;
    const double raw = h_xy + sh.r_core_max * chord_upper(ht);
    return raw + roundoff(raw) + sh.geom_guard;
}

inline bool check_voxel_killed_by_list(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    double xc, double yc,
    double h_xy, double ht, double delta_safe, double guard,
    int& hint_killer,
    int min_pid = 0,
    uint64_t* crit_pruned_counter = nullptr
) noexcept {
    const bool track_crit = (crit_pruned_counter != nullptr && is_exact_critical_threshold(sh));
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            const Vec2 shift{grid.min_img(p.x, xc), grid.min_img(p.y, yc)};
            bool used_anal = false;
            if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                if (track_crit && used_anal) ++(*crit_pruned_counter);
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            const Vec2 shift{grid.min_img(p.x, xc), grid.min_img(p.y, yc)};
            bool used_anal = false;
            if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                hint_killer = pid;
                if (track_crit && used_anal) ++(*crit_pruned_counter);
                return true;
            }
        }
        return false;
    } else {
        // Small-box conservative self-image voxel elimination:
        // Translating a particle leaves periodic self-image shift (sx*L, sy*L) unchanged;
        // rotating both copies by <= ht moves their relative point separation by at most 2 * r_core * chord(ht).
        const double raw_self = 2.0 * sh.r_core_max * chord_upper(ht) + 2.0 * guard + sh.geom_guard;
        const double delta_self = raw_self + roundoff(raw_self);
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (sx == 0 && sy == 0) continue;
                const Vec2 shift{static_cast<double>(sx) * grid.L, static_cast<double>(sy) * grid.L};
                if (norm2(shift) > sh.r_pair_safe2) continue;
                if (shapes_max_pd(sh, probe, probe, shift) > delta_self) return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid) continue;
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    const Vec2 shift{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)};
                    bool used_anal = false;
                    if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                        hint_killer = pid;
                        if (track_crit && used_anal) ++(*crit_pruned_counter);
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

static double pose_coordinate(const Voxel& v, int axis) noexcept {
    if (axis == 0) return v.xc;
    if (axis == 1) return v.yc;
    return v.tc;
}

static int longest_axis(const std::array<double, 3>& half, double lever) noexcept {
    const int spatial = (half[0] >= half[1]) ? 0 : 1;
    return (lever * half[2] > half[spatial]) ? 2 : spatial;
}

struct LocalCover {
    const KeyholeShape& sh;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    std::vector<int> neighbors;
    RotatedPose probe;

    LocalCover(const KeyholeShape& shape, const TorusCellList& cells,
               const std::vector<PlacedParticle>& particles, double guard)
        : sh(shape), grid(cells), placed(particles), base_guard(guard) {
        neighbors.reserve(64);
    }

    // Returns true iff the entire ProofBox is proven empty.
    // Sets *out_used_critical_pruner = true ONLY when the entire proof succeeds AND
    // at least one leaf of that committed proof relied on the exact-critical analytical pruner.
    bool prove(const ProofBox& box, int& budget, bool* out_used_critical_pruner = nullptr, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI * sh.r_core_max);
        const double h_xy = std::hypot(hx, hy);
        const double reach = sh.r_pair_safe + h_xy + guard;
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (neighbors.empty() && grid.use_grid) return false;

        build_rotated_pose(sh, v.tc, probe);
        const double delta_safe = compute_delta_safe(sh, hx, hy, ht, guard);
        int hint = -1;
        uint64_t local_crit_hit = 0;
        if (check_voxel_killed_by_list(sh, grid, placed, neighbors, probe, v.xc, v.yc,
                                       h_xy, ht, delta_safe, guard, hint, 0, &local_crit_hit)) {
            if (out_used_critical_pruner && local_crit_hit > 0) *out_used_critical_pruner = true;
            return true;
        }
        if (multi_owner_covers_voxel(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (sh.kind == ShapeKind::SquareCFrame &&
            corner_owner_covers_square(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;

        const int axis = longest_axis(box.half, sh.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0.0 && center - step < center && center + step > center)) return false;
        double& coord = (axis == 0) ? child.center.xc : (axis == 1 ? child.center.yc : child.center.tc);
        bool left_crit = false, right_crit = false;
        coord = center - step;
        if (!prove(child, budget, &left_crit, depth + 1)) return false;
        coord = center + step;
        if (!prove(child, budget, &right_crit, depth + 1)) return false;
        if (out_used_critical_pruner && (left_crit || right_crit)) *out_used_critical_pruner = true;
        return true;
    }
};

// ============================================================================
// Task & Result Structures
// ============================================================================

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 48.0;
    uint64_t seed = 0;
    double tau_prefill = 128.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.20;
    int init_voxel_nt = 32;
    int max_voxel_levels = 108;
    size_t max_active_voxels = 12000000;
    bool dump_poses = false;
    bool dump_late_taus = true;
    double late_tau_frac = 0.75; // dump acceptance taus from floor(frac * N) .. N-1
    bool verify_overlap = true;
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
    uint64_t cover_checks = 0;
    uint64_t covered_voxels = 0;
    uint64_t zero_measure_critical_pruned_leaves = 0;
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
    int late_tau_start_idx = 0;
    std::vector<double> late_insert_taus;
    std::vector<std::array<double, 3>> poses;
};

static void prune_dead_groups(
    std::vector<Voxel>& active,
    std::array<double, 3> half,
    LocalCover& prover,
    SimResult& result
) {
    result.cover_checks += active.size();
    const size_t tile_size = std::min<size_t>(active.size(), 65536);
    std::vector<size_t> indices(tile_size);
    std::vector<uint8_t> covered(tile_size);
    size_t base = 0;

    auto visit = [&](auto&& self, size_t start, size_t end) -> void {
        std::array<double, 3> lo, hi, mid, radius, spread;
        for (int axis = 0; axis < 3; ++axis) {
            lo[axis] = hi[axis] = pose_coordinate(active[indices[start]], axis);
        }
        for (size_t k = start + 1; k < end; ++k) {
            const auto& v = active[indices[k]];
            for (int axis = 0; axis < 3; ++axis) {
                const double x = pose_coordinate(v, axis);
                lo[axis] = std::min(lo[axis], x);
                hi[axis] = std::max(hi[axis], x);
            }
        }
        for (int axis = 0; axis < 3; ++axis) {
            mid[axis] = std::midpoint(lo[axis], hi[axis]);
            spread[axis] = std::max(mid[axis] - lo[axis], hi[axis] - mid[axis]);
            const double w = spread[axis] + half[axis];
            radius[axis] = w + roundoff(w);
        }
        const int axis = longest_axis(spread, prover.sh.r_core_max);
        const bool one = (end - start == 1);
        if (one || (spread[axis] * (axis == 2 ? prover.sh.r_core_max : 1.0) <= 0.5 * prover.sh.r_max)) {
            int budget = one ? 31 : 1;
            bool used_crit = false;
            if (prover.prove({{mid[0], mid[1], mid[2]}, radius}, budget, &used_crit)) {
                for (size_t k = start; k < end; ++k) covered[indices[k] - base] = 1;
                if (used_crit) result.zero_measure_critical_pruned_leaves += (end - start);
                return;
            }
        }
        if (one) return;
        const size_t pivot = start + (end - start) / 2;
        std::nth_element(indices.begin() + static_cast<ptrdiff_t>(start),
                         indices.begin() + static_cast<ptrdiff_t>(pivot),
                         indices.begin() + static_cast<ptrdiff_t>(end),
                         [&](size_t a, size_t b) {
                             return pose_coordinate(active[a], axis) < pose_coordinate(active[b], axis);
                         });
        self(self, start, pivot);
        self(self, pivot, end);
    };

    size_t kept = 0;
    for (; base < active.size(); base += tile_size) {
        const size_t count = std::min(tile_size, active.size() - base);
        std::iota(indices.begin(), indices.begin() + static_cast<ptrdiff_t>(count), base);
        std::fill_n(covered.begin(), count, uint8_t{0});
        visit(visit, 0, count);
        for (size_t i = 0; i < count; ++i) {
            if (!covered[i]) active[kept++] = active[base + i];
        }
    }
    result.covered_voxels += active.size() - kept;
    active.resize(kept);
}

// ============================================================================
// Initial Voxel Grid (Serves Both Prefill Dead-Voxel Cache & Stage 2 Seed Grid)
// ============================================================================

struct InitialVoxelGrid {
    int nx = 1;
    int nt = 1;
    double dx = 1.0;
    double dt = TWO_PI;
    double inv_dx = 1.0;
    double inv_dt = 1.0 / TWO_PI;
    std::vector<uint32_t> masks;
    std::vector<RotatedPose> poses;

    InitialVoxelGrid(const KeyholeShape& sh, const SimTask& task) {
        nx = task.voxel_finish
            ? std::max(4, static_cast<int>(std::ceil(task.L / std::max(0.05, task.init_voxel_dx))))
            : 1;
        nt = (task.voxel_finish && !sh.is_isotropic)
            ? std::max(8, std::min(32, task.init_voxel_nt))
            : 1;
        dx = task.L / static_cast<double>(nx);
        dt = sh.theta_period / static_cast<double>(nt);
        inv_dx = static_cast<double>(nx) / task.L;
        inv_dt = static_cast<double>(nt) / sh.theta_period;
    }

    bool can_cache() const noexcept { return nt <= 32 && nx <= 1024; }

    bool excludes(double x, double y, double theta) const noexcept {
        if (masks.empty()) return false;
        const int ix = std::min(nx - 1, std::max(0, static_cast<int>(x * inv_dx)));
        const int iy = std::min(nx - 1, std::max(0, static_cast<int>(y * inv_dx)));
        const int it = std::min(nt - 1, std::max(0, static_cast<int>(theta * inv_dt)));
        return (masks[static_cast<size_t>(iy) * nx + ix] & (uint32_t{1} << it)) != 0;
    }

    void scan(
        const KeyholeShape& sh,
        const TorusCellList& grid,
        const std::vector<PlacedParticle>& placed,
        double guard,
        std::vector<Voxel>* live,
        uint64_t* crit_pruned_counter = nullptr
    ) {
        if (!live) masks.assign(static_cast<size_t>(nx) * nx, 0);
        if (poses.empty()) {
            poses.resize(static_cast<size_t>(nt));
            for (int it = 0; it < nt; ++it) {
                const double tc = (it + 0.5) * dt;
                build_rotated_pose(sh, tc, poses[it]);
            }
        }
        const uint32_t all_angles = (nt >= 32) ? UINT32_MAX : ((uint32_t{1} << nt) - 1U);
        const double hx = 0.5 * dx;
        const double ht = 0.5 * dt;
        const double h_xy = std::hypot(hx, hx);
        const double delta_safe = compute_delta_safe(sh, hx, hx, ht, guard);
        const double reach = sh.r_pair_safe + h_xy + guard;
        std::vector<int> nbs;
        nbs.reserve(64);

        for (int iy = 0; iy < nx; ++iy) {
            const double yc = (iy + 0.5) * dx;
            for (int ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy) * nx + ix;
                const uint32_t known = masks.empty() ? 0U : masks[idx];
                if (known == all_angles) continue;
                const double xc = (ix + 0.5) * dx;
                grid.gather_neighbors(placed, xc, yc, reach + roundoff(reach), nbs);
                int hint = nbs.empty() ? -1 : nbs.front();
                for (int it = 0; it < nt; ++it) {
                    const uint32_t bit = masks.empty() ? 0U : (uint32_t{1} << it);
                    if (known & bit) continue;
                    if (check_voxel_killed_by_list(sh, grid, placed, nbs, poses[it], xc, yc,
                                                   h_xy, ht, delta_safe, guard, hint, 0, crit_pruned_counter)) {
                        if (!live) masks[idx] |= bit;
                    } else if (live) {
                        live->push_back({xc, yc, (it + 0.5) * dt});
                    }
                }
            }
        }
    }
};

// ============================================================================
// Core Continuous-Time Exact Voxel-Elimination RSA Simulation
// ============================================================================

static SimResult run_single_task(const KeyholeShape& sh, const SimTask& task) {
    const auto t_start = std::chrono::steady_clock::now();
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
    const size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, sh.r_max_safe, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    InitialVoxelGrid initial(sh, task);
    auto center_guard = [&](int level) noexcept {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() *
               (4.0 * L + 4.0 * TWO_PI * sh.r_core_max);
    };
    double mask_at = (task.voxel_finish && initial.can_cache() && task.tau_prefill >= 64.0)
                     ? 24.0
                     : std::numeric_limits<double>::infinity();

    RotatedPose probe_pose;
    if (sh.is_isotropic) {
        build_rotated_pose(sh, 0.0, probe_pose);
    }

    // ------------------------------------------------------------------------
    // Stage 1: Exact Continuous-Time Poisson RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t props = 0;
    double tau_phys = 0.0;

    while (true) {
        const double u_exp = std::max(1e-16, 1.0 - tau_rng.uniform01());
        const double dt_arr = -std::log(u_exp) / area_box;
        if (tau_phys + dt_arr > task.tau_prefill) {
            tau_phys = task.tau_prefill;
            break;
        }
        tau_phys += dt_arr;
        ++props;

        const double x = rng.uniform01() * L;
        const double y = rng.uniform01() * L;
        const double th = rng.uniform01() * theta_per;
        if (tau_phys >= mask_at) {
            initial.scan(sh, grid, placed, center_guard(0), nullptr, &res.zero_measure_critical_pruned_leaves);
            mask_at = std::numeric_limits<double>::infinity();
        }
        if (initial.excludes(x, y, th)) {
            ++res.prefill_cached_rejections;
            continue;
        }
        if (!sh.is_isotropic) {
            build_rotated_pose(sh, th, probe_pose);
        }
        if (grid.find_overlap(sh, placed, probe_pose, x, y) == -1) {
            const int pid = static_cast<int>(placed.size());
            placed.push_back({x, y, th, probe_pose});
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    const auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = static_cast<double>(placed.size()) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact Conservative 3D Voxel-Elimination Continuous-Time Finisher
    // ------------------------------------------------------------------------
    if (!task.voxel_finish) {
        res.endpoint_status = "rejection_stall";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        const auto t_vox_start = std::chrono::steady_clock::now();

        double hx = 0.5 * initial.dx;
        double hy = hx;
        double ht = 0.5 * initial.dt;
        double h_xy = std::hypot(hx, hy);
        double cur_guard = center_guard(0);
        double delta_safe = compute_delta_safe(sh, hx, hy, ht, cur_guard);

        std::vector<Voxel> active;
        active.reserve(65536);
        initial.scan(sh, grid, placed, cur_guard, &active, &res.zero_measure_critical_pruned_leaves);

        std::vector<int> nbs;
        nbs.reserve(64);
        std::vector<Voxel> next_active;
        std::unordered_map<uint64_t, RotatedPose> parent_pose_cache;
        std::unordered_map<uint64_t, RotatedPose> child_pose_cache;
        RotatedPose scratch0, scratch1;

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        bool aborted = false;

        auto get_pose_cached = [&](
            double tc,
            std::unordered_map<uint64_t, RotatedPose>& cache,
            RotatedPose& scratch
        ) -> const RotatedPose* {
            if (sh.is_isotropic) return &probe_pose;
            const uint64_t key = std::bit_cast<uint64_t>(tc);
            auto it = cache.find(key);
            if (it != cache.end()) return &it->second;
            if (cache.size() < 8192) {
                auto& slot = cache[key];
                build_rotated_pose(sh, tc, slot);
                return &slot;
            }
            build_rotated_pose(sh, tc, scratch);
            return &scratch;
        };

        const bool track_crit = is_exact_critical_threshold(sh);
        while (!active.empty()) {
            // Invoke multi-owner affine cover + private DFS on persistent or large sheets
            if ((level >= 12 && active.size() >= 2048) ||
                active.size() >= 65536 ||
                (level >= 24 && active.size() >= 64)) {
                LocalCover prover(sh, grid, placed, cur_guard);
                prune_dead_groups(active, {hx, hy, ht}, prover, res);
                if (active.empty()) break;
            }

            // Phase A: Exact measure-preserving uniform sampling over equal-volume active voxels
            parent_pose_cache.clear();
            child_pose_cache.clear();
            const int n_at_level_start = static_cast<int>(placed.size());
            int last_swept_pid = n_at_level_start;

            auto compute_max_streak = [&]() noexcept -> uint64_t {
                uint64_t ms = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 4ULL * active.size()));
                if (active.size() <= 256) ms = std::max<uint64_t>(2048ULL, 32ULL * active.size());
                return ms;
            };
            uint64_t max_streak = compute_max_streak();
            uint64_t streak = 0;
            const double sweep_reach = sh.r_pair_safe + h_xy + cur_guard;
            const double sweep_reach2 = sweep_reach * sweep_reach;

            while (!active.empty() && streak < max_streak) {
                const double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                const double v_act = (static_cast<double>(active.size()) * vox_vol_cur) / theta_per;
                const double u_exp = std::max(1e-16, 1.0 - tau_rng.uniform01());
                tau_phys += (-std::log(u_exp)) / std::max(1e-300, v_act);

                const uint64_t idx = rng.uniform_u64(active.size());
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;

                if (!sh.is_isotropic) {
                    build_rotated_pose(sh, th, probe_pose);
                }
                ++vox_props;

                const int killer = grid.find_overlap(sh, placed, probe_pose, x, y);
                if (killer == -1) {
                    const int pid = static_cast<int>(placed.size());
                    placed.push_back({x, y, th, probe_pose});
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* cpose = get_pose_cached(v.tc, parent_pose_cache, scratch0);
                        const Vec2 shift{grid.min_img(pnew.x, v.xc), grid.min_img(pnew.y, v.yc)};
                        bool used_anal = false;
                        if (particle_eliminates_voxel(sh, *cpose, pnew, shift, h_xy, ht, delta_safe, cur_guard, &used_anal)) {
                            if (track_crit && used_anal) ++res.zero_measure_critical_pruned_leaves;
                            active[idx] = active.back();
                            active.pop_back();
                        }
                        // Fast opportunistic sweep against newly accepted particles to clear filled keyholes immediately
                        if (!active.empty() && active.size() <= 16384 &&
                            (active.size() <= 2048 || (pid - last_swept_pid) >= 3)) {
                            size_t kept = 0;
                            for (size_t i = 0; i < active.size(); ++i) {
                                const auto& av = active[i];
                                bool killed = false;
                                for (int np = last_swept_pid; np <= pid; ++np) {
                                    const auto& pn = placed[np];
                                    const Vec2 shv{grid.min_img(pn.x, av.xc), grid.min_img(pn.y, av.yc)};
                                    if (norm2(shv) > sweep_reach2) continue;
                                    const auto* ap = get_pose_cached(av.tc, parent_pose_cache, scratch0);
                                    bool ua = false;
                                    if (particle_eliminates_voxel(sh, *ap, pn, shv, h_xy, ht, delta_safe, cur_guard, &ua)) {
                                        if (track_crit && ua) ++res.zero_measure_critical_pruned_leaves;
                                        killed = true;
                                        break;
                                    }
                                }
                                if (!killed) active[kept++] = av;
                            }
                            active.resize(kept);
                            last_swept_pid = pid + 1;
                        }
                    }
                    max_streak = compute_max_streak();
                } else {
                    ++streak;
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* cpose = get_pose_cached(v.tc, parent_pose_cache, scratch0);
                        const Vec2 shift{grid.min_img(pk.x, v.xc), grid.min_img(pk.y, v.yc)};
                        bool ua = false;
                        if (particle_eliminates_voxel(sh, *cpose, pk, shift, h_xy, ht, delta_safe, cur_guard, &ua)) {
                            if (track_crit && ua) ++res.zero_measure_critical_pruned_leaves;
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (active.empty()) break;

            // Phase B: Greedy-Optimal Single-Axis Equal-Volume Subdivision (2x)
            if (level >= task.max_voxel_levels || delta_safe <= 2.0 * cur_guard + sh.geom_guard) {
                aborted = true;
                break;
            }

            const double red_x = h_xy - std::hypot(0.5 * hx, hy);
            const double red_y = h_xy - std::hypot(hx, 0.5 * hy);
            const double red_t = sh.is_isotropic
                ? -1.0
                : (2.0 * sh.r_core_max * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));

            int axis = 0;
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * hx) : hx;
            const double nhy = (axis == 1) ? (0.5 * hy) : hy;
            const double nht = (axis == 2) ? (0.5 * ht) : ht;
            const double nh_xy = std::hypot(nhx, nhy);
            const double next_guard = center_guard(level + 1);
            const double next_delta = compute_delta_safe(sh, nhx, nhy, nht, next_guard);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));

            const double parent_search_r = sh.r_pair_safe + h_xy + cur_guard + roundoff(sh.r_pair_safe + h_xy);
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;
            uint64_t level_crit_pruned = 0;

            double last_qx = -1e300, last_qy = -1e300;
            uint64_t last_tc_bits = ~0ULL;
            const RotatedPose* last_p_pose = nullptr;

            for (const auto& pv : active) {
                if (pv.xc != last_qx || pv.yc != last_qy) {
                    grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                    last_qx = pv.xc;
                    last_qy = pv.yc;
                }

                const RotatedPose* p_pose = nullptr;
                if (axis != 2 || any_new_in_phase_a || !grid.use_grid) {
                    if (sh.is_isotropic) {
                        p_pose = &probe_pose;
                    } else {
                        const uint64_t bits = std::bit_cast<uint64_t>(pv.tc);
                        if (bits == last_tc_bits && last_p_pose != nullptr) {
                            p_pose = last_p_pose;
                        } else {
                            p_pose = get_pose_cached(pv.tc, parent_pose_cache, scratch0);
                            if (p_pose != &scratch0) {
                                last_tc_bits = bits;
                                last_p_pose = p_pose;
                            }
                        }
                    }
                }

                int hint = nbs.empty() ? -1 : nbs[0];
                if (any_new_in_phase_a || !grid.use_grid) {
                    const int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, pv.xc, pv.yc,
                                                   h_xy, ht, delta_safe, cur_guard, hint, min_p,
                                                   &level_crit_pruned)) {
                        continue;
                    }
                }

                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, cx_arr[k], pv.yc,
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, pv.xc, cy_arr[k],
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedPose* cposes[2] = {
                        get_pose_cached(tc_arr[0], child_pose_cache, scratch0),
                        get_pose_cached(tc_arr[1], child_pose_cache, scratch1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *cposes[k], pv.xc, pv.yc,
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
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

            res.zero_measure_critical_pruned_leaves += level_crit_pruned;
            active.swap(next_active);
            hx = nhx;
            hy = nhy;
            ht = nht;
            h_xy = nh_xy;
            cur_guard = next_guard;
            delta_safe = next_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        const auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = static_cast<double>(placed.size()) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        const double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / (area_box * theta_per));
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
    }

    // Exact kinetic quantiles (exact integer ceil(num * nf / den)), dense log-time curve, and late acceptance-time tail
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau_rat = [&](size_t num, size_t den) {
            size_t idx = (num * nf + den - 1) / den;
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = qtau_rat(90, 100);
        res.tau_95 = qtau_rat(95, 100);
        res.tau_98 = qtau_rat(98, 100);
        res.tau_99 = qtau_rat(99, 100);
        res.tau_995 = qtau_rat(995, 1000);
        res.tau_last = insert_taus.back();
        for (double tm : miles) {
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            const size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_curve.push_back({tm, static_cast<double>(cnt) / area_box});
        }
        if (task.dump_late_taus) {
            const size_t start_i = std::min(nf, static_cast<size_t>(std::floor(std::clamp(task.late_tau_frac, 0.0, 1.0) * static_cast<double>(nf))));
            res.late_tau_start_idx = static_cast<int>(start_i);
            res.late_insert_taus.assign(insert_taus.begin() + static_cast<ptrdiff_t>(start_i), insert_taus.end());
        }
    }

    // Stage 3: Exhaustive Exact Periodic Pairwise Zero-Overlap Audit (80-bit long double displacement!)
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = sh.r_pair_safe2;
        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    const Vec2 shift{grid.min_img(b.x, a.x), grid.min_img(b.y, a.y)};
                    if (norm2(shift) > rmax2_sq) continue;
                    const Vec2L shift_ld{grid.min_img_ld(b.x, a.x), grid.min_img_ld(b.y, a.y)};
                    const double pd = shapes_max_pd(sh, a.pose, b.pose, shift, &shift_ld);
                    if (shapes_strictly_overlap(sh, a.pose, b.pose, shift, &shift_ld)) ++ov;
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
                            const Vec2 shift{grid.image_delta(b.x, a.x, sx), grid.image_delta(b.y, a.y, sy)};
                            if (norm2(shift) > rmax2_sq) continue;
                            const Vec2L shift_ld{grid.image_delta_ld(b.x, a.x, sx), grid.image_delta_ld(b.y, a.y, sy)};
                            const double pd = shapes_max_pd(sh, a.pose, b.pose, shift, &shift_ld);
                            if (shapes_strictly_overlap(sh, a.pose, b.pose, shift, &shift_ld)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
        // Hard invariant: NEVER report voxel_eliminated_fp64 if ANY overlap pair was detected!
        if (res.overlap_pairs > 0) {
            res.endpoint_status = "overlap_audit_failed";
        }
    }

    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) res.poses.push_back({p.x, p.y, p.theta});
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

// ============================================================================
// CLI Subcommands: inspect-shapes, test-pairs, test-voxels, measure-pocket, run-batch
// ============================================================================

static JsonValue shape_meta_json(const KeyholeShape& sh) {
    std::map<std::string, JsonValue> m;
    m["id"] = JsonValue::make_string(sh.id);
    m["kind"] = JsonValue::make_string(sh.kind == ShapeKind::ContinuousCArc ? "continuous_c_arc" : "square_c_frame");
    m["area_unscaled"] = JsonValue::make_double(sh.area_unscaled);
    m["scale"] = JsonValue::make_double(sh.scale);
    m["area"] = JsonValue::make_double(sh.area);
    m["r_max"] = JsonValue::make_double(sh.r_max);
    m["r_max_safe"] = JsonValue::make_double(sh.r_max_safe);
    m["r_core_max"] = JsonValue::make_double(sh.r_core_max);
    m["is_isotropic"] = JsonValue::make_bool(sh.is_isotropic);
    if (sh.kind == ShapeKind::ContinuousCArc) {
        m["rho"] = JsonValue::make_double(sh.rho);
        m["q"] = JsonValue::make_double(sh.q);
        m["closed"] = JsonValue::make_bool(sh.closed);
        m["alpha"] = JsonValue::make_double(sh.alpha);
        m["cos_alpha"] = JsonValue::make_double(sh.cos_alpha);
        m["r_phys"] = JsonValue::make_double(sh.r_phys);
        m["R_phys"] = JsonValue::make_double(sh.R_phys);
        m["xm"] = JsonValue::make_double(sh.xm);
        m["e1y"] = JsonValue::make_double(sh.e1y);
        m["lens_rad"] = JsonValue::make_double(sh.lens_rad);
    } else {
        m["w"] = JsonValue::make_double(sh.w);
    }
    return JsonValue::make_object(std::move(m));
}

static int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::vector<JsonValue> out;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        out.push_back(shape_meta_json(parse_shape(sj)));
    }
    write_json_file(out_path, JsonValue::make_object({{"shapes", JsonValue::make_array(std::move(out))}}));
    return 0;
}

static int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& pj : cfg.at("pairs").as_array()) {
        const auto& sh = smap.at(pj.at("shape_id").as_string());
        const double x1 = pj.at("x1").as_double();
        const double y1 = pj.at("y1").as_double();
        const double t1 = pj.at("t1").as_double();
        const double x2 = pj.at("x2").as_double();
        const double y2 = pj.at("y2").as_double();
        const double t2 = pj.at("t2").as_double();
        const Vec2 shift{x2 - x1, y2 - y1};
        const Vec2L shift_ld{
            static_cast<long double>(x2) - static_cast<long double>(x1),
            static_cast<long double>(y2) - static_cast<long double>(y1)
        };

        RotatedPose p1, p2;
        build_rotated_pose(sh, t1, p1);
        build_rotated_pose(sh, t2, p2);

        std::map<std::string, JsonValue> row;
        if (sh.kind == ShapeKind::ContinuousCArc) {
            const double dist = exact_arc_arc_dist(sh, p1, p2, shift, nullptr, nullptr, &shift_ld);
            row["dist"] = JsonValue::make_double(dist);
            row["pd"] = JsonValue::make_double(shapes_max_pd(sh, p1, p2, shift, &shift_ld));
        } else {
            row["pd"] = JsonValue::make_double(square_max_pd(sh, p1, p2, shift));
        }
        row["overlap"] = JsonValue::make_bool(shapes_strictly_overlap(sh, p1, p2, shift, &shift_ld));
        if (const auto* hxj = pj.find("hx")) {
            const double hx = hxj->as_double();
            const double hy = pj.at("hy").as_double();
            const double ht = pj.at("ht").as_double();
            const double h_xy = std::hypot(hx, hy);
            const double guard = roundoff(16.0 * sh.r_max);
            const double ds = compute_delta_safe(sh, hx, hy, ht, guard);
            PlacedParticle pp2{x2, y2, t2, p2};
            bool used_anal = false;
            const bool elim = particle_eliminates_voxel(sh, p1, pp2, shift, h_xy, ht, ds, guard, &used_anal);
            row["eliminates"] = JsonValue::make_bool(elim);
            row["used_analytical"] = JsonValue::make_bool(used_anal);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

static int cmd_test_voxels(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& vj : cfg.at("voxels").as_array()) {
        const auto& sh = smap.at(vj.at("shape_id").as_string());
        const double L = vj.at("L").as_double();
        const double xc = vj.at("xc").as_double();
        const double yc = vj.at("yc").as_double();
        const double tc = vj.at("tc").as_double();
        const double hx = vj.at("hx").as_double();
        const double hy = vj.at("hy").as_double();
        const double ht = vj.at("ht").as_double();

        std::vector<PlacedParticle> placed;
        TorusCellList grid;
        const auto& pl_arr = vj.at("placed").as_array();
        grid.init(L, sh.r_max_safe, pl_arr.size());
        for (const auto& p : pl_arr) {
            const auto& xyz = p.as_array();
            PlacedParticle pp;
            pp.x = xyz.at(0).as_double();
            pp.y = xyz.at(1).as_double();
            pp.theta = xyz.at(2).as_double();
            build_rotated_pose(sh, pp.theta, pp.pose);
            grid.insert(static_cast<int>(placed.size()), pp.x, pp.y);
            placed.push_back(pp);
        }

        const double guard = roundoff(L + TWO_PI * sh.r_core_max);
        const double h_xy = std::hypot(hx, hy);
        const double delta_safe = compute_delta_safe(sh, hx, hy, ht, guard);
        const double reach = sh.r_pair_safe + h_xy + guard;
        std::vector<int> nbs;
        grid.gather_neighbors(placed, xc, yc, reach + roundoff(reach), nbs);
        RotatedPose cpose;
        build_rotated_pose(sh, tc, cpose);

        bool single_killed = false;
        bool analytical_killed = false;
        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, xc), grid.min_img(b.y, yc)};
            if (sh.kind == ShapeKind::ContinuousCArc) {
                if (exact_arc_arc_dist(sh, cpose, b.pose, shift) < sh.two_r - delta_safe) single_killed = true;
                if (arc_lens_eliminates_voxel(sh, cpose, b.pose, shift, h_xy, ht, guard)) analytical_killed = true;
            } else {
                if (square_max_pd(sh, cpose, b.pose, shift) > delta_safe) single_killed = true;
                if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, cpose, b.pose, shift, h_xy, ht, delta_safe, guard))
                    analytical_killed = true;
            }
        }
        const bool multi_killed = multi_owner_covers_voxel(sh, grid, placed, nbs, cpose, {xc, yc, tc}, hx, hy, ht, guard);
        const bool corner_killed = corner_owner_covers_square(sh, grid, placed, nbs, cpose, {xc, yc, tc}, hx, hy, ht, guard);

        LocalCover prover(sh, grid, placed, guard);
        int budget = vj.find("node_budget") ? static_cast<int>(vj.at("node_budget").as_int64()) : 31;
        const bool local_cover_killed = prover.prove({{xc, yc, tc}, {hx, hy, ht}}, budget);

        std::map<std::string, JsonValue> row;
        row["single_killed"] = JsonValue::make_bool(single_killed);
        row["analytical_killed"] = JsonValue::make_bool(analytical_killed);
        row["multi_killed"] = JsonValue::make_bool(multi_killed);
        row["corner_killed"] = JsonValue::make_bool(corner_killed);
        row["local_cover_killed"] = JsonValue::make_bool(local_cover_killed);
        row["eliminated"] = JsonValue::make_bool(single_killed || analytical_killed || multi_killed || corner_killed || local_cover_killed);

        if (const auto* wj = vj.find("witness")) {
            const auto& xyz = wj->as_array();
            const double wx = xyz.at(0).as_double();
            const double wy = xyz.at(1).as_double();
            const double wt = xyz.at(2).as_double();
            RotatedPose wp;
            build_rotated_pose(sh, wt, wp);
            row["witness_feasible"] = JsonValue::make_bool(grid.find_overlap(sh, placed, wp, wx, wy) == -1);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

// Exact box-to-point distance bounds [d_min, d_max] for rectangle [cx +- hx] x [cy +- hy] and point (px, py)
inline void box_point_dist_bounds(
    double cx, double cy, double hx, double hy, double px, double py,
    double& out_dmin, double& out_dmax
) noexcept {
    const double ax = std::abs(cx - px);
    const double ay = std::abs(cy - py);
    const double lx = std::max(0.0, ax - hx);
    const double ly = std::max(0.0, ay - hy);
    out_dmin = std::hypot(lx, ly);
    out_dmax = std::hypot(ax + hx, ay + hy);
}

// Conservative anisotropic arc certified-valid check against a fixed host at origin (0, 0, 0).
// Checks: (1) collinear interior distances > 2r, (2) circle-circle intersections strictly outside
// at least one arc, (3) all 4 endpoints strictly separated (> 2r) from partner circle!
inline bool arc_aniso_certified_valid_host0(
    const KeyholeShape& sh,
    const Voxel& v,
    double hx, double hy, double ht, double guard
) noexcept {
    if (sh.closed) {
        double dmin = 0.0, dmax = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, 0.0, 0.0, dmin, dmax);
        return dmin > sh.r_pair_safe + guard;
    }
    const double R = sh.R_phys;
    const double h_xy = std::hypot(hx, hy);
    double dmin = 0.0, dmax = 0.0;
    box_point_dist_bounds(v.xc, v.yc, hx, hy, 0.0, 0.0, dmin, dmax);

    // 1. Collinear interior-interior distances: d and |d - 2*R|
    if (!(dmin > sh.two_r + guard)) return false;
    if (!(2.0 * R - dmax > sh.two_r + guard || dmin - 2.0 * R > sh.two_r + guard)) return false;

    // 2. Circle-circle intersections (if circles can intersect)
    const double ct = std::cos(v.tc), st = std::sin(v.tc);
    const Vec2 m1{1.0, 0.0};
    const Vec2 m2{ct, st};
    if (dmin <= 2.0 * R + guard) {
        if (!(dmin > h_xy + 1e-6 * R && dmax < 2.0 * R - 1e-6 * R)) return false;
        const double d_c = std::hypot(v.xc, v.yc);
        const double h = std::sqrt(std::max(0.0, R * R - 0.25 * d_c * d_c));
        const double k = h / d_c;
        const Vec2 mid{0.5 * v.xc, 0.5 * v.yc};
        const Vec2 perp{-k * v.yc, k * v.xc};
        const double dphi = h_xy / std::sqrt(dmin * dmin - h_xy * h_xy)
                          + h_xy / std::sqrt(4.0 * R * R - dmax * dmax)
                          + guard / R;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q{p.x - v.xc, p.y - v.yc};
            const bool out1 = (dot(p, m1) / R - dphi > sh.cos_alpha);
            const bool out2 = (dot(q, m2) / R - dphi - ht > sh.cos_alpha);
            if (!(out1 || out2)) return false;
        }
    }

    // 3. Host endpoints E1+, E1- strictly separated (> 2r) from Circle 2
    const double rp = sh.lens_r_plus + guard;
    const double rm = sh.lens_r_minus - guard;
    auto check_ep_to_c2 = [&](double ex, double ey) noexcept {
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, ex, ey, lo, hi);
        return (lo > rp) || (hi < rm);
    };
    if (!check_ep_to_c2(sh.xm, sh.e1y)) return false;
    if (!check_ep_to_c2(sh.xm, -sh.e1y)) return false;

    // 4. Moving endpoints E2+, E2- strictly separated (> 2r) from Circle 1 (centered at origin)
    const double rot_quad = 0.5 * R * ht * ht + guard;
    auto check_e2_to_c1 = [&](Vec2 e_loc) noexcept {
        const Vec2 e_rot = rot(e_loc, ct, st);
        const double ex_c = v.xc + e_rot.x;
        const double ey_c = v.yc + e_rot.y;
        const double ehx = hx + std::abs(e_rot.y) * ht + rot_quad;
        const double ehy = hy + std::abs(e_rot.x) * ht + rot_quad;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(ex_c, ey_c, ehx, ehy, 0.0, 0.0, lo, hi);
        return (lo > rp) || (hi < rm);
    };
    if (!check_e2_to_c1({sh.xm, sh.e1y})) return false;
    if (!check_e2_to_c1({sh.xm, -sh.e1y})) return false;
    return true;
}

// Conservative anisotropic arc dead check against fixed host at origin (0, 0, 0) using exact box-to-point
// bounds on all 4 endpoints (certifies endpoint falls in forbidden annulus [R-2r, R+2r] AND on partner arc).
inline bool arc_aniso_dead_host0(
    const KeyholeShape& sh,
    const Voxel& v,
    double hx, double hy, double ht, double guard
) noexcept {
    if (sh.closed) return false;
    const double R = sh.R_phys;
    const double h_xy = std::hypot(hx, hy);
    const double ct = std::cos(v.tc), st = std::sin(v.tc);
    const Vec2 m2{ct, st};
    const double rp = sh.lens_r_plus - guard;
    const double rm = sh.lens_r_minus + guard;

    // Host endpoints E1+, E1- vs moving Arc 2
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        const double ex = sh.xm, ey = sgn * sh.e1y;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, ex, ey, lo, hi);
        if (lo > rm && hi < rp) {
            const Vec2 w{ex - v.xc, ey - v.yc};
            const double dw = norm(w);
            if (dw > h_xy) {
                const double ang_err = h_xy / std::sqrt(dw * dw - h_xy * h_xy) + ht + guard / R;
                if (dot(w, m2) / dw + ang_err <= sh.cos_alpha) return true;
            }
        }
    }
    // Moving endpoints E2+, E2- vs host Arc 1 (m1 = (1, 0))
    const double rot_quad = 0.5 * R * ht * ht + guard;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        const Vec2 e_rot = rot({sh.xm, sgn * sh.e1y}, ct, st);
        const double ex_c = v.xc + e_rot.x;
        const double ey_c = v.yc + e_rot.y;
        const double ehx = hx + std::abs(e_rot.y) * ht + rot_quad;
        const double ehy = hy + std::abs(e_rot.x) * ht + rot_quad;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(ex_c, ey_c, ehx, ehy, 0.0, 0.0, lo, hi);
        if (lo > rm && hi < rp) {
            const double eh_xy = std::hypot(ehx, ehy);
            const double dw = std::hypot(ex_c, ey_c);
            if (dw > eh_xy) {
                const double ang_err = eh_xy / std::sqrt(dw * dw - eh_xy * eh_xy) + guard / R;
                if (ex_c / dw + ang_err <= sh.cos_alpha) return true;
            }
        }
    }
    return false;
}

// Isolated 2-body pocket Haar measure bracketing + Poisson clock verification
static int cmd_measure_pocket(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<JsonValue> rows;
    for (const auto& qj : cfg.at("queries").as_array()) {
        const auto& sh = smap.at(qj.at("shape_id").as_string());
        const double x_lo = qj.at("x_lo").as_double();
        const double x_hi = qj.at("x_hi").as_double();
        const double y_lo = qj.at("y_lo").as_double();
        const double y_hi = qj.at("y_hi").as_double();
        const double t_lo = qj.at("t_lo").as_double();
        const double t_hi = qj.at("t_hi").as_double();
        const int max_levels = qj.find("max_levels") ? static_cast<int>(qj.at("max_levels").as_int64()) : 30;
        const int n_clock_trials = qj.find("clock_trials") ? static_cast<int>(qj.at("clock_trials").as_int64()) : 0;
        const uint64_t seed = qj.find("seed") ? static_cast<uint64_t>(qj.at("seed").as_int64()) : 12345ULL;

        // Fixed host particle at origin (0, 0, 0)
        PlacedParticle host{};
        host.x = 0.0; host.y = 0.0; host.theta = 0.0;
        build_rotated_pose(sh, 0.0, host.pose);

        const double root_hx = 0.5 * (x_hi - x_lo);
        const double root_hy = 0.5 * (y_hi - y_lo);
        const double root_ht = 0.5 * (t_hi - t_lo);
        const Voxel root_v{0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.5 * (t_lo + t_hi)};

        auto vox_haar = [](double ahx, double ahy, double aht) noexcept {
            return (2.0 * ahx) * (2.0 * ahy) * (2.0 * aht) / TWO_PI;
        };

        auto classify_voxel = [&](const Voxel& v, double ahx, double ahy, double aht, double guard) noexcept -> int {
            // Returns: -1 = conservatively dead, +1 = conservatively 100% valid, 0 = boundary
            RotatedPose probe;
            build_rotated_pose(sh, v.tc, probe);
            const Vec2 shift{-v.xc, -v.yc};
            const double h_xy = std::hypot(ahx, ahy);
            const double ds = compute_delta_safe(sh, ahx, ahy, aht, guard);
            if (sh.kind == ShapeKind::ContinuousCArc) {
                if (particle_eliminates_voxel(sh, probe, host, shift, h_xy, aht, ds, guard)) return -1;
                if (arc_aniso_dead_host0(sh, v, ahx, ahy, aht, guard)) return -1;
                if (exact_arc_arc_dist(sh, probe, host.pose, shift) > sh.two_r + ds) return +1;
                if (arc_aniso_certified_valid_host0(sh, v, ahx, ahy, aht, guard)) return +1;
                return 0;
            } else {
                const double drot = sh.r_core_max * chord_upper(aht) + guard + sh.geom_guard;
                const double drot_safe = drot + roundoff(drot);
                if (square_aniso_eliminates_voxel(sh, probe, host.pose, shift, ahx, ahy, h_xy, drot_safe)) return -1;
                if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, probe, host.pose, shift, h_xy, aht, ds, guard)) return -1;
                if (square_aniso_certified_valid(sh, probe, host.pose, shift, ahx, ahy, h_xy, drot_safe)) return +1;
                return 0;
            }
        };

        // Memory-free adaptive recursive DFS splitting on largest normalized box fraction (hx/root_hx, hy/root_hy, ht/root_ht)
        double vol_valid = 0.0;
        double vol_boundary = 0.0;
        long long n_boundary_leaves = 0;
        int max_depth_hit = 0;

        auto dfs = [&](auto&& self, const Voxel& v, double ahx, double ahy, double aht, int depth) -> void {
            const double guard = (4.0 + depth) * std::numeric_limits<double>::epsilon() * (32.0 * sh.r_max);
            const int cls = classify_voxel(v, ahx, ahy, aht, guard);
            if (cls == -1) return;
            if (cls == +1) {
                vol_valid += vox_haar(ahx, ahy, aht);
                return;
            }
            if (depth >= max_levels) {
                vol_boundary += vox_haar(ahx, ahy, aht);
                ++n_boundary_leaves;
                if (depth > max_depth_hit) max_depth_hit = depth;
                return;
            }
            // Pick axis with largest relative width wrt pocket box (keeps natural anisotropic aspect ratio!)
            const double fx = ahx / root_hx;
            const double fy = ahy / root_hy;
            const double ft = aht / root_ht;
            int axis = 0;
            if (fy >= fx && fy >= ft) axis = 1;
            else if (ft >= fx && ft >= fy) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * ahx) : ahx;
            const double nhy = (axis == 1) ? (0.5 * ahy) : ahy;
            const double nht = (axis == 2) ? (0.5 * aht) : aht;
            for (int k = -1; k <= 1; k += 2) {
                Voxel cv = v;
                if (axis == 0) cv.xc += k * nhx;
                else if (axis == 1) cv.yc += k * nhy;
                else cv.tc += k * nht;
                self(self, cv, nhx, nhy, nht, depth + 1);
            }
        };

        dfs(dfs, root_v, root_hx, root_hy, root_ht, 0);

        const double vol_lower = vol_valid;
        const double vol_upper = vol_valid + vol_boundary;

        // Optional exact Poisson clock trials over a conservative equal-volume surviving superset
        double clock_inv_mean_tau = 0.0;
        if (n_clock_trials > 0) {
            double shx = root_hx, shy = root_hy, sht = root_ht;
            std::vector<Voxel> sup = {root_v};
            std::vector<Voxel> nsup;
            int slev = 0;
            while (!sup.empty() && slev < 24 && sup.size() < 4096) {
                const double fx = shx / root_hx, fy = shy / root_hy, ft = sht / root_ht;
                int axis = 0;
                if (fy >= fx && fy >= ft) axis = 1;
                else if (ft >= fx && ft >= fy) axis = 2;
                const double nhx = (axis == 0) ? (0.5 * shx) : shx;
                const double nhy = (axis == 1) ? (0.5 * shy) : shy;
                const double nht = (axis == 2) ? (0.5 * sht) : sht;
                const double guard = (4.0 + slev) * std::numeric_limits<double>::epsilon() * (32.0 * sh.r_max);
                nsup.clear();
                for (const auto& pv : sup) {
                    for (int k = -1; k <= 1; k += 2) {
                        Voxel cv = pv;
                        if (axis == 0) cv.xc += k * nhx;
                        else if (axis == 1) cv.yc += k * nhy;
                        else cv.tc += k * nht;
                        if (classify_voxel(cv, nhx, nhy, nht, guard) >= 0) nsup.push_back(cv);
                    }
                }
                sup.swap(nsup);
                shx = nhx; shy = nhy; sht = nht;
                ++slev;
            }
            if (!sup.empty()) {
                const double v_act = static_cast<double>(sup.size()) * vox_haar(shx, shy, sht);
                Rng64 rng(seed ^ 0xA5A5A5A55A5A5A5AULL);
                Rng64 trng(seed ^ 0x517CC1B727220A95ULL);
                double sum_tau = 0.0;
                RotatedPose pp;
                for (int tr = 0; tr < n_clock_trials; ++tr) {
                    double tau = 0.0;
                    while (true) {
                        const double u_exp = std::max(1e-16, 1.0 - trng.uniform01());
                        tau += (-std::log(u_exp)) / v_act;
                        const Voxel& v = sup[rng.uniform_u64(sup.size())];
                        const double x = v.xc + (2.0 * rng.uniform01() - 1.0) * shx;
                        const double y = v.yc + (2.0 * rng.uniform01() - 1.0) * shy;
                        const double th = v.tc + (2.0 * rng.uniform01() - 1.0) * sht;
                        build_rotated_pose(sh, th, pp);
                        if (!shapes_strictly_overlap(sh, pp, host.pose, {-x, -y})) break;
                    }
                    sum_tau += tau;
                }
                clock_inv_mean_tau = static_cast<double>(n_clock_trials) / sum_tau;
            }
        }

        std::map<std::string, JsonValue> row;
        row["shape_id"] = JsonValue::make_string(sh.id);
        row["levels"] = JsonValue::make_int(max_depth_hit);
        row["boundary_voxels"] = JsonValue::make_int(n_boundary_leaves);
        row["vol_lower"] = JsonValue::make_double(vol_lower);
        row["vol_upper"] = JsonValue::make_double(vol_upper);
        row["vol_mid"] = JsonValue::make_double(0.5 * (vol_lower + vol_upper));
        row["rel_gap"] = JsonValue::make_double(vol_lower > 0.0 ? (vol_boundary / vol_lower) : 1.0);
        if (n_clock_trials > 0) {
            row["clock_rate_est"] = JsonValue::make_double(clock_inv_mean_tau);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

static int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        shape_meta.push_back(shape_meta_json(sh));
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 128.0;
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        }
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* dlj = tj.find("dump_late_taus")) t.dump_late_taus = dlj->as_bool();
        if (const auto* lfj = tj.find("late_tau_frac")) t.late_tau_frac = lfj->as_double();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        tasks.push_back(std::move(t));
    }

    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(static_cast<size_t>(n_tasks));

    const auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        const auto& sh = smap.at(tasks[i].shape_id);
        results[i] = run_single_task(sh, tasks[i]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    uint64_t tot_pre_props = 0, tot_vox_props = 0, tot_crit_pruned = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0, n_overlap_fail = 0;

    std::vector<JsonValue> out_results;
    out_results.reserve(static_cast<size_t>(n_tasks));
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_crit_pruned += r.zero_measure_critical_pruned_leaves;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete") ++n_vox_inc;
        else if (r.endpoint_status == "rejection_stall") ++n_stall;
        if (r.overlap_pairs > 0 || r.endpoint_status == "overlap_audit_failed") ++n_overlap_fail;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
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
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["cover_checks"] = JsonValue::make_int(static_cast<long long>(r.cover_checks));
        obj["covered_voxels"] = JsonValue::make_int(static_cast<long long>(r.covered_voxels));
        obj["zero_measure_critical_pruned_leaves"] = JsonValue::make_int(static_cast<long long>(r.zero_measure_critical_pruned_leaves));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["tau_90"] = JsonValue::make_double(r.tau_90);
        obj["tau_95"] = JsonValue::make_double(r.tau_95);
        obj["tau_98"] = JsonValue::make_double(r.tau_98);
        obj["tau_99"] = JsonValue::make_double(r.tau_99);
        obj["tau_995"] = JsonValue::make_double(r.tau_995);
        obj["tau_last"] = JsonValue::make_double(r.tau_last);

        std::vector<JsonValue> tc;
        tc.reserve(r.tau_curve.size());
        for (const auto& [tm, cov] : r.tau_curve) {
            tc.push_back(JsonValue::make_array({JsonValue::make_double(tm), JsonValue::make_double(cov)}));
        }
        obj["tau_curve"] = JsonValue::make_array(std::move(tc));

        if (!r.late_insert_taus.empty()) {
            obj["late_tau_start_idx"] = JsonValue::make_int(r.late_tau_start_idx);
            std::vector<JsonValue> lt;
            lt.reserve(r.late_insert_taus.size());
            for (double tv : r.late_insert_taus) lt.push_back(JsonValue::make_double(tv));
            obj["late_insert_taus"] = JsonValue::make_array(std::move(lt));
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
        out_results.push_back(JsonValue::make_object(std::move(obj)));
    }

    std::map<std::string, JsonValue> summary;
    summary["workers"] = JsonValue::make_int(workers);
    summary["n_tasks"] = JsonValue::make_int(n_tasks);
    summary["batch_wall_s"] = JsonValue::make_double(batch_wall);
    summary["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    summary["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    summary["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    summary["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    summary["n_rejection_stall"] = JsonValue::make_int(n_stall);
    summary["n_overlap_fail"] = JsonValue::make_int(n_overlap_fail);
    summary["total_zero_measure_critical_pruned_leaves"] = JsonValue::make_int(static_cast<long long>(tot_crit_pruned));

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("exact_keyhole_rsa_cpp20");
    root["summary"] = JsonValue::make_object(std::move(summary));
    root["shapes"] = JsonValue::make_array(std::move(shape_meta));
    root["results"] = JsonValue::make_array(std::move(out_results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

} // namespace keyhole_rsa

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage:\n"
                      << "  exact_keyhole_rsa inspect-shapes <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa test-pairs <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa test-voxels <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa measure-pocket <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa run-batch <cfg.json> <out.json> [--workers N]\n";
            return 2;
        }
        const std::string cmd = argv[1];
        const std::string cfg = argv[2];
        const std::string out = argv[3];
        if (cmd == "inspect-shapes") return keyhole_rsa::cmd_inspect_shapes(cfg, out);
        if (cmd == "test-pairs") return keyhole_rsa::cmd_test_pairs(cfg, out);
        if (cmd == "test-voxels") return keyhole_rsa::cmd_test_voxels(cfg, out);
        if (cmd == "measure-pocket") return keyhole_rsa::cmd_measure_pocket(cfg, out);
        if (cmd == "run-batch") {
            int workers = keyhole_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i + 1 < argc; ++i) {
                if (std::string(argv[i]) == "--workers") {
                    workers = std::stoi(argv[i + 1]);
                }
            }
            return keyhole_rsa::cmd_run_batch(cfg, out, workers);
        }
        std::cerr << "Unknown command: " << cmd << "\n";
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
