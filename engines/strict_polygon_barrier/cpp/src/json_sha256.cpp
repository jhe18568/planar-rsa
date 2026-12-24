#include "strict_barrier/json_sha256.hpp"

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <stdexcept>

namespace strict_barrier {

int64_t JsonValue::as_int64() const {
    if (kind != Kind::Int) {
        throw std::invalid_argument("expected integer JSON value");
    }
    int64_t out = 0;
    auto [ptr, ec] = std::from_chars(str_val.data(), str_val.data() + str_val.size(), out);
    if (ec != std::errc{} || ptr != str_val.data() + str_val.size()) {
        throw std::invalid_argument("integer out of int64 range: " + str_val);
    }
    return out;
}

double JsonValue::as_double() const {
    if (kind == Kind::Double) return double_val;
    if (kind == Kind::Int) {
        mpz_class z(str_val);
        return z.get_d();
    }
    throw std::invalid_argument("expected numeric JSON value");
}

const std::string& JsonValue::as_string() const {
    if (kind != Kind::String) throw std::invalid_argument("expected JSON string");
    return str_val;
}

const std::vector<JsonValue>& JsonValue::as_array() const {
    if (kind != Kind::Array) throw std::invalid_argument("expected JSON array");
    return arr_val;
}

const std::map<std::string, JsonValue>& JsonValue::as_object() const {
    if (kind != Kind::Object) throw std::invalid_argument("expected JSON object");
    return obj_val;
}

const JsonValue* JsonValue::find(const std::string& key) const {
    if (kind != Kind::Object) return nullptr;
    auto it = obj_val.find(key);
    return (it == obj_val.end()) ? nullptr : &it->second;
}

const JsonValue& JsonValue::at(const std::string& key) const {
    const JsonValue* p = find(key);
    if (!p) throw std::invalid_argument("missing JSON key: " + key);
    return *p;
}

namespace {

class JsonParser {
public:
    explicit JsonParser(const std::string& s)
        : cur_(s.data()), end_(s.data() + s.size()) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (cur_ != end_) throw std::invalid_argument("trailing characters after JSON");
        return v;
    }

private:
    const char* cur_;
    const char* end_;

    void skip_ws() {
        while (cur_ < end_ &&
               (*cur_ == ' ' || *cur_ == '\n' || *cur_ == '\r' || *cur_ == '\t')) {
            ++cur_;
        }
    }

    char peek() const {
        if (cur_ >= end_) throw std::invalid_argument("unexpected end of JSON");
        return *cur_;
    }

    char get() {
        char c = peek();
        ++cur_;
        return c;
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (end_ - cur_ < 4) throw std::invalid_argument("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *cur_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::invalid_argument("invalid hex in unicode escape");
        }
        return v;
    }

    std::string parse_string_raw() {
        if (get() != '"') throw std::invalid_argument("expected '\"'");
        std::string out;
        while (cur_ < end_) {
            char c = *cur_++;
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && end_ - cur_ >= 2 &&
                            cur_[0] == '\\' && cur_[1] == 'u') {
                            cur_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default: throw std::invalid_argument("invalid string escape");
                }
            } else {
                const char* scan = cur_ - 1;
                while (cur_ < end_ && static_cast<unsigned char>(*cur_) >= 0x20 &&
                       *cur_ != '"' && *cur_ != '\\') {
                    ++cur_;
                }
                out.append(scan, static_cast<size_t>(cur_ - scan));
            }
        }
        throw std::invalid_argument("unterminated JSON string");
    }

    JsonValue parse_number() {
        const char* start = cur_;
        if (*cur_ == '-') ++cur_;
        if (cur_ >= end_) throw std::invalid_argument("invalid JSON number");
        if (*cur_ == '0') {
            ++cur_;
        } else if (*cur_ >= '1' && *cur_ <= '9') {
            while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        } else {
            throw std::invalid_argument("invalid JSON number start");
        }
        bool is_float = false;
        if (cur_ < end_ && *cur_ == '.') {
            is_float = true;
            ++cur_;
            if (cur_ >= end_ || *cur_ < '0' || *cur_ > '9') {
                throw std::invalid_argument("invalid fraction in JSON number");
            }
            while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        }
        if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
            is_float = true;
            ++cur_;
            if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-')) ++cur_;
            if (cur_ >= end_ || *cur_ < '0' || *cur_ > '9') {
                throw std::invalid_argument("invalid exponent in JSON number");
            }
            while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9') ++cur_;
        }
        if (!is_float) {
            return JsonValue::make_int_str(std::string(start, static_cast<size_t>(cur_ - start)));
        }
        double d = 0.0;
        auto [p, ec] = std::from_chars(start, cur_, d);
        if (ec != std::errc{} || p != cur_) {
            std::string tmp(start, static_cast<size_t>(cur_ - start));
            d = std::strtod(tmp.c_str(), nullptr);
        }
        return JsonValue::make_double(d);
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '"') return JsonValue::make_string(parse_string_raw());
        if (c == '{') {
            ++cur_;
            skip_ws();
            JsonValue obj = JsonValue::make_object();
            if (peek() == '}') {
                ++cur_;
                return obj;
            }
            while (true) {
                skip_ws();
                std::string k = parse_string_raw();
                skip_ws();
                if (get() != ':') throw std::invalid_argument("expected ':'");
                JsonValue val = parse_value();
                obj.obj_val.emplace(std::move(k), std::move(val));
                skip_ws();
                char sep = get();
                if (sep == '}') break;
                if (sep != ',') throw std::invalid_argument("expected ',' or '}'");
            }
            return obj;
        }
        if (c == '[') {
            ++cur_;
            skip_ws();
            JsonValue arr = JsonValue::make_array();
            if (peek() == ']') {
                ++cur_;
                return arr;
            }
            while (true) {
                arr.arr_val.push_back(parse_value());
                skip_ws();
                char sep = get();
                if (sep == ']') break;
                if (sep != ',') throw std::invalid_argument("expected ',' or ']'");
            }
            return arr;
        }
        if (c == 't') {
            if (end_ - cur_ < 4 || std::memcmp(cur_, "true", 4) != 0)
                throw std::invalid_argument("invalid literal");
            cur_ += 4;
            return JsonValue::make_bool(true);
        }
        if (c == 'f') {
            if (end_ - cur_ < 5 || std::memcmp(cur_, "false", 5) != 0)
                throw std::invalid_argument("invalid literal");
            cur_ += 5;
            return JsonValue::make_bool(false);
        }
        if (c == 'n') {
            if (end_ - cur_ < 4 || std::memcmp(cur_, "null", 4) != 0)
                throw std::invalid_argument("invalid literal");
            cur_ += 4;
            return JsonValue::make_null();
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::invalid_argument("unexpected JSON token");
    }
};

void escape_json_string(const std::string& s, std::string& out) {
    static constexpr char HEX[] = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out.append("\\\""); ++i; break;
            case '\\': out.append("\\\\"); ++i; break;
            case '\b': out.append("\\b"); ++i; break;
            case '\f': out.append("\\f"); ++i; break;
            case '\n': out.append("\\n"); ++i; break;
            case '\r': out.append("\\r"); ++i; break;
            case '\t': out.append("\\t"); ++i; break;
            default:
                if (c < 0x20) {
                    char buf[7] = {'\\', 'u', '0', '0', HEX[(c >> 4) & 0xf], HEX[c & 0xf], 0};
                    out.append(buf, 6);
                    ++i;
                } else if (c < 0x80) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                } else {
                    // Decode UTF-8 and emit \uXXXX matching Python json.dumps(ensure_ascii=True)
                    uint32_t cp = 0;
                    size_t advance = 1;
                    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                        cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
                        advance = 2;
                    } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                        cp = ((c & 0x0F) << 12) |
                             ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                             (static_cast<unsigned char>(s[i + 2]) & 0x3F);
                        advance = 3;
                    } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                        cp = ((c & 0x07) << 18) |
                             ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                             ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                             (static_cast<unsigned char>(s[i + 3]) & 0x3F);
                        advance = 4;
                    }
                    if (cp <= 0xFFFF) {
                        char buf[7] = {
                            '\\', 'u',
                            HEX[(cp >> 12) & 0xf], HEX[(cp >> 8) & 0xf],
                            HEX[(cp >> 4) & 0xf], HEX[cp & 0xf], 0};
                        out.append(buf, 6);
                    } else {
                        cp -= 0x10000;
                        uint32_t hi = 0xD800 + (cp >> 10);
                        uint32_t lo = 0xDC00 + (cp & 0x3FF);
                        char buf[13] = {
                            '\\', 'u', HEX[(hi >> 12) & 0xf], HEX[(hi >> 8) & 0xf],
                            HEX[(hi >> 4) & 0xf], HEX[hi & 0xf],
                            '\\', 'u', HEX[(lo >> 12) & 0xf], HEX[(lo >> 8) & 0xf],
                            HEX[(lo >> 4) & 0xf], HEX[lo & 0xf], 0};
                        out.append(buf, 12);
                    }
                    i += advance;
                }
        }
    }
    out.push_back('"');
}

}  // namespace

JsonValue parse_json(const std::string& text) {
    JsonParser p(text);
    return p.parse();
}

JsonValue read_json_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("failed to open JSON file: " + path);
    auto sz = ifs.tellg();
    std::string data(static_cast<size_t>(sz), '\0');
    ifs.seekg(0);
    if (sz > 0 && !ifs.read(data.data(), sz)) {
        throw std::runtime_error("failed to read JSON file: " + path);
    }
    return parse_json(data);
}

void dump_json_compact(const JsonValue& v, std::string& out) {
    switch (v.kind) {
        case JsonValue::Kind::Null:
            out.append("null");
            break;
        case JsonValue::Kind::Bool:
            out.append(v.bool_val ? "true" : "false");
            break;
        case JsonValue::Kind::Int:
            out.append(v.str_val);
            break;
        case JsonValue::Kind::Double: {
            if (!std::isfinite(v.double_val)) {
                throw std::invalid_argument("non-finite double in JSON");
            }
            char buf[64];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.double_val,
                                           std::chars_format::general, 17);
            if (ec == std::errc{}) {
                out.append(buf, static_cast<size_t>(ptr - buf));
            } else {
                std::ostringstream oss;
                oss << v.double_val;
                out.append(oss.str());
            }
            break;
        }
        case JsonValue::Kind::String:
            escape_json_string(v.str_val, out);
            break;
        case JsonValue::Kind::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                dump_json_compact(v.arr_val[i], out);
            }
            out.push_back(']');
            break;
        case JsonValue::Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, val] : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                escape_json_string(k, out);
                out.push_back(':');
                dump_json_compact(val, out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string dumps_json_compact(const JsonValue& v) {
    std::string out;
    out.reserve(4096);
    dump_json_compact(v, out);
    return out;
}

namespace {

void dump_charts_array_parallel(const JsonValue& charts_v, std::string& out, int n_threads) {
    if (!charts_v.is_array() || charts_v.arr_val.size() != 2 ||
        !charts_v.arr_val[0].is_array() || !charts_v.arr_val[1].is_array() ||
        n_threads <= 1) {
        dump_json_compact(charts_v, out);
        return;
    }
    const auto& b0 = charts_v.arr_val[0].arr_val;
    const auto& b1 = charts_v.arr_val[1].arr_val;
    const size_t n0 = b0.size();
    const size_t n1 = b1.size();
    const size_t total = n0 + n1;
    if (total < 4) {
        dump_json_compact(charts_v, out);
        return;
    }
    std::vector<std::string> tile_strs(total);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (size_t idx = 0; idx < total; ++idx) {
        const JsonValue& tv = (idx < n0) ? b0[idx] : b1[idx - n0];
        std::string s;
        s.reserve(256);
        dump_json_compact(tv, s);
        tile_strs[idx] = std::move(s);
    }
    size_t extra_bytes = 6 + total;
    for (const auto& s : tile_strs) extra_bytes += s.size();
    out.reserve(out.size() + extra_bytes);
    out.append("[[");
    for (size_t i = 0; i < n0; ++i) {
        if (i) out.push_back(',');
        out.append(tile_strs[i]);
    }
    out.append("],[");
    for (size_t i = 0; i < n1; ++i) {
        if (i) out.push_back(',');
        out.append(tile_strs[n0 + i]);
    }
    out.append("]]");
}

void dump_json_compact_par_impl(const JsonValue& v, std::string& out, int n_threads) {
    if (v.kind != JsonValue::Kind::Object || n_threads <= 1) {
        dump_json_compact(v, out);
        return;
    }
    out.push_back('{');
    bool first = true;
    for (const auto& [k, val] : v.obj_val) {
        if (!first) out.push_back(',');
        first = false;
        escape_json_string(k, out);
        out.push_back(':');
        if (k == "charts" || k == "closed_charts") {
            dump_charts_array_parallel(val, out, n_threads);
        } else if (k == "strict_certificate" || k == "terminal_certificate" || k == "certificate") {
            dump_json_compact_par_impl(val, out, n_threads);
        } else {
            dump_json_compact(val, out);
        }
    }
    out.push_back('}');
}

}  // namespace

std::string dumps_json_compact_parallel(const JsonValue& v, int workers) {
    int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    if (n_threads <= 1) return dumps_json_compact(v);
    std::string out;
    out.reserve(4096);
    dump_json_compact_par_impl(v, out, n_threads);
    return out;
}

void write_json_file(const std::string& path, const JsonValue& v, bool trailing_newline) {
    std::string data = dumps_json_compact(v);
    if (trailing_newline) data.push_back('\n');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("failed to open output file: " + path);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!ofs) throw std::runtime_error("failed to write output file: " + path);
}

std::string sha256_hex(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
        0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
        0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
        0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
        0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32 - n)); };

    std::array<uint32_t, 8> h = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    size_t rem = len % 64;
    size_t padded_len = len + 1 + ((55 >= rem) ? (55 - rem) : (64 + 55 - rem)) + 8;
    std::vector<uint8_t> buf(padded_len, 0);
    if (len > 0) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    for (int i = 0; i < 8; ++i) {
        buf[padded_len - 1 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFU);
    }

    uint32_t w[64];
    for (size_t off = 0; off < padded_len; off += 64) {
        for (int i = 0; i < 16; ++i) {
            size_t p = off + static_cast<size_t>(i) * 4;
            w[i] = (static_cast<uint32_t>(buf[p]) << 24) |
                   (static_cast<uint32_t>(buf[p + 1]) << 16) |
                   (static_cast<uint32_t>(buf[p + 2]) << 8) |
                   static_cast<uint32_t>(buf[p + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static constexpr char HEX[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 8; ++b) {
            out[static_cast<size_t>(i * 8 + (7 - b))] = HEX[(h[i] >> (b * 4)) & 0xF];
        }
    }
    return out;
}

std::string canonical_json_sha256(const JsonValue& v) {
    std::string canonical = dumps_json_compact(v);
    return sha256_hex(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size());
}

mpq_class json_to_mpq(const JsonValue& v) {
    if (v.kind == JsonValue::Kind::Int) {
        return mpq_class(mpz_class(v.str_val), mpz_class(1));
    }
    if (v.kind == JsonValue::Kind::String) {
        const std::string& s = v.str_val;
        if (s.empty()) throw std::invalid_argument("empty scalar string");
        size_t slash = s.find('/');
        if (slash == std::string::npos) {
            if (s.find('.') != std::string::npos || s.find('e') != std::string::npos ||
                s.find('E') != std::string::npos) {
                throw std::invalid_argument("float formatting unsupported in exact scalar: " + s);
            }
            mpz_class n(s);
            return mpq_class(n, mpz_class(1));
        }
        std::string ns = s.substr(0, slash);
        std::string ds = s.substr(slash + 1);
        if (ns.empty() || ds.empty() || ds.find('/') != std::string::npos) {
            throw std::invalid_argument("invalid fraction string: " + s);
        }
        mpq_class q{mpz_class(ns), mpz_class(ds)};
        if (q.get_den() == 0) throw std::invalid_argument("zero denominator");
        q.canonicalize();
        return q;
    }
    throw std::invalid_argument("expected integer or exact rational string");
}

std::string mpq_to_str(const mpq_class& q) {
    return q.get_str();
}

JsonValue mpq_to_json(const mpq_class& q) {
    return JsonValue::make_string(q.get_str());
}

}  // namespace strict_barrier
