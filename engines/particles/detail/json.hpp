#pragma once

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <ios>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace sphero_rsa {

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

} // namespace sphero_rsa
