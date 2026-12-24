#pragma once

#include <cstdint>
#include <gmpxx.h>
#include <map>
#include <string>
#include <vector>

namespace strict_barrier {

struct JsonValue {
    enum class Kind : uint8_t {
        Null = 0,
        Bool = 1,
        Int = 2,
        Double = 3,
        String = 4,
        Array = 5,
        Object = 6
    };

    Kind kind = Kind::Null;
    bool bool_val = false;
    double double_val = 0.0;
    std::string str_val;  // used for String and exact arbitrary-precision canonical Int token
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;  // lexicographically sorted keys

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) {
        JsonValue v;
        v.kind = Kind::Bool;
        v.bool_val = b;
        return v;
    }
    static JsonValue make_int(int64_t x) {
        JsonValue v;
        v.kind = Kind::Int;
        v.str_val = std::to_string(x);
        return v;
    }
    static JsonValue make_int_str(std::string dec) {
        JsonValue v;
        v.kind = Kind::Int;
        v.str_val = std::move(dec);
        return v;
    }
    static JsonValue make_double(double d) {
        JsonValue v;
        v.kind = Kind::Double;
        v.double_val = d;
        return v;
    }
    static JsonValue make_string(std::string s) {
        JsonValue v;
        v.kind = Kind::String;
        v.str_val = std::move(s);
        return v;
    }
    static JsonValue make_array(std::vector<JsonValue> a = {}) {
        JsonValue v;
        v.kind = Kind::Array;
        v.arr_val = std::move(a);
        return v;
    }
    static JsonValue make_object(std::map<std::string, JsonValue> o = {}) {
        JsonValue v;
        v.kind = Kind::Object;
        v.obj_val = std::move(o);
        return v;
    }

    bool is_null() const noexcept { return kind == Kind::Null; }
    bool is_bool() const noexcept { return kind == Kind::Bool; }
    bool is_int() const noexcept { return kind == Kind::Int; }
    bool is_number() const noexcept { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_array() const noexcept { return kind == Kind::Array; }
    bool is_object() const noexcept { return kind == Kind::Object; }

    int64_t as_int64() const;
    double as_double() const;
    const std::string& as_string() const;
    const std::vector<JsonValue>& as_array() const;
    const std::map<std::string, JsonValue>& as_object() const;
    const JsonValue* find(const std::string& key) const;
    const JsonValue& at(const std::string& key) const;

    bool operator==(const JsonValue& o) const = default;
};

JsonValue parse_json(const std::string& text);
JsonValue read_json_file(const std::string& path);
void dump_json_compact(const JsonValue& v, std::string& out);
std::string dumps_json_compact(const JsonValue& v);
std::string dumps_json_compact_parallel(const JsonValue& v, int workers = 0);
void write_json_file(const std::string& path, const JsonValue& v, bool trailing_newline = true);

// Canonical Python-identical sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")))
std::string sha256_hex(const uint8_t* data, size_t len);
std::string canonical_json_sha256(const JsonValue& v);

// Exact rational conversion matching arithmetic.scalar (for field=None) & JSON round-trip.
mpq_class json_to_mpq(const JsonValue& v);
std::string mpq_to_str(const mpq_class& q);
JsonValue mpq_to_json(const mpq_class& q);

}  // namespace strict_barrier
