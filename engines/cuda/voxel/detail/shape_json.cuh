#pragma once

#if !defined(__CUDA_ARCH__)

#include "builtin_shapes.cuh"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

// ============================================================================
// Minimal Zero-Dependency JSON Loader for Arbitrary Shape2D Definitions
// ============================================================================

namespace json_min {

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    const Value* find(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    const Value& at(const std::string& k) const {
        const Value* p = find(k);
        if (!p) throw std::runtime_error("Missing JSON key: " + k);
        return *p;
    }
    double as_double() const {
        if (kind != Kind::Number) throw std::runtime_error("Expected JSON number");
        return num;
    }
    bool as_bool() const {
        if (kind != Kind::Bool) throw std::runtime_error("Expected JSON bool");
        return b;
    }
    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("Expected JSON string");
        return str;
    }
    const std::vector<Value>& as_array() const {
        if (kind != Kind::Array) throw std::runtime_error("Expected JSON array");
        return arr;
    }
};

struct Parser {
    const std::string& s;
    size_t pos = 0;
    void ws() { while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos; }
    char peek() { ws(); if (pos >= s.size()) throw std::runtime_error("EOF in JSON"); return s[pos]; }
    char get() { const char c = peek(); ++pos; return c; }
    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\' && pos < s.size()) {
                const char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }
    Value parse() {
        const char c = peek();
        if (c == '"') { Value v; v.kind = Value::Kind::String; v.str = parse_str(); return v; }
        if (c == '{') {
            ++pos; Value v; v.kind = Value::Kind::Object;
            if (peek() == '}') { ++pos; return v; }
            while (true) {
                std::string k = parse_str();
                if (get() != ':') throw std::runtime_error("Expected ':'");
                v.obj.emplace(std::move(k), parse());
                const char nxt = get();
                if (nxt == '}') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos; Value v; v.kind = Value::Kind::Array;
            if (peek() == ']') { ++pos; return v; }
            while (true) {
                v.arr.push_back(parse());
                const char nxt = get();
                if (nxt == ']') break;
                if (nxt != ',') throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0) { pos += 4; Value v; v.kind = Value::Kind::Bool; v.b = true; return v; }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; Value v; v.kind = Value::Kind::Bool; v.b = false; return v; }
        if (c == 'n' && s.compare(pos, 4, "null") == 0) { pos += 4; return Value{}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const size_t st = pos;
            if (s[pos] == '-') ++pos;
            while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                                      s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
                                      s[pos] == '+' || s[pos] == '-')) {
                if ((s[pos] == '+' || s[pos] == '-') && pos > st && s[pos - 1] != 'e' && s[pos - 1] != 'E') break;
                ++pos;
            }
            Value v; v.kind = Value::Kind::Number; v.num = std::stod(s.substr(st, pos - st)); return v;
        }
        throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
    }
};

} // namespace json_min

inline const std::vector<json_min::Value>& polygon_vertices(const json_min::Value& value) {
    const auto& vertices = value.as_array();
    if (vertices.size() < 3 || vertices.size() > MAX_SINGLE_POLY_VERTS)
        throw std::runtime_error("Polygon vertex count out of [3, 64]");
    return vertices;
}

inline Shape2D parse_shape_json_string(const std::string& json_text) {
    json_min::Parser p{json_text, 0};
    const auto j = p.parse();
    const std::string id = j.find("id") ? j.at("id").as_string() : "json_shape";
    const std::string kind = j.at("kind").as_string();
    const double req_per = j.find("theta_period") ? j.at("theta_period").as_double() : VX_TWO_PI;
    const bool norm_area = j.find("normalize_area") ? j.at("normalize_area").as_bool() : true;

    if (kind == "builtin") return make_builtin_shape(j.at("name").as_string());
    if (kind == "disk") {
        if (req_per != VX_TWO_PI) {
            if (!std::isfinite(req_per) || !(req_per > 0.0)) {
                throw std::runtime_error("Invalid theta_period for disk " + id);
            }
            const double order_d = std::round(VX_TWO_PI / req_per);
            if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 && req_per == VX_TWO_PI / order_d)) {
                throw std::runtime_error("Invalid non-canonical theta_period for disk " + id);
            }
        }
        return make_disk(id);
    }
    if (kind == "c_ring") {
        const double Rr = j.at("R_over_r").as_double();
        const double wt = j.at("w_over_t").as_double();
        const int nseg = j.find("n_seg") ? static_cast<int>(j.at("n_seg").as_double()) : 36;
        return make_c_ring(id, Rr, wt, nseg);
    }
    if (kind == "arc_spline") {
        std::vector<detail_host::RawArc> raw;
        for (const auto& ap : j.at("arcs").as_array()) {
            const auto& a = ap.as_array();
            raw.push_back({a.at(0).as_double(), a.at(1).as_double(), a.at(2).as_double(), a.at(3).as_double(), a.at(4).as_double()});
        }
        return detail_host::finalize_arc_body(id, std::move(raw), false, req_per, norm_area);
    }
    if (kind == "disk_hull") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& dp : j.at("disks").as_array()) {
            const auto& a = dp.as_array();
            disks.push_back({a.at(0).as_double(), a.at(1).as_double(), a.at(2).as_double()});
        }
        return detail_host::build_disk_hull_arc_shape(id, disks, req_per);
    }
    if (kind == "spheropolygon" || kind == "polygon") {
        const double r = (kind == "spheropolygon" && j.find("radius")) ? j.at("radius").as_double() : 0.0;
        const bool as_union = j.find("as_union") ? j.at("as_union").as_bool() : (r == 0.0);
        if (!as_union) {
            std::vector<Vec2> verts;
            for (const auto& vp : polygon_vertices(j.at("vertices"))) {
                const auto& a = vp.as_array();
                verts.push_back({a.at(0).as_double(), a.at(1).as_double()});
            }
            if (req_per != VX_TWO_PI) {
                throw std::runtime_error("ArcSpline spheropolygon " + id + " requires theta_period == TWO_PI");
            }
            return make_spheropolygon_arc(id, verts, r);
        }
        detail_host::HostPrim pr;
        pr.kind = PrimKind::Poly;
        pr.r = r;
        const auto& vs = polygon_vertices(j.at("vertices"));
        pr.nv = static_cast<int>(vs.size());
        for (int i = 0; i < pr.nv; ++i) {
            pr.v[i] = {vs[i].as_array().at(0).as_double(), vs[i].as_array().at(1).as_double()};
        }
        return detail_host::compile_primitive_union(id, {pr}, norm_area, req_per);
    }
    if (kind == "union" || kind == "primitives") {
        std::vector<detail_host::HostPrim> prims;
        for (const auto& pj : j.at("primitives").as_array()) {
            const std::string pk = pj.at("kind").as_string();
            detail_host::HostPrim pr;
            if (pk == "disk") {
                pr.kind = PrimKind::Disk; pr.nv = 1;
                pr.v[0] = {pj.at("x").as_double(), pj.at("y").as_double()};
                pr.r = pj.at("r").as_double();
            } else if (pk == "capsule") {
                pr.kind = PrimKind::Capsule; pr.nv = 2;
                pr.v[0] = {pj.at("x0").as_double(), pj.at("y0").as_double()};
                pr.v[1] = {pj.at("x1").as_double(), pj.at("y1").as_double()};
                pr.r = pj.at("r").as_double();
            } else if (pk == "poly" || pk == "spheropolygon") {
                pr.kind = PrimKind::Poly;
                const auto& vs = polygon_vertices(pj.at("vertices"));
                pr.nv = static_cast<int>(vs.size());
                for (int i = 0; i < pr.nv; ++i) {
                    pr.v[i] = {vs[i].as_array().at(0).as_double(), vs[i].as_array().at(1).as_double()};
                }
                pr.r = pj.find("r") ? pj.at("r").as_double() : 0.0;
            } else {
                throw std::runtime_error("Unknown primitive kind in JSON: " + pk);
            }
            prims.push_back(pr);
        }
        return detail_host::compile_primitive_union(id, std::move(prims), norm_area, req_per);
    }
    throw std::runtime_error("Unknown Shape2D JSON kind: " + kind);
}

inline Shape2D load_shape_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open shape JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_shape_json_string(oss.str());
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
