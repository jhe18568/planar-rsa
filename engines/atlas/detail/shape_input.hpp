#pragma once

#include "json.hpp"
#include "union_shape.hpp"

#include <stdexcept>
#include <string>

namespace nonconvex_rsa {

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

} // namespace nonconvex_rsa
