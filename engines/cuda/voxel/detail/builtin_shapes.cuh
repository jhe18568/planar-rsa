#pragma once

#if !defined(__CUDA_ARCH__)

#include "arc_builder.cuh"
#include "union_builder.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

// --- Public Built-in Exact Shape Constructors (Zero Python!) ---

// 1. Exact unit-area Disk (Mode A, is_centered_disk = 1)
inline Shape2D make_disk(const std::string& id = "disk") {
    return detail_host::build_disk_hull_arc_shape(id, {{0.0, 0.0, 1.0 / std::sqrt(VX_PI)}});
}

// 2. Exact Ciesla-Kozubek-Kubala uniform rounded isosceles triangle (H/W=1.40, r/W=0.25, outer conv)
inline Shape2D make_ckk_hw140_r025(const std::string& id = "ckk_hw140_r025") {
    const double W = 2.0, H = 2.8, r = 0.5;
    const double b = W - 2.0 * r; // 1.0
    const double h = H - 2.0 * r; // 1.8
    return detail_host::build_disk_hull_arc_shape(
        id, {{-0.5 * b, 0.0, r}, {0.5 * b, 0.0, r}, {0.0, h, r}}
    );
}

// 3. Exact 6-arc curved-flank bowed-base sharpened-apex triangle w2a_rt0.44_ds0.04_db0.22
inline Shape2D make_w2a_rt044_ds004_db022(const std::string& id = "w2a_rt0.44_ds0.04_db0.22") {
    return detail_host::build_var_curv_triangle(id, 0.271, 0.50, 0.44, 1.87, 0.04, 0.22);
}

// 4. Exact 8-raw-arc (10 compiled arcs) ogive-apex variable-curvature champion vc8_apex_ogive_c28_s58
inline Shape2D make_vc8_apex_ogive_c28_s58(const std::string& id = "vc8_apex_ogive_c28_s58") {
    return detail_host::build_var_curv_triangle(id, 0.271, 0.50, 0.58, 1.87, 0.04, 0.22, 0.45, 0.28);
}

// 5. General spheropolygon / polygon in Mode A (ArcSpline)
inline Shape2D make_spheropolygon_arc(
    const std::string& id,
    const std::vector<Vec2>& verts,
    double radius = 0.0
) {
    std::vector<std::array<double, 3>> disks;
    disks.reserve(verts.size());
    for (const auto& v : verts) disks.push_back({v.x, v.y, std::max(0.0, radius)});
    return detail_host::build_disk_hull_arc_shape(id, disks);
}

// 6. Exact smooth capsule E8 C-ring (R_over_r, q = w_over_t, n_seg <= 160; q <= 0 -> closed ring!)
inline Shape2D make_c_ring(
    const std::string& id,
    double R_over_r,
    double w_over_t,
    int n_seg = 36
) {
    if (n_seg < 3 || n_seg > MAX_PRIMS) throw std::runtime_error("C-ring n_seg out of [3, 160]");
    const double R = R_over_r;
    const double r = 1.0;
    std::vector<detail_host::HostPrim> prims;
    prims.reserve(static_cast<size_t>(n_seg));
    if (w_over_t <= 0.0) {
        std::vector<Vec2> pts(static_cast<size_t>(n_seg));
        for (int k = 0; k < n_seg; ++k) {
            const double ang = VX_TWO_PI * static_cast<double>(k) / static_cast<double>(n_seg);
            pts[k] = {R * std::cos(ang), R * std::sin(ang)};
        }
        for (int k = 0; k < n_seg; ++k) {
            detail_host::HostPrim p;
            p.kind = PrimKind::Capsule;
            p.r = r;
            p.nv = 2;
            p.v[0] = pts[k];
            p.v[1] = pts[(k + 1) % n_seg];
            prims.push_back(p);
        }
    } else {
        const double sin_a = std::min(0.992, (1.0 + w_over_t) / R);
        const double alpha = std::asin(sin_a);
        const double arc_span = 2.0 * (VX_PI - alpha);
        std::vector<Vec2> pts(static_cast<size_t>(n_seg + 1));
        for (int k = 0; k <= n_seg; ++k) {
            const double ang = alpha + arc_span * static_cast<double>(k) / static_cast<double>(n_seg);
            pts[k] = {R * std::cos(ang), R * std::sin(ang)};
        }
        for (int k = 0; k < n_seg; ++k) {
            detail_host::HostPrim p;
            p.kind = PrimKind::Capsule;
            p.r = r;
            p.nv = 2;
            p.v[0] = pts[k];
            p.v[1] = pts[k + 1];
            prims.push_back(p);
        }
    }
    return detail_host::compile_primitive_union(id, std::move(prims), true, VX_TWO_PI);
}

// 7. Exact Unit Square [-1/2, 1/2]^2 (Mode B, 100% exact binary64 dyadic vertices!)
inline Shape2D make_unit_square(const std::string& id = "unit_square") {
    detail_host::HostPrim p;
    p.kind = PrimKind::Poly;
    p.r = 0.0;
    p.nv = 4;
    p.v[0] = {-0.5, -0.5};
    p.v[1] = {0.5, -0.5};
    p.v[2] = {0.5, 0.5};
    p.v[3] = {-0.5, 0.5};
    return detail_host::compile_primitive_union(id, {p}, false, VX_HALF_PI, true);
}

// 8. Exact single capsule (stadium, aspect ratio = L_core / (2*r) + 1)
inline Shape2D make_capsule_stadium(const std::string& id, double ar = 2.0) {
    if (ar < 1.0) ar = 1.0;
    const double r = 1.0;
    const double half_L = (ar - 1.0) * r;
    detail_host::HostPrim p;
    p.kind = (half_L > 1e-12) ? PrimKind::Capsule : PrimKind::Disk;
    p.r = r;
    p.nv = (half_L > 1e-12) ? 2 : 1;
    p.v[0] = {-half_L, 0.0};
    p.v[1] = {half_L, 0.0};
    return detail_host::compile_primitive_union(id, {p}, true, VX_PI, true);
}

// 9. Exact T10 Iso-Hadwiger + Iso-All-Radial-Moments Twin Polygons (Mode B)
//    Pair 1: iso_rad_8_15_D2 vs iso_rad_8_15_C4 (X=16/28, p=8/28, q=15/28; A=1, P=26/7)
//    Pair 2: iso_inertia_D2  vs iso_inertia_C4  (X=35/58, p=24/58, q=32/58; A=1, P=108/29)
inline Shape2D make_t10_iso_radial_8_15(bool c4_variant, const std::string& id = "") {
    const double X = 16.0 / 28.0, p = 8.0 / 28.0, q = 15.0 / 28.0;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    if (!c4_variant) {
        pr.v[0] = {X - p, -X}; pr.v[1] = {X, -(X - q)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - p), X}; pr.v[5] = {-X, X - q}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    } else {
        pr.v[0] = {X - q, -X}; pr.v[1] = {X, -(X - p)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - q), X}; pr.v[5] = {-X, X - p}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    }
    const std::string name = id.empty() ? (c4_variant ? "iso_rad_8_15_C4" : "iso_rad_8_15_D2") : id;
    return detail_host::compile_primitive_union(name, {pr}, false, c4_variant ? VX_HALF_PI : VX_PI, true);
}

inline Shape2D make_t10_iso_inertia(bool c4_variant, const std::string& id = "") {
    const double X = 35.0 / 58.0, p = 24.0 / 58.0, q = 32.0 / 58.0;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    if (!c4_variant) {
        pr.v[0] = {X - p, -X}; pr.v[1] = {X, -(X - q)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - p), X}; pr.v[5] = {-X, X - q}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    } else {
        pr.v[0] = {X - q, -X}; pr.v[1] = {X, -(X - p)}; pr.v[2] = {X, X - q}; pr.v[3] = {X - p, X};
        pr.v[4] = {-(X - q), X}; pr.v[5] = {-X, X - p}; pr.v[6] = {-X, -(X - q)}; pr.v[7] = {-(X - p), -X};
    }
    const std::string name = id.empty() ? (c4_variant ? "iso_inertia_C4" : "iso_inertia_D2") : id;
    return detail_host::compile_primitive_union(name, {pr}, false, c4_variant ? VX_HALF_PI : VX_PI, true);
}

// 10. Exact T10 Iso-Hadwiger Octagon K_oct(u) (u > 2; A=1, P=4)
inline Shape2D make_t10_oct_u(double u, const std::string& id = "") {
    if (u <= 2.0) throw std::runtime_error("K_oct(u) requires u > 2");
    const double t = 1.0 / (u * u + 5.0);
    const double X = 0.5 * (1.0 + 2.0 * (u + 1.0) * t);
    const double Y = 0.5 * (1.0 - 2.0 * (u - 1.0) * t);
    const double p = 3.0 * t, q = 4.0 * t;
    detail_host::HostPrim pr;
    pr.kind = PrimKind::Poly;
    pr.r = 0.0;
    pr.nv = 8;
    pr.v[0] = {X - p, -Y}; pr.v[1] = {X, -(Y - q)}; pr.v[2] = {X, Y - q}; pr.v[3] = {X - p, Y};
    pr.v[4] = {-(X - p), Y}; pr.v[5] = {-X, Y - q}; pr.v[6] = {-X, -(Y - q)}; pr.v[7] = {-(X - p), -Y};
    const std::string name = id.empty() ? ("t10_oct_u" + std::to_string(u)) : id;
    return detail_host::compile_primitive_union(name, {pr}, false, VX_PI, true);
}

// Built-in shape lookup by canonical name (also supports "c_ring:2.8:1.005:36", "capsule:2.0", etc.)
inline Shape2D make_builtin_shape(const std::string& spec) {
    if (spec == "disk") return make_disk();
    if (spec == "unit_square" || spec == "square") return make_unit_square();
    if (spec == "ckk_hw140_r025" || spec == "ckk") return make_ckk_hw140_r025();
    if (spec == "w2a_rt0.44_ds0.04_db0.22" || spec == "w2a") return make_w2a_rt044_ds004_db022();
    if (spec == "vc8_apex_ogive_c28_s58" || spec == "vc8") return make_vc8_apex_ogive_c28_s58();
    if (spec == "iso_rad_8_15_D2") return make_t10_iso_radial_8_15(false);
    if (spec == "iso_rad_8_15_C4") return make_t10_iso_radial_8_15(true);
    if (spec == "iso_inertia_D2") return make_t10_iso_inertia(false);
    if (spec == "iso_inertia_C4") return make_t10_iso_inertia(true);
    if (spec.rfind("c_ring:", 0) == 0) {
        // Format: c_ring:<R_over_r>:<w_over_t>:<n_seg>
        std::vector<std::string> parts;
        std::stringstream ss(spec.substr(7));
        std::string tok;
        while (std::getline(ss, tok, ':')) parts.push_back(tok);
        if (parts.size() < 2) throw std::runtime_error("Bad c_ring spec: " + spec);
        const double Rr = std::stod(parts[0]);
        const double wt = std::stod(parts[1]);
        const int nseg = (parts.size() >= 3) ? std::stoi(parts[2]) : 36;
        return make_c_ring(spec, Rr, wt, nseg);
    }
    if (spec.rfind("capsule:", 0) == 0) {
        return make_capsule_stadium(spec, std::stod(spec.substr(8)));
    }
    if (spec.rfind("t10_oct:", 0) == 0) {
        return make_t10_oct_u(std::stod(spec.substr(8)), spec);
    }
    throw std::runtime_error("Unknown built-in shape spec: " + spec);
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
