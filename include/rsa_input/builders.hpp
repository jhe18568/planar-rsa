#pragma once

#include "arcs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_input {

namespace detail {

inline ParticleGeometry finalize_polygon_or_union(
    const std::string& id,
    const std::vector<Vec2>& raw_ccw,
    ApproxReport report
) {
    const PolyMoments m = compute_poly_moments(raw_ccw);
    const std::vector<Vec2> norm = normalize_poly(raw_ccw, m.signed_area, m.centroid);
    double rmax = 0.0;
    for (const auto& p : norm) rmax = std::max(rmax, std::hypot(p.x, p.y));

    ParticleGeometry g;
    g.id = id.empty() ? "polygon" : id;
    g.raw_area = m.signed_area;
    g.raw_centroid = m.centroid;
    g.norm_perimeter = m.perimeter / std::sqrt(m.signed_area);
    g.norm_r_max = rmax;

    if (is_strictly_convex_ccw(norm)) {
        g.kind = GeometryKind::Polygon;
        g.is_convex = true;
        g.vertices = raw_ccw;
        g.verified_dyadic_symmetry = detect_exact_dyadic_symmetry_verts(raw_ccw);
        report.n_pieces = 1;
        report.total_poly_verts = static_cast<int>(raw_ccw.size());
        // Only compute Gauss-map arc count if polygon could target particles CPU
        if (raw_ccw.size() <= static_cast<size_t>(kParticlesMaxCompiledArcs)) {
            report.n_compiled_arcs = count_compiled_arcs_for_polygon(norm, 0.0);
        } else {
            report.n_compiled_arcs = static_cast<int>(raw_ccw.size()) + 1;
        }
        g.report = std::move(report);
        return g;
    }

    // Nonconvex simple polygon -> exact convex decomposition (NEVER convex hull!)
    const auto pieces = decompose_simple_polygon_convex(raw_ccw, kAtlasMaxSinglePolyVerts);
    g.kind = GeometryKind::PrimitiveUnion;
    g.is_convex = false;
    g.primitives.reserve(pieces.size());
    int tot_v = 0;
    for (const auto& pc : pieces) {
        tot_v += static_cast<int>(pc.size());
        g.primitives.push_back(Primitive::poly(pc, 0.0));
    }
    g.verified_dyadic_symmetry = detect_exact_dyadic_symmetry_prims(g.primitives);
    report.n_pieces = static_cast<int>(pieces.size());
    report.total_poly_verts = tot_v;
    report.n_compiled_arcs = 0;
    g.report = std::move(report);
    return g;
}

} // namespace detail

// ---------------------------------------------------------------------------
// Explicit Geometry-Preserving Convex Fan Splitter (reuses reference/input-check)
// ---------------------------------------------------------------------------

inline std::vector<Primitive> split_convex_polygon_to_primitives(
    const std::vector<Vec2>& vertices,
    int max_piece_verts = kAtlasMaxSinglePolyVerts
) {
    if (max_piece_verts < 3) throw std::invalid_argument("max_piece_verts must be >= 3");
    if (!detail::is_strictly_convex_ccw(vertices)) {
        throw std::invalid_argument("split_convex_polygon_to_primitives requires a strictly convex CCW polygon");
    }
    const size_t n = vertices.size();
    if (static_cast<int>(n) <= max_piece_verts) {
        return {Primitive::poly(vertices, 0.0)};
    }
    const size_t step = static_cast<size_t>(max_piece_verts - 2);
    std::vector<Primitive> out;
    for (size_t j = 1; j + 1 < n; j += step) {
        const size_t end = std::min(j + step + 1, n);
        std::vector<Vec2> pc;
        pc.reserve(1 + (end - j));
        pc.push_back(vertices[0]);
        for (size_t k = j; k < end; ++k) pc.push_back(vertices[k]);
        out.push_back(Primitive::poly(std::move(pc), 0.0));
    }
    return out;
}

// Symmetry-preserving radial split from (0,0) for convex N-gons (N > max_piece_verts)
// that possess bit-exact C4 or C2 symmetry around (0,0). Preserves exact Atlas theta_period!
inline std::vector<Primitive> split_convex_polygon_symmetric_to_primitives(
    const std::vector<Vec2>& vertices,
    int sym_order,
    int max_piece_verts = kAtlasMaxSinglePolyVerts
) {
    if (max_piece_verts < 4) throw std::invalid_argument("max_piece_verts must be >= 4");
    const size_t n = vertices.size();
    if (static_cast<int>(n) <= max_piece_verts) {
        return {Primitive::poly(vertices, 0.0)};
    }
    if ((sym_order != 2 && sym_order != 4) || (n % static_cast<size_t>(sym_order) != 0) ||
        detail::detect_exact_dyadic_symmetry_verts(vertices) < sym_order) {
        return split_convex_polygon_to_primitives(vertices, max_piece_verts);
    }
    const size_t m = static_cast<size_t>(sym_order);
    const size_t sector_edges = n / m;
    const size_t max_edges = static_cast<size_t>(max_piece_verts - 2);
    const size_t chunks = (sector_edges + max_edges - 1) / max_edges;
    const size_t base_e = sector_edges / chunks;
    const size_t rem_e = sector_edges % chunks;

    std::vector<Primitive> out;
    out.reserve(m * chunks);
    for (size_t s = 0; s < m; ++s) {
        size_t cur = s * sector_edges;
        for (size_t c = 0; c < chunks; ++c) {
            const size_t e = base_e + (c < rem_e ? 1 : 0);
            std::vector<Vec2> pc;
            pc.reserve(e + 2);
            pc.push_back({0.0, 0.0});
            for (size_t k = 0; k <= e; ++k) pc.push_back(vertices[(cur + k) % n]);
            if (!detail::is_strictly_convex_ccw(pc)) {
                return split_convex_polygon_to_primitives(vertices, max_piece_verts);
            }
            out.push_back(Primitive::poly(std::move(pc), 0.0));
            cur += e;
        }
    }
    if (detail::detect_exact_dyadic_symmetry_prims(out) < sym_order) {
        return split_convex_polygon_to_primitives(vertices, max_piece_verts);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Native Analytic & Exact Discrete Builders
// ---------------------------------------------------------------------------

inline ParticleGeometry make_disk(const std::string& id = "disk") {
    ParticleGeometry g;
    g.id = id.empty() ? "disk" : id;
    g.kind = GeometryKind::Disk;
    g.is_convex = true;
    g.verified_dyadic_symmetry = 0;
    g.verified_continuous_symmetry = 0;
    g.raw_area = 1.0;
    g.norm_perimeter = 2.0 * std::sqrt(kPi);
    g.norm_r_max = 1.0 / std::sqrt(kPi);
    g.report.exact_input = true;
    g.report.method = "exact_disk";
    g.report.n_compiled_arcs = 4;
    return g;
}

inline ParticleGeometry make_ellipse(const std::string& id, double aspect_ratio) {
    if (!std::isfinite(aspect_ratio) || aspect_ratio < 1.0) {
        throw std::invalid_argument("ellipse aspect ratio must be finite and >= 1.0");
    }
    const double b = 1.0 / std::sqrt(kPi * aspect_ratio);
    const double a = aspect_ratio * b;
    const double h = ((a - b) * (a - b)) / ((a + b) * (a + b));
    ParticleGeometry g;
    g.id = id.empty() ? "ellipse" : id;
    g.kind = GeometryKind::Ellipse;
    g.ellipse_ar = aspect_ratio;
    g.is_convex = true;
    g.verified_dyadic_symmetry = (aspect_ratio == 1.0) ? 0 : 2;
    g.verified_continuous_symmetry = (aspect_ratio == 1.0) ? 0 : 2;
    g.raw_area = 1.0;
    g.norm_perimeter = kPi * (a + b) * (1.0 + 3.0 * h / (10.0 + std::sqrt(4.0 - 3.0 * h)));
    g.norm_r_max = a;
    g.report.exact_input = true;
    g.report.method = "exact_ellipse_perram_wertheim";
    return g;
}

inline ParticleGeometry from_polygon(
    const std::string& id,
    std::vector<Vec2> vertices,
    double rounding_r = 0.0
) {
    if (!std::isfinite(rounding_r) || rounding_r < 0.0) {
        throw std::invalid_argument("rounding_r must be nonnegative and finite");
    }
    std::vector<Vec2> clean = detail::clean_simple_polygon(std::move(vertices));
    if (rounding_r > 0.0) {
        if (!detail::is_strictly_convex_ccw(clean)) {
            throw std::invalid_argument(
                "spheropolygon (rounding_r > 0) requires a strictly convex polygon; "
                "use from_primitives with rounded convex pieces for concave bodies");
        }
        ParticleGeometry g;
        g.id = id.empty() ? "spheropolygon" : id;
        g.kind = GeometryKind::Spheropolygon;
        g.is_convex = true;
        g.vertices = std::move(clean);
        g.verified_dyadic_symmetry = detail::detect_exact_dyadic_symmetry_verts(g.vertices);
        g.rounding_r = rounding_r;
        const auto m = detail::compute_poly_moments(g.vertices);
        g.raw_area = m.signed_area + m.perimeter * rounding_r + kPi * rounding_r * rounding_r;
        g.raw_centroid = m.centroid;
        g.norm_perimeter = (m.perimeter + kTwoPi * rounding_r) / std::sqrt(g.raw_area);
        double max_vr = 0.0;
        for (const auto& v : g.vertices) {
            max_vr = std::max(max_vr, std::hypot(v.x - m.centroid.x, v.y - m.centroid.y));
        }
        g.norm_r_max = (max_vr + rounding_r) / std::sqrt(g.raw_area);
        g.report.exact_input = true;
        g.report.method = "exact_spheropolygon";
        g.report.n_pieces = 1;
        g.report.total_poly_verts = static_cast<int>(g.vertices.size());
        g.report.n_compiled_arcs = detail::count_compiled_arcs_for_polygon(g.vertices, rounding_r);
        return g;
    }

    ApproxReport rep;
    rep.exact_input = true;
    rep.method = "exact_polygon";
    rep.n_samples = static_cast<int>(clean.size());
    return detail::finalize_polygon_or_union(id, clean, std::move(rep));
}

inline ParticleGeometry from_disk_hull(const std::string& id, std::vector<Disk> disks) {
    if (disks.empty()) throw std::invalid_argument("disk_hull requires at least one disk");
    const int n_comp = detail::count_compiled_arcs_for_disk_hull(disks);
    ParticleGeometry g;
    g.id = id.empty() ? "disk_hull" : id;
    g.kind = GeometryKind::DiskHull;
    g.is_convex = true;
    g.disks = std::move(disks);
    g.report.exact_input = true;
    g.report.method = "exact_disk_hull";
    g.report.n_compiled_arcs = n_comp;
    return g;
}

inline ParticleGeometry from_arcs(const std::string& id, std::vector<Arc> raw_arcs) {
    detail::ArcMoments m0{};
    double p_norm = 0.0, rmax = 0.0;
    const auto compiled = detail::compile_arcs_gauss_map(raw_arcs, true, &m0, &p_norm, &rmax);
    ParticleGeometry g;
    g.id = id.empty() ? "arc_spline" : id;
    g.kind = GeometryKind::ArcSpline;
    g.is_convex = true;
    g.arcs = compiled;
    g.raw_area = m0.area;
    g.raw_centroid = m0.centroid;
    g.norm_perimeter = p_norm;
    g.norm_r_max = rmax;
    g.report.exact_input = true;
    g.report.method = "exact_arc_spline";
    g.report.n_raw_arcs = static_cast<int>(raw_arcs.size());
    g.report.n_compiled_arcs = static_cast<int>(compiled.size());
    g.report.raw_area = m0.area;
    return g;
}

inline ParticleGeometry from_var_curv_triangle(
    const std::string& id,
    const VarCurvTriangleParams& p = vc8_params()
) {
    for (double v : {p.psi_side, p.r_base, p.r_tip, p.L_side, p.delta_side, p.delta_base_mid, p.d_tip0, p.r_tip_cap}) {
        if (!std::isfinite(v)) throw std::invalid_argument("var_curv_triangle parameter is not finite");
    }
    if (!(p.psi_side > 0.01 && p.psi_side < kHalfPi - 0.01)) {
        throw std::invalid_argument("psi_side out of (0.01, pi/2 - 0.01)");
    }
    if (p.r_base < 0.0 || p.r_tip < 0.0 || p.L_side <= 0.0 ||
        p.delta_side < 0.0 || p.delta_base_mid < 0.0 || p.d_tip0 < 0.0) {
        throw std::invalid_argument("invalid negative length or angle in var_curv_triangle");
    }

    struct Seg { bool is_arc; double a0, a1, val; };
    const double a_base_end = -kHalfPi + p.delta_base_mid;
    const double a_side_lo = p.psi_side - p.delta_side;
    const double a_side_hi = p.psi_side + p.delta_side;
    const double a_tip_cap_lo = kHalfPi - p.d_tip0;

    if (a_side_lo <= a_base_end + 1e-6) throw std::invalid_argument("base corner span collapsed");
    if (p.d_tip0 > 1e-9) {
        if (a_tip_cap_lo <= a_side_hi + 1e-6) throw std::invalid_argument("apex shoulder span collapsed");
    } else if (kHalfPi <= a_side_hi + 1e-6) {
        throw std::invalid_argument("apex span collapsed");
    }

    std::vector<Seg> right_segs;
    right_segs.push_back({true, a_base_end, a_side_lo, p.r_base});
    if (p.delta_side > 1e-9) {
        right_segs.push_back({true, a_side_lo, a_side_hi, p.L_side / (2.0 * std::sin(p.delta_side))});
    } else {
        right_segs.push_back({false, p.psi_side, p.psi_side, p.L_side});
    }
    if (p.d_tip0 > 1e-9) {
        const double rc = (p.r_tip_cap > 0.0) ? p.r_tip_cap : p.r_tip;
        right_segs.push_back({true, a_side_hi, a_tip_cap_lo, p.r_tip});
        right_segs.push_back({true, a_tip_cap_lo, kHalfPi, rc});
    } else {
        right_segs.push_back({true, a_side_hi, kHalfPi, p.r_tip});
    }

    double dx_rest = 0.0;
    for (const auto& s : right_segs) {
        dx_rest += s.is_arc ? (s.val * (std::cos(s.a1) - std::cos(s.a0))) : (-s.val * std::sin(s.a0));
    }
    const double L_base = -2.0 * dx_rest;
    if (L_base <= 1e-7) throw std::invalid_argument("var_curv_triangle horizontal closure L_base <= 0");

    std::vector<Seg> full_segs;
    const bool last_arc = right_segs.back().is_arc;
    const size_t n_copy = last_arc ? (right_segs.size() - 1) : right_segs.size();
    for (size_t i = 0; i < n_copy; ++i) full_segs.push_back(right_segs[i]);
    if (last_arc) {
        const auto& top = right_segs.back();
        full_segs.push_back({true, top.a0, kPi - top.a0, top.val});
    }
    for (size_t idx = n_copy; idx > 0; --idx) {
        const auto& s = right_segs[idx - 1];
        if (s.is_arc) full_segs.push_back({true, kPi - s.a1, kPi - s.a0, s.val});
        else full_segs.push_back({false, kPi - s.a0, kPi - s.a0, s.val});
    }
    if (p.delta_base_mid > 1e-9) {
        full_segs.push_back({true, 1.5 * kPi - p.delta_base_mid, 1.5 * kPi + p.delta_base_mid,
                             L_base / (2.0 * std::sin(p.delta_base_mid))});
    } else {
        full_segs.push_back({false, 1.5 * kPi, 1.5 * kPi, L_base});
    }

    double px = 0.0, py = 0.0;
    std::vector<Arc> raw;
    for (const auto& s : full_segs) {
        if (s.is_arc) {
            const double cx = px - s.val * std::cos(s.a0);
            const double cy = py - s.val * std::sin(s.a0);
            raw.push_back({cx, cy, s.val, s.a0, s.a1});
            px = cx + s.val * std::cos(s.a1);
            py = cy + s.val * std::sin(s.a1);
        } else {
            px += s.val * (-std::sin(s.a0));
            py += s.val * std::cos(s.a0);
        }
    }
    if (std::hypot(px, py) > 1e-10) throw std::runtime_error("var_curv_triangle failed to close");
    ParticleGeometry g = from_arcs(id.empty() ? "var_curv_triangle" : id, std::move(raw));
    g.report.method = "exact_var_curv_triangle";
    return g;
}

inline ParticleGeometry from_primitives(const std::string& id, std::vector<Primitive> primitives) {
    if (primitives.empty()) throw std::invalid_argument("from_primitives requires at least one primitive");
    int tot_v = 0;
    for (auto& p : primitives) {
        if (!std::isfinite(p.r) || p.r < 0.0) throw std::invalid_argument("primitive radius must be nonnegative");
        if (p.kind == PrimKind::Disk) {
            if (!std::isfinite(p.x0) || !std::isfinite(p.y0) || !(p.r > 0.0)) {
                throw std::invalid_argument("disk primitive requires finite center and r > 0");
            }
        } else if (p.kind == PrimKind::Capsule) {
            if (!std::isfinite(p.x0) || !std::isfinite(p.y0) ||
                !std::isfinite(p.x1) || !std::isfinite(p.y1) || !(p.r > 0.0)) {
                throw std::invalid_argument("capsule primitive requires finite endpoints and r > 0");
            }
        } else {
            p.vertices = detail::clean_simple_polygon(std::move(p.vertices));
            if (!detail::is_strictly_convex_ccw(p.vertices)) {
                throw std::invalid_argument("each Poly primitive in from_primitives must be strictly convex CCW");
            }
            tot_v += static_cast<int>(p.vertices.size());
        }
    }
    ParticleGeometry g;
    g.id = id.empty() ? "union" : id;
    g.kind = GeometryKind::PrimitiveUnion;
    g.is_convex = (primitives.size() == 1);
    g.primitives = std::move(primitives);
    g.verified_dyadic_symmetry = detail::detect_exact_dyadic_symmetry_prims(g.primitives);
    g.report.exact_input = true;
    g.report.method = "exact_primitive_union";
    g.report.n_pieces = static_cast<int>(g.primitives.size());
    g.report.total_poly_verts = tot_v;
    return g;
}

} // namespace rsa_input
