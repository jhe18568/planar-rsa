#pragma once

// Validate contours, detect exact rotations and decompose nonconvex polygons.

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_input {

namespace detail {

inline bool finite_pt(Vec2 p) noexcept {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

inline double cross(Vec2 o, Vec2 a, Vec2 b) noexcept {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

inline double wrap_0_2pi(double a) noexcept {
    double r = std::fmod(a, kTwoPi);
    if (r < 0.0) r += kTwoPi;
    if (r >= kTwoPi) r -= kTwoPi;
    return r;
}

inline double dist_point_segment(Vec2 p, Vec2 a, Vec2 b) noexcept {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double dd = dx * dx + dy * dy;
    if (dd <= 0.0) return std::hypot(p.x - a.x, p.y - a.y);
    const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / dd, 0.0, 1.0);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

struct PolyMoments {
    double signed_area = 0.0;
    Vec2 centroid{};
    double perimeter = 0.0;
};

inline PolyMoments compute_poly_moments(const std::vector<Vec2>& v) {
    const size_t n = v.size();
    if (n < 3) throw std::invalid_argument("polygon requires at least 3 vertices");
    double area2 = 0.0, mx = 0.0, my = 0.0, perim = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Vec2& a = v[i];
        const Vec2& b = v[(i + 1) % n];
        if (!finite_pt(a)) throw std::invalid_argument("polygon vertex is not finite");
        const double cr = a.x * b.y - a.y * b.x;
        area2 += cr;
        mx += cr * (a.x + b.x);
        my += cr * (a.y + b.y);
        perim += std::hypot(b.x - a.x, b.y - a.y);
    }
    const double area = 0.5 * area2;
    if (!std::isfinite(area) || std::abs(area) <= 1e-15) {
        throw std::invalid_argument("polygon has numerically zero area");
    }
    return {area, {mx / (6.0 * area), my / (6.0 * area)}, perim};
}

inline std::vector<Vec2> normalize_poly(const std::vector<Vec2>& v, double area, Vec2 c) {
    const double sc = 1.0 / std::sqrt(area);
    std::vector<Vec2> out;
    out.reserve(v.size());
    for (const auto& p : v) out.push_back({(p.x - c.x) * sc, (p.y - c.y) * sc});
    return out;
}

inline bool segments_intersect(Vec2 a, Vec2 b, Vec2 c, Vec2 d, double tol = 1e-12) noexcept {
    if (std::max(a.x, b.x) < std::min(c.x, d.x) - tol ||
        std::max(c.x, d.x) < std::min(a.x, b.x) - tol ||
        std::max(a.y, b.y) < std::min(c.y, d.y) - tol ||
        std::max(c.y, d.y) < std::min(a.y, b.y) - tol) {
        return false;
    }
    const double o1 = cross(a, b, c);
    const double o2 = cross(a, b, d);
    const double o3 = cross(c, d, a);
    const double o4 = cross(c, d, b);
    const double sab = std::hypot(b.x - a.x, b.y - a.y);
    const double scd = std::hypot(d.x - c.x, d.y - c.y);
    const double eps = tol * std::max(1.0, sab * scd);
    if (((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
        ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))) {
        return true;
    }
    auto on_seg = [&](Vec2 p, Vec2 q, Vec2 r) noexcept {
        return std::min(p.x, q.x) - tol <= r.x && r.x <= std::max(p.x, q.x) + tol &&
               std::min(p.y, q.y) - tol <= r.y && r.y <= std::max(p.y, q.y) + tol;
    };
    if (std::abs(o1) <= eps && on_seg(a, b, c)) return true;
    if (std::abs(o2) <= eps && on_seg(a, b, d)) return true;
    if (std::abs(o3) <= eps && on_seg(c, d, a)) return true;
    if (std::abs(o4) <= eps && on_seg(c, d, b)) return true;
    return false;
}

inline bool is_strictly_convex_ccw(const std::vector<Vec2>& v, double sin_tol = 1e-11) noexcept {
    const size_t n = v.size();
    if (n < 3) return false;
    for (size_t i = 0; i < n; ++i) {
        const Vec2& a = v[i];
        const Vec2& b = v[(i + 1) % n];
        const Vec2& c = v[(i + 2) % n];
        const double e1 = std::hypot(b.x - a.x, b.y - a.y);
        const double e2 = std::hypot(c.x - b.x, c.y - b.y);
        if (!(e1 > 0.0) || !(e2 > 0.0)) return false;
        if (cross(a, b, c) <= sin_tol * e1 * e2) return false;
    }
    // Global supporting check (matches solver HostPrim convexity predicate)
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        const double dx = v[j].x - v[i].x;
        const double dy = v[j].y - v[i].y;
        for (size_t k = 0; k < n; ++k) {
            if (k == i || k == j) continue;
            if (dx * (v[k].y - v[i].y) <= dy * (v[k].x - v[i].x)) return false;
        }
    }
    return true;
}

inline std::vector<Vec2> clean_simple_polygon(std::vector<Vec2> pts) {
    if (pts.size() < 3) throw std::invalid_argument("contour requires at least 3 vertices");
    for (const auto& p : pts) {
        if (!finite_pt(p)) throw std::invalid_argument("contour contains non-finite coordinate");
    }
    if (pts.size() > 1 && std::hypot(pts.front().x - pts.back().x, pts.front().y - pts.back().y) <= 1e-12) {
        pts.pop_back();
    }
    std::vector<Vec2> dedup;
    dedup.reserve(pts.size());
    for (const auto& p : pts) {
        if (!dedup.empty() && std::hypot(p.x - dedup.back().x, p.y - dedup.back().y) <= 1e-12) continue;
        dedup.push_back(p);
    }
    if (dedup.size() > 1 && std::hypot(dedup.front().x - dedup.back().x, dedup.front().y - dedup.back().y) <= 1e-12) {
        dedup.pop_back();
    }
    pts = std::move(dedup);
    if (pts.size() < 3) throw std::invalid_argument("contour has fewer than 3 distinct vertices");

    // Drop strictly collinear intermediate points along straight segments
    bool changed = true;
    while (changed && pts.size() >= 3) {
        changed = false;
        const size_t n = pts.size();
        std::vector<Vec2> kept;
        kept.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const Vec2 a = pts[(i + n - 1) % n];
            const Vec2 b = pts[i];
            const Vec2 c = pts[(i + 1) % n];
            const double e1 = std::hypot(b.x - a.x, b.y - a.y);
            const double e2 = std::hypot(c.x - b.x, c.y - b.y);
            const double cr = cross(a, b, c);
            const double dp = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y);
            if (std::abs(cr) <= 1e-12 * e1 * e2 && dp > 0.0) {
                changed = true;
                continue;
            }
            kept.push_back(b);
        }
        pts = std::move(kept);
    }
    if (pts.size() < 3) throw std::invalid_argument("contour is degenerate after collinear cleanup");

    const PolyMoments m = compute_poly_moments(pts);
    if (m.signed_area < 0.0) std::reverse(pts.begin(), pts.end());

    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec2 a = pts[i];
        const Vec2 b = pts[(i + 1) % n];
        for (size_t j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1) continue;
            if (segments_intersect(a, b, pts[j], pts[(j + 1) % n])) {
                throw std::invalid_argument(
                    "polygon contour is self-intersecting (edges " + std::to_string(i) + " and " +
                    std::to_string(j) + " cross)");
            }
        }
    }
    return pts;
}

inline bool pt_in_tri_ccw(Vec2 p, Vec2 a, Vec2 b, Vec2 c, double eps) noexcept {
    return cross(a, b, p) >= -eps && cross(b, c, p) >= -eps && cross(c, a, p) >= -eps;
}

inline int gcd_int(int a, int b) noexcept {
    a = std::abs(a);
    b = std::abs(b);
    while (b != 0) {
        const int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline Vec2 rot_dyadic(Vec2 p, int order) noexcept {
    if (order == 4) return {-p.y, p.x};
    if (order == 2) return {-p.x, -p.y};
    return p;
}

inline bool poly_rot_matches_exact(const std::vector<Vec2>& a, const std::vector<Vec2>& b, int order) noexcept {
    if (a.size() != b.size() || a.empty()) return false;
    const size_t n = a.size();
    const Vec2 r0 = rot_dyadic(a[0], order);
    for (size_t shift = 0; shift < n; ++shift) {
        if (r0.x != b[shift].x || r0.y != b[shift].y) continue;
        bool ok = true;
        for (size_t i = 1; i < n; ++i) {
            const Vec2 ri = rot_dyadic(a[i], order);
            const Vec2& bi = b[(i + shift) % n];
            if (ri.x != bi.x || ri.y != bi.y) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

inline bool prim_rot_matches_exact(const Primitive& a, const Primitive& b, int order) noexcept {
    if (a.kind != b.kind || a.r != b.r) return false;
    if (a.kind == PrimKind::Disk) {
        const Vec2 r0 = rot_dyadic({a.x0, a.y0}, order);
        return r0.x == b.x0 && r0.y == b.y0;
    }
    if (a.kind == PrimKind::Capsule) {
        const Vec2 r0 = rot_dyadic({a.x0, a.y0}, order);
        const Vec2 r1 = rot_dyadic({a.x1, a.y1}, order);
        return (r0.x == b.x0 && r0.y == b.y0 && r1.x == b.x1 && r1.y == b.y1) ||
               (r0.x == b.x1 && r0.y == b.y1 && r1.x == b.x0 && r1.y == b.y0);
    }
    return poly_rot_matches_exact(a.vertices, b.vertices, order);
}

inline int detect_exact_dyadic_symmetry_verts(const std::vector<Vec2>& v) noexcept {
    if (v.size() < 3) return 1;
    if (poly_rot_matches_exact(v, v, 4)) return 4;
    if (poly_rot_matches_exact(v, v, 2)) return 2;
    return 1;
}

inline int detect_exact_dyadic_symmetry_prims(const std::vector<Primitive>& prims) noexcept {
    if (prims.empty()) return 1;
    auto check_order = [&](int order) -> bool {
        std::vector<uint8_t> used(prims.size(), 0);
        for (size_t i = 0; i < prims.size(); ++i) {
            bool found = false;
            for (size_t j = 0; j < prims.size(); ++j) {
                if (!used[j] && prim_rot_matches_exact(prims[i], prims[j], order)) {
                    used[j] = 1;
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    };
    if (check_order(4)) return 4;
    if (check_order(2)) return 2;
    return 1;
}

inline int detect_exact_dyadic_symmetry_pieces(const std::vector<std::vector<Vec2>>& pieces) noexcept {
    if (pieces.empty()) return 1;
    std::vector<Primitive> prims;
    prims.reserve(pieces.size());
    for (const auto& pc : pieces) prims.push_back(Primitive::poly(pc, 0.0));
    return detect_exact_dyadic_symmetry_prims(prims);
}

// Star-center reflex-cut decomposition: for a strictly star-shaped polygon about `center`
// with >= 2 reflex vertices, cutting radially from `center` to each reflex vertex achieves
// the theoretical minimum piece count for smooth concave notches (e.g. 4 pieces for 4-lobed
// N=32, 12 for N=64, 28 for N=128) AND preserves exact C4/C2 symmetry of the piece list.
inline std::vector<std::vector<Vec2>> try_decompose_star_reflex(
    const std::vector<Vec2>& pts,
    Vec2 center,
    int max_piece_verts
) {
    const size_t n = pts.size();
    if (n < 4 || max_piece_verts < 3) return {};
    double scale = 1.0;
    for (const auto& p : pts) scale = std::max(scale, std::hypot(p.x - center.x, p.y - center.y));
    const double area_eps = 1e-12 * scale * scale;

    // 1. Verify center strictly sees every boundary edge in CCW order
    for (size_t i = 0; i < n; ++i) {
        if (cross(center, pts[i], pts[(i + 1) % n]) <= area_eps) return {};
    }

    // 2. Collect all reflex (or near-flat) vertices
    std::vector<size_t> split;
    for (size_t i = 0; i < n; ++i) {
        const Vec2& a = pts[(i + n - 1) % n];
        const Vec2& b = pts[i];
        const Vec2& c = pts[(i + 1) % n];
        const double e1 = std::hypot(b.x - a.x, b.y - a.y);
        const double e2 = std::hypot(c.x - b.x, c.y - b.y);
        if (cross(a, b, c) <= 1e-11 * e1 * e2) split.push_back(i);
    }
    if (split.size() < 2) return {};

    // 3. Build radial sectors between consecutive reflex vertices (subdividing if > max_piece_verts)
    const size_t max_arc_verts = static_cast<size_t>(max_piece_verts - 1);
    std::vector<std::vector<Vec2>> out;
    out.reserve(split.size());
    double sum_area = 0.0;

    for (size_t k = 0; k < split.size(); ++k) {
        const size_t l = split[k];
        const size_t h = (k + 1 == split.size()) ? (split[0] + n) : split[k + 1];
        const size_t span_verts = (h - l) + 1;
        if (span_verts < 2) return {};

        const size_t step = max_arc_verts - 1;
        for (size_t cur = l; cur < h; cur += step) {
            const size_t end = std::min(cur + step, h);
            std::vector<Vec2> pc;
            pc.reserve(1 + (end - cur + 1));
            pc.push_back(center);
            for (size_t j = cur; j <= end; ++j) pc.push_back(pts[j % n]);
            if (!is_strictly_convex_ccw(pc)) return {};
            sum_area += compute_poly_moments(pc).signed_area;
            out.push_back(std::move(pc));
        }
    }

    const double orig_area = compute_poly_moments(pts).signed_area;
    if (std::abs(sum_area - orig_area) > 1e-10 * std::max(1.0, orig_area)) return {};
    return out;
}

// Exact area-preserving decomposition of a simple CCW polygon into strictly convex CCW pieces.
// Compares star-center reflex-cut decomposition (optimal for star-shaped symmetric lobes and
// preserves bit-exact C4/C2 symmetry) against fattest-ear triangulation + Hertel-Mehlhorn,
// selecting the valid exact partition with fewest convex pieces (ties broken by exact dyadic
// symmetry, then fewest total vertices). Never alters the boundary.
inline std::vector<std::vector<Vec2>> decompose_simple_polygon_convex(
    const std::vector<Vec2>& pts,
    int max_piece_verts = kAtlasMaxSinglePolyVerts
) {
    const size_t n = pts.size();
    if (n < 3) throw std::invalid_argument("polygon requires at least 3 vertices");
    if (is_strictly_convex_ccw(pts) && static_cast<int>(n) <= max_piece_verts) {
        return {pts};
    }

    // Candidate A: Star-center reflex-cut decomposition (try exact (0,0) first to preserve dyadic symmetry)
    std::vector<std::vector<Vec2>> star = try_decompose_star_reflex(pts, {0.0, 0.0}, max_piece_verts);
    if (star.empty()) {
        const Vec2 c = compute_poly_moments(pts).centroid;
        if (std::hypot(c.x, c.y) > 1e-15) {
            star = try_decompose_star_reflex(pts, c, max_piece_verts);
        }
    }

    // Candidate B: Fattest-ear triangulation + Hertel-Mehlhorn diagonal removal
    double scale = 1.0;
    for (const auto& p : pts) scale = std::max(scale, std::hypot(p.x, p.y));
    const double area_eps = 1e-13 * scale * scale;

    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::vector<std::vector<size_t>> tris;
    tris.reserve(n - 2);

    while (idx.size() > 3) {
        const size_t m = idx.size();
        int best_k = -1;
        double best_score = -1.0;
        for (size_t k = 0; k < m; ++k) {
            const size_t i0 = idx[(k + m - 1) % m];
            const size_t i1 = idx[k];
            const size_t i2 = idx[(k + 1) % m];
            const Vec2 a = pts[i0], b = pts[i1], c = pts[i2];
            const double cr = cross(a, b, c);
            if (cr <= area_eps) continue;
            bool blocked = false;
            for (size_t j : idx) {
                if (j == i0 || j == i1 || j == i2) continue;
                if (pt_in_tri_ccw(pts[j], a, b, c, area_eps)) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;
            const double longest = std::max({
                std::hypot(b.x - a.x, b.y - a.y),
                std::hypot(c.x - b.x, c.y - b.y),
                std::hypot(a.x - c.x, a.y - c.y),
            });
            const double alt = cr / std::max(1e-30, longest);
            if (alt > best_score) {
                best_score = alt;
                best_k = static_cast<int>(k);
            }
        }
        if (best_k < 0) {
            if (!star.empty()) return star;
            throw std::invalid_argument("failed to triangulate simple polygon (degenerate or self-intersecting)");
        }
        const size_t bk = static_cast<size_t>(best_k);
        tris.push_back({idx[(bk + m - 1) % m], idx[bk], idx[(bk + 1) % m]});
        idx.erase(idx.begin() + best_k);
    }
    if (cross(pts[idx[0]], pts[idx[1]], pts[idx[2]]) <= area_eps) {
        if (!star.empty()) return star;
        throw std::invalid_argument("degenerate final triangle in polygon decomposition");
    }
    tris.push_back(idx);

    auto can_merge = [&](const std::vector<size_t>& p) -> bool {
        if (static_cast<int>(p.size()) > max_piece_verts) return false;
        std::vector<Vec2> v;
        v.reserve(p.size());
        for (size_t k : p) v.push_back(pts[k]);
        return is_strictly_convex_ccw(v);
    };

    bool changed = true;
    while (changed) {
        changed = false;
        int best_i = -1, best_j = -1;
        double best_diag = -1.0;
        std::vector<size_t> best_merged;

        for (size_t i = 0; i < tris.size(); ++i) {
            const auto& pi = tris[i];
            const size_t mi = pi.size();
            for (size_t j = i + 1; j < tris.size(); ++j) {
                const auto& pj = tris[j];
                const size_t mj = pj.size();
                for (size_t k = 0; k < mi; ++k) {
                    const size_t u = pi[k];
                    const size_t v = pi[(k + 1) % mi];
                    for (size_t l = 0; l < mj; ++l) {
                        if (pj[l] == v && pj[(l + 1) % mj] == u) {
                            std::vector<size_t> merged;
                            merged.reserve(mi + mj - 2);
                            for (size_t t = 1; t < mi; ++t) merged.push_back(pi[(k + t) % mi]);
                            for (size_t t = 1; t < mj; ++t) merged.push_back(pj[(l + t) % mj]);
                            if (can_merge(merged)) {
                                const double diag = std::hypot(pts[u].x - pts[v].x, pts[u].y - pts[v].y);
                                if (diag > best_diag) {
                                    best_diag = diag;
                                    best_i = static_cast<int>(i);
                                    best_j = static_cast<int>(j);
                                    best_merged = std::move(merged);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (best_i >= 0) {
            tris[static_cast<size_t>(best_i)] = std::move(best_merged);
            tris.erase(tris.begin() + best_j);
            changed = true;
        }
    }

    std::vector<std::vector<Vec2>> hm;
    hm.reserve(tris.size());
    double sum_area = 0.0;
    for (const auto& p : tris) {
        std::vector<Vec2> v;
        v.reserve(p.size());
        for (size_t k : p) v.push_back(pts[k]);
        sum_area += compute_poly_moments(v).signed_area;
        hm.push_back(std::move(v));
    }
    const double orig_area = compute_poly_moments(pts).signed_area;
    if (std::abs(sum_area - orig_area) > 1e-10 * std::max(1.0, orig_area)) {
        if (!star.empty()) return star;
        throw std::runtime_error("convex decomposition area mismatch");
    }

    if (star.empty()) return hm;

    // Compare effective Atlas cost: preserving bit-exact C4 (~3.2x-3.8x) or C2 (~1.8x) symmetry
    // outweighs a small piece-count difference because Atlas requires tol=0 bitwise symmetry to fold theta_period.
    const int sym_star = detect_exact_dyadic_symmetry_pieces(star);
    const int sym_hm = detect_exact_dyadic_symmetry_pieces(hm);
    auto eff_cost = [](size_t n_pcs, int sym) noexcept -> double {
        const double factor = (sym == 4) ? 3.0 : ((sym == 2) ? 1.8 : 1.0);
        return static_cast<double>(n_pcs) / factor;
    };
    const double c_star = eff_cost(star.size(), sym_star);
    const double c_hm = eff_cost(hm.size(), sym_hm);
    if (std::abs(c_star - c_hm) > 1e-9) return (c_star < c_hm) ? star : hm;
    if (star.size() != hm.size()) return (star.size() < hm.size()) ? star : hm;
    if (sym_star != sym_hm) return (sym_star > sym_hm) ? star : hm;
    size_t v_star = 0, v_hm = 0;
    for (const auto& p : star) v_star += p.size();
    for (const auto& p : hm) v_hm += p.size();
    return (v_star <= v_hm) ? star : hm;
}

} // namespace detail

} // namespace rsa_input
