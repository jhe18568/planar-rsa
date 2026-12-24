#pragma once

// ============================================================================
// Standalone C++20 Particle Geometry Input & Validation Layer for Planar RSA
//
// Design principles:
//   - Pure C++20 standard library only (zero Python, Boost, OpenMP, GMP, CUDA).
//   - One-time geometry construction, validation, and diagnostic reporting.
//   - Completely decoupled from Monte Carlo sampling, collision, voxel pruning,
//     and termination: deleting this header leaves every solver core callable
//     directly from native C++ / CUDA.
//   - Never silently takes a convex hull of a nonconvex contour, never silently
//     downgrades resolution to fit backend limits, and never fabricates formal
//     error guarantees for arbitrary black-box C++ callables/lambdas.
// ============================================================================

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_input {

inline constexpr double kPi = std::numbers::pi_v<double>;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kHalfPi = 0.5 * kPi;
inline constexpr double kMaxArcSpan = kHalfPi - 1e-4;

// Compile-time capacities of existing solver cores (do not silently truncate).
inline constexpr int kParticlesMaxCompiledArcs = 128;
inline constexpr int kAtlasMaxSinglePolyVerts = 64;
inline constexpr int kVoxelMaxCompiledArcs = 64;
inline constexpr int kVoxelMaxSinglePolyVerts = 64;
inline constexpr int kVoxelMaxPrims = 160;
inline constexpr int kVoxelMaxPolyVertsTotal = 256;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Arc {
    double cx = 0.0;
    double cy = 0.0;
    double r = 0.0;
    double a0 = 0.0;
    double a1 = 0.0;
};

struct Disk {
    double x = 0.0;
    double y = 0.0;
    double r = 0.0;
};

struct Capsule {
    Vec2 p0{};
    Vec2 p1{};
    double r = 0.0;
};

enum class PrimKind {
    Disk,
    Capsule,
    Poly,
};

struct Primitive {
    PrimKind kind = PrimKind::Disk;
    double x0 = 0.0;
    double y0 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;
    double r = 0.0;
    std::vector<Vec2> vertices;

    static Primitive disk(double x, double y, double r) {
        Primitive p;
        p.kind = PrimKind::Disk;
        p.x0 = x;
        p.y0 = y;
        p.r = r;
        return p;
    }

    static Primitive capsule(Vec2 a, Vec2 b, double r) {
        Primitive p;
        p.kind = PrimKind::Capsule;
        p.x0 = a.x;
        p.y0 = a.y;
        p.x1 = b.x;
        p.y1 = b.y;
        p.r = r;
        return p;
    }

    static Primitive poly(std::vector<Vec2> verts, double r = 0.0) {
        Primitive p;
        p.kind = PrimKind::Poly;
        p.vertices = std::move(verts);
        p.r = r;
        return p;
    }
};

struct FourierMode {
    int k = 2;
    double cos_coeff = 0.0;
    double sin_coeff = 0.0;
};

struct VarCurvTriangleParams {
    double psi_side = 0.271;
    double r_base = 0.50;
    double r_tip = 0.58;
    double L_side = 1.87;
    double delta_side = 0.04;
    double delta_base_mid = 0.22;
    double d_tip0 = 0.45;
    double r_tip_cap = 0.28;
};

inline VarCurvTriangleParams vc8_params() noexcept {
    return VarCurvTriangleParams{};
}

inline VarCurvTriangleParams w2a_params() noexcept {
    return VarCurvTriangleParams{0.271, 0.50, 0.44, 1.87, 0.04, 0.22, 0.0, -1.0};
}

enum class GeometryKind {
    Disk,
    Ellipse,
    Polygon,
    Spheropolygon,
    DiskHull,
    ArcSpline,
    PrimitiveUnion,
    PolarFourier,
};

enum class CurveTarget {
    Polygon,
    ArcSpline,
};

enum class JsonTarget {
    Particles,
    Atlas,
    VoxelStrict,
};

struct ApproxReport {
    bool exact_input = true;
    bool has_certified_bound = false;
    std::string method = "exact_native";
    int n_samples = 0;
    int n_pieces = 0;
    int n_raw_arcs = 0;
    int n_compiled_arcs = 0;
    int total_poly_verts = 0;
    double ref_area = std::numeric_limits<double>::quiet_NaN();
    double raw_area = std::numeric_limits<double>::quiet_NaN();
    double area_rel_diff = 0.0;
    double perimeter_rel_diff = 0.0;
    double hausdorff_raw = 0.0;
    double hausdorff_norm = 0.0;
    double hausdorff_raw_bound = std::numeric_limits<double>::quiet_NaN();
    double hausdorff_norm_bound = std::numeric_limits<double>::quiet_NaN();
    std::string note;

    std::string summary() const {
        std::ostringstream os;
        os << method;
        if (exact_input) {
            os << " (exact input, zero curve discretization";
            if (n_raw_arcs > 0) os << ", raw_arcs=" << n_raw_arcs << ", compiled_arcs=" << n_compiled_arcs;
            if (n_pieces > 0) os << ", pieces=" << n_pieces << ", total_verts=" << total_poly_verts;
            os << ")";
            return os.str();
        }
        os << std::scientific << std::setprecision(3)
           << " (n=" << n_samples
           << ", area_rel_diff=" << area_rel_diff
           << ", dH_norm=" << hausdorff_norm;
        if (has_certified_bound) {
            os << " <= certified_bound=" << hausdorff_norm_bound;
        } else {
            os << " [empirical finer-grid check only; NO formal bound for arbitrary callable]";
        }
        if (n_pieces > 1) os << ", pieces=" << n_pieces << ", total_verts=" << total_poly_verts;
        if (n_compiled_arcs > 0) os << ", compiled_arcs=" << n_compiled_arcs;
        os << ")";
        return os.str();
    }
};

struct ParticleGeometry {
    std::string id;
    GeometryKind kind = GeometryKind::Disk;
    double ellipse_ar = 1.0;
    std::vector<Vec2> vertices;
    double rounding_r = 0.0;
    std::vector<Disk> disks;
    std::vector<Arc> arcs;
    std::vector<Primitive> primitives;
    double fourier_a0 = 1.0;
    std::vector<FourierMode> fourier_modes;
    bool fourier_normalize_area = true;
    bool is_convex = true;
    int verified_dyadic_symmetry = 1;     // 0=disk, 4=bit-exact C4, 2=bit-exact C2, 1=none verified
    int verified_continuous_symmetry = 1; // 0=disk, algebraic GCD of Fourier modes, or 1 if unknown
    double raw_area = 0.0;
    Vec2 raw_centroid{};
    double norm_perimeter = 0.0;
    double norm_r_max = 0.0;
    ApproxReport report;

    double verified_atlas_theta_period() const noexcept {
        if (verified_dyadic_symmetry == 4) return kHalfPi;
        if (verified_dyadic_symmetry == 2) return kPi;
        return kTwoPi;
    }

    int split_polygon_pieces(int max_piece_verts = kAtlasMaxSinglePolyVerts) const noexcept {
        if (kind != GeometryKind::Polygon) return 0;
        const int n = static_cast<int>(vertices.size());
        if (n <= max_piece_verts) return 1;
        const int step = max_piece_verts - 2;
        return (n - 2 + step - 1) / step;
    }

    int split_polygon_total_verts(int max_piece_verts = kAtlasMaxSinglePolyVerts) const noexcept {
        if (kind != GeometryKind::Polygon) return 0;
        const int n = static_cast<int>(vertices.size());
        const int p = split_polygon_pieces(max_piece_verts);
        return n + 2 * (p - 1);
    }

    bool fits_particles_cpu() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
            case GeometryKind::Ellipse:
            case GeometryKind::PolarFourier:
                return true;
            case GeometryKind::Polygon:
            case GeometryKind::Spheropolygon:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
                return report.n_compiled_arcs > 0 && report.n_compiled_arcs <= kParticlesMaxCompiledArcs;
            case GeometryKind::PrimitiveUnion:
                return false;
        }
        return false;
    }

    bool fits_atlas_cpu() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
            case GeometryKind::Polygon:
                return true;
            case GeometryKind::Spheropolygon:
                return static_cast<int>(vertices.size()) <= kAtlasMaxSinglePolyVerts;
            case GeometryKind::PrimitiveUnion: {
                for (const auto& p : primitives) {
                    if (p.kind == PrimKind::Poly &&
                        static_cast<int>(p.vertices.size()) > kAtlasMaxSinglePolyVerts) {
                        return false;
                    }
                }
                return !primitives.empty();
            }
            case GeometryKind::Ellipse:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
            case GeometryKind::PolarFourier:
                return false;
        }
        return false;
    }

    bool fits_voxel_cuda() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
                return true;
            case GeometryKind::Ellipse:
            case GeometryKind::PolarFourier:
                return false;
            case GeometryKind::Polygon:
                return split_polygon_pieces(kVoxelMaxSinglePolyVerts) <= kVoxelMaxPrims &&
                       split_polygon_total_verts(kVoxelMaxSinglePolyVerts) <= kVoxelMaxPolyVertsTotal;
            case GeometryKind::Spheropolygon:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
                return report.n_compiled_arcs > 0 && report.n_compiled_arcs <= kVoxelMaxCompiledArcs;
            case GeometryKind::PrimitiveUnion: {
                if (primitives.empty() || static_cast<int>(primitives.size()) > kVoxelMaxPrims) return false;
                int tot_v = 0;
                for (const auto& p : primitives) {
                    if (p.kind == PrimKind::Poly) {
                        const int nv = static_cast<int>(p.vertices.size());
                        if (nv < 3 || nv > kVoxelMaxSinglePolyVerts) return false;
                        tot_v += nv;
                    }
                }
                return tot_v <= kVoxelMaxPolyVertsTotal;
            }
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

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

struct ArcMoments {
    double area = 0.0;
    Vec2 centroid{};
    double perimeter = 0.0;
};

inline ArcMoments compute_arc_moments(const std::vector<Arc>& raw) {
    if (raw.empty()) throw std::invalid_argument("empty arc list");
    double A = 0.0, Mx = 0.0, My = 0.0, P = 0.0;
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const Arc& ar = raw[i];
        const Arc& nxt = raw[(i + 1) % n];
        if (!std::isfinite(ar.cx) || !std::isfinite(ar.cy) || !std::isfinite(ar.r) ||
            !std::isfinite(ar.a0) || !std::isfinite(ar.a1) || ar.r < 0.0) {
            throw std::invalid_argument("invalid arc parameters");
        }
        double da = ar.a1 - ar.a0;
        if (da < -1e-12) throw std::invalid_argument("negative arc angular span");
        if (da < 0.0) da = 0.0;
        const Vec2 p0{ar.cx + ar.r * std::cos(ar.a0), ar.cy + ar.r * std::sin(ar.a0)};
        const Vec2 p1{ar.cx + ar.r * std::cos(ar.a1), ar.cy + ar.r * std::sin(ar.a1)};
        const Vec2 q0{nxt.cx + nxt.r * std::cos(nxt.a0), nxt.cy + nxt.r * std::sin(nxt.a0)};

        if (da > 1e-15 && ar.r > 0.0) {
            const int splits = std::max(1, static_cast<int>(std::ceil(da / kHalfPi)));
            const double step = da / splits;
            for (int s = 0; s < splits; ++s) {
                const double t0 = ar.a0 + s * step;
                const double t1 = ar.a0 + (s + 1) * step;
                const double dt = t1 - t0;
                const Vec2 s0{ar.cx + ar.r * std::cos(t0), ar.cy + ar.r * std::sin(t0)};
                const Vec2 s1{ar.cx + ar.r * std::cos(t1), ar.cy + ar.r * std::sin(t1)};
                const double cr = s0.x * s1.y - s0.y * s1.x;
                A += 0.5 * cr;
                Mx += (1.0 / 6.0) * cr * (s0.x + s1.x);
                My += (1.0 / 6.0) * cr * (s0.y + s1.y);
                const double a_cap = 0.5 * ar.r * ar.r * (dt - std::sin(dt));
                const double sh = std::sin(0.5 * dt);
                const double m_rad = (2.0 / 3.0) * ar.r * ar.r * ar.r * sh * sh * sh;
                const double mid = 0.5 * (t0 + t1);
                A += a_cap;
                Mx += a_cap * ar.cx + m_rad * std::cos(mid);
                My += a_cap * ar.cy + m_rad * std::sin(mid);
                P += ar.r * dt;
            }
        } else {
            const double cr = p0.x * p1.y - p0.y * p1.x;
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p0.x + p1.x);
            My += (1.0 / 6.0) * cr * (p0.y + p1.y);
        }
        const double seg_len = std::hypot(q0.x - p1.x, q0.y - p1.y);
        if (seg_len > 1e-15) {
            const double cr = p1.x * q0.y - p1.y * q0.x;
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p1.x + q0.x);
            My += (1.0 / 6.0) * cr * (p1.y + q0.y);
            P += seg_len;
        }
    }
    if (!std::isfinite(A) || A <= 1e-14) throw std::invalid_argument("non-positive arc body area");
    return {A, {Mx / A, My / A}, P};
}

// Mirrors finalize_arc_body in spheropolygon_rsa.hpp & voxel_geometry.cuh exactly.
inline std::vector<Arc> compile_arcs_gauss_map(
    std::vector<Arc> arcs,
    bool normalize,
    ArcMoments* out_raw_moments = nullptr,
    double* out_norm_perim = nullptr,
    double* out_norm_rmax = nullptr
) {
    const ArcMoments m0 = compute_arc_moments(arcs);
    if (out_raw_moments) *out_raw_moments = m0;
    double p_norm = m0.perimeter / std::sqrt(m0.area);
    if (normalize) {
        for (int pass = 0; pass < 3; ++pass) {
            const ArcMoments m = compute_arc_moments(arcs);
            const double sc = 1.0 / std::sqrt(m.area);
            for (auto& a : arcs) {
                a.cx = (a.cx - m.centroid.x) * sc;
                a.cy = (a.cy - m.centroid.y) * sc;
                a.r *= sc;
            }
            if (std::abs(m.area - 1.0) < 1e-13 && std::hypot(m.centroid.x, m.centroid.y) < 1e-13) break;
        }
        const ArcMoments m1 = compute_arc_moments(arcs);
        if (std::abs(m1.area - 1.0) > 1e-9 || std::hypot(m1.centroid.x, m1.centroid.y) > 1e-9) {
            throw std::runtime_error("arc body unit-area normalization failed");
        }
        p_norm = m1.perimeter;
    }
    if (out_norm_perim) *out_norm_perim = p_norm;

    std::vector<Arc> pieces;
    for (const auto& ar : arcs) {
        double a0 = ar.a0, a1 = ar.a1;
        while (a0 < 0.0) { a0 += kTwoPi; a1 += kTwoPi; }
        while (a0 >= kTwoPi) { a0 -= kTwoPi; a1 -= kTwoPi; }
        if (a1 - a0 <= 1e-13) continue;
        if (a1 <= kTwoPi + 1e-13) {
            pieces.push_back({ar.cx, ar.cy, ar.r, a0, std::min(a1, kTwoPi)});
        } else {
            if (kTwoPi - a0 > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.r, a0, kTwoPi});
            double rem = a1 - kTwoPi;
            while (rem > kTwoPi) {
                pieces.push_back({ar.cx, ar.cy, ar.r, 0.0, kTwoPi});
                rem -= kTwoPi;
            }
            if (rem > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.r, 0.0, rem});
        }
    }
    std::sort(pieces.begin(), pieces.end(), [](const Arc& a, const Arc& b) { return a.a0 < b.a0; });
    if (pieces.empty() || std::abs(pieces.front().a0) > 1e-7 || std::abs(pieces.back().a1 - kTwoPi) > 1e-7) {
        throw std::invalid_argument("incomplete arc_spline Gauss map (must cover [0, 2*pi])");
    }
    pieces.front().a0 = 0.0;
    pieces.back().a1 = kTwoPi;
    for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        const double gap = pieces[i + 1].a0 - pieces[i].a1;
        if (std::abs(gap) > 1e-7) throw std::invalid_argument("arc_spline Gauss-map gap");
        const double mid = 0.5 * (pieces[i].a1 + pieces[i + 1].a0);
        pieces[i].a1 = mid;
        pieces[i + 1].a0 = mid;
    }

    std::vector<Arc> compiled;
    for (const auto& p : pieces) {
        const double span = p.a1 - p.a0;
        if (span <= 1e-13) continue;
        const int nsub = std::max(1, static_cast<int>(std::ceil(span / kMaxArcSpan)));
        for (int k = 0; k < nsub; ++k) {
            const double t0 = (k == 0) ? p.a0 : (p.a0 + span * k / nsub);
            const double t1 = (k + 1 == nsub) ? p.a1 : (p.a0 + span * (k + 1) / nsub);
            compiled.push_back({p.cx, p.cy, p.r, t0, t1});
        }
    }

    const size_t M = compiled.size();
    double rmax = 0.0;
    for (size_t i = 0; i < M; ++i) {
        const Arc& a = compiled[i];
        const Arc& b = compiled[(i + 1) % M];
        const double ux = std::cos(a.a1), uy = std::sin(a.a1);
        const double h1 = ux * a.cx + uy * a.cy + a.r;
        const double h2 = ux * b.cx + uy * b.cy + b.r;
        if (std::abs(h1 - h2) > 1e-6) {
            throw std::invalid_argument("arc_spline support discontinuity at junction " + std::to_string(i));
        }
        const Vec2 p0{a.cx + a.r * std::cos(a.a0), a.cy + a.r * std::sin(a.a0)};
        const Vec2 p1{a.cx + a.r * ux, a.cy + a.r * uy};
        rmax = std::max(rmax, std::max(std::hypot(p0.x, p0.y), std::hypot(p1.x, p1.y)));
        const double cn = std::hypot(a.cx, a.cy);
        if (cn > 1e-14) {
            const double u0x = std::cos(a.a0), u0y = std::sin(a.a0);
            if ((u0x * a.cy - u0y * a.cx) > 0.0 && (a.cx * uy - a.cy * ux) > 0.0) {
                rmax = std::max(rmax, cn + a.r);
            }
        } else {
            rmax = std::max(rmax, a.r);
        }
    }
    if (out_norm_rmax) *out_norm_rmax = rmax;
    return compiled;
}

inline int count_compiled_arcs_for_disk_hull(const std::vector<Disk>& input_disks) {
    if (input_disks.empty()) throw std::invalid_argument("empty disk list");
    std::vector<bool> keep(input_disks.size(), true);
    for (size_t i = 0; i < input_disks.size(); ++i) {
        if (!std::isfinite(input_disks[i].x) || !std::isfinite(input_disks[i].y) ||
            !std::isfinite(input_disks[i].r) || input_disks[i].r < 0.0) {
            throw std::invalid_argument("invalid disk in disk_hull");
        }
        if (!keep[i]) continue;
        for (size_t j = 0; j < input_disks.size(); ++j) {
            if (i == j || !keep[j]) continue;
            const double d = std::hypot(input_disks[i].x - input_disks[j].x, input_disks[i].y - input_disks[j].y);
            if (d + input_disks[i].r <= input_disks[j].r + 1e-12) {
                if (d < 1e-12 && std::abs(input_disks[i].r - input_disks[j].r) < 1e-12 && i < j) continue;
                keep[i] = false;
                break;
            }
        }
    }
    std::vector<Disk> active;
    for (size_t i = 0; i < input_disks.size(); ++i) if (keep[i]) active.push_back(input_disks[i]);
    if (active.empty()) throw std::invalid_argument("all disks pruned in disk_hull");
    if (active.size() == 1) {
        if (!(active[0].r > 0.0)) throw std::invalid_argument("single zero-radius disk is degenerate");
        return static_cast<int>(compile_arcs_gauss_map({{0.0, 0.0, active[0].r, 0.0, kTwoPi}}, false).size());
    }
    struct Edge { int from, to; double psi; };
    std::vector<Edge> edges;
    const int n = static_cast<int>(active.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dx = active[j].x - active[i].x;
            const double dy = active[j].y - active[i].y;
            const double L = std::hypot(dx, dy);
            const double dr = active[i].r - active[j].r;
            if (L <= std::abs(dr) + 1e-12) continue;
            const double ex = dx / L, ey = dy / L;
            const double epx = ey, epy = -ex;
            const double c = dr / L;
            const double s = std::sqrt(std::max(0.0, 1.0 - c * c));
            const double nx = c * ex + s * epx;
            const double ny = c * ey + s * epy;
            const double tx = -ny, ty = nx;
            const double H = nx * active[i].x + ny * active[i].y + active[i].r;
            const double ti = tx * (active[i].x + active[i].r * nx) + ty * (active[i].y + active[i].r * ny);
            const double tj = tx * (active[j].x + active[j].r * nx) + ty * (active[j].y + active[j].r * ny);
            bool ok = (tj >= ti - 1e-11);
            for (int m = 0; m < n && ok; ++m) {
                if (m == i || m == j) continue;
                const double hm = nx * active[m].x + ny * active[m].y + active[m].r;
                if (hm > H + 1e-10) ok = false;
                else if (hm >= H - 1e-10) {
                    const double tm = tx * (active[m].x + active[m].r * nx) + ty * (active[m].y + active[m].r * ny);
                    if (tm < ti - 1e-10 || tm > tj + 1e-10) ok = false;
                }
            }
            if (ok) edges.push_back({i, j, wrap_0_2pi(std::atan2(ny, nx))});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.psi < b.psi; });
    std::vector<Edge> clean;
    for (const auto& e : edges) {
        if (!clean.empty() && std::abs(e.psi - clean.back().psi) < 1e-9) continue;
        clean.push_back(e);
    }
    if (clean.size() >= 2 && (kTwoPi - clean.back().psi + clean.front().psi) < 1e-9) clean.pop_back();
    if (clean.size() < 2) throw std::invalid_argument("disk_hull bitangent topology failed");
    std::vector<Arc> raw;
    const size_t E = clean.size();
    for (size_t q = 0; q < E; ++q) {
        const auto& prev = clean[(q + E - 1) % E];
        const auto& curr = clean[q];
        double a0 = prev.psi, a1 = curr.psi;
        if (a1 <= a0 + 1e-12) a1 += kTwoPi;
        const auto& dk = active[static_cast<size_t>(curr.from)];
        raw.push_back({dk.x, dk.y, dk.r, a0, a1});
    }
    return static_cast<int>(compile_arcs_gauss_map(raw, false).size());
}

inline int count_compiled_arcs_for_polygon(const std::vector<Vec2>& verts, double r = 0.0) {
    std::vector<Disk> disks;
    disks.reserve(verts.size());
    for (const auto& v : verts) disks.push_back({v.x, v.y, r});
    return count_compiled_arcs_for_disk_hull(disks);
}

inline double eval_compiled_arc_support(const std::vector<Arc>& compiled, double theta) noexcept {
    const double t = wrap_0_2pi(theta);
    size_t lo = 0, hi = compiled.size() - 1;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (compiled[mid].a1 <= t) lo = mid + 1;
        else hi = mid;
    }
    const Arc& a = compiled[lo];
    return a.cx * std::cos(t) + a.cy * std::sin(t) + a.r;
}

inline std::vector<Arc> build_convex_biarcs(
    const std::vector<Vec2>& pts,
    const std::vector<double>& normal_angles
) {
    const size_t m = pts.size();
    if (m < 4 || normal_angles.size() != m) {
        throw std::invalid_argument("convex biarc requires at least 4 (point, normal) panels");
    }
    std::vector<double> thetas;
    thetas.reserve(m + 1);
    thetas.push_back(normal_angles[0]);
    for (size_t j = 1; j < m; ++j) {
        double th = normal_angles[j];
        while (th <= thetas.back()) th += kTwoPi;
        thetas.push_back(th);
    }
    thetas.push_back(thetas.front() + kTwoPi);

    std::vector<Arc> arcs;
    arcs.reserve(2 * m);
    for (size_t j = 0; j < m; ++j) {
        const Vec2 p0 = pts[j];
        const Vec2 p1 = pts[(j + 1) % m];
        const double th0 = thetas[j];
        const double th1 = thetas[j + 1];
        const double dth = th1 - th0;
        if (dth <= 1e-12 || dth >= kPi - 1e-6) {
            throw std::invalid_argument("biarc panel has invalid normal turn angle");
        }
        const double dx = p1.x - p0.x, dy = p1.y - p0.y;
        const double L = std::hypot(dx, dy);
        if (L <= 1e-13) throw std::invalid_argument("biarc panel has zero chord length");

        const double a0 = th0 + kHalfPi;
        double psi = std::atan2(dy, dx);
        while (psi < a0 - kPi) psi += kTwoPi;
        while (psi > a0 + kPi) psi -= kTwoPi;
        const double al1 = psi - a0;
        const double al2 = (th1 + kHalfPi) - psi;
        if (al1 <= 1e-11 || al2 <= 1e-11) {
            throw std::invalid_argument("biarc panel is nonconvex or flat");
        }
        const double sh = std::sin(0.5 * dth);
        const double R1 = L * std::sin(0.5 * al2) / (2.0 * sh * std::sin(0.5 * al1));
        const double R2 = L * std::sin(0.5 * al1) / (2.0 * sh * std::sin(0.5 * al2));
        if (!std::isfinite(R1) || !std::isfinite(R2) || !(R1 > 0.0) || !(R2 > 0.0)) {
            throw std::invalid_argument("biarc produced invalid arc radius");
        }
        const double thm = th0 + al1;
        const double c1x = p0.x - R1 * std::cos(th0);
        const double c1y = p0.y - R1 * std::sin(th0);
        const double mx = c1x + R1 * std::cos(thm);
        const double my = c1y + R1 * std::sin(thm);
        const double c2x = mx - R2 * std::cos(thm);
        const double c2y = my - R2 * std::sin(thm);
        const double ex = c2x + R2 * std::cos(th1);
        const double ey = c2y + R2 * std::sin(th1);
        if (std::hypot(ex - p1.x, ey - p1.y) > 1e-9 * std::max(1.0, L)) {
            throw std::runtime_error("biarc panel failed to close");
        }
        arcs.push_back({c1x, c1y, R1, th0, thm});
        arcs.push_back({c2x, c2y, R2, thm, th1});
    }
    return arcs;
}

inline double hausdorff_polygon_vs_reference_pts(
    const std::vector<Vec2>& poly,
    const std::vector<Vec2>& ref_pts,
    int sub_per_edge
) noexcept {
    const size_t n = poly.size();
    const size_t m = ref_pts.size();
    double d_max = 0.0;
    // Reference points -> polygon edges (check local window if evenly subdivided, else all edges)
    const bool local_ok = (sub_per_edge > 0 && m == n * static_cast<size_t>(sub_per_edge));
    for (size_t k = 0; k < m; ++k) {
        double best = std::numeric_limits<double>::infinity();
        if (local_ok) {
            const size_t j = k / static_cast<size_t>(sub_per_edge);
            for (int off = -2; off <= 2; ++off) {
                const size_t e = (j + n + static_cast<size_t>(off)) % n;
                best = std::min(best, dist_point_segment(ref_pts[k], poly[e], poly[(e + 1) % n]));
            }
        } else {
            for (size_t e = 0; e < n; ++e) {
                best = std::min(best, dist_point_segment(ref_pts[k], poly[e], poly[(e + 1) % n]));
            }
        }
        d_max = std::max(d_max, best);
    }
    // Polygon vertices & edge midpoints -> reference polyline
    for (size_t j = 0; j < n; ++j) {
        const Vec2 mid{0.5 * (poly[j].x + poly[(j + 1) % n].x), 0.5 * (poly[j].y + poly[(j + 1) % n].y)};
        for (const Vec2 q : {poly[j], mid}) {
            double best = std::numeric_limits<double>::infinity();
            if (local_ok) {
                const size_t base = j * static_cast<size_t>(sub_per_edge);
                const int win = 2 * sub_per_edge;
                for (int off = -win; off <= win; ++off) {
                    const size_t e = (base + m + static_cast<size_t>(off)) % m;
                    best = std::min(best, dist_point_segment(q, ref_pts[e], ref_pts[(e + 1) % m]));
                }
            } else {
                for (size_t e = 0; e < m; ++e) {
                    best = std::min(best, dist_point_segment(q, ref_pts[e], ref_pts[(e + 1) % m]));
                }
            }
            d_max = std::max(d_max, best);
        }
    }
    return d_max;
}

inline void append_double_json(double v, std::string& out) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    if (v == 0.0) v = 0.0;
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        std::ostringstream oss;
        oss << std::setprecision(17) << v;
        out += oss.str();
    }
}

inline void append_escaped_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
}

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
// 1. Native Analytic & Exact Discrete Builders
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

// ---------------------------------------------------------------------------
// 2. Ordinary C++ Functions & Lambdas (Empirical Diagnostics Only — No Fabricated Bounds)
// ---------------------------------------------------------------------------

template <class Fn>
inline ParticleGeometry from_polar(
    const std::string& id,
    Fn&& r_of_phi,
    int n_samples,
    double phi0 = 0.0,
    int check_subdiv = 16
) {
    if (n_samples < 3) throw std::invalid_argument("from_polar requires n_samples >= 3");
    if (!std::isfinite(phi0)) throw std::invalid_argument("phi0 must be finite");
    if (check_subdiv < 2) check_subdiv = 2;

    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    const double h = kTwoPi / static_cast<double>(n_samples);
    for (int j = 0; j < n_samples; ++j) {
        const double phi = phi0 + j * h;
        const double r = static_cast<double>(r_of_phi(phi));
        if (!std::isfinite(r) || !(r > 0.0)) {
            throw std::invalid_argument(
                "from_polar: r(phi) must be strictly positive and finite (got " + std::to_string(r) + ")");
        }
        raw.push_back({r * std::cos(phi), r * std::sin(phi)});
    }
    raw = detail::clean_simple_polygon(std::move(raw));

    // Finer-grid empirical diagnostic (explicitly NOT a formal bound for an arbitrary callable)
    const int n_ref = n_samples * check_subdiv;
    std::vector<Vec2> ref_raw;
    ref_raw.reserve(static_cast<size_t>(n_ref));
    const double h_ref = kTwoPi / static_cast<double>(n_ref);
    for (int k = 0; k < n_ref; ++k) {
        const double phi = phi0 + k * h_ref;
        const double r = static_cast<double>(r_of_phi(phi));
        if (!std::isfinite(r) || !(r > 0.0)) {
            throw std::invalid_argument(
                "from_polar: r(phi) becomes non-positive on finer reference grid (" + std::to_string(r) + ")");
        }
        ref_raw.push_back({r * std::cos(phi), r * std::sin(phi)});
    }

    const auto m_raw = detail::compute_poly_moments(raw);
    const auto m_ref = detail::compute_poly_moments(ref_raw);
    const auto norm_poly = detail::normalize_poly(raw, m_raw.signed_area, m_raw.centroid);
    const auto norm_ref = detail::normalize_poly(ref_raw, m_ref.signed_area, m_ref.centroid);

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = false;
    rep.method = "polar_callable_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = m_ref.signed_area;
    rep.raw_area = m_raw.signed_area;
    rep.area_rel_diff = std::abs(m_raw.signed_area - m_ref.signed_area) / m_ref.signed_area;
    const double p_norm_raw = m_raw.perimeter / std::sqrt(m_raw.signed_area);
    const double p_norm_ref = m_ref.perimeter / std::sqrt(m_ref.signed_area);
    rep.perimeter_rel_diff = std::abs(p_norm_raw - p_norm_ref) / p_norm_ref;
    const int sub_used = (raw.size() == static_cast<size_t>(n_samples)) ? check_subdiv : 0;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, sub_used);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_poly, norm_ref, sub_used);
    rep.note = "Empirical check against " + std::to_string(check_subdiv) +
               "x finer grid; no formal error bound exists for an arbitrary callable.";
    return detail::finalize_polygon_or_union(id, raw, std::move(rep));
}

template <class Fn>
inline ParticleGeometry from_parametric(
    const std::string& id,
    Fn&& xy_of_t,
    int n_samples,
    double t0 = 0.0,
    int check_subdiv = 16
) {
    if (n_samples < 3) throw std::invalid_argument("from_parametric requires n_samples >= 3");
    if (!std::isfinite(t0)) throw std::invalid_argument("t0 must be finite");
    if (check_subdiv < 2) check_subdiv = 2;

    auto to_vec2 = [](auto&& pt) -> Vec2 {
        if constexpr (std::is_same_v<std::decay_t<decltype(pt)>, Vec2>) {
            return pt;
        } else {
            return Vec2{static_cast<double>(pt.first), static_cast<double>(pt.second)};
        }
    };

    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    const double h = kTwoPi / static_cast<double>(n_samples);
    for (int j = 0; j < n_samples; ++j) raw.push_back(to_vec2(xy_of_t(t0 + j * h)));
    raw = detail::clean_simple_polygon(std::move(raw));

    const int n_ref = n_samples * check_subdiv;
    std::vector<Vec2> ref_raw;
    ref_raw.reserve(static_cast<size_t>(n_ref));
    const double h_ref = kTwoPi / static_cast<double>(n_ref);
    for (int k = 0; k < n_ref; ++k) ref_raw.push_back(to_vec2(xy_of_t(t0 + k * h_ref)));
    const auto m_raw = detail::compute_poly_moments(raw);
    auto m_ref = detail::compute_poly_moments(ref_raw);
    if (m_ref.signed_area < 0.0) {
        std::reverse(ref_raw.begin(), ref_raw.end());
        m_ref = detail::compute_poly_moments(ref_raw);
    }
    const auto norm_poly = detail::normalize_poly(raw, m_raw.signed_area, m_raw.centroid);
    const auto norm_ref = detail::normalize_poly(ref_raw, m_ref.signed_area, m_ref.centroid);

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = false;
    rep.method = "parametric_callable_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = m_ref.signed_area;
    rep.raw_area = m_raw.signed_area;
    rep.area_rel_diff = std::abs(m_raw.signed_area - m_ref.signed_area) / m_ref.signed_area;
    const double p_norm_raw = m_raw.perimeter / std::sqrt(m_raw.signed_area);
    const double p_norm_ref = m_ref.perimeter / std::sqrt(m_ref.signed_area);
    rep.perimeter_rel_diff = std::abs(p_norm_raw - p_norm_ref) / p_norm_ref;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, 0);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_poly, norm_ref, 0);
    rep.note = "Empirical check against " + std::to_string(check_subdiv) +
               "x finer grid; no formal error bound exists for an arbitrary callable.";
    return detail::finalize_polygon_or_union(id, raw, std::move(rep));
}

// ---------------------------------------------------------------------------
// 3a. Exact Continuous Polar Fourier Shape (ZERO polygon discretization!)
// ---------------------------------------------------------------------------

inline ParticleGeometry from_polar_fourier_continuous(
    const std::string& id,
    double a0,
    const std::vector<FourierMode>& raw_modes,
    bool normalize_area = true
) {
    if (!std::isfinite(a0) || !(a0 > 0.0)) {
        throw std::invalid_argument("polar_fourier a0 must be positive and finite");
    }
    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (m.k < 1) throw std::invalid_argument("polar_fourier harmonic order k must be >= 1");
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        auto it = std::find_if(modes.begin(), modes.end(), [&](const FourierMode& x) { return x.k == m.k; });
        if (it != modes.end()) {
            it->cos_coeff += m.cos_coeff;
            it->sin_coeff += m.sin_coeff;
        } else {
            modes.push_back(m);
        }
    }
    modes.erase(std::remove_if(modes.begin(), modes.end(), [](const FourierMode& m) {
        return m.cos_coeff == 0.0 && m.sin_coeff == 0.0;
    }), modes.end());
    std::sort(modes.begin(), modes.end(), [](const FourierMode& x, const FourierMode& y) { return x.k < y.k; });

    int k_max = 1;
    int m_cont = 0;
    double sum_amp = 0.0, sum_k_amp = 0.0, sum_k2_amp = 0.0, sum_sq = 0.0;
    for (const auto& m : modes) {
        k_max = std::max(k_max, m.k);
        m_cont = detail::gcd_int(m_cont, m.k);
        const double amp = std::hypot(m.cos_coeff, m.sin_coeff);
        sum_amp += amp;
        sum_k_amp += static_cast<double>(m.k) * amp;
        sum_k2_amp += static_cast<double>(m.k) * static_cast<double>(m.k) * amp;
        sum_sq += m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff;
    }

    auto eval = [&](double phi, double& r, double& dr, double& d2r) {
        r = a0; dr = 0.0; d2r = 0.0;
        for (const auto& m : modes) {
            const double ang = m.k * phi;
            const double c = std::cos(ang), s = std::sin(ang);
            const double fk = static_cast<double>(m.k);
            const double term = m.cos_coeff * c + m.sin_coeff * s;
            r += term;
            dr += fk * (-m.cos_coeff * s + m.sin_coeff * c);
            d2r -= fk * fk * term;
        }
    };

    const int n_chk = std::max(256, 64 * k_max);
    const double h_chk = kTwoPi / static_cast<double>(n_chk);
    double r_min_grid = std::numeric_limits<double>::infinity();
    double r_max_grid = 0.0;
    double min_kappa_num = std::numeric_limits<double>::infinity();
    double perim_raw = 0.0;
    double cx_int = 0.0, cy_int = 0.0;
    for (int i = 0; i < n_chk; ++i) {
        const double phi = i * h_chk;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        r_min_grid = std::min(r_min_grid, r);
        r_max_grid = std::max(r_max_grid, r);
        min_kappa_num = std::min(min_kappa_num, r * r + 2.0 * dr * dr - r * d2r);
        perim_raw += std::hypot(r, dr) * h_chk;
        const double r3 = r * r * r;
        cx_int += r3 * std::cos(phi) * h_chk;
        cy_int += r3 * std::sin(phi) * h_chk;
    }
    if (!(r_min_grid > 0.0) || (a0 <= sum_amp && (r_min_grid - 0.5 * h_chk * sum_k_amp) <= 0.0)) {
        const int n_fine = std::max(4096, 256 * k_max);
        const double h_fine = kTwoPi / static_cast<double>(n_fine);
        double r_min_fine = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n_fine; ++i) {
            double r, dr, d2r;
            eval(i * h_fine, r, dr, d2r);
            r_min_fine = std::min(r_min_fine, r);
        }
        if (!(r_min_fine - (h_fine * h_fine / 8.0) * sum_k2_amp > 0.0)) {
            throw std::invalid_argument("polar_fourier r(phi) is not strictly positive everywhere");
        }
    }

    const double A_ex = kPi * (a0 * a0 + 0.5 * sum_sq);
    const double sc = normalize_area ? (1.0 / std::sqrt(A_ex)) : 1.0;

    ParticleGeometry g;
    g.id = id.empty() ? "polar_fourier" : id;
    g.kind = GeometryKind::PolarFourier;
    g.fourier_a0 = a0;
    g.fourier_modes = std::move(modes);
    g.fourier_normalize_area = normalize_area;
    g.is_convex = (min_kappa_num > 1e-12);
    g.verified_continuous_symmetry = m_cont;
    g.verified_dyadic_symmetry = (m_cont == 0) ? 0 : ((m_cont % 4 == 0) ? 4 : ((m_cont % 2 == 0) ? 2 : 1));
    g.raw_area = A_ex;
    g.raw_centroid = (m_cont == 0 || m_cont >= 2) ? Vec2{0.0, 0.0} : Vec2{cx_int / (3.0 * A_ex), cy_int / (3.0 * A_ex)};
    g.norm_perimeter = perim_raw * sc;
    g.norm_r_max = (r_max_grid + (h_chk * h_chk / 8.0) * sum_k2_amp) * sc;
    g.report.exact_input = true;
    g.report.has_certified_bound = true;
    g.report.method = "exact_continuous_polar_fourier";
    g.report.ref_area = A_ex;
    g.report.raw_area = A_ex;
    g.report.area_rel_diff = 0.0;
    g.report.perimeter_rel_diff = 0.0;
    g.report.hausdorff_raw = 0.0;
    g.report.hausdorff_norm = 0.0;
    g.report.hausdorff_raw_bound = 0.0;
    g.report.hausdorff_norm_bound = 0.0;
    g.report.note = "Exact continuous polar Fourier curve (zero polygon discretization; CPU continuous engine).";
    return g;
}

// ---------------------------------------------------------------------------
// 3b. Explicit Finite Fourier Series -> User-Requested Discrete Polygon / Biarc
//     (Certified Mathematical Bounds!)
// ---------------------------------------------------------------------------

inline ParticleGeometry from_polar_fourier(
    const std::string& id,
    double r0,
    const std::vector<FourierMode>& raw_modes,
    int n_samples,
    CurveTarget target = CurveTarget::Polygon
) {
    if (!std::isfinite(r0) || !(r0 > 0.0)) throw std::invalid_argument("polar_fourier r0 must be > 0");
    if (n_samples < 3) throw std::invalid_argument("n_samples must be >= 3");

    // Merge duplicate harmonic orders k and drop exact zeros before Parseval / symmetry checks
    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (m.k < 1) throw std::invalid_argument("polar_fourier harmonic order k must be >= 1");
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        auto it = std::find_if(modes.begin(), modes.end(), [&](const FourierMode& x) { return x.k == m.k; });
        if (it != modes.end()) {
            it->cos_coeff += m.cos_coeff;
            it->sin_coeff += m.sin_coeff;
        } else {
            modes.push_back(m);
        }
    }
    modes.erase(
        std::remove_if(modes.begin(), modes.end(),
                       [](const FourierMode& m) { return m.cos_coeff == 0.0 && m.sin_coeff == 0.0; }),
        modes.end());

    int max_k = 0;
    double sum_a2_b2 = 0.0;
    double r_lip = 0.0;
    double r_hi = r0, dr_hi = 0.0, d2r_hi = 0.0, d3r_hi = 0.0;
    for (const auto& m : modes) {
        max_k = std::max(max_k, m.k);
        const double c = std::hypot(m.cos_coeff, m.sin_coeff);
        sum_a2_b2 += m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff;
        r_lip += m.k * c;
        r_hi += c;
        dr_hi += m.k * c;
        d2r_hi += static_cast<double>(m.k) * m.k * c;
        d3r_hi += static_cast<double>(m.k) * m.k * m.k * c;
    }

    auto eval = [&](double phi, double& r, double& dr, double& d2r) noexcept {
        r = r0; dr = 0.0; d2r = 0.0;
        for (const auto& m : modes) {
            const double ck = std::cos(m.k * phi);
            const double sk = std::sin(m.k * phi);
            const double v = m.cos_coeff * ck + m.sin_coeff * sk;
            r += v;
            dr += m.k * (-m.cos_coeff * sk + m.sin_coeff * ck);
            d2r -= static_cast<double>(m.k) * m.k * v;
        }
    };

    // Certified positivity & curvature scan
    const int grid_n = std::max(2048, 64 * std::max(1, max_k));
    double r_min = std::numeric_limits<double>::infinity();
    double n_min = std::numeric_limits<double>::infinity();
    double g2_max = 0.0;
    double perim_ex = 0.0;
    for (int j = 0; j < grid_n; ++j) {
        const double phi = kTwoPi * j / grid_n;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        r_min = std::min(r_min, r);
        n_min = std::min(n_min, r * r + 2.0 * dr * dr - r * d2r);
        g2_max = std::max(g2_max, std::hypot(d2r - r, 2.0 * dr));
        perim_ex += std::hypot(r, dr);
    }
    perim_ex *= kTwoPi / grid_n;
    const double r_min_cert = r_min - (kPi / grid_n) * r_lip;
    if (r_min <= 1e-12 * r0 || (r_min_cert <= 0.0 && r_min <= 1e-9 * r0)) {
        throw std::invalid_argument("polar_fourier radius becomes non-positive; not a simple star-shaped curve");
    }

    // Exact Parseval area & exact trig-polynomial centroid
    const double A_ex = kPi * (r0 * r0 + 0.5 * sum_a2_b2);
    const int mq = std::max(64, 4 * (3 * max_k + 2));
    double mx = 0.0, my = 0.0;
    for (int j = 0; j < mq; ++j) {
        const double phi = kTwoPi * j / mq;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        const double r3 = r * r * r;
        mx += r3 * std::cos(phi);
        my += r3 * std::sin(phi);
    }
    Vec2 C_ex{(mx * kTwoPi / mq) / (3.0 * A_ex), (my * kTwoPi / mq) / (3.0 * A_ex)};
    if (std::abs(C_ex.x) < 1e-14) C_ex.x = 0.0;
    if (std::abs(C_ex.y) < 1e-14) C_ex.y = 0.0;
    const double sc_ex = 1.0 / std::sqrt(A_ex);
    const double p_norm_ex = perim_ex * sc_ex;

    const double m2_spec = std::hypot(r_hi + d2r_hi, 2.0 * dr_hi);
    const double m3_spec = std::hypot(d3r_hi + 3.0 * dr_hi, r_hi + 3.0 * d2r_hi);
    const double m2_cert = std::min(m2_spec, g2_max + (kPi / grid_n) * m3_spec);

    const double n_scale = r0 * r0 + (d2r_hi + r_hi) * r0;
    const bool analytic_convex = (n_min >= -1e-10 * n_scale);

    if (target == CurveTarget::ArcSpline) {
        if (!analytic_convex) {
            throw std::invalid_argument(
                "polar_fourier with CurveTarget::ArcSpline requires a convex curve; "
                "use CurveTarget::Polygon for exact nonconvex decomposition (never hulled)");
        }
        if (n_samples < 8 || (n_samples % 2) != 0) {
            throw std::invalid_argument("CurveTarget::ArcSpline biarc requires an even n_samples >= 8 (number of arcs)");
        }
        const int n_panels = n_samples / 2;
        // Align phi0 to outward normal theta = 0 so 0 arcs straddle 0/2pi
        double phi0 = 0.0;
        {
            const int scan_m = std::max(256, 32 * std::max(1, max_k));
            for (int j = 0; j < scan_m; ++j) {
                const double p0 = kTwoPi * j / scan_m;
                const double p1 = kTwoPi * (j + 1) / scan_m;
                double r0v, dr0, d20, r1v, dr1, d21;
                eval(p0, r0v, dr0, d20);
                eval(p1, r1v, dr1, d21);
                const double tx0 = dr0 * std::cos(p0) - r0v * std::sin(p0);
                const double ty0 = dr0 * std::sin(p0) + r0v * std::cos(p0);
                const double tx1 = dr1 * std::cos(p1) - r1v * std::sin(p1);
                const double ty1 = dr1 * std::sin(p1) + r1v * std::cos(p1);
                if (ty0 > 0.0 && ty1 > 0.0 && tx0 >= 0.0 && tx1 <= 0.0) {
                    double lo = p0, hi = p1;
                    for (int it = 0; it < 60; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        double rm, drm, d2m;
                        eval(mid, rm, drm, d2m);
                        if (drm * std::cos(mid) - rm * std::sin(mid) > 0.0) lo = mid;
                        else hi = mid;
                    }
                    phi0 = detail::wrap_0_2pi(0.5 * (lo + hi));
                    break;
                }
            }
        }
        std::vector<Vec2> pts;
        std::vector<double> ths;
        pts.reserve(static_cast<size_t>(n_panels));
        ths.reserve(static_cast<size_t>(n_panels));
        const double dphi = kTwoPi / n_panels;
        for (int j = 0; j < n_panels; ++j) {
            const double phi = phi0 + j * dphi;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            const double cp = std::cos(phi), sp = std::sin(phi);
            const double tx = dr * cp - r * sp, ty = dr * sp + r * cp;
            const double tn = std::hypot(tx, ty);
            pts.push_back({r * cp, r * sp});
            ths.push_back(detail::wrap_0_2pi(std::atan2(-tx / tn, ty / tn)));
        }
        const auto raw_arcs = detail::build_convex_biarcs(pts, ths);
        detail::ArcMoments m_arc{};
        double p_norm = 0.0, rmax_norm = 0.0;
        const auto comp_norm = detail::compile_arcs_gauss_map(raw_arcs, true, &m_arc, &p_norm, &rmax_norm);
        const auto comp_raw = detail::compile_arcs_gauss_map(raw_arcs, false);

        // Provable panelwise min(h_tri, ODE O(M^-3)) bound
        const double n_lip = 2.0 * r_hi * dr_hi + 3.0 * dr_hi * d2r_hi + r_hi * d3r_hi;
        const double sp_lip = std::hypot(dr_hi, d2r_hi);
        double raw_bnd = 0.0;
        for (int j = 0; j < n_panels; ++j) {
            const Arc& a1 = raw_arcs[static_cast<size_t>(2 * j)];
            const Arc& a2 = raw_arcs[static_cast<size_t>(2 * j + 1)];
            const double al1 = a1.a1 - a1.a0;
            const double al2 = a2.a1 - a2.a0;
            const Vec2 p0 = pts[static_cast<size_t>(j)];
            const Vec2 p1 = pts[static_cast<size_t>((j + 1) % n_panels)];
            const double L = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const double h_tri = L * std::sin(al1) * std::sin(al2) / std::sin(al1 + al2);
            const int S = 16;
            const double st = dphi / S;
            double nlo = 1e300, nhi = -1e300, splo = 1e300, sphi = -1e300;
            for (int s = 0; s <= S; ++s) {
                double r, dr, d2r;
                eval(phi0 + j * dphi + s * st, r, dr, d2r);
                const double nv = r * r + 2.0 * dr * dr - r * d2r;
                const double spv = std::hypot(r, dr);
                nlo = std::min(nlo, nv); nhi = std::max(nhi, nv);
                splo = std::min(splo, spv); sphi = std::max(sphi, spv);
            }
            const double n_min_c = nlo - 0.5 * st * n_lip;
            const double n_max_c = nhi + 0.5 * st * n_lip;
            const double sp_min_c = std::max(0.0, splo - 0.5 * st * sp_lip);
            const double sp_max_c = sphi + 0.5 * st * sp_lip;
            double pbnd = h_tri;
            if (n_min_c > 1e-9) {
                const double rho_lo = (sp_min_c * sp_min_c * sp_min_c) / n_max_c;
                const double rho_hi = (sp_max_c * sp_max_c * sp_max_c) / n_min_c;
                const double b1 = (1.0 - std::cos(al1)) * std::max(std::abs(a1.r - rho_lo), std::abs(a1.r - rho_hi));
                const double b2 = (1.0 - std::cos(al2)) * std::max(std::abs(a2.r - rho_lo), std::abs(a2.r - rho_hi));
                pbnd = std::min(h_tri, std::max(b1, b2));
            }
            raw_bnd = std::max(raw_bnd, pbnd);
        }
        raw_bnd += 1e-14;

        double r_max_raw = 0.0;
        for (const auto& a : raw_arcs) {
            r_max_raw = std::max(r_max_raw, std::hypot(a.cx - m_arc.centroid.x, a.cy - m_arc.centroid.y) + a.r);
        }
        const double sc_arc = 1.0 / std::sqrt(m_arc.area);
        const double c_shift = std::hypot(m_arc.centroid.x - C_ex.x, m_arc.centroid.y - C_ex.y);
        const double norm_bnd = raw_bnd * sc_ex + std::abs(sc_arc - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

        // Exact support-function Hausdorff measurement (both bodies convex)
        double dH_raw = 0.0, dH_norm = 0.0;
        const int nsamp = std::max(512, 16 * n_panels);
        for (int k = 0; k < nsamp; ++k) {
            const double phi = phi0 + kTwoPi * k / nsamp;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            const double cp = std::cos(phi), sp = std::sin(phi);
            const double px = r * cp, py = r * sp;
            const double tx = dr * cp - r * sp, ty = dr * sp + r * cp;
            const double tn = std::hypot(tx, ty);
            const double ux = ty / tn, uy = -tx / tn;
            const double th = detail::wrap_0_2pi(std::atan2(uy, ux));
            const double h_ex_raw = px * ux + py * uy;
            const double h_a_raw = detail::eval_compiled_arc_support(comp_raw, th);
            dH_raw = std::max(dH_raw, std::abs(h_a_raw - h_ex_raw));
            const double h_ex_n = ((px - C_ex.x) * ux + (py - C_ex.y) * uy) * sc_ex;
            const double h_a_n = detail::eval_compiled_arc_support(comp_norm, th);
            dH_norm = std::max(dH_norm, std::abs(h_a_n - h_ex_n));
        }

        ParticleGeometry g;
        g.id = id.empty() ? "polar_fourier" : id;
        g.kind = GeometryKind::ArcSpline;
        g.is_convex = true;
        g.arcs = comp_norm;
        g.raw_area = m_arc.area;
        g.raw_centroid = m_arc.centroid;
        g.norm_perimeter = p_norm;
        g.norm_r_max = rmax_norm;
        g.report.exact_input = false;
        g.report.has_certified_bound = true;
        g.report.method = "polar_fourier_biarc";
        g.report.n_samples = n_samples;
        g.report.n_raw_arcs = static_cast<int>(raw_arcs.size());
        g.report.n_compiled_arcs = static_cast<int>(comp_norm.size());
        g.report.ref_area = A_ex;
        g.report.raw_area = m_arc.area;
        g.report.area_rel_diff = std::abs(m_arc.area - A_ex) / A_ex;
        g.report.perimeter_rel_diff = std::abs(p_norm - p_norm_ex) / p_norm_ex;
        g.report.hausdorff_raw = dH_raw;
        g.report.hausdorff_norm = dH_norm;
        g.report.hausdorff_raw_bound = raw_bnd;
        g.report.hausdorff_norm_bound = norm_bnd;
        g.report.note = "Certified geometric bound for exact real arithmetic; does not replace RSA saturation error.";
        int m_cont_arc = 0;
        for (const auto& m : modes) m_cont_arc = detail::gcd_int(m_cont_arc, m.k);
        g.verified_continuous_symmetry = m_cont_arc;
        return g;
    }

    // Exact algebraic rotational symmetry of the continuous finite polar Fourier series (0 = disk SO(2))
    int m_cont = 0;
    for (const auto& m : modes) m_cont = detail::gcd_int(m_cont, m.k);

    // Inscribed N-gon with certified linear-interpolation + triangle-inequality bound.
    // When exact C4 or C2 continuous symmetry holds and divides n_samples, generate the
    // fundamental sector and replicate by exact signed-swap (-y, x) or negation (-x, -y)
    // so there is zero trig phase drift across quadrants and Atlas accepts exact theta_period.
    const double h = kTwoPi / static_cast<double>(n_samples);
    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    if ((m_cont == 0 || m_cont % 4 == 0) && (n_samples % 4 == 0)) {
        const int q = n_samples / 4;
        for (int j = 0; j < n_samples; ++j) {
            const double phi = (j % q) * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            for (int rot = 0; rot < j / q; ++rot) v = {-v.y, v.x};
            raw.push_back(v);
        }
    } else if ((m_cont == 0 || m_cont % 2 == 0) && (n_samples % 2 == 0)) {
        const int half = n_samples / 2;
        for (int j = 0; j < n_samples; ++j) {
            const double phi = (j % half) * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            if (j >= half) v = {-v.x, -v.y};
            raw.push_back(v);
        }
    } else {
        for (int j = 0; j < n_samples; ++j) {
            const double phi = j * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            raw.push_back({r * std::cos(phi), r * std::sin(phi)});
        }
    }
    raw = detail::clean_simple_polygon(std::move(raw));
    const auto m_N = detail::compute_poly_moments(raw);
    const auto norm_N = detail::normalize_poly(raw, m_N.signed_area, m_N.centroid);
    const double sc_N = 1.0 / std::sqrt(m_N.signed_area);
    double r_max_raw = 0.0;
    for (const auto& p : raw) r_max_raw = std::max(r_max_raw, std::hypot(p.x - m_N.centroid.x, p.y - m_N.centroid.y));

    const double dH_raw_bnd = (h * h / 8.0) * m2_cert + 1e-14;
    const double c_shift = std::hypot(m_N.centroid.x - C_ex.x, m_N.centroid.y - C_ex.y);
    const double dH_norm_bnd = dH_raw_bnd * sc_ex + std::abs(sc_N - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

    // Fine reference measurement (16x)
    const int sub = 16;
    std::vector<Vec2> ref_raw, ref_norm;
    ref_raw.reserve(static_cast<size_t>(n_samples * sub));
    ref_norm.reserve(static_cast<size_t>(n_samples * sub));
    const double hr = h / sub;
    for (int k = 0; k < n_samples * sub; ++k) {
        const double phi = k * hr;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        const Vec2 p{r * std::cos(phi), r * std::sin(phi)};
        ref_raw.push_back(p);
        ref_norm.push_back({(p.x - C_ex.x) * sc_ex, (p.y - C_ex.y) * sc_ex});
    }

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = true;
    rep.method = "polar_fourier_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = A_ex;
    rep.raw_area = m_N.signed_area;
    rep.area_rel_diff = std::abs(m_N.signed_area - A_ex) / A_ex;
    rep.perimeter_rel_diff = std::abs(m_N.perimeter * sc_N - p_norm_ex) / p_norm_ex;
    const int sub_used = (raw.size() == static_cast<size_t>(n_samples)) ? sub : 0;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, sub_used);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_N, ref_norm, sub_used);
    rep.hausdorff_raw_bound = dH_raw_bnd;
    rep.hausdorff_norm_bound = dH_norm_bnd;
    rep.note = "Certified geometric bound for exact real arithmetic; does not replace RSA saturation error.";
    ParticleGeometry g = detail::finalize_polygon_or_union(id, raw, std::move(rep));
    g.verified_continuous_symmetry = m_cont;
    return g;
}

inline ParticleGeometry from_support_fourier(
    const std::string& id,
    double h0,
    const std::vector<FourierMode>& raw_modes,
    int n_samples,
    CurveTarget target = CurveTarget::Polygon
) {
    if (!std::isfinite(h0) || !(h0 > 0.0)) throw std::invalid_argument("support_fourier h0 must be > 0");
    if (n_samples < 3) throw std::invalid_argument("n_samples must be >= 3");

    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        if (m.k < 1) throw std::invalid_argument("support_fourier harmonic order k must be >= 2");
        auto it = std::find_if(modes.begin(), modes.end(), [&](const FourierMode& x) { return x.k == m.k; });
        if (it != modes.end()) {
            it->cos_coeff += m.cos_coeff;
            it->sin_coeff += m.sin_coeff;
        } else {
            modes.push_back(m);
        }
    }
    modes.erase(
        std::remove_if(modes.begin(), modes.end(),
                       [](const FourierMode& m) { return m.cos_coeff == 0.0 && m.sin_coeff == 0.0; }),
        modes.end());

    int max_k = 0;
    double blaschke_sum = 0.0;
    double rho_spec_max = h0;
    double rho_lip = 0.0;
    for (const auto& m : modes) {
        if (m.k == 1) {
            throw std::invalid_argument("support_fourier k=1 is pure translation; use harmonics k >= 2");
        }
        max_k = std::max(max_k, m.k);
        const double c = std::hypot(m.cos_coeff, m.sin_coeff);
        const double k2m1 = static_cast<double>(m.k) * m.k - 1.0;
        blaschke_sum += k2m1 * (m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff);
        rho_spec_max += k2m1 * c;
        rho_lip += m.k * k2m1 * c;
    }

    auto eval = [&](double th, double& h, double& hp, double& rho) noexcept {
        h = h0; hp = 0.0; rho = h0;
        for (const auto& m : modes) {
            if (m.k < 2) continue;
            const double ck = std::cos(m.k * th);
            const double sk = std::sin(m.k * th);
            const double v = m.cos_coeff * ck + m.sin_coeff * sk;
            h += v;
            hp += m.k * (-m.cos_coeff * sk + m.sin_coeff * ck);
            rho -= (static_cast<double>(m.k) * m.k - 1.0) * v;
        }
    };
    auto point = [&](double th) noexcept -> Vec2 {
        double h, hp, rho;
        eval(th, h, hp, rho);
        const double c = std::cos(th), s = std::sin(th);
        return {h * c - hp * s, h * s + hp * c};
    };

    const int grid_n = std::max(2048, 64 * std::max(1, max_k));
    double rho_min = std::numeric_limits<double>::infinity();
    double rho_max = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < grid_n; ++j) {
        double h, hp, rho;
        eval(kTwoPi * j / grid_n, h, hp, rho);
        rho_min = std::min(rho_min, rho);
        rho_max = std::max(rho_max, rho);
    }
    if (rho_min < -1e-10 * h0) {
        throw std::invalid_argument(
            "support_fourier violates convexity (min rho = h + h'' = " + std::to_string(rho_min) +
            " < 0); never silently hulled");
    }
    const double rho_max_cert = std::min(rho_spec_max, rho_max + (kPi / grid_n) * rho_lip);
    const double A_ex = kPi * (h0 * h0 - 0.5 * blaschke_sum);
    if (!(A_ex > 1e-14)) throw std::invalid_argument("support_fourier has non-positive area");
    const double P_ex = kTwoPi * h0;

    // Exact centroid via Green's theorem (trig polynomial of degree <= 3K + 1)
    const int mq = std::max(64, 4 * (3 * max_k + 2));
    double mx = 0.0, my = 0.0;
    for (int j = 0; j < mq; ++j) {
        const double th = kTwoPi * j / mq;
        const Vec2 p = point(th);
        double h, hp, rho;
        eval(th, h, hp, rho);
        mx += p.x * p.x * rho * std::cos(th);
        my += p.y * p.y * rho * std::sin(th);
    }
    Vec2 C_ex{0.5 * (mx * kTwoPi / mq) / A_ex, 0.5 * (my * kTwoPi / mq) / A_ex};
    if (std::abs(C_ex.x) < 1e-14) C_ex.x = 0.0;
    if (std::abs(C_ex.y) < 1e-14) C_ex.y = 0.0;
    const double sc_ex = 1.0 / std::sqrt(A_ex);
    const double p_norm_ex = P_ex * sc_ex;

    if (target == CurveTarget::ArcSpline) {
        if (n_samples < 8 || (n_samples % 2) != 0) {
            throw std::invalid_argument("CurveTarget::ArcSpline biarc requires an even n_samples >= 8");
        }
        const int n_panels = n_samples / 2;
        std::vector<Vec2> pts;
        std::vector<double> ths;
        pts.reserve(static_cast<size_t>(n_panels));
        ths.reserve(static_cast<size_t>(n_panels));
        for (int j = 0; j < n_panels; ++j) {
            const double th = kTwoPi * j / n_panels;
            pts.push_back(point(th));
            ths.push_back(th);
        }
        const auto raw_arcs = detail::build_convex_biarcs(pts, ths);
        detail::ArcMoments m_arc{};
        double p_norm = 0.0, rmax_norm = 0.0;
        const auto comp_norm = detail::compile_arcs_gauss_map(raw_arcs, true, &m_arc, &p_norm, &rmax_norm);
        const auto comp_raw = detail::compile_arcs_gauss_map(raw_arcs, false);

        double raw_bnd = 0.0;
        const int S = 12;
        for (int j = 0; j < n_panels; ++j) {
            const Arc& a1 = raw_arcs[static_cast<size_t>(2 * j)];
            const Arc& a2 = raw_arcs[static_cast<size_t>(2 * j + 1)];
            const double al1 = a1.a1 - a1.a0;
            const double al2 = a2.a1 - a2.a0;
            const Vec2 p0 = pts[static_cast<size_t>(j)];
            const Vec2 p1 = pts[static_cast<size_t>((j + 1) % n_panels)];
            const double L = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const double h_tri = L * std::sin(al1) * std::sin(al2) / std::sin(al1 + al2);
            auto sub_ode = [&](double t0, double t1, double R_arc) {
                const double span = t1 - t0;
                const double st = span / S;
                double rlo = 1e300, rhi = -1e300;
                for (int s = 0; s <= S; ++s) {
                    double h, hp, rho;
                    eval(t0 + s * st, h, hp, rho);
                    rlo = std::min(rlo, rho);
                    rhi = std::max(rhi, rho);
                }
                const double pad = 0.5 * st * rho_lip;
                return (1.0 - std::cos(span)) *
                       std::max(std::abs(R_arc - (rlo - pad)), std::abs(R_arc - (rhi + pad)));
            };
            const double ode_b = std::max(sub_ode(a1.a0, a1.a1, a1.r), sub_ode(a2.a0, a2.a1, a2.r));
            raw_bnd = std::max(raw_bnd, std::min(h_tri, ode_b));
        }
        raw_bnd += 1e-14;

        double r_max_raw = 0.0;
        for (const auto& a : raw_arcs) {
            r_max_raw = std::max(r_max_raw, std::hypot(a.cx - m_arc.centroid.x, a.cy - m_arc.centroid.y) + a.r);
        }
        const double sc_arc = 1.0 / std::sqrt(m_arc.area);
        const double c_shift = std::hypot(m_arc.centroid.x - C_ex.x, m_arc.centroid.y - C_ex.y);
        const double norm_bnd = raw_bnd * sc_ex + std::abs(sc_arc - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

        double dH_raw = 0.0, dH_norm = 0.0;
        const int nsamp = std::max(512, 16 * n_panels);
        for (int k = 0; k < nsamp; ++k) {
            const double th = kTwoPi * k / nsamp;
            double h, hp, rho;
            eval(th, h, hp, rho);
            dH_raw = std::max(dH_raw, std::abs(detail::eval_compiled_arc_support(comp_raw, th) - h));
            const double h_ex_n = (h - C_ex.x * std::cos(th) - C_ex.y * std::sin(th)) * sc_ex;
            dH_norm = std::max(dH_norm, std::abs(detail::eval_compiled_arc_support(comp_norm, th) - h_ex_n));
        }

        ParticleGeometry g;
        g.id = id.empty() ? "support_fourier" : id;
        g.kind = GeometryKind::ArcSpline;
        g.is_convex = true;
        g.arcs = comp_norm;
        g.raw_area = m_arc.area;
        g.raw_centroid = m_arc.centroid;
        g.norm_perimeter = p_norm;
        g.norm_r_max = rmax_norm;
        g.report.exact_input = false;
        g.report.has_certified_bound = true;
        g.report.method = "support_fourier_biarc";
        g.report.n_samples = n_samples;
        g.report.n_raw_arcs = static_cast<int>(raw_arcs.size());
        g.report.n_compiled_arcs = static_cast<int>(comp_norm.size());
        g.report.ref_area = A_ex;
        g.report.raw_area = m_arc.area;
        g.report.area_rel_diff = std::abs(m_arc.area - A_ex) / A_ex;
        g.report.perimeter_rel_diff = std::abs(p_norm - p_norm_ex) / p_norm_ex;
        g.report.hausdorff_raw = dH_raw;
        g.report.hausdorff_norm = dH_norm;
        g.report.hausdorff_raw_bound = raw_bnd;
        g.report.hausdorff_norm_bound = norm_bnd;
        g.report.note = "Certified geometric bound for exact real arithmetic; does not replace RSA saturation error.";
        return g;
    }

    // Circumscribed N-gon Q_N with exact Helmholtz Green's-function bound
    const double d = kTwoPi / static_cast<double>(n_samples);
    const double sin_d = std::sin(d);
    std::vector<double> hs(static_cast<size_t>(n_samples));
    std::vector<double> cs(static_cast<size_t>(n_samples));
    std::vector<double> ss(static_cast<size_t>(n_samples));
    for (int j = 0; j < n_samples; ++j) {
        double h, hp, rho;
        eval(j * d, h, hp, rho);
        hs[static_cast<size_t>(j)] = h;
        cs[static_cast<size_t>(j)] = std::cos(j * d);
        ss[static_cast<size_t>(j)] = std::sin(j * d);
    }
    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    int m_cont = 0;
    for (const auto& m : modes) {
        if (m.k >= 2 && (m.cos_coeff != 0.0 || m.sin_coeff != 0.0)) m_cont = detail::gcd_int(m_cont, m.k);
    }
    if ((m_cont == 0 || m_cont % 4 == 0) && (n_samples % 4 == 0)) {
        const int q = n_samples / 4;
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j % q);
            const size_t in = static_cast<size_t>((j % q + 1) % n_samples);
            Vec2 v{
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            };
            for (int rot = 0; rot < j / q; ++rot) v = {-v.y, v.x};
            raw.push_back(v);
        }
    } else if ((m_cont == 0 || m_cont % 2 == 0) && (n_samples % 2 == 0)) {
        const int half = n_samples / 2;
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j % half);
            const size_t in = static_cast<size_t>((j % half + 1) % n_samples);
            Vec2 v{
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            };
            if (j >= half) v = {-v.x, -v.y};
            raw.push_back(v);
        }
    } else {
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j);
            const size_t in = static_cast<size_t>((j + 1) % n_samples);
            raw.push_back({
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            });
        }
    }
    if (!detail::is_strictly_convex_ccw(raw)) {
        throw std::invalid_argument("circumscribed support polygon is not strictly convex at this n_samples");
    }
    const auto m_N = detail::compute_poly_moments(raw);
    const auto norm_N = detail::normalize_poly(raw, m_N.signed_area, m_N.centroid);
    const double sc_N = 1.0 / std::sqrt(m_N.signed_area);
    double r_max_raw = 0.0;
    for (const auto& p : raw) r_max_raw = std::max(r_max_raw, std::hypot(p.x - m_N.centroid.x, p.y - m_N.centroid.y));

    const double dH_raw_bnd = rho_max_cert * (1.0 / std::cos(kPi / static_cast<double>(n_samples)) - 1.0) + 1e-14;
    const double c_shift = std::hypot(m_N.centroid.x - C_ex.x, m_N.centroid.y - C_ex.y);
    const double dH_norm_bnd = dH_raw_bnd * sc_ex + std::abs(sc_N - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

    double dH_raw = 0.0, dH_norm = 0.0;
    const int nsamp = std::max(512, 16 * n_samples);
    for (int k = 0; k < nsamp; ++k) {
        const double th = kTwoPi * k / nsamp;
        const double ux = std::cos(th), uy = std::sin(th);
        double h, hp, rho;
        eval(th, h, hp, rho);
        double h_q = -1e300, h_qn = -1e300;
        for (const auto& p : raw) h_q = std::max(h_q, p.x * ux + p.y * uy);
        for (const auto& p : norm_N) h_qn = std::max(h_qn, p.x * ux + p.y * uy);
        dH_raw = std::max(dH_raw, std::abs(h_q - h));
        const double h_ex_n = (h - C_ex.x * ux - C_ex.y * uy) * sc_ex;
        dH_norm = std::max(dH_norm, std::abs(h_qn - h_ex_n));
    }

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = true;
    rep.method = "support_fourier_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = A_ex;
    rep.raw_area = m_N.signed_area;
    rep.area_rel_diff = std::abs(m_N.signed_area - A_ex) / A_ex;
    rep.perimeter_rel_diff = std::abs(m_N.perimeter * sc_N - p_norm_ex) / p_norm_ex;
    rep.hausdorff_raw = dH_raw;
    rep.hausdorff_norm = dH_norm;
    rep.hausdorff_raw_bound = dH_raw_bnd;
    rep.hausdorff_norm_bound = dH_norm_bnd;
    rep.note = "Certified geometric bound (Helmholtz Green's function); does not replace RSA saturation error.";
    ParticleGeometry g = detail::finalize_polygon_or_union(id, raw, std::move(rep));
    g.verified_continuous_symmetry = m_cont;
    return g;
}

inline ParticleGeometry from_curvature_fourier(
    const std::string& id,
    double rho0,
    const std::vector<FourierMode>& modes,
    int n_samples,
    CurveTarget target = CurveTarget::ArcSpline
) {
    if (!std::isfinite(rho0) || !(rho0 > 0.0)) throw std::invalid_argument("curvature_fourier rho0 must be > 0");
    std::vector<FourierMode> h_modes;
    h_modes.reserve(modes.size());
    for (const auto& m : modes) {
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        if (m.k == 1) {
            if (m.cos_coeff != 0.0 || m.sin_coeff != 0.0) {
                throw std::invalid_argument(
                    "curvature_fourier k=1 violates closed-curve closure (integral of rho(theta) e^{i theta} = 0)");
            }
            continue;
        }
        if (m.k < 2) throw std::invalid_argument("curvature_fourier harmonic order k must be >= 2");
        const double denom = static_cast<double>(m.k) * m.k - 1.0;
        h_modes.push_back({m.k, -m.cos_coeff / denom, -m.sin_coeff / denom});
    }
    ParticleGeometry g = from_support_fourier(
        id.empty() ? "curvature_fourier" : id, rho0, h_modes, n_samples, target);
    g.report.method = (target == CurveTarget::ArcSpline) ? "curvature_fourier_biarc" : "curvature_fourier_polygon";
    return g;
}

// ---------------------------------------------------------------------------
// 4. Native JSON Serialization (matches particles, atlas, voxel_strict, rsa.py)
// ---------------------------------------------------------------------------

inline std::string to_shape_json(
    const ParticleGeometry& g,
    JsonTarget target,
    bool normalize_polygon_or_union = false,
    bool emit_verified_theta_period = false
) {
    auto write_verts = [](const std::vector<Vec2>& vs, std::string& out) {
        out.push_back('[');
        for (size_t i = 0; i < vs.size(); ++i) {
            if (i) out.push_back(',');
            out.push_back('[');
            detail::append_double_json(vs[i].x, out);
            out.push_back(',');
            detail::append_double_json(vs[i].y, out);
            out.push_back(']');
        }
        out.push_back(']');
    };

    auto write_prims = [&](const std::vector<Primitive>& prims, std::string& out) {
        out.push_back('[');
        for (size_t i = 0; i < prims.size(); ++i) {
            if (i) out.push_back(',');
            const auto& p = prims[i];
            out.push_back('{');
            if (p.kind == PrimKind::Disk) {
                out += "\"kind\":\"disk\",\"x\":";
                detail::append_double_json(p.x0, out);
                out += ",\"y\":";
                detail::append_double_json(p.y0, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            } else if (p.kind == PrimKind::Capsule) {
                out += "\"kind\":\"capsule\",\"x0\":";
                detail::append_double_json(p.x0, out);
                out += ",\"y0\":";
                detail::append_double_json(p.y0, out);
                out += ",\"x1\":";
                detail::append_double_json(p.x1, out);
                out += ",\"y1\":";
                detail::append_double_json(p.y1, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            } else {
                out += "\"kind\":\"poly\",\"vertices\":";
                write_verts(p.vertices, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            }
            out.push_back('}');
        }
        out.push_back(']');
    };

    std::string out;
    out.reserve(4096);
    out += "{\"id\":";
    detail::append_escaped_string(g.id, out);

    if (target == JsonTarget::Particles) {
        if (!g.fits_particles_cpu()) {
            throw std::invalid_argument("geometry '" + g.id + "' does not fit CPU particles backend (use Atlas)");
        }
        if (g.kind == GeometryKind::Disk) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[[0,0,1]]";
        } else if (g.kind == GeometryKind::Ellipse) {
            out += ",\"kind\":\"ellipse\",\"ar\":";
            detail::append_double_json(g.ellipse_ar, out);
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            out += ",\"kind\":\"polygon\",\"vertices\":";
            write_verts(vs, out);
        } else if (g.kind == GeometryKind::Spheropolygon) {
            out += ",\"kind\":\"spheropolygon\",\"radius\":";
            detail::append_double_json(g.rounding_r, out);
            out += ",\"vertices\":";
            write_verts(g.vertices, out);
        } else if (g.kind == GeometryKind::DiskHull) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[";
            for (size_t i = 0; i < g.disks.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.disks[i].x, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].y, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].r, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::ArcSpline) {
            out += ",\"kind\":\"arc_spline\",\"arcs\":[";
            for (size_t i = 0; i < g.arcs.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.arcs[i].cx, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].cy, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].r, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a0, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a1, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::PolarFourier) {
            out += ",\"kind\":\"polar_fourier\",\"a0\":";
            detail::append_double_json(g.fourier_a0, out);
            out += ",\"modes\":[";
            for (size_t i = 0; i < g.fourier_modes.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                out += std::to_string(g.fourier_modes[i].k);
                out.push_back(',');
                detail::append_double_json(g.fourier_modes[i].cos_coeff, out);
                out.push_back(',');
                detail::append_double_json(g.fourier_modes[i].sin_coeff, out);
                out.push_back(']');
            }
            out += "],\"normalize_area\":";
            out += g.fourier_normalize_area ? "true" : "false";
        }
    } else if (target == JsonTarget::Atlas) {
        if (!g.fits_atlas_cpu()) {
            if (g.kind == GeometryKind::PolarFourier) {
                throw std::invalid_argument(
                    "continuous PolarFourier geometry '" + g.id +
                    "' is not supported natively in CPU Atlas; use JsonTarget::Particles "
                    "(never silently polygonized)");
            }
            throw std::invalid_argument("geometry '" + g.id + "' does not fit CPU Atlas backend");
        }
        std::vector<Primitive> prims;
        if (g.kind == GeometryKind::Disk) {
            prims.push_back(Primitive::disk(0.0, 0.0, 1.0 / std::sqrt(kPi)));
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            if (emit_verified_theta_period && g.verified_dyadic_symmetry >= 2 &&
                static_cast<int>(vs.size()) > kAtlasMaxSinglePolyVerts) {
                prims = split_convex_polygon_symmetric_to_primitives(
                    vs, g.verified_dyadic_symmetry, kAtlasMaxSinglePolyVerts);
            } else {
                prims = split_convex_polygon_to_primitives(vs, kAtlasMaxSinglePolyVerts);
            }
        } else if (g.kind == GeometryKind::Spheropolygon) {
            prims.push_back(Primitive::poly(g.vertices, g.rounding_r));
        } else {
            prims = g.primitives;
            if (normalize_polygon_or_union && g.raw_area > 0.0 && !g.is_convex) {
                const double sc = 1.0 / std::sqrt(g.raw_area);
                for (auto& p : prims) {
                    if (p.kind == PrimKind::Poly) {
                        for (auto& v : p.vertices) {
                            v.x = (v.x - g.raw_centroid.x) * sc;
                            v.y = (v.y - g.raw_centroid.y) * sc;
                        }
                        p.r *= sc;
                    }
                }
            }
        }
        out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
        write_prims(prims, out);
        if (emit_verified_theta_period && g.verified_dyadic_symmetry >= 2 &&
            detail::detect_exact_dyadic_symmetry_prims(prims) >= g.verified_dyadic_symmetry) {
            out += ",\"theta_period\":";
            detail::append_double_json(g.verified_atlas_theta_period(), out);
        }
    } else {
        // VoxelStrict (host CPU / CUDA Shape2D JSON)
        if (!g.fits_voxel_cuda()) {
            std::ostringstream msg;
            if (g.kind == GeometryKind::PolarFourier) {
                msg << "continuous PolarFourier geometry '" << g.id
                    << "' is CPU-only (use JsonTarget::Particles; never silently polygonized for CUDA)";
                throw std::invalid_argument(msg.str());
            }
            msg << "geometry '" << g.id << "' exceeds voxel_strict CUDA/Shape2D limits";
            if (g.kind == GeometryKind::Polygon) {
                msg << " (fan-split polygon needs " << g.split_polygon_total_verts(kVoxelMaxSinglePolyVerts)
                    << " total verts > " << kVoxelMaxPolyVertsTotal
                    << "; max split convex polygon for voxel_strict is n=248 -> 254 verts, "
                    << "or use CurveTarget::ArcSpline <= " << kVoxelMaxCompiledArcs << " arcs)";
            }
            throw std::invalid_argument(msg.str());
        }
        if (g.kind == GeometryKind::Disk) {
            out += ",\"kind\":\"disk\"";
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            if (static_cast<int>(vs.size()) <= kVoxelMaxSinglePolyVerts) {
                out += ",\"kind\":\"polygon\",\"normalize_area\":true,\"vertices\":";
                write_verts(vs, out);
            } else {
                const auto prims = split_convex_polygon_to_primitives(vs, kVoxelMaxSinglePolyVerts);
                out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
                write_prims(prims, out);
            }
        } else if (g.kind == GeometryKind::Spheropolygon) {
            out += ",\"kind\":\"spheropolygon\",\"radius\":";
            detail::append_double_json(g.rounding_r, out);
            out += ",\"vertices\":";
            write_verts(g.vertices, out);
        } else if (g.kind == GeometryKind::DiskHull) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[";
            for (size_t i = 0; i < g.disks.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.disks[i].x, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].y, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].r, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::ArcSpline) {
            out += ",\"kind\":\"arc_spline\",\"normalize_area\":true,\"arcs\":[";
            for (size_t i = 0; i < g.arcs.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.arcs[i].cx, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].cy, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].r, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a0, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a1, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::PrimitiveUnion) {
            auto prims = g.primitives;
            if (normalize_polygon_or_union && g.raw_area > 0.0 && !g.is_convex) {
                const double sc = 1.0 / std::sqrt(g.raw_area);
                for (auto& p : prims) {
                    if (p.kind == PrimKind::Poly) {
                        for (auto& v : p.vertices) {
                            v.x = (v.x - g.raw_centroid.x) * sc;
                            v.y = (v.y - g.raw_centroid.y) * sc;
                        }
                        p.r *= sc;
                    }
                }
            }
            out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
            write_prims(prims, out);
        }
    }

    out.push_back('}');
    return out;
}

inline std::string to_batch_json(
    const ParticleGeometry& g,
    JsonTarget target,
    double L,
    const std::vector<uint64_t>& seeds,
    double tau_prefill = 32.0,
    bool dump_poses = false,
    bool normalize = false,
    bool emit_verified_theta_period = false
) {
    if (target == JsonTarget::VoxelStrict) {
        throw std::invalid_argument("voxel_strict takes a single-shape JSON via --shape-json, not run-batch");
    }
    std::string out = "{\"shapes\":[";
    out += to_shape_json(g, target, normalize, emit_verified_theta_period);
    out += "],\"tasks\":[";
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (i) out.push_back(',');
        out += "{\"label\":";
        detail::append_escaped_string(g.id + "_s" + std::to_string(seeds[i]), out);
        out += ",\"shape_id\":";
        detail::append_escaped_string(g.id, out);
        out += ",\"L\":";
        detail::append_double_json(L, out);
        out += ",\"seed\":";
        out += std::to_string(seeds[i]);
        out += ",\"tau_prefill\":";
        detail::append_double_json(tau_prefill, out);
        out += ",\"voxel_finish\":true,\"verify_overlap\":true,\"dump_poses\":";
        out += dump_poses ? "true" : "false";
        out.push_back('}');
    }
    out += "]}\n";
    return out;
}

inline void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write file: " + path);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs) throw std::runtime_error("write failed: " + path);
}

} // namespace rsa_input
