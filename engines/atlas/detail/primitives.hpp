#pragma once

#include "limits.hpp"

#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace nonconvex_rsa {

// ============================================================================
// 2D Geometry Helpers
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

// Sign of (b-a) x (c-a) for the actual binary64 vertices. Extended precision
// has enough exponent range for products of binary64 differences. Each
// product has at most three rounding errors; the filter also covers subtraction.
inline int orient2d(Vec2 a, Vec2 b, Vec2 c) {
    using boost::multiprecision::cpp_rational;
    const long double dx = (long double)b.x - a.x, dy = (long double)b.y - a.y;
    const long double ex = (long double)c.x - a.x, ey = (long double)c.y - a.y;
    const long double p = dx * ey, q = dy * ex, det = p - q;
    if (p == 0 && q == 0) return 0;
    if (std::abs(det) > 8 * std::numeric_limits<long double>::epsilon() * (std::abs(p) + std::abs(q)))
        return det > 0 ? 1 : -1;
    cpp_rational exact = (cpp_rational(b.x) - a.x) * (cpp_rational(c.y) - a.y)
                       - (cpp_rational(b.y) - a.y) * (cpp_rational(c.x) - a.x);
    return exact.sign();
}

inline double wrap_angle_0_2pi(double a) noexcept {
    a = std::fmod(a, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    return a;
}

inline double dist2_point_segment(Vec2 p, Vec2 a, Vec2 b) noexcept {
    Vec2 e = b - a;
    Vec2 w = p - a;
    double ee = norm2(e);
    if (ee == 0.0) return norm2(w);
    double t = dot(w, e) / ee;
    if (t <= 0.0) return norm2(w);
    if (t >= 1.0) return norm2(p - b);
    Vec2 d = w - t * e;
    return norm2(d);
}

inline double dist2_point_segment_pre(Vec2 p, Vec2 a, Vec2 e, double inv_ee) noexcept {
    Vec2 w = p - a;
    double t = dot(w, e) * inv_ee;
    if (t <= 0.0) return norm2(w);
    if (t >= 1.0) {
        Vec2 d = w - e;
        return norm2(d);
    }
    Vec2 d = w - t * e;
    return norm2(d);
}

// Strict interior crossing test (collinear / touching endpoints have dist2 == 0 via point-segment!)
inline bool segments_strictly_cross_2d(Vec2 a0, Vec2 da, Vec2 b0, Vec2 db) noexcept {
    double c1 = cross(da, b0 - a0);
    double c2 = cross(da, (b0 + db) - a0);
    if (!((c1 > 0.0 && c2 < 0.0) || (c1 < 0.0 && c2 > 0.0))) return false;
    double c3 = cross(db, a0 - b0);
    double c4 = cross(db, (a0 + da) - b0);
    return ((c3 > 0.0 && c4 < 0.0) || (c3 < 0.0 && c4 > 0.0));
}

inline double dist2_segment_segment(Vec2 a0, Vec2 a1, Vec2 b0, Vec2 b1) noexcept {
    Vec2 da = a1 - a0;
    Vec2 db = b1 - b0;
    if (std::max(a0.x, a1.x) >= std::min(b0.x, b1.x) &&
        std::max(b0.x, b1.x) >= std::min(a0.x, a1.x) &&
        std::max(a0.y, a1.y) >= std::min(b0.y, b1.y) &&
        std::max(b0.y, b1.y) >= std::min(a0.y, a1.y)) {
        if (segments_strictly_cross_2d(a0, da, b0, db)) return 0.0;
    }
    double d0 = dist2_point_segment(a0, b0, b1);
    double d1 = dist2_point_segment(a1, b0, b1);
    double d2 = dist2_point_segment(b0, a0, a1);
    double d3 = dist2_point_segment(b1, a0, a1);
    return std::min(std::min(d0, d1), std::min(d2, d3));
}

// ============================================================================
// Primitives & Union Shape Definition
// ============================================================================

enum class PrimKind : uint8_t {
    Disk = 0,
    Capsule = 1,
    Poly = 2,
};

struct Primitive {
    PrimKind kind = PrimKind::Disk;
    double r = 0.0;          // rounding radius (>0 for Disk/Capsule, >=0 for Poly)
    int nv = 0;              // 1 for Disk, 2 for Capsule, 3..MAX_POLY_VERTS for Poly
    std::array<Vec2, MAX_POLY_VERTS> v{};
    std::array<Vec2, MAX_POLY_VERTS> n{}; // outward unit edge normals (for Poly, and +-normal for Capsule)
    Vec2 bc{};               // component bounding circle center
    double br = 0.0;         // component bounding circle radius
    double r_in_bc = 0.0;    // conservative inscribed radius around bc (strictly <= true)
    double r_core = 0.0;     // max_{u in core} ||u|| (exact rotational lever arm!)
    double r_outer = 0.0;    // r_core + r

    void bound_radii() noexcept {
        // bc may itself be a rounded centroid. Reserve the absolute coordinate
        // scale as well as the local radius, also covering independent rotations.
        const double guard = roundoff(r_core + r);
        br += guard;
        r_in_bc = std::max(0.0, r_in_bc - guard);
        if (r_core != 0.0) r_core += roundoff(r_core);
        r_outer = r_core + r + guard;
    }

    void finalize() {
        if (kind == PrimKind::Disk) {
            nv = 1;
            if (r <= 0.0) throw std::runtime_error("Disk radius must be > 0");
            bc = v[0];
            br = r;
            r_in_bc = r;
            r_core = norm(v[0]);
        } else if (kind == PrimKind::Capsule) {
            nv = 2;
            if (r <= 0.0) throw std::runtime_error("Capsule radius must be > 0");
            Vec2 e = v[1] - v[0];
            double len = norm(e);
            if (len == 0.0) {
                kind = PrimKind::Disk;
                nv = 1;
                bc = v[0];
                br = r;
                r_in_bc = r;
                r_core = norm(v[0]);
                bound_radii();
                return;
            }
            // Outward normal to right of v0->v1, and opposite
            n[0] = {e.y / len, -e.x / len};
            n[1] = {-e.y / len, e.x / len};
            bc = 0.5 * (v[0] + v[1]);
            br = 0.5 * len + r;
            r_in_bc = r;
            r_core = std::max(norm(v[0]), norm(v[1]));
        } else {
            if (nv < 3 || nv > MAX_POLY_VERTS) throw std::runtime_error("Poly vertex count out of [3,64]");
            if (r < 0.0) throw std::runtime_error("Poly radius must be >= 0");
            // Every directed edge must support the whole polygon on the same
            // side. Together with distinct vertices and monotone collinear
            // chains this is a simple, once-traversed convex boundary (local
            // turn signs alone would admit a pentagram).
            int winding = 0;
            for (int i = 0; i < nv; ++i) {
                Vec2 a = v[i], b = v[(i + 1) % nv], c = v[(i + 2) % nv];
                for (int k = 0; k < nv; ++k) {
                    if (k != i && v[k].x == a.x && v[k].y == a.y)
                        throw std::runtime_error("Repeated vertex in Poly boundary");
                    if (k == i || k == (i + 1) % nv) continue;
                    int side = orient2d(a, b, v[k]);
                    if (side == 0) continue;
                    if (winding && winding != side)
                        throw std::runtime_error("Poly boundary must be simple and convex");
                    winding = side;
                }
                if (orient2d(a, b, c) == 0 &&
                    (b.x < std::min(a.x,c.x) || b.x > std::max(a.x,c.x) ||
                     b.y < std::min(a.y,c.y) || b.y > std::max(a.y,c.y)))
                    throw std::runtime_error("Backtracking edge in Poly boundary");
            }
            if (!winding) throw std::runtime_error("Degenerate zero-area Poly core");
            if (winding < 0) std::reverse(v.begin(), v.begin() + nv);
            Vec2 c{0.0, 0.0};
            r_core = 0.0;
            for (int i = 0; i < nv; ++i) {
                int j = (i + 1) % nv;
                Vec2 e = v[j] - v[i];
                double el = norm(e);
                n[i] = {e.y / el, -e.x / el};
                c = c + v[i];
                r_core = std::max(r_core, norm(v[i]));
            }
            bc = (1.0 / static_cast<double>(nv)) * c;
            double max_bc = 0.0;
            double min_in = 1e300;
            for (int i = 0; i < nv; ++i) {
                max_bc = std::max(max_bc, norm(v[i] - bc));
                double dist_edge = dot(v[i] - bc, n[i]);
                if (dist_edge < min_in) min_in = dist_edge;
            }
            br = max_bc + r;
            r_in_bc = min_in + r;
        }
        bound_radii();
    }
};

// Exact signed distance from point p to primitive K (< 0 strictly inside, > 0 outside)
inline double signed_dist_point_prim(Vec2 p, const Primitive& k) noexcept {
    if (k.kind == PrimKind::Disk) {
        return norm(p - k.v[0]) - k.r;
    } else if (k.kind == PrimKind::Capsule) {
        return std::sqrt(dist2_point_segment(p, k.v[0], k.v[1])) - k.r;
    } else {
        double max_s = -1e300;
        for (int i = 0; i < k.nv; ++i) {
            double s = dot(p - k.v[i], k.n[i]);
            if (s > max_s) max_s = s;
        }
        bool inside=max_s<=0.0;
        if (std::abs(max_s)<=roundoff(k.r_outer+norm(p))) {
            inside=true;
            for (int i=0;i<k.nv;++i)
                if (orient2d(k.v[i],k.v[(i+1)%k.nv],p)<0) { inside=false; break; }
        }
        if (inside) return max_s-k.r;
        double best_d2 = 1e300;
        for (int i = 0; i < k.nv; ++i) {
            int j = (i + 1) % k.nv;
            double d2 = dist2_point_segment(p, k.v[i], k.v[j]);
            if (d2 < best_d2) best_d2 = d2;
        }
        return std::sqrt(best_d2) - k.r;
    }
}

} // namespace nonconvex_rsa
