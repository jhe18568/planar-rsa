#pragma once

#include "primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace nonconvex_rsa {

// ============================================================================
// Exact Analytical Boundary Arrangement & Green's Theorem Integration
// ============================================================================

struct BoundaryElem {
    bool is_arc = false;
    int owner = -1;
    // If segment: p0 -> p1, outward normal = nrm
    Vec2 p0{};
    Vec2 p1{};
    Vec2 nrm{};
    Vec2 core0{}, core1{}; // unrounded line endpoints, for constructed tangencies
    // If arc: center c, radius rad, CCW [a0, a1] with a1 > a0
    Vec2 c{};
    double rad = 0.0;
    double a0 = 0.0;
    double a1 = 0.0;
};

inline void emit_prim_boundary(const Primitive& k, int owner, std::vector<BoundaryElem>& out) {
    if (k.kind == PrimKind::Disk) {
        BoundaryElem e;
        e.is_arc = true;
        e.owner = owner;
        e.c = k.v[0];
        e.rad = k.r;
        e.a0 = 0.0;
        e.a1 = TWO_PI;
        out.push_back(e);
    } else if (k.kind == PrimKind::Capsule) {
        Vec2 d = k.v[1] - k.v[0];
        double alpha = std::atan2(d.y, d.x);
        double a_right = alpha - HALF_PI;
        double a_left = alpha + HALF_PI;
        Vec2 nr = k.n[0], nl = k.n[1];
        // Right straight edge
        {
            BoundaryElem e;
            e.is_arc = false;
            e.owner = owner;
            e.core0 = k.v[0]; e.core1 = k.v[1]; e.rad = k.r;
            e.p0 = k.v[0] + k.r * nr;
            e.p1 = k.v[1] + k.r * nr;
            e.nrm = nr;
            out.push_back(e);
        }
        // Cap at v1: [a_right, a_left]
        {
            BoundaryElem e;
            e.is_arc = true;
            e.owner = owner;
            e.c = k.v[1];
            e.rad = k.r;
            e.a0 = a_right;
            e.a1 = a_left;
            out.push_back(e);
        }
        // Left straight edge
        {
            BoundaryElem e;
            e.is_arc = false;
            e.owner = owner;
            e.core0 = k.v[1]; e.core1 = k.v[0]; e.rad = k.r;
            e.p0 = k.v[1] + k.r * nl;
            e.p1 = k.v[0] + k.r * nl;
            e.nrm = nl;
            out.push_back(e);
        }
        // Cap at v0: [a_left, a_right + TWO_PI]
        {
            BoundaryElem e;
            e.is_arc = true;
            e.owner = owner;
            e.c = k.v[0];
            e.rad = k.r;
            e.a0 = a_left;
            e.a1 = a_right + TWO_PI;
            out.push_back(e);
        }
    } else {
        for (int i = 0; i < k.nv; ++i) {
            int j = (i + 1) % k.nv;
            Vec2 ni = k.n[i];
            {
                BoundaryElem e;
                e.is_arc = false;
                e.owner = owner;
                e.core0 = k.v[i]; e.core1 = k.v[j]; e.rad = k.r;
                e.p0 = k.v[i] + k.r * ni;
                e.p1 = k.v[j] + k.r * ni;
                e.nrm = ni;
                out.push_back(e);
            }
            if (k.r > 0.0) {
                Vec2 nj = k.n[j];
                double a0 = std::atan2(ni.y, ni.x);
                double a1 = std::atan2(nj.y, nj.x);
                if (a1 < a0) a1 += TWO_PI;
                if (a1 > a0 && orient2d(k.v[i], k.v[j], k.v[(j+1)%k.nv]) > 0) {
                    BoundaryElem e;
                    e.is_arc = true;
                    e.owner = owner;
                    e.c = k.v[j];
                    e.rad = k.r;
                    e.a0 = a0;
                    e.a1 = a1;
                    out.push_back(e);
                }
            }
        }
    }
}

inline void add_angle_in_range(double ang, double a0, double a1, std::vector<double>& breaks) {
    // Shift ang by multiples of 2*pi to find any copy inside (a0, a1)
    double k_shift = std::floor((a0 - ang) / TWO_PI);
    for (int m = 0; m <= 2; ++m) {
        double a = ang + (k_shift + m) * TWO_PI;
        if (a > a0 && a < a1) {
            breaks.push_back(a);
        }
    }
}

// Both sides of a line/circle intersection use the same roots. Computing
// r² |d|² - cross(f,d)² in binary128 avoids spurious ~sqrt(epsilon) pieces
// at rounded tangent joins. The parameter is rounded only after division.
template <class Visit>
inline void line_circle_roots(const BoundaryElem& line, const BoundaryElem& arc, Visit visit) {
    if (line.rad == arc.rad) {
        if (line.core0.x == arc.c.x && line.core0.y == arc.c.y) { visit(0); return; }
        if (line.core1.x == arc.c.x && line.core1.y == arc.c.y) { visit(1); return; }
    }
    const __float128 dx = (__float128)line.p1.x - line.p0.x, dy = (__float128)line.p1.y - line.p0.y;
    const __float128 fx = (__float128)line.p0.x - arc.c.x, fy = (__float128)line.p0.y - arc.c.y;
    const __float128 dd = dx*dx + dy*dy, cr = fx*dy - fy*dx;
    const __float128 discr = (__float128)arc.rad * arc.rad * dd - cr*cr;
    if (dd == 0 || discr < 0) return;
    const __float128 root = std::sqrt((long double)discr), mid = -(fx*dx + fy*dy);
    for (__float128 t : {(mid-root)/dd, (mid+root)/dd}) {
        if (t >= 0 && t <= 1) visit(t);
    }
}

inline void intersect_seg_with_elem(const BoundaryElem& seg, const BoundaryElem& other, std::vector<double>& ts) {
    if (other.is_arc) {
        line_circle_roots(seg, other, [&](__float128 t) { ts.push_back((double)t); });
        return;
    }
    const long double dx = (long double)seg.p1.x - seg.p0.x, dy = (long double)seg.p1.y - seg.p0.y;
    const long double ex = (long double)other.p1.x - other.p0.x, ey = (long double)other.p1.y - other.p0.y;
    const long double fx = (long double)other.p0.x - seg.p0.x, fy = (long double)other.p0.y - seg.p0.y;
    const long double denom = dx*ey - dy*ex;
    auto add = [&](long double t) { if (t > 0 && t < 1) ts.push_back((double)t); };
    if (denom != 0) {
        long double u = (fx*dy-fy*dx)/denom;
        if (u >= 0 && u <= 1) add((fx*ey-fy*ex)/denom);
    } else if (dx != 0 || dy != 0) {
        if (std::abs(dx) >= std::abs(dy)) { add(fx/dx); add((fx+ex)/dx); }
        else { add(fy/dy); add((fy+ey)/dy); }
    }
}

inline void intersect_arc_with_elem(const BoundaryElem& arc, const BoundaryElem& other, std::vector<double>& angs) {
    if (!other.is_arc) {
        line_circle_roots(other, arc, [&](__float128 t) {
            const __float128 dx = (__float128)other.p1.x - other.p0.x, dy = (__float128)other.p1.y - other.p0.y;
            long double x = ((__float128)other.p0.x - arc.c.x) + t*dx;
            long double y = ((__float128)other.p0.y - arc.c.y) + t*dy;
            add_angle_in_range((double)std::atan2(y,x), arc.a0, arc.a1, angs);
        });
    } else {
        const __float128 dx = (__float128)other.c.x - arc.c.x, dy = (__float128)other.c.y - arc.c.y;
        const __float128 dd = dx*dx + dy*dy;
        if (dd == 0) {
            if (other.rad == arc.rad) {
                add_angle_in_range(other.a0, arc.a0, arc.a1, angs);
                add_angle_in_range(other.a1, arc.a0, arc.a1, angs);
            }
            return;
        }
        const __float128 sum = (__float128)arc.rad + other.rad, diff = (__float128)arc.rad - other.rad;
        const __float128 u = sum*sum - dd, v = dd - diff*diff;
        if (u < 0 || v < 0) return;
        const long double base = std::atan2((long double)dy, (long double)dx);
        const long double angle = std::atan2(std::sqrt((long double)(u*v)), (long double)(dd + sum*diff));
        add_angle_in_range((double)(base - angle), arc.a0, arc.a1, angs);
        add_angle_in_range((double)(base + angle), arc.a0, arc.a1, angs);
    }
}

inline bool boundary_midpoint_inside(const BoundaryElem& el, double t, const Primitive& body) {
    __float128 x, y;
    if (el.is_arc) {
        // Renormalization removes the radial error of the binary64 trig pair.
        __float128 c = std::cos(t), s = std::sin(t);
        __float128 r = el.rad * (1 - (c*c + s*s - 1)/2);
        x = el.c.x + r*c; y = el.c.y + r*s;
    } else {
        x = el.p0.x + (__float128)t * ((__float128)el.p1.x - el.p0.x);
        y = el.p0.y + (__float128)t * ((__float128)el.p1.y - el.p0.y);
    }
    const __float128 rr = (__float128)body.r * body.r;
    if (body.kind == PrimKind::Disk) {
        __float128 dx = x-body.v[0].x, dy = y-body.v[0].y;
        return dx*dx + dy*dy < rr;
    }
    bool in_core = body.kind == PrimKind::Poly;
    for (int i = 0; i < body.nv; ++i) {
        const Vec2 a = body.v[i], b = body.v[(i+1)%body.nv];
        __float128 wx = x-a.x, wy = y-a.y, dx = (__float128)b.x - a.x, dy = (__float128)b.y - a.y;
        __float128 cr = dx*wy - dy*wx, proj = dx*wx + dy*wy, dd = dx*dx + dy*dy;
        if (cr <= 0) in_core = false;
        bool shared = el.is_arc && el.rad == body.r && el.c.x == a.x && el.c.y == a.y;
        if ((!shared && wx*wx + wy*wy < rr) || (proj > 0 && proj < dd && cr*cr < dd*rr)) return true;
    }
    return in_core;
}

struct UnionMoments {
    double area = 0.0;
    double perimeter = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int exposed_pieces = 0;
};

inline UnionMoments compute_exact_union_moments(const std::vector<Primitive>& prims) {
    if (prims.size() == 1 && prims[0].kind != PrimKind::Poly) {
        const auto& p = prims[0];
        Vec2 a = p.v[0], b = p.v[p.nv - 1];
        double len = norm(b - a);
        double area = p.r * (PI * p.r + 2 * len);
        if (!(area > 0.0) || !std::isfinite(area))
            throw std::runtime_error("Primitive area outside binary64 range");
        return {area, TWO_PI * p.r + 2 * len,
                std::midpoint(a.x, b.x), std::midpoint(a.y, b.y), p.nv == 1 ? 1 : 4};
    }
    std::vector<BoundaryElem> elems;
    elems.reserve(prims.size() * 8);
    std::vector<size_t> start;
    for (int i = 0; i < static_cast<int>(prims.size()); ++i) {
        start.push_back(elems.size());
        emit_prim_boundary(prims[i], i, elems);
    }
    start.push_back(elems.size());

    long double area = 0.0L, perim = 0.0L, mx = 0.0L, my = 0.0L;
    int pieces = 0;

    std::vector<double> breaks;
    breaks.reserve(64);

    auto is_covered = [&](Vec2 p, const BoundaryElem& el, double param) -> bool {
        for (int b = 0; b < static_cast<int>(prims.size()); ++b) {
            if (b == el.owner) continue;
            double sd = signed_dist_point_prim(p, prims[b]);
            const double band = 64 * std::numeric_limits<double>::epsilon() *
                (std::abs(p.x) + std::abs(p.y) + prims[b].r_core + prims[b].r);
            if (sd < -band) return true;
            if (sd > band) continue;
            // Entire open pieces on the same carrier are coincident. Opposite
            // segment normals put material on both sides (an interior seam).
            // Equal outward normals contribute exactly once, by owner index.
            bool same = false;
            for (size_t j = start[b]; j < start[b + 1]; ++j) {
                const auto& q = elems[j];
                if (el.is_arc != q.is_arc) continue;
                if (el.is_arc) {
                    same = el.c.x == q.c.x && el.c.y == q.c.y && el.rad == q.rad &&
                           wrap_angle_0_2pi(param - q.a0) <= q.a1 - q.a0;
                } else if (p.x >= std::min(q.p0.x, q.p1.x) && p.x <= std::max(q.p0.x, q.p1.x) &&
                           p.y >= std::min(q.p0.y, q.p1.y) && p.y <= std::max(q.p0.y, q.p1.y) &&
                           orient2d(el.p0, el.p1, q.p0) == 0 && orient2d(el.p0, el.p1, q.p1) == 0) {
                    if (dot(el.nrm, q.nrm) < 0) return true;
                    same = true;
                }
                if (same) break;
            }
            if (same ? b < el.owner : boundary_midpoint_inside(el, param, prims[b])) return true;
        }
        return false;
    };

    for (size_t i = 0; i < elems.size(); ++i) {
        const auto& el = elems[i];
        breaks.clear();
        if (!el.is_arc) {
            breaks.push_back(0.0);
            breaks.push_back(1.0);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                intersect_seg_with_elem(el, elems[j], breaks);
            }
            std::sort(breaks.begin(), breaks.end());
            for (size_t k = 0; k + 1 < breaks.size(); ++k) {
                double t0 = breaks[k];
                double t1 = breaks[k + 1];
                if (t1 <= t0) continue;
                double tm = 0.5 * (t0 + t1);
                Vec2 pm = el.p0 + tm * (el.p1 - el.p0);
                if (is_covered(pm, el, tm)) continue;
                Vec2 q0 = el.p0 + t0 * (el.p1 - el.p0);
                Vec2 q1 = el.p0 + t1 * (el.p1 - el.p0);
                double cr = cross(q0, q1);
                area += 0.5 * cr;
                perim += norm(q1 - q0);
                // Same first-moment forms used on the arcs: x² dy/2 and -y² dx/2.
                mx += (q1.y - q0.y) * (q0.x*q0.x + q0.x*q1.x + q1.x*q1.x) / 6.0;
                my -= (q1.x - q0.x) * (q0.y*q0.y + q0.y*q1.y + q1.y*q1.y) / 6.0;
                ++pieces;
            }
        } else {
            breaks.push_back(el.a0);
            breaks.push_back(el.a1);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                intersect_arc_with_elem(el, elems[j], breaks);
            }
            std::sort(breaks.begin(), breaks.end());
            const double cx = el.c.x;
            const double cy = el.c.y;
            const double R = el.rad;
            for (size_t k = 0; k + 1 < breaks.size(); ++k) {
                double a0 = breaks[k];
                double a1 = breaks[k + 1];
                if (a1 <= a0) continue;
                double am = 0.5 * (a0 + a1);
                Vec2 n_out{std::cos(am), std::sin(am)};
                Vec2 pm = el.c + R * n_out;
                if (is_covered(pm, el, am)) continue;

                double s0 = std::sin(a0), c0 = std::cos(a0);
                double s1 = std::sin(a1), c1 = std::cos(a1);
                double da = a1 - a0;
                // Exact Green's theorem integrals over CCW circular arc [a0, a1]
                area += 0.5 * (R * R * da + R * cx * (s1 - s0) - R * cy * (c1 - c0));
                perim += R * da;

                // M_x = (1/2) int_{a0}^{a1} (cx + R cos a)^2 R cos a da
                auto Fx = [&](double a, double sa, double ca) -> double {
                    return cx * cx * sa
                         + 2.0 * cx * R * (0.5 * a + 0.5 * sa * ca)
                         + R * R * (sa - (1.0 / 3.0) * sa * sa * sa);
                };
                // M_y = (1/2) int_{a0}^{a1} (cy + R sin a)^2 R sin a da
                auto Fy = [&](double a, double sa, double ca) -> double {
                    return -cy * cy * ca
                         + 2.0 * cy * R * (0.5 * a - 0.5 * sa * ca)
                         + R * R * (-ca + (1.0 / 3.0) * ca * ca * ca);
                };
                mx += 0.5 * R * (Fx(a1, s1, c1) - Fx(a0, s0, c0));
                my += 0.5 * R * (Fy(a1, s1, c1) - Fy(a0, s0, c0));
                ++pieces;
            }
        }
    }

    if (!(area > 0.0) || !std::isfinite(area)) {
        throw std::runtime_error("Computed non-positive union area: " + std::to_string(area));
    }
    UnionMoments res;
    res.area = area;
    res.perimeter = perim;
    res.cx = mx / area;
    res.cy = my / area;
    res.exposed_pieces = pieces;
    return res;
}

} // namespace nonconvex_rsa
