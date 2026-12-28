#pragma once

#if !defined(__CUDA_ARCH__)

#include "host_primitives.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rsa_voxel {

namespace detail_host {

// Analytical Green's theorem area/centroid for arbitrary finite primitive unions
struct BndElem {
    bool is_arc = false;
    int owner = -1;
    Vec2 p0{}, p1{}, nrm{}, core0{}, core1{};
    Vec2 c{};
    double rad = 0.0, a0 = 0.0, a1 = 0.0;
};

inline double signed_dist_point_host_prim(Vec2 p, const HostPrim& k) noexcept {
    if (k.kind == PrimKind::Disk) return std::hypot(p.x - k.v[0].x, p.y - k.v[0].y) - k.r;
    if (k.kind == PrimKind::Capsule) return std::sqrt(dist2_point_seg_fp64(p, k.v[0], k.v[1])) - k.r;
    double max_s = -1e300;
    for (int i = 0; i < k.nv; ++i) {
        const double s = v2_dot(v2_sub(p, k.v[i]), k.n[i]);
        if (s > max_s) max_s = s;
    }
    if (max_s <= 0.0) return max_s - k.r;
    double best_d2 = 1e300;
    for (int i = 0; i < k.nv; ++i) {
        const double d2 = dist2_point_seg_fp64(p, k.v[i], k.v[(i + 1) % k.nv]);
        if (d2 < best_d2) best_d2 = d2;
    }
    return std::sqrt(best_d2) - k.r;
}

inline void emit_host_prim_boundary(const HostPrim& k, int owner, std::vector<BndElem>& out) {
    if (k.kind == PrimKind::Disk) {
        BndElem e; e.is_arc = true; e.owner = owner; e.c = k.v[0]; e.rad = k.r; e.a0 = 0.0; e.a1 = VX_TWO_PI;
        out.push_back(e);
    } else if (k.kind == PrimKind::Capsule) {
        const Vec2 d = v2_sub(k.v[1], k.v[0]);
        const double alpha = std::atan2(d.y, d.x);
        const double ar = alpha - VX_HALF_PI, al = alpha + VX_HALF_PI;
        const Vec2 nr = k.n[0], nl = k.n[1];
        BndElem s0; s0.is_arc = false; s0.owner = owner; s0.core0 = k.v[0]; s0.core1 = k.v[1]; s0.rad = k.r;
        s0.p0 = v2_add(k.v[0], v2_scale(k.r, nr)); s0.p1 = v2_add(k.v[1], v2_scale(k.r, nr)); s0.nrm = nr;
        out.push_back(s0);
        BndElem a1; a1.is_arc = true; a1.owner = owner; a1.c = k.v[1]; a1.rad = k.r; a1.a0 = ar; a1.a1 = al;
        out.push_back(a1);
        BndElem s1; s1.is_arc = false; s1.owner = owner; s1.core0 = k.v[1]; s1.core1 = k.v[0]; s1.rad = k.r;
        s1.p0 = v2_add(k.v[1], v2_scale(k.r, nl)); s1.p1 = v2_add(k.v[0], v2_scale(k.r, nl)); s1.nrm = nl;
        out.push_back(s1);
        BndElem a0; a0.is_arc = true; a0.owner = owner; a0.c = k.v[0]; a0.rad = k.r; a0.a0 = al; a0.a1 = ar + VX_TWO_PI;
        out.push_back(a0);
    } else {
        for (int i = 0; i < k.nv; ++i) {
            const int j = (i + 1) % k.nv;
            const Vec2 ni = k.n[i];
            BndElem s; s.is_arc = false; s.owner = owner; s.core0 = k.v[i]; s.core1 = k.v[j]; s.rad = k.r;
            s.p0 = v2_add(k.v[i], v2_scale(k.r, ni)); s.p1 = v2_add(k.v[j], v2_scale(k.r, ni)); s.nrm = ni;
            out.push_back(s);
            if (k.r > 0.0) {
                const Vec2 nj = k.n[j];
                double a0 = std::atan2(ni.y, ni.x), a1 = std::atan2(nj.y, nj.x);
                if (a1 < a0) a1 += VX_TWO_PI;
                if (a1 > a0 + 1e-13) {
                    BndElem a; a.is_arc = true; a.owner = owner; a.c = k.v[j]; a.rad = k.r; a.a0 = a0; a.a1 = a1;
                    out.push_back(a);
                }
            }
        }
    }
}

inline void add_ang_range(double ang, double a0, double a1, std::vector<double>& brks) {
    const double k0 = std::floor((a0 - ang) / VX_TWO_PI);
    for (int m = 0; m <= 2; ++m) {
        const double a = ang + (k0 + m) * VX_TWO_PI;
        if (a > a0 + 1e-13 && a < a1 - 1e-13) brks.push_back(a);
    }
}

inline bool boundary_midpoint_inside(const BndElem& el, double t, const HostPrim& body) noexcept {
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
    __extension__ using F128 = __float128;
#else
    using F128 = long double;
#endif
    F128 x, y;
    if (el.is_arc) {
        // Renormalization removes the radial error of the binary64 trig pair.
        const F128 c = static_cast<F128>(std::cos(t));
        const F128 s = static_cast<F128>(std::sin(t));
        const F128 r = static_cast<F128>(el.rad) *
            (static_cast<F128>(1.0) - (c * c + s * s - static_cast<F128>(1.0)) * static_cast<F128>(0.5));
        x = static_cast<F128>(el.c.x) + r * c;
        y = static_cast<F128>(el.c.y) + r * s;
    } else {
        const F128 ft = static_cast<F128>(t);
        x = static_cast<F128>(el.p0.x) + ft * (static_cast<F128>(el.p1.x) - static_cast<F128>(el.p0.x));
        y = static_cast<F128>(el.p0.y) + ft * (static_cast<F128>(el.p1.y) - static_cast<F128>(el.p0.y));
    }
    const F128 rr = static_cast<F128>(body.r) * static_cast<F128>(body.r);
    if (body.kind == PrimKind::Disk) {
        const F128 dx = x - static_cast<F128>(body.v[0].x);
        const F128 dy = y - static_cast<F128>(body.v[0].y);
        return dx * dx + dy * dy < rr;
    }
    bool in_core = (body.kind == PrimKind::Poly);
    for (int i = 0; i < body.nv; ++i) {
        const Vec2 a = body.v[i];
        const Vec2 b = body.v[(i + 1) % body.nv];
        const F128 wx = x - static_cast<F128>(a.x);
        const F128 wy = y - static_cast<F128>(a.y);
        const F128 dx = static_cast<F128>(b.x) - static_cast<F128>(a.x);
        const F128 dy = static_cast<F128>(b.y) - static_cast<F128>(a.y);
        const F128 cr = dx * wy - dy * wx;
        const F128 proj = dx * wx + dy * wy;
        const F128 dd = dx * dx + dy * dy;
        if (cr <= static_cast<F128>(0.0)) in_core = false;
        const bool shared = el.is_arc && el.rad == body.r && el.c.x == a.x && el.c.y == a.y;
        if ((!shared && wx * wx + wy * wy < rr) ||
            (proj > static_cast<F128>(0.0) && proj < dd && cr * cr < dd * rr)) {
            return true;
        }
    }
    return in_core;
}

// The signed-distance band in is_covered only triggers a closer look. It
// cannot decide coincidence: two opposing walls can bound a real narrow slot.
// Match carriers consistently when splitting and when classifying subedges.
inline bool same_line_carrier(const BndElem& a, const BndElem& b) noexcept {
    const Vec2 ab = v2_sub(a.p1, a.p0), cd = v2_sub(b.p1, b.p0);
    if (ab.x == 0 && cd.x == 0) return a.p0.x == b.p0.x;
    if (ab.y == 0 && cd.y == 0) return a.p0.y == b.p0.y;
    // A rotated T joint can have a rounded vertex in the middle of a long
    // edge. Bound its perpendicular error at the scale of the input points.
    const bool first_longer = v2_norm2(ab) >= v2_norm2(cd);
    const BndElem& line = first_longer ? a : b;
    const BndElem& part = first_longer ? b : a;
    const Vec2 d = first_longer ? ab : cd;
    const double scale = std::max({std::abs(line.p0.x), std::abs(line.p0.y),
                                   std::abs(line.p1.x), std::abs(line.p1.y),
                                   std::abs(part.p0.x), std::abs(part.p0.y),
                                   std::abs(part.p1.x), std::abs(part.p1.y)});
    const double limit = 8 * std::numeric_limits<double>::epsilon() * scale * std::hypot(d.x, d.y);
    return std::abs(v2_cross(d, v2_sub(part.p0, line.p0))) <= limit &&
           std::abs(v2_cross(d, v2_sub(part.p1, line.p0))) <= limit;
}

inline void compute_union_moments(
    const std::vector<HostPrim>& prims,
    double& out_area, double& out_perim, Vec2& out_centroid
) {
    if (prims.size() == 1 && prims[0].kind == PrimKind::Disk) {
        out_area = VX_PI * prims[0].r * prims[0].r;
        out_perim = VX_TWO_PI * prims[0].r;
        out_centroid = prims[0].v[0];
        return;
    }
    if (prims.size() == 1 && prims[0].kind == PrimKind::Capsule) {
        const double len = std::hypot(prims[0].v[1].x - prims[0].v[0].x, prims[0].v[1].y - prims[0].v[0].y);
        out_area = prims[0].r * (VX_PI * prims[0].r + 2.0 * len);
        out_perim = VX_TWO_PI * prims[0].r + 2.0 * len;
        out_centroid = {0.5 * (prims[0].v[0].x + prims[0].v[1].x), 0.5 * (prims[0].v[0].y + prims[0].v[1].y)};
        return;
    }
    if (prims.size() == 1 && prims[0].kind == PrimKind::Poly && prims[0].r == 0.0) {
        double A = 0.0, Mx = 0.0, My = 0.0, P = 0.0;
        const auto& p = prims[0];
        for (int i = 0; i < p.nv; ++i) {
            const Vec2 a = p.v[i], b = p.v[(i + 1) % p.nv];
            const double cr = v2_cross(a, b);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (a.x + b.x);
            My += (1.0 / 6.0) * cr * (a.y + b.y);
            P += std::hypot(b.x - a.x, b.y - a.y);
        }
        out_area = A; out_perim = P; out_centroid = {Mx / A, My / A};
        return;
    }

    std::vector<BndElem> elems;
    elems.reserve(prims.size() * 8);
    std::vector<size_t> prim_elem_start;
    prim_elem_start.reserve(prims.size() + 1);
    for (int i = 0; i < static_cast<int>(prims.size()); ++i) {
        prim_elem_start.push_back(elems.size());
        emit_host_prim_boundary(prims[i], i, elems);
    }
    prim_elem_start.push_back(elems.size());

    double area = 0.0, perim = 0.0, mx = 0.0, my = 0.0;
    std::vector<double> brks;
    brks.reserve(64);

    auto line_circ = [](const BndElem& seg, const BndElem& arc, auto&& visit) {
        if (seg.rad == arc.rad) {
            if (std::hypot(seg.core0.x - arc.c.x, seg.core0.y - arc.c.y) < 1e-13) { visit(0.0); return; }
            if (std::hypot(seg.core1.x - arc.c.x, seg.core1.y - arc.c.y) < 1e-13) { visit(1.0); return; }
        }
        const double dx = seg.p1.x - seg.p0.x, dy = seg.p1.y - seg.p0.y;
        const double fx = seg.p0.x - arc.c.x, fy = seg.p0.y - arc.c.y;
        const double dd = dx * dx + dy * dy;
        const double cr = fx * dy - fy * dx;
        const double disc = arc.rad * arc.rad * dd - cr * cr;
        if (dd <= 0.0) return;
        if (disc < 0.0) {
            // Only re-evaluate in high precision inside the knife-edge tangency band
            // so FP64 cancellation cannot disagree with boundary_midpoint_inside.
            if (disc < -1e-12 * arc.rad * arc.rad * dd) return;
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
            __extension__ using F128 = __float128;
#else
            using F128 = long double;
#endif
            const F128 dxq = static_cast<F128>(seg.p1.x) - static_cast<F128>(seg.p0.x);
            const F128 dyq = static_cast<F128>(seg.p1.y) - static_cast<F128>(seg.p0.y);
            const F128 fxq = static_cast<F128>(seg.p0.x) - static_cast<F128>(arc.c.x);
            const F128 fyq = static_cast<F128>(seg.p0.y) - static_cast<F128>(arc.c.y);
            const F128 ddq = dxq * dxq + dyq * dyq;
            const F128 crq = fxq * dyq - fyq * dxq;
            const F128 discq = static_cast<F128>(arc.rad) * static_cast<F128>(arc.rad) * ddq - crq * crq;
            if (discq < static_cast<F128>(0.0)) return;
            const F128 rtq = static_cast<F128>(std::sqrt(static_cast<long double>(discq)));
            const F128 midq = -(fxq * dxq + fyq * dyq);
            for (double t : {static_cast<double>((midq - rtq) / ddq), static_cast<double>((midq + rtq) / ddq)}) {
                if (t > 1e-13 && t < 1.0 - 1e-13) visit(t);
            }
            return;
        }
        const double rt = std::sqrt(std::max(0.0, disc));
        const double mid = -(fx * dx + fy * dy);
        for (double t : {(mid - rt) / dd, (mid + rt) / dd}) {
            if (t > 1e-13 && t < 1.0 - 1e-13) visit(t);
        }
    };

    auto is_covered = [&](Vec2 pm, const BndElem& el, double param) -> bool {
        for (int b = 0; b < static_cast<int>(prims.size()); ++b) {
            if (b == el.owner) continue;
            const double sd = signed_dist_point_host_prim(pm, prims[b]);
            const double eps = 1e-11 * (1.0 + prims[b].r_outer);
            if (sd < -eps) return true;
            if (sd > eps) continue;
            // Inside the |sd| <= eps boundary coincidence band:
            // - Opposite-normal collinear straight edges form an interior seam (material on both sides)
            //   and must cancel on BOTH sides.
            // - Equal-normal collinear straight edges or coincident circular arcs contribute once (b < owner).
            // - Non-coincident grazes/tangencies fall back to high-precision interior test.
            bool same = false;
            for (size_t j = prim_elem_start[b]; j < prim_elem_start[b + 1]; ++j) {
                const auto& q = elems[j];
                if (el.is_arc != q.is_arc) continue;
                if (el.is_arc) {
                    if (el.c.x == q.c.x && el.c.y == q.c.y && el.rad == q.rad &&
                        vx_wrap_0_2pi(param - q.a0) <= q.a1 - q.a0) {
                        same = true;
                        break;
                    }
                } else {
                    if (std::abs(v2_cross(el.nrm, q.nrm)) <= 1e-9 && same_line_carrier(el, q)) {
                        const Vec2 qe = v2_sub(q.p1, q.p0);
                        const double qee = v2_norm2(qe);
                        const double s_proj = (qee > 0.0) ? (v2_dot(v2_sub(pm, q.p0), qe) / qee) : -1.0;
                        if (s_proj > 0.0 && s_proj < 1.0) {
                            const double ndot = v2_dot(el.nrm, q.nrm);
                            if (ndot < -0.5) return true;
                            if (ndot > 0.5) {
                                same = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (same ? (b < el.owner) : boundary_midpoint_inside(el, param, prims[b])) return true;
        }
        return false;
    };

    for (size_t i = 0; i < elems.size(); ++i) {
        const auto& el = elems[i];
        brks.clear();
        if (!el.is_arc) {
            brks.push_back(0.0);
            brks.push_back(1.0);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                if (elems[j].is_arc) {
                    line_circ(el, elems[j], [&](double t) { brks.push_back(t); });
                } else {
                    const double dx = el.p1.x - el.p0.x, dy = el.p1.y - el.p0.y;
                    const double ex = elems[j].p1.x - elems[j].p0.x, ey = elems[j].p1.y - elems[j].p0.y;
                    const double fx = elems[j].p0.x - el.p0.x, fy = elems[j].p0.y - el.p0.y;
                    const double den = dx * ey - dy * ex;
                    const double dd = dx * dx + dy * dy;
                    const double ee = ex * ex + ey * ey;
                    const double scale_de = std::sqrt(dd * ee);
                    if (scale_de > 0 && std::abs(den) <= 1e-9 * scale_de &&
                        same_line_carrier(el, elems[j])) {
                        const double wx1 = elems[j].p1.x - el.p0.x, wy1 = elems[j].p1.y - el.p0.y;
                        const double t0 = (fx * dx + fy * dy) / dd;
                        const double t1 = (wx1 * dx + wy1 * dy) / dd;
                        if (t0 > 0 && t0 < 1) brks.push_back(t0);
                        if (t1 > 0 && t1 < 1) brks.push_back(t1);
                    } else if (den != 0.0) {
                        const double u = (fx * dy - fy * dx) / den;
                        const double t = (fx * ey - fy * ex) / den;
                        if (u >= -1e-12 && u <= 1.0 + 1e-12 && t > 1e-13 && t < 1.0 - 1e-13) brks.push_back(t);
                    }
                }
            }
            std::sort(brks.begin(), brks.end());
            for (size_t k = 0; k + 1 < brks.size(); ++k) {
                const double t0 = brks[k], t1 = brks[k + 1];
                if (t1 - t0 <= 1e-13) continue;
                const double tm = 0.5 * (t0 + t1);
                const Vec2 pm{el.p0.x + tm * (el.p1.x - el.p0.x), el.p0.y + tm * (el.p1.y - el.p0.y)};
                if (is_covered(pm, el, tm)) continue;
                const Vec2 q0{el.p0.x + t0 * (el.p1.x - el.p0.x), el.p0.y + t0 * (el.p1.y - el.p0.y)};
                const Vec2 q1{el.p0.x + t1 * (el.p1.x - el.p0.x), el.p0.y + t1 * (el.p1.y - el.p0.y)};
                area += 0.5 * v2_cross(q0, q1);
                perim += std::hypot(q1.x - q0.x, q1.y - q0.y);
                mx += (q1.y - q0.y) * (q0.x * q0.x + q0.x * q1.x + q1.x * q1.x) / 6.0;
                my -= (q1.x - q0.x) * (q0.y * q0.y + q0.y * q1.y + q1.y * q1.y) / 6.0;
            }
        } else {
            brks.push_back(el.a0);
            brks.push_back(el.a1);
            for (size_t j = 0; j < elems.size(); ++j) {
                if (elems[j].owner == el.owner) continue;
                if (!elems[j].is_arc) {
                    line_circ(elems[j], el, [&](double t) {
                        const double x = elems[j].p0.x + t * (elems[j].p1.x - elems[j].p0.x) - el.c.x;
                        const double y = elems[j].p0.y + t * (elems[j].p1.y - elems[j].p0.y) - el.c.y;
                        add_ang_range(std::atan2(y, x), el.a0, el.a1, brks);
                    });
                } else {
                    const double dx = elems[j].c.x - el.c.x, dy = elems[j].c.y - el.c.y;
                    const double dd = dx * dx + dy * dy;
                    if (dd == 0.0) {
                        if (elems[j].rad == el.rad) {
                            add_ang_range(elems[j].a0, el.a0, el.a1, brks);
                            add_ang_range(elems[j].a1, el.a0, el.a1, brks);
                        }
                        continue;
                    }
                    const double sum = el.rad + elems[j].rad, diff = el.rad - elems[j].rad;
                    const double u = sum * sum - dd, v = dd - diff * diff;
                    if (u < 0.0 || v < 0.0) {
                        const double tang_band = 1e-12 * (sum * sum + 1.0);
                        if (u < -tang_band || v < -tang_band) continue;
#if defined(__SIZEOF_FLOAT128__) && !defined(__CUDACC__)
                        __extension__ using F128 = __float128;
#else
                        using F128 = long double;
#endif
                        const F128 dxq = static_cast<F128>(elems[j].c.x) - static_cast<F128>(el.c.x);
                        const F128 dyq = static_cast<F128>(elems[j].c.y) - static_cast<F128>(el.c.y);
                        const F128 ddq = dxq * dxq + dyq * dyq;
                        const F128 sumq = static_cast<F128>(el.rad) + static_cast<F128>(elems[j].rad);
                        const F128 diffq = static_cast<F128>(el.rad) - static_cast<F128>(elems[j].rad);
                        const F128 uq = sumq * sumq - ddq;
                        const F128 vq = ddq - diffq * diffq;
                        if (uq < static_cast<F128>(0.0) || vq < static_cast<F128>(0.0)) continue;
                        const double base = std::atan2(dy, dx);
                        const double uvq = static_cast<double>(uq * vq);
                        const double ang = std::atan2(std::sqrt(std::max(0.0, uvq)),
                                                      static_cast<double>(ddq + sumq * diffq));
                        add_ang_range(base - ang, el.a0, el.a1, brks);
                        add_ang_range(base + ang, el.a0, el.a1, brks);
                        continue;
                    }
                    const double base = std::atan2(dy, dx);
                    const double ang = std::atan2(std::sqrt(std::max(0.0, u * v)), dd + sum * diff);
                    add_ang_range(base - ang, el.a0, el.a1, brks);
                    add_ang_range(base + ang, el.a0, el.a1, brks);
                }
            }
            std::sort(brks.begin(), brks.end());
            const double cx = el.c.x, cy = el.c.y, R = el.rad;
            for (size_t k = 0; k + 1 < brks.size(); ++k) {
                const double a0 = brks[k], a1 = brks[k + 1];
                if (a1 - a0 <= 1e-13) continue;
                const double am = 0.5 * (a0 + a1);
                const Vec2 pm{cx + R * std::cos(am), cy + R * std::sin(am)};
                if (is_covered(pm, el, am)) continue;
                const double s0 = std::sin(a0), c0 = std::cos(a0);
                const double s1 = std::sin(a1), c1 = std::cos(a1);
                const double da = a1 - a0;
                area += 0.5 * (R * R * da + R * cx * (s1 - s0) - R * cy * (c1 - c0));
                perim += R * da;
                auto Fx = [&](double a, double sa, double ca) {
                    return cx * cx * sa + 2.0 * cx * R * (0.5 * a + 0.5 * sa * ca) + R * R * (sa - (1.0 / 3.0) * sa * sa * sa);
                };
                auto Fy = [&](double a, double sa, double ca) {
                    return -cy * cy * ca + 2.0 * cy * R * (0.5 * a - 0.5 * sa * ca) + R * R * (-ca + (1.0 / 3.0) * ca * ca * ca);
                };
                mx += 0.5 * R * (Fx(a1, s1, c1) - Fx(a0, s0, c0));
                my += 0.5 * R * (Fy(a1, s1, c1) - Fy(a0, s0, c0));
            }
        }
    }
    if (!(area > 0.0) || !std::isfinite(area)) throw std::runtime_error("Non-positive union area");
    out_area = area;
    out_perim = perim;
    out_centroid = {mx / area, my / area};
}

} // namespace detail_host

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
