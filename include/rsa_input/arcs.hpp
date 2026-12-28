#pragma once

// Compute arc moments, compile support intervals and measure approximation error.

#include "polygon.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsa_input {

namespace detail {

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

} // namespace detail

} // namespace rsa_input
