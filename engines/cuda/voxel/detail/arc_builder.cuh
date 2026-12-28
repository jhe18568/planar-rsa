#pragma once

// Compile arc splines, disk hulls and variable-curvature triangles.

#if !defined(__CUDA_ARCH__)

#include "host_primitives.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

namespace detail_host {

inline void compute_arc_body_moments(
    const std::vector<RawArc>& raw,
    double& out_area,
    Vec2& out_centroid,
    double& out_perim
) {
    double A = 0.0, Mx = 0.0, My = 0.0, P = 0.0;
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& ar = raw[i];
        const auto& nxt = raw[(i + 1) % n];
        double da = ar.a1 - ar.a0;
        if (da < -1e-12) throw std::runtime_error("Negative arc span");
        if (da < 0.0) da = 0.0;

        const Vec2 p0{ar.cx + ar.R * std::cos(ar.a0), ar.cy + ar.R * std::sin(ar.a0)};
        const Vec2 p1{ar.cx + ar.R * std::cos(ar.a1), ar.cy + ar.R * std::sin(ar.a1)};
        const Vec2 q0{nxt.cx + nxt.R * std::cos(nxt.a0), nxt.cy + nxt.R * std::sin(nxt.a0)};

        if (da > 1e-15 && ar.R > 0.0) {
            const int splits = std::max(1, static_cast<int>(std::ceil(da / VX_HALF_PI)));
            const double step = da / splits;
            for (int s = 0; s < splits; ++s) {
                const double t0 = ar.a0 + s * step;
                const double t1 = ar.a0 + (s + 1) * step;
                const double dt = t1 - t0;
                const Vec2 s0{ar.cx + ar.R * std::cos(t0), ar.cy + ar.R * std::sin(t0)};
                const Vec2 s1{ar.cx + ar.R * std::cos(t1), ar.cy + ar.R * std::sin(t1)};
                const double cr = v2_cross(s0, s1);
                A += 0.5 * cr;
                Mx += (1.0 / 6.0) * cr * (s0.x + s1.x);
                My += (1.0 / 6.0) * cr * (s0.y + s1.y);

                const double a_cap = 0.5 * ar.R * ar.R * (dt - std::sin(dt));
                const double sh_v = std::sin(0.5 * dt);
                const double m_rad = (2.0 / 3.0) * ar.R * ar.R * ar.R * sh_v * sh_v * sh_v;
                const double mid = 0.5 * (t0 + t1);
                A += a_cap;
                Mx += a_cap * ar.cx + m_rad * std::cos(mid);
                My += a_cap * ar.cy + m_rad * std::sin(mid);
                P += ar.R * dt;
            }
        } else {
            const double cr = v2_cross(p0, p1);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p0.x + p1.x);
            My += (1.0 / 6.0) * cr * (p0.y + p1.y);
        }
        const double seg_len = std::hypot(q0.x - p1.x, q0.y - p1.y);
        if (seg_len > 1e-15) {
            const double cr = v2_cross(p1, q0);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p1.x + q0.x);
            My += (1.0 / 6.0) * cr * (p1.y + q0.y);
            P += seg_len;
        }
    }
    if (A <= 1e-14) throw std::runtime_error("Non-positive arc body area");
    out_area = A;
    out_centroid = {Mx / A, My / A};
    out_perim = P;
}

inline Shape2D finalize_arc_body(
    const std::string& id,
    std::vector<RawArc> raw,
    bool is_disk_hull_flag = false,
    double requested_period = VX_TWO_PI,
    bool normalize_area = true
) {
    if (raw.empty()) throw std::runtime_error("Empty arc list: " + id);
    double A0 = 0.0, P0 = 0.0;
    Vec2 C0{0.0, 0.0};
    compute_arc_body_moments(raw, A0, C0, P0);
    if (normalize_area) {
        const double sc = 1.0 / std::sqrt(A0);
        for (auto& ar : raw) {
            ar.cx = (ar.cx - C0.x) * sc;
            ar.cy = (ar.cy - C0.y) * sc;
            ar.R *= sc;
        }
        compute_arc_body_moments(raw, A0, C0, P0);
        if (std::abs(A0 - 1.0) > 1e-12 || std::hypot(C0.x, C0.y) > 1e-12) {
            const double sc2 = 1.0 / std::sqrt(A0);
            for (auto& ar : raw) {
                ar.cx = (ar.cx - C0.x) * sc2;
                ar.cy = (ar.cy - C0.y) * sc2;
                ar.R *= sc2;
            }
            compute_arc_body_moments(raw, A0, C0, P0);
        }
    }

    struct Piece { double cx, cy, R, a0, a1; };
    std::vector<Piece> pieces;
    for (const auto& ar : raw) {
        double a0 = ar.a0, a1 = ar.a1;
        while (a0 < 0.0) { a0 += VX_TWO_PI; a1 += VX_TWO_PI; }
        while (a0 >= VX_TWO_PI) { a0 -= VX_TWO_PI; a1 -= VX_TWO_PI; }
        if (a1 - a0 <= 1e-13) continue;
        if (a1 <= VX_TWO_PI + 1e-13) {
            pieces.push_back({ar.cx, ar.cy, ar.R, a0, std::min(a1, VX_TWO_PI)});
        } else {
            if (VX_TWO_PI - a0 > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.R, a0, VX_TWO_PI});
            double rem = a1 - VX_TWO_PI;
            while (rem > VX_TWO_PI) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, VX_TWO_PI});
                rem -= VX_TWO_PI;
            }
            if (rem > 1e-13) pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, rem});
        }
    }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& p, const Piece& q) { return p.a0 < q.a0; });
    if (pieces.empty() || std::abs(pieces.front().a0) > 1e-7 ||
        std::abs(pieces.back().a1 - VX_TWO_PI) > 1e-7) {
        throw std::runtime_error("Incomplete arc Gauss map: " + id);
    }
    pieces.front().a0 = 0.0;
    pieces.back().a1 = VX_TWO_PI;
    for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        const double gap = pieces[i + 1].a0 - pieces[i].a1;
        if (std::abs(gap) > 1e-7) throw std::runtime_error("Gauss-map gap in " + id);
        const double mid = 0.5 * (pieces[i].a1 + pieces[i + 1].a0);
        pieces[i].a1 = mid;
        pieces[i + 1].a0 = mid;
    }

    std::vector<Piece> final_arcs;
    constexpr double MAX_SPAN = VX_HALF_PI - 1e-4;
    for (const auto& p : pieces) {
        const double span = p.a1 - p.a0;
        if (span <= 1e-13) continue;
        const int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
        for (int k = 0; k < nsub; ++k) {
            const double t0 = (k == 0) ? p.a0 : (p.a0 + span * k / nsub);
            const double t1 = (k + 1 == nsub) ? p.a1 : (p.a0 + span * (k + 1) / nsub);
            final_arcs.push_back({p.cx, p.cy, p.R, t0, t1});
        }
    }
    const int M = static_cast<int>(final_arcs.size());
    if (M <= 0 || M > MAX_ARCS) {
        throw std::runtime_error("ArcSpline arc count out of [1, 64] for " + id + ": " + std::to_string(M));
    }

    Shape2D sh{};
    sh.mode = ShapeMode::ArcSpline;
    sh.is_disk_hull = is_disk_hull_flag ? 1 : 0;
    set_shape_name(sh, id);
    sh.n_arcs = M;
    sh.area = A0;
    sh.perimeter = P0;
    sh.vex_exact = 2.0 * A0 + (P0 * P0) / VX_TWO_PI;

    double max_junc_gap = 0.0;
    for (int i = 0; i < M; ++i) {
        sh.arc_cx[i] = final_arcs[i].cx;
        sh.arc_cy[i] = final_arcs[i].cy;
        sh.arc_rad[i] = final_arcs[i].R;
        sh.arc_ang[i] = final_arcs[i].a0;
        sh.arc_ux[i] = std::cos(final_arcs[i].a0);
        sh.arc_uy[i] = std::sin(final_arcs[i].a0);
    }
    sh.arc_ang[M] = VX_TWO_PI;
    sh.arc_ux[M] = 1.0;
    sh.arc_uy[M] = 0.0;

    for (int i = 0; i < M; ++i) {
        const int nxt = (i + 1) % M;
        const double ux = sh.arc_ux[i + 1], uy = sh.arc_uy[i + 1];
        const double h1 = ux * sh.arc_cx[i] + uy * sh.arc_cy[i] + sh.arc_rad[i];
        const double h2 = ux * sh.arc_cx[nxt] + uy * sh.arc_cy[nxt] + sh.arc_rad[nxt];
        const double diff = std::abs(h1 - h2);
        if (diff > 1e-6) throw std::runtime_error("ArcSpline support discontinuity in " + id);
        if (diff > max_junc_gap) max_junc_gap = diff;
    }
    sh.arc_junction_eps = max_junc_gap + 1e-14;

    // On each arc (span < pi), support extrema occur at the two ends or
    // at +/-c/|c| inside its cone. Include stationary points on uncertain signs.
    double rmax = 0.0, rin = std::numeric_limits<double>::infinity();
    bool centered_disk = true;
    {
        rsa_iv::FpuRoundUpGuard guard;
        for (int i = 0; i < M; ++i) {
            const Iv radius(sh.arc_rad[i]);
            const Iv cx(sh.arc_cx[i]), cy(sh.arc_cy[i]);
            const Iv cn = rsa_iv::hypot_iv(cx, cy);
            const auto a = iv_trig::sincos_point_iv(sh.arc_ang[i]);
            const auto b = i+1 == M ? IvSinCos{Iv(1.0), Iv(0.0)}
                                    : iv_trig::sincos_point_iv(sh.arc_ang[i+1]);
            const auto support = [&](IvSinCos u) {
                return rsa_iv::add(radius, rsa_iv::add(rsa_iv::mul(cx,u.c), rsa_iv::mul(cy,u.s)));
            };
            const Iv ha = support(a), hb = support(b);
            rmax = std::max(rmax, std::max(ha.hi, hb.hi));
            rin = std::min(rin, std::min(ha.lo, hb.lo));
            const Iv left  = rsa_iv::sub(rsa_iv::mul(a.c,cy), rsa_iv::mul(a.s,cx));
            const Iv right = rsa_iv::sub(rsa_iv::mul(cx,b.s), rsa_iv::mul(cy,b.c));
            if (left.hi >= 0 && right.hi >= 0) rmax = std::max(rmax, rsa_iv::add(radius,cn).hi);
            if (left.lo <= 0 && right.lo <= 0) rin = std::min(rin, rsa_iv::sub(radius,cn).lo);
            centered_disk = centered_disk && sh.arc_cx[i] == 0.0 && sh.arc_cy[i] == 0.0
                                          && sh.arc_rad[i] == sh.arc_rad[0];
        }
    }
    sh.r_max = sh.r_core_max = rmax;
    sh.r_in = std::max(0.0, rin);
    sh.geom_guard = vx_roundoff(sh.r_max);
    sh.squared_guard = vx_roundoff(16.0 * sh.r_max * sh.r_max);
    sh.is_centered_disk = centered_disk;
    sh.is_c2_symmetric = centered_disk;
    sh.is_c4_symmetric = centered_disk;
    if (requested_period != VX_TWO_PI) {
        if (!std::isfinite(requested_period) || !(requested_period > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for " + id);
        }
        const double order_d = std::round(VX_TWO_PI / requested_period);
        if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
              requested_period == VX_TWO_PI / order_d && centered_disk)) {
            throw std::runtime_error("ArcSpline " + id + " lacks verified exact symmetry for requested theta_period");
        }
    }
    sh.theta_period = VX_TWO_PI;
    return sh;
}

inline Shape2D build_disk_hull_arc_shape(
    const std::string& id,
    const std::vector<std::array<double, 3>>& input_disks,
    double requested_period = VX_TWO_PI
) {
    struct Dk { double x, y, r; };
    std::vector<Dk> disks;
    for (const auto& d : input_disks) {
        if (!std::isfinite(d[0]) || !std::isfinite(d[1]) || !(d[2] >= 0.0) || !std::isfinite(d[2]))
            throw std::runtime_error("Invalid disk-hull geometry");
        disks.push_back({d[0], d[1], d[2]});
    }
    std::vector<bool> keep(disks.size(), true);
    {
        rsa_iv::FpuRoundUpGuard guard;
        for (size_t i = 0; i < disks.size(); ++i) {
            for (size_t j = 0; j < disks.size(); ++j) {
                if (i == j || !keep[j] || disks[j].r < disks[i].r) continue;
                if (i < j && disks[i].r == disks[j].r) continue;
                const Iv dx = rsa_iv::sub(Iv(disks[i].x), Iv(disks[j].x));
                const Iv dy = rsa_iv::sub(Iv(disks[i].y), Iv(disks[j].y));
                const Iv dr = rsa_iv::sub(Iv(disks[j].r), Iv(disks[i].r));
                if (rsa_iv::add(rsa_iv::sqr(dx),rsa_iv::sqr(dy)).hi <= rsa_iv::sqr(dr).lo) {
                    keep[i] = false;
                    break;
                }
            }
        }
    }
    std::vector<Dk> active;
    for (size_t i = 0; i < disks.size(); ++i) if (keep[i]) active.push_back(disks[i]);
    if (active.size() == 1) {
        if (!(active[0].r > 0.0)) throw std::runtime_error("Degenerate disk hull: " + id);
        // A single disk has known centroid and unit-area normalization.
        return finalize_arc_body(id, {{0.0, 0.0, 1.0 / std::sqrt(VX_PI), 0.0, VX_TWO_PI}},
                                 true, requested_period, false);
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
            if (ok) edges.push_back({i, j, vx_wrap_0_2pi(std::atan2(ny, nx))});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.psi < b.psi; });
    std::vector<Edge> clean;
    for (const auto& e : edges) {
        if (!clean.empty() && std::abs(e.psi - clean.back().psi) < 1e-9) continue;
        clean.push_back(e);
    }
    if (clean.size() >= 2 && (VX_TWO_PI - clean.back().psi + clean.front().psi) < 1e-9) clean.pop_back();

    std::vector<RawArc> raw;
    const size_t E = clean.size();
    for (size_t q = 0; q < E; ++q) {
        const auto& prev = clean[(q + E - 1) % E];
        const auto& curr = clean[q];
        double a0 = prev.psi, a1 = curr.psi;
        if (a1 <= a0 + 1e-12) a1 += VX_TWO_PI;
        const auto& dk = active[curr.from];
        raw.push_back({dk.x, dk.y, dk.r, a0, a1});
    }
    return finalize_arc_body(id, std::move(raw), true, requested_period);
}

// Mirror-symmetric variable-curvature C^1 arc-spline constructor
inline Shape2D build_var_curv_triangle(
    const std::string& id,
    double psi_side, double r_base, double r_tip, double L_side,
    double delta_side, double delta_base_mid,
    double d_tip0 = 0.0, double r_tip_cap = -1.0
) {
    struct Seg { bool is_arc; double a0, a1, val; };
    std::vector<Seg> right_segs;

    const double a_base_end = -VX_HALF_PI + delta_base_mid;
    const double a_side_lo = psi_side - delta_side;
    const double a_side_hi = psi_side + delta_side;
    const double a_tip_cap_lo = VX_HALF_PI - d_tip0;

    right_segs.push_back({true, a_base_end, a_side_lo, r_base});
    if (delta_side > 1e-9) {
        const double R_side = L_side / (2.0 * std::sin(delta_side));
        right_segs.push_back({true, a_side_lo, a_side_hi, R_side});
    } else {
        right_segs.push_back({false, psi_side, psi_side, L_side});
    }
    if (d_tip0 > 1e-9) {
        const double rc = (r_tip_cap > 0.0) ? r_tip_cap : r_tip;
        right_segs.push_back({true, a_side_hi, a_tip_cap_lo, r_tip});
        right_segs.push_back({true, a_tip_cap_lo, VX_HALF_PI, rc});
    } else {
        right_segs.push_back({true, a_side_hi, VX_HALF_PI, r_tip});
    }

    double dx_rest = 0.0;
    for (const auto& s : right_segs) {
        if (s.is_arc) dx_rest += s.val * (std::cos(s.a1) - std::cos(s.a0));
        else dx_rest += -s.val * std::sin(s.a0);
    }
    const double L_base = -2.0 * dx_rest;
    if (L_base <= 1e-7) throw std::runtime_error("Invalid closure L_base in " + id);

    std::vector<Seg> full_segs;
    const bool last_arc = right_segs.back().is_arc;
    const size_t n_copy = last_arc ? (right_segs.size() - 1) : right_segs.size();
    for (size_t i = 0; i < n_copy; ++i) full_segs.push_back(right_segs[i]);
    if (last_arc) {
        const auto& top = right_segs.back();
        full_segs.push_back({true, top.a0, VX_PI - top.a0, top.val});
    }
    for (size_t idx = n_copy; idx > 0; --idx) {
        const auto& s = right_segs[idx - 1];
        if (s.is_arc) full_segs.push_back({true, VX_PI - s.a1, VX_PI - s.a0, s.val});
        else full_segs.push_back({false, VX_PI - s.a0, VX_PI - s.a0, s.val});
    }
    if (delta_base_mid > 1e-9) {
        const double R_base = L_base / (2.0 * std::sin(delta_base_mid));
        full_segs.push_back({true, 1.5 * VX_PI - delta_base_mid, 1.5 * VX_PI + delta_base_mid, R_base});
    } else {
        full_segs.push_back({false, 1.5 * VX_PI, 1.5 * VX_PI, L_base});
    }

    double px = 0.0, py = 0.0;
    std::vector<RawArc> raw;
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
    if (std::hypot(px, py) > 1e-10) throw std::runtime_error("Arc-spline failed to close: " + id);
    return finalize_arc_body(id, std::move(raw), false, VX_TWO_PI);
}

} // namespace detail_host

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
