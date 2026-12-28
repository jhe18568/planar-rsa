#pragma once

#include "arc_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace disk_rf {

// Fixed-capacity stack representation of Q \ union B(c_j, D) inside a micro-cell
// Q = [-hx, hx]^2 with h = 2*hx <= D / sqrt(2) (typically h <= D / 4).
// All coordinates are cell-local relative to Q's center.

struct DiskLocal {
    double cx;
    double cy;
};

struct ArcEdge {
    bool is_arc;
    double x0, y0;
    double x1, y1;
    double cx, cy; // valid iff is_arc == true (CW minor arc of radius D around (cx, cy))
};

struct ArcLoop {
    static constexpr int kMaxEdges = 16;
    int n = 0;
    ArcEdge e[kMaxEdges];
    double area = 0.0;
};

struct CellLoops {
    static constexpr int kMaxLoops = 4;
    int n_loops = 0;
    ArcLoop loops[kMaxLoops];
    double total_area = 0.0;
};

enum class ClipStatus : uint8_t {
    Exact = 0,
    Uncertain = 1, // near-tangency, vertex-on-circle, tiny pocket, or capacity overflow -> escalate to MPFR!
};

namespace detail {

inline constexpr double kClipGuard = 1e-11;

// Compute exact loop area via Green's theorem shifted to v0 (eliminates coordinate-offset cancellation)
// minus circular segment areas for each inward-bulging CW arc.
inline double compute_loop_area(const ArcLoop& lp, double D2) noexcept {
    if (lp.n < 2) return 0.0;
    const double ox = lp.e[0].x0;
    const double oy = lp.e[0].y0;
    double poly2 = 0.0;
    double seg_sum = 0.0;
    for (int i = 0; i < lp.n; ++i) {
        const ArcEdge& ed = lp.e[i];
        const double ax = ed.x0 - ox;
        const double ay = ed.y0 - oy;
        const double bx = ed.x1 - ox;
        const double by = ed.y1 - oy;
        poly2 += ax * by - ay * bx;
        if (ed.is_arc) {
            const double dx = ed.x1 - ed.x0;
            const double dy = ed.y1 - ed.y0;
            seg_sum += circular_segment_area_from_chord2(dx * dx + dy * dy, D2);
        }
    }
    return 0.5 * poly2 - seg_sum;
}

inline double loop_bbox_diam2(const ArcLoop& lp) noexcept {
    double xlo = lp.e[0].x0, xhi = xlo, ylo = lp.e[0].y0, yhi = ylo;
    for (int i = 0; i < lp.n; ++i) {
        xlo = std::min(xlo, lp.e[i].x0);
        xhi = std::max(xhi, lp.e[i].x0);
        ylo = std::min(ylo, lp.e[i].y0);
        yhi = std::max(yhi, lp.e[i].y0);
    }
    const double dx = xhi - xlo;
    const double dy = yhi - ylo;
    return dx * dx + dy * dy;
}

// Clip a single CCW simple closed curved loop `lp` by open disk B^o((cx, cy), D).
// Appends resulting loops to `out` (returns ClipStatus::Uncertain on any guard violation).
// When `compute_area == false` (intermediate disks in multi-disk clips), skips Green/Horner area.
template <bool ComputeArea = true>
inline ClipStatus clip_single_loop_by_disk(
    const ArcLoop& lp,
    double cx, double cy,
    double D, double D2,
    CellLoops& out
) noexcept {
    const double guard_d2 = kClipGuard * D2;

    // 1. Fast all-vertices-inside kill check.
    // Theorem (for minor arcs of equal radius D, span < pi): if every vertex v of lp satisfies
    // |v - c|^2 < D^2, then every straight edge and every minor arc lies strictly in B^o(c, D),
    // so by convexity of B^o(c, D), lp \ B^o(c, D) = empty.
    bool all_strictly_in = true;
    for (int i = 0; i < lp.n; ++i) {
        const double dx = lp.e[i].x0 - cx;
        const double dy = lp.e[i].y0 - cy;
        const double diff = dx * dx + dy * dy - D2;
        if (std::abs(diff) <= guard_d2) return ClipStatus::Uncertain;
        if (diff > 0.0) all_strictly_in = false;
    }
    if (all_strictly_in) {
        return ClipStatus::Exact; // killed!
    }

    // 2. Split every edge at intersections with circle (cx, cy, D) and classify sub-edges.
    static constexpr int kMaxSub = ArcLoop::kMaxEdges * 3;
    ArcEdge sub_e[kMaxSub];
    bool sub_out[kMaxSub];
    int n_sub = 0;

    for (int i = 0; i < lp.n; ++i) {
        const ArcEdge& ed = lp.e[i];
        if (!ed.is_arc) {
            const double dx = ed.x1 - ed.x0;
            const double dy = ed.y1 - ed.y0;
            const double fx = ed.x0 - cx;
            const double fy = ed.y0 - cy;
            const double A = dx * dx + dy * dy;
            if (A <= 1e-28) return ClipStatus::Uncertain;
            const double B = fx * dx + fy * dy;
            const double C = fx * fx + fy * fy - D2;
            const double disc = B * B - A * C;
            if (std::abs(disc) <= kClipGuard * A * D2) return ClipStatus::Uncertain;

            double ts[4];
            int nt = 0;
            ts[nt++] = 0.0;
            if (disc > 0.0) {
                const double s = std::sqrt(disc);
                const double t1 = (-B - s) / A;
                const double t2 = (-B + s) / A;
                const double t_guard = kClipGuard * std::sqrt(D2 / A);
                if (std::abs(t1) <= t_guard || std::abs(t1 - 1.0) <= t_guard ||
                    std::abs(t2) <= t_guard || std::abs(t2 - 1.0) <= t_guard ||
                    std::abs(t2 - t1) <= t_guard) {
                    return ClipStatus::Uncertain;
                }
                if (t1 > 0.0 && t1 < 1.0) ts[nt++] = t1;
                if (t2 > 0.0 && t2 < 1.0) ts[nt++] = t2;
            }
            ts[nt++] = 1.0;

            for (int k = 0; k < nt - 1; ++k) {
                if (n_sub >= kMaxSub) return ClipStatus::Uncertain;
                const double ta = ts[k], tb = ts[k + 1];
                const double tm = 0.5 * (ta + tb);
                const double xm = ed.x0 + tm * dx;
                const double ym = ed.y0 + tm * dy;
                const double md = (xm - cx) * (xm - cx) + (ym - cy) * (ym - cy) - D2;
                if (std::abs(md) <= guard_d2) return ClipStatus::Uncertain;
                const double xa = (k == 0) ? ed.x0 : (ed.x0 + ta * dx);
                const double ya = (k == 0) ? ed.y0 : (ed.y0 + ta * dy);
                const double xb = (k == nt - 2) ? ed.x1 : (ed.x0 + tb * dx);
                const double yb = (k == nt - 2) ? ed.y1 : (ed.y0 + tb * dy);
                sub_e[n_sub] = ArcEdge{false, xa, ya, xb, yb, 0.0, 0.0};
                sub_out[n_sub] = (md > 0.0);
                ++n_sub;
            }
        } else {
            // Equal-radius circle-circle intersection: zero trig.
            const double dcx = cx - ed.cx;
            const double dcy = cy - ed.cy;
            const double r2 = dcx * dcx + dcy * dcy;
            if (r2 <= guard_d2) return ClipStatus::Uncertain;
            const double rem = 4.0 * D2 - r2;
            if (std::abs(rem) <= guard_d2) return ClipStatus::Uncertain;

            double px[4], py[4];
            int np = 0;
            px[np] = ed.x0; py[np] = ed.y0; ++np;

            if (rem > 0.0) {
                const double mx = 0.5 * (ed.cx + cx);
                const double my = 0.5 * (ed.cy + cy);
                const double h_perp = 0.5 * std::sqrt(rem / r2);
                const double cand_x[2] = {mx - h_perp * dcy, mx + h_perp * dcy};
                const double cand_y[2] = {my + h_perp * dcx, my - h_perp * dcx};

                const double u0x = ed.x0 - ed.cx;
                const double u0y = ed.y0 - ed.cy;
                const double u1x = ed.x1 - ed.cx;
                const double u1y = ed.y1 - ed.cy;

                double hit_x[2], hit_y[2];
                int nh = 0;
                for (int c = 0; c < 2; ++c) {
                    const double wx = cand_x[c] - ed.cx;
                    const double wy = cand_y[c] - ed.cy;
                    const double cr0 = u0x * wy - u0y * wx; // must be < 0 for CW interior
                    const double cr1 = wx * u1y - wy * u1x; // must be < 0 for CW interior
                    if (std::abs(cr0) <= guard_d2 || std::abs(cr1) <= guard_d2) {
                        return ClipStatus::Uncertain;
                    }
                    if (cr0 < 0.0 && cr1 < 0.0) {
                        hit_x[nh] = cand_x[c];
                        hit_y[nh] = cand_y[c];
                        ++nh;
                    }
                }
                if (nh == 2) {
                    // Order in CW direction around (ed.cx, ed.cy): first precedes second iff cross < 0
                    const double w0x = hit_x[0] - ed.cx, w0y = hit_y[0] - ed.cy;
                    const double w1x = hit_x[1] - ed.cx, w1y = hit_y[1] - ed.cy;
                    const double cr = w0x * w1y - w0y * w1x;
                    if (std::abs(cr) <= guard_d2) return ClipStatus::Uncertain;
                    if (cr > 0.0) {
                        std::swap(hit_x[0], hit_x[1]);
                        std::swap(hit_y[0], hit_y[1]);
                    }
                }
                for (int h_i = 0; h_i < nh; ++h_i) {
                    px[np] = hit_x[h_i]; py[np] = hit_y[h_i]; ++np;
                }
            }
            px[np] = ed.x1; py[np] = ed.y1; ++np;

            for (int k = 0; k < np - 1; ++k) {
                if (n_sub >= kMaxSub) return ClipStatus::Uncertain;
                // Exact minor-arc midpoint without trig: c + D * (ua + ub) / |ua + ub|
                const double sx = (px[k] - ed.cx) + (px[k + 1] - ed.cx);
                const double sy = (py[k] - ed.cy) + (py[k + 1] - ed.cy);
                const double s2 = sx * sx + sy * sy;
                if (s2 <= guard_d2) return ClipStatus::Uncertain;
                const double inv_s = D / std::sqrt(s2);
                const double xm = ed.cx + sx * inv_s;
                const double ym = ed.cy + sy * inv_s;
                const double md = (xm - cx) * (xm - cx) + (ym - cy) * (ym - cy) - D2;
                if (std::abs(md) <= guard_d2) return ClipStatus::Uncertain;
                sub_e[n_sub] = ArcEdge{true, px[k], py[k], px[k + 1], py[k + 1], ed.cx, ed.cy};
                sub_out[n_sub] = (md > 0.0);
                ++n_sub;
            }
        }
    }

    // 3. Check all-outside / all-inside
    bool any_in = false, any_out = false;
    for (int i = 0; i < n_sub; ++i) {
        if (sub_out[i]) any_out = true;
        else any_in = true;
    }
    if (!any_in) {
        if (out.n_loops >= CellLoops::kMaxLoops) return ClipStatus::Uncertain;
        out.loops[out.n_loops++] = lp;
        return ClipStatus::Exact;
    }
    if (!any_out) {
        return ClipStatus::Exact; // killed!
    }

    // 4. Extract maximal contiguous outside chains (cyclically)
    int start_idx = -1;
    for (int i = 0; i < n_sub; ++i) {
        const int prev = (i == 0) ? (n_sub - 1) : (i - 1);
        if (sub_out[i] && !sub_out[prev]) {
            start_idx = i;
            break;
        }
    }
    if (start_idx < 0) return ClipStatus::Uncertain;

    static constexpr int kMaxChains = 12;
    int ch_begin[kMaxChains], ch_len[kMaxChains];
    int n_ch = 0;
    {
        int i = 0;
        while (i < n_sub) {
            const int idx = (start_idx + i) % n_sub;
            if (sub_out[idx]) {
                if (n_ch >= kMaxChains) return ClipStatus::Uncertain;
                ch_begin[n_ch] = i;
                int len = 0;
                while (i < n_sub && sub_out[(start_idx + i) % n_sub]) {
                    ++len;
                    ++i;
                }
                ch_len[n_ch] = len;
                ++n_ch;
            } else {
                ++i;
            }
        }
    }

    // Fast common case: 1 surviving chain -> close with 1 CW arc on circle (cx, cy, D).
    if (n_ch == 1) {
        if (out.n_loops >= CellLoops::kMaxLoops) return ClipStatus::Uncertain;
        ArcLoop& dst = out.loops[out.n_loops];
        dst.n = 0;
        const int len = ch_len[0];
        if (len + 1 > ArcLoop::kMaxEdges) return ClipStatus::Uncertain;
        for (int j = 0; j < len; ++j) {
            dst.e[dst.n++] = sub_e[(start_idx + ch_begin[0] + j) % n_sub];
        }
        const double ax = dst.e[dst.n - 1].x1;
        const double ay = dst.e[dst.n - 1].y1;
        const double ex = dst.e[0].x0;
        const double ey = dst.e[0].y0;
        // Verify CW minor arc orientation (ax-c) x (ex-c) < 0
        const double cr = (ax - cx) * (ey - cy) - (ay - cy) * (ex - cx);
        if (cr >= -guard_d2) return ClipStatus::Uncertain;
        dst.e[dst.n++] = ArcEdge{true, ax, ay, ex, ey, cx, cy};
        if constexpr (ComputeArea) dst.area = compute_loop_area(dst, D2);
        ++out.n_loops;
        return ClipStatus::Exact;
    }

    // Multiple chains: sort 2*n_ch events (ENTRY=0, EXIT=1) in CW order around (cx, cy).
    // Since h <= D / sqrt(2) and c is strictly outside Q, all points lie inside a < 60 deg sector,
    // so CW order is strictly equivalent to cross product (pa - c) x (pb - c) < 0.
    struct Ev {
        double ux, uy;
        int is_exit;
        int cid;
    };
    Ev ev[2 * kMaxChains];
    const int n_ev = 2 * n_ch;
    for (int c = 0; c < n_ch; ++c) {
        const ArcEdge& first_e = sub_e[(start_idx + ch_begin[c]) % n_sub];
        const ArcEdge& last_e = sub_e[(start_idx + ch_begin[c] + ch_len[c] - 1) % n_sub];
        ev[2 * c]     = Ev{last_e.x1 - cx, last_e.y1 - cy, 0, c}; // ENTRY
        ev[2 * c + 1] = Ev{first_e.x0 - cx, first_e.y0 - cy, 1, c}; // EXIT
    }
    // Verify all vectors lie in a single strict half-plane (dot > 0 with ev[0]) and no near-ties
    for (int i = 1; i < n_ev; ++i) {
        if (ev[0].ux * ev[i].ux + ev[0].uy * ev[i].uy <= 0.25 * D2) {
            return ClipStatus::Uncertain;
        }
    }
    for (int i = 0; i < n_ev; ++i) {
        for (int j = i + 1; j < n_ev; ++j) {
            const double cr = ev[i].ux * ev[j].uy - ev[i].uy * ev[j].ux;
            if (std::abs(cr) <= guard_d2) return ClipStatus::Uncertain;
        }
    }
    // Insertion sort in CW order (a precedes b iff a x b < 0)
    for (int i = 1; i < n_ev; ++i) {
        Ev key = ev[i];
        int j = i - 1;
        while (j >= 0 && (ev[j].ux * key.uy - ev[j].uy * key.ux) > 0.0) {
            ev[j + 1] = ev[j];
            --j;
        }
        ev[j + 1] = key;
    }

    // Strict alternating parity check: ENTRY(0), EXIT(1), ENTRY(0), EXIT(1), ...
    if (ev[0].is_exit != 0) return ClipStatus::Uncertain;
    int next_ch[kMaxChains];
    for (int i = 0; i < n_ev; i += 2) {
        if (ev[i].is_exit != 0 || ev[i + 1].is_exit != 1) return ClipStatus::Uncertain;
        next_ch[ev[i].cid] = ev[i + 1].cid;
    }

    bool vis[kMaxChains] = {};
    for (int c = 0; c < n_ch; ++c) {
        if (vis[c]) continue;
        if (out.n_loops >= CellLoops::kMaxLoops) return ClipStatus::Uncertain;
        ArcLoop& dst = out.loops[out.n_loops];
        dst.n = 0;
        int cur = c;
        while (!vis[cur]) {
            vis[cur] = true;
            const int len = ch_len[cur];
            if (dst.n + len + 1 > ArcLoop::kMaxEdges) return ClipStatus::Uncertain;
            for (int j = 0; j < len; ++j) {
                dst.e[dst.n++] = sub_e[(start_idx + ch_begin[cur] + j) % n_sub];
            }
            const int nxt = next_ch[cur];
            const double ax = dst.e[dst.n - 1].x1;
            const double ay = dst.e[dst.n - 1].y1;
            const ArcEdge& nxt_first = sub_e[(start_idx + ch_begin[nxt]) % n_sub];
            const double ex = nxt_first.x0;
            const double ey = nxt_first.y0;
            const double cr = (ax - cx) * (ey - cy) - (ay - cy) * (ex - cx);
            if (cr >= -guard_d2) return ClipStatus::Uncertain;
            dst.e[dst.n++] = ArcEdge{true, ax, ay, ex, ey, cx, cy};
            cur = nxt;
        }
        if constexpr (ComputeArea) dst.area = compute_loop_area(dst, D2);
        ++out.n_loops;
    }
    return ClipStatus::Exact;
}

} // namespace detail

// Fast specialized exact clipper for square [-hx, hx]^2 minus ONE disk (cx, cy, D).
// The single-circle case has a direct area formula.
template <bool ComputeArea = true>
inline ClipStatus clip_square_by_1_disk_double(
    double hx,
    double cx, double cy,
    double /*D*/, double D2,
    CellLoops& out
) noexcept {
    const double guard_d2 = detail::kClipGuard * D2;
    const double x0 = -hx - cx, x1 = hx - cx;
    const double y0 = -hx - cy, y1 = hx - cy;
    const double x02 = x0 * x0, x12 = x1 * x1;
    const double y02 = y0 * y0, y12 = y1 * y1;

    const double d[4] = {
        x02 + y02 - D2, // corner 0: (-hx, -hx)
        x12 + y02 - D2, // corner 1: (+hx, -hx)
        x12 + y12 - D2, // corner 2: (+hx, +hx)
        x02 + y12 - D2, // corner 3: (-hx, +hx)
    };
    if (std::abs(d[0]) <= guard_d2 || std::abs(d[1]) <= guard_d2 ||
        std::abs(d[2]) <= guard_d2 || std::abs(d[3]) <= guard_d2) {
        return ClipStatus::Uncertain;
    }

    const int b0 = d[0] > 0.0 ? 1 : 0;
    const int b1 = d[1] > 0.0 ? 1 : 0;
    const int b2 = d[2] > 0.0 ? 1 : 0;
    const int b3 = d[3] > 0.0 ? 1 : 0;
    const int mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);

    if (mask == 0) {
        out.n_loops = 0;
        out.total_area = 0.0;
        return ClipStatus::Exact;
    }
    if (mask == 15) {
        // Check if circle dips into any of the 4 edges (center projects inside (-hx, hx) and dist < D)
        const double edge_guard = D2 + guard_d2;
        const bool dip_b = (cy < -hx) && (std::abs(cx) < hx) && (y02 < edge_guard);
        const bool dip_t = (cy >  hx) && (std::abs(cx) < hx) && (y12 < edge_guard);
        const bool dip_l = (cx < -hx) && (std::abs(cy) < hx) && (x02 < edge_guard);
        const bool dip_r = (cx >  hx) && (std::abs(cy) < hx) && (x12 < edge_guard);
        if (!dip_b && !dip_t && !dip_l && !dip_r) {
            // Disk completely misses square.
            out.n_loops = 1;
            ArcLoop& sq = out.loops[0];
            sq.n = 4;
            sq.e[0] = ArcEdge{false, -hx, -hx,  hx, -hx, 0.0, 0.0};
            sq.e[1] = ArcEdge{false,  hx, -hx,  hx,  hx, 0.0, 0.0};
            sq.e[2] = ArcEdge{false,  hx,  hx, -hx,  hx, 0.0, 0.0};
            sq.e[3] = ArcEdge{false, -hx,  hx, -hx, -hx, 0.0, 0.0};
            sq.area = 4.0 * hx * hx;
            out.total_area = sq.area;
            return ClipStatus::Exact;
        }
        // Rare single-edge cap dip: signal caller to run generic clipper
        return ClipStatus::Uncertain;
    }
    if (mask == 5 || mask == 10) {
        // Opposite corners outside: impossible for h < D/sqrt(2); escalate safely
        return ClipStatus::Uncertain;
    }

    // Exactly one ENTRY edge (1 -> 0) and one EXIT edge (0 -> 1) on the 4-cycle.
    const double corner_x[4] = {-hx,  hx,  hx, -hx};
    const double corner_y[4] = {-hx, -hx,  hx,  hx};
    const int bits[4] = {b0, b1, b2, b3};
    int e_in = -1, e_out = -1;
    for (int e = 0; e < 4; ++e) {
        const int en = (e + 1) & 3;
        if (bits[e] == 1 && bits[en] == 0) e_in = e;
        else if (bits[e] == 0 && bits[en] == 1) e_out = e;
    }
    if (e_in < 0 || e_out < 0) return ClipStatus::Uncertain;

    const double h_guard = detail::kClipGuard * (2.0 * hx);
    auto edge_hit = [&](int e, bool is_entry, double& px, double& py) noexcept -> bool {
        if (e == 0) { // bottom y = -hx, increasing x
            const double rad = D2 - y02;
            if (rad <= guard_d2) return false;
            const double s = std::sqrt(rad);
            px = is_entry ? (cx - s) : (cx + s);
            py = -hx;
            return (px > -hx + h_guard && px < hx - h_guard);
        } else if (e == 1) { // right x = +hx, increasing y
            const double rad = D2 - x12;
            if (rad <= guard_d2) return false;
            const double s = std::sqrt(rad);
            px = hx;
            py = is_entry ? (cy - s) : (cy + s);
            return (py > -hx + h_guard && py < hx - h_guard);
        } else if (e == 2) { // top y = +hx, decreasing x
            const double rad = D2 - y12;
            if (rad <= guard_d2) return false;
            const double s = std::sqrt(rad);
            px = is_entry ? (cx + s) : (cx - s);
            py = hx;
            return (px > -hx + h_guard && px < hx - h_guard);
        } else { // left x = -hx, decreasing y
            const double rad = D2 - x02;
            if (rad <= guard_d2) return false;
            const double s = std::sqrt(rad);
            px = -hx;
            py = is_entry ? (cy + s) : (cy - s);
            return (py > -hx + h_guard && py < hx - h_guard);
        }
    };

    double ax = 0.0, ay = 0.0, ex = 0.0, ey = 0.0;
    if (!edge_hit(e_in, true, ax, ay) || !edge_hit(e_out, false, ex, ey)) {
        return ClipStatus::Uncertain;
    }

    // Verify CW minor arc orientation (A - c) x (E - c) < 0
    const double cr = (ax - cx) * (ey - cy) - (ay - cy) * (ex - cx);
    if (cr >= -guard_d2) return ClipStatus::Uncertain;

    // Build CCW loop: E -> surviving corners -> A -> CW arc(A -> E)
    out.n_loops = 1;
    ArcLoop& lp = out.loops[0];
    lp.n = 0;
    double cur_x = ex, cur_y = ey;
    int c = (e_out + 1) & 3;
    while (true) {
        lp.e[lp.n++] = ArcEdge{false, cur_x, cur_y, corner_x[c], corner_y[c], 0.0, 0.0};
        cur_x = corner_x[c];
        cur_y = corner_y[c];
        if (c == e_in) break;
        c = (c + 1) & 3;
    }
    lp.e[lp.n++] = ArcEdge{false, cur_x, cur_y, ax, ay, 0.0, 0.0};
    lp.e[lp.n++] = ArcEdge{true, ax, ay, ex, ey, cx, cy};
    if constexpr (ComputeArea) {
        lp.area = detail::compute_loop_area(lp, D2);
        const double cell_area = 4.0 * hx * hx;
        const double min_diam2 = (1e-6 * 2.0 * hx) * (1e-6 * 2.0 * hx);
        if (!(lp.area > 1e-12 * cell_area) || detail::loop_bbox_diam2(lp) < min_diam2) {
            return ClipStatus::Uncertain;
        }
        out.total_area = lp.area;
    }
    return ClipStatus::Exact;
}

// Clip square Q = [-hx, hx]^2 against a list of local disks (cx, cy).
// Returns ClipStatus::Exact iff EVERY geometric predicate had clear margin and every surviving
// loop is well-resolved in double precision; otherwise returns ClipStatus::Uncertain so caller
// escalates to exact 256-bit MPFR.
inline ClipStatus clip_square_by_disks_double(
    double hx,
    const DiskLocal* disks, int n_disks,
    double D, double D2,
    CellLoops& out
) noexcept {
    if (n_disks == 1) {
        const double cx = disks[0].cx, cy = disks[0].cy;
        const double x0 = -hx - cx, x1 = hx - cx, y0 = -hx - cy, y1 = hx - cy;
        const double x02 = x0 * x0, x12 = x1 * x1, y02 = y0 * y0, y12 = y1 * y1;
        const int mask = ((x02 + y02 > D2) ? 1 : 0) | ((x12 + y02 > D2) ? 2 : 0) |
                         ((x12 + y12 > D2) ? 4 : 0) | ((x02 + y12 > D2) ? 8 : 0);
        if (mask != 15) {
            return clip_square_by_1_disk_double(hx, cx, cy, D, D2, out);
        }
        // Check dip-free miss in 5 ns; only fall through to generic loop if circle actually dips an edge
        const double edge_guard = D2 + detail::kClipGuard * D2;
        const bool dip_b = (cy < -hx) && (std::abs(cx) < hx) && (y02 < edge_guard);
        const bool dip_t = (cy >  hx) && (std::abs(cx) < hx) && (y12 < edge_guard);
        const bool dip_l = (cx < -hx) && (std::abs(cy) < hx) && (x02 < edge_guard);
        const bool dip_r = (cx >  hx) && (std::abs(cy) < hx) && (x12 < edge_guard);
        if (!dip_b && !dip_t && !dip_l && !dip_r &&
            std::abs(x02 + y02 - D2) > detail::kClipGuard * D2 &&
            std::abs(x12 + y02 - D2) > detail::kClipGuard * D2 &&
            std::abs(x12 + y12 - D2) > detail::kClipGuard * D2 &&
            std::abs(x02 + y12 - D2) > detail::kClipGuard * D2) {
            out.n_loops = 1;
            ArcLoop& sq = out.loops[0];
            sq.n = 4;
            sq.e[0] = ArcEdge{false, -hx, -hx,  hx, -hx, 0.0, 0.0};
            sq.e[1] = ArcEdge{false,  hx, -hx,  hx,  hx, 0.0, 0.0};
            sq.e[2] = ArcEdge{false,  hx,  hx, -hx,  hx, 0.0, 0.0};
            sq.e[3] = ArcEdge{false, -hx,  hx, -hx, -hx, 0.0, 0.0};
            sq.area = 4.0 * hx * hx;
            out.total_area = sq.area;
            return ClipStatus::Exact;
        }
    }
    // For n_disks >= 2: first check if ANY single disk kills all 4 corners (5 ns fast kill!),
    // AND pick the closest disk to clip first via fast 1-disk clipper (eliminates generic 4-edge square split!)
    int first_disk = 0;
    if (n_disks >= 2) {
        double best_r2 = 1e300;
        for (int d = 0; d < n_disks; ++d) {
            const double cx = disks[d].cx, cy = disks[d].cy;
            const double maxx = std::abs(cx) + hx;
            const double maxy = std::abs(cy) + hx;
            if (maxx * maxx + maxy * maxy < D2 - detail::kClipGuard * D2) {
                out.n_loops = 0;
                out.total_area = 0.0;
                return ClipStatus::Exact;
            }
            const double r2 = cx * cx + cy * cy;
            if (r2 < best_r2) { best_r2 = r2; first_disk = d; }
        }
    }

    CellLoops buf_a, buf_b;
    CellLoops* cur = &buf_a;
    CellLoops* nxt = &buf_b;

    int start_d = 0;
    if (n_disks >= 2) {
        // Try fast 1-disk clipper on closest disk `first_disk` WITHOUT computing area (more disks follow!).
        const double cx = disks[first_disk].cx, cy = disks[first_disk].cy;
        const double x0 = -hx - cx, x1 = hx - cx, y0 = -hx - cy, y1 = hx - cy;
        const int mask = ((x0 * x0 + y0 * y0 > D2) ? 1 : 0) | ((x1 * x1 + y0 * y0 > D2) ? 2 : 0) |
                         ((x1 * x1 + y1 * y1 > D2) ? 4 : 0) | ((x0 * x0 + y1 * y1 > D2) ? 8 : 0);
        if (mask != 15 && clip_square_by_1_disk_double<false>(hx, cx, cy, D, D2, *cur) == ClipStatus::Exact) {
            if (cur->n_loops == 0) {
                out.n_loops = 0;
                out.total_area = 0.0;
                return ClipStatus::Exact;
            }
            start_d = -1; // signal that `first_disk` is already applied!
        }
    }
    if (start_d == 0) {
        cur->n_loops = 1;
        ArcLoop& sq = cur->loops[0];
        sq.n = 4;
        sq.e[0] = ArcEdge{false, -hx, -hx,  hx, -hx, 0.0, 0.0};
        sq.e[1] = ArcEdge{false,  hx, -hx,  hx,  hx, 0.0, 0.0};
        sq.e[2] = ArcEdge{false,  hx,  hx, -hx,  hx, 0.0, 0.0};
        sq.e[3] = ArcEdge{false, -hx,  hx, -hx, -hx, 0.0, 0.0};
        sq.area = 4.0 * hx * hx;
        cur->total_area = sq.area;
    }

    for (int d = 0; d < n_disks; ++d) {
        if (start_d == -1 && d == first_disk) continue;
        nxt->n_loops = 0;
        nxt->total_area = 0.0;
        for (int l = 0; l < cur->n_loops; ++l) {
            if (detail::clip_single_loop_by_disk<false>(cur->loops[l], disks[d].cx, disks[d].cy, D, D2, *nxt)
                != ClipStatus::Exact) {
                return ClipStatus::Uncertain;
            }
        }
        std::swap(cur, nxt);
        if (cur->n_loops == 0) {
            out.n_loops = 0;
            out.total_area = 0.0;
            return ClipStatus::Exact;
        }
    }

    const double cell_area = 4.0 * hx * hx;
    const double min_diam2 = (1e-6 * 2.0 * hx) * (1e-6 * 2.0 * hx);
    double tot = 0.0;
    for (int l = 0; l < cur->n_loops; ++l) {
        const double a = detail::compute_loop_area(cur->loops[l], D2);
        cur->loops[l].area = a;
        // Escalate any tiny pocket or suspicious negative area to MPFR (NEVER threshold-delete!)
        if (!(a > 1e-12 * cell_area) || detail::loop_bbox_diam2(cur->loops[l]) < min_diam2) {
            return ClipStatus::Uncertain;
        }
        tot += a;
    }
    out.n_loops = cur->n_loops;
    for (int l = 0; l < cur->n_loops; ++l) {
        out.loops[l].n = cur->loops[l].n;
        out.loops[l].area = cur->loops[l].area;
        for (int i = 0; i < cur->loops[l].n; ++i) {
            out.loops[l].e[i] = cur->loops[l].e[i];
        }
    }
    out.total_area = tot;
    return ClipStatus::Exact;
}

// ============================================================================
// Exact Zero-Rejection Vertical Curved-Slab Sampler on a Single Loop (double)
// ============================================================================

struct MonotoneEdge {
    bool is_arc;
    double x0, x1; // strictly x0 < x1
    double y_const; // if !is_arc
    double cx, cy;  // if is_arc
    double sign;    // +1.0 for upper semicircle (BOTTOM boundary), -1.0 for lower semicircle (TOP boundary)

    inline double eval_y(double x, double D2) const noexcept {
        if (!is_arc) return y_const;
        const double u = x - cx;
        const double rad = D2 - u * u;
        return cy + sign * std::sqrt(rad > 0.0 ? rad : 0.0);
    }

    inline double eval_w(double x, double D2) const noexcept {
        const double u = x - cx;
        const double rad = D2 - u * u;
        return std::sqrt(rad > 0.0 ? rad : 0.0);
    }
};

// Exact area of curved slab {(t, y) : t in [a, x], bot(t) <= y <= top(t)}
// Computes each arc's sqrt ONCE (returns hx_out = yt - yb as well for Newton derivative!).
inline double slab_cdf(
    const MonotoneEdge& bot, const MonotoneEdge& top,
    double a, double x,
    double ha, double bot_wa, double top_wa,
    double D2,
    double* hx_out = nullptr
) noexcept {
    const double dx = x - a;
    if (dx <= 0.0) {
        if (hx_out) *hx_out = ha;
        return 0.0;
    }
    double yb = bot.y_const, bot_wx = 0.0;
    if (bot.is_arc) {
        const double u = x - bot.cx;
        const double rad = D2 - u * u;
        bot_wx = std::sqrt(rad > 0.0 ? rad : 0.0);
        yb = bot.cy + bot.sign * bot_wx;
    }
    double yt = top.y_const, top_wx = 0.0;
    if (top.is_arc) {
        const double u = x - top.cx;
        const double rad = D2 - u * u;
        top_wx = std::sqrt(rad > 0.0 ? rad : 0.0);
        yt = top.cy + top.sign * top_wx;
    }
    const double hx = yt - yb;
    if (hx_out) *hx_out = hx;
    double area = 0.5 * (ha + hx) * dx;
    if (top.is_arc) {
        const double wsum = top_wx + top_wa;
        const double dw = (wsum > 0.0) ? (-dx * ((x - top.cx) + (a - top.cx)) / wsum) : (top_wx - top_wa);
        area -= circular_segment_area_from_chord2(dx * dx + dw * dw, D2);
    }
    if (bot.is_arc) {
        const double wsum = bot_wx + bot_wa;
        const double dw = (wsum > 0.0) ? (-dx * ((x - bot.cx) + (a - bot.cx)) / wsum) : (bot_wx - bot_wa);
        area -= circular_segment_area_from_chord2(dx * dx + dw * dw, D2);
    }
    return area;
}

// Sample (out_x, out_y) by inverting the cross-sectional area on `lp` without rejecting candidate points.
// Returns false iff any numerical ambiguity / area mismatch arises (caller escalates to MPFR).
inline bool sample_loop_exact_slabs_double(
    const ArcLoop& lp,
    double D, double D2,
    double u1, double u2,
    double& out_x, double& out_y
) noexcept {
    static constexpr int kMaxMono = ArcLoop::kMaxEdges * 2;
    MonotoneEdge bots[kMaxMono], tops[kMaxMono];
    int nb = 0, nt = 0;
    double xs[kMaxMono * 2];
    int nx = 0;

    for (int i = 0; i < lp.n; ++i) {
        const ArcEdge& ed = lp.e[i];
        if (!ed.is_arc) {
            if (ed.x0 == ed.x1) continue; // vertical edge
            if (ed.x0 < ed.x1) {
                if (nb >= kMaxMono) return false;
                bots[nb++] = MonotoneEdge{false, ed.x0, ed.x1, ed.y0, 0.0, 0.0, 0.0};
                xs[nx++] = ed.x0; xs[nx++] = ed.x1;
            } else {
                if (nt >= kMaxMono) return false;
                tops[nt++] = MonotoneEdge{false, ed.x1, ed.x0, ed.y0, 0.0, 0.0, 0.0};
                xs[nx++] = ed.x1; xs[nx++] = ed.x0;
            }
        } else {
            // Check x-extrema (cx + D, cy) and (cx - D, cy) strictly inside CW minor arc
            const double u0y = ed.y0 - ed.cy;
            const double u1y = ed.y1 - ed.cy;
            if (u0y > 0.0 && u1y < 0.0) {
                // Passes through rightmost extremum (cx + D, cy)
                const double xr = ed.cx + D;
                if (nb >= kMaxMono || nt >= kMaxMono) return false;
                bots[nb++] = MonotoneEdge{true, ed.x0, xr, 0.0, ed.cx, ed.cy, +1.0};
                tops[nt++] = MonotoneEdge{true, ed.x1, xr, 0.0, ed.cx, ed.cy, -1.0};
                xs[nx++] = ed.x0; xs[nx++] = ed.x1; xs[nx++] = xr;
            } else if (u0y < 0.0 && u1y > 0.0) {
                // Passes through leftmost extremum (cx - D, cy)
                const double xl = ed.cx - D;
                if (nb >= kMaxMono || nt >= kMaxMono) return false;
                tops[nt++] = MonotoneEdge{true, xl, ed.x0, 0.0, ed.cx, ed.cy, -1.0};
                bots[nb++] = MonotoneEdge{true, xl, ed.x1, 0.0, ed.cx, ed.cy, +1.0};
                xs[nx++] = xl; xs[nx++] = ed.x0; xs[nx++] = ed.x1;
            } else if (ed.x0 < ed.x1) {
                if (nb >= kMaxMono) return false;
                bots[nb++] = MonotoneEdge{true, ed.x0, ed.x1, 0.0, ed.cx, ed.cy, +1.0};
                xs[nx++] = ed.x0; xs[nx++] = ed.x1;
            } else if (ed.x0 > ed.x1) {
                if (nt >= kMaxMono) return false;
                tops[nt++] = MonotoneEdge{true, ed.x1, ed.x0, 0.0, ed.cx, ed.cy, -1.0};
                xs[nx++] = ed.x1; xs[nx++] = ed.x0;
            }
        }
    }
    if (nx < 2 || nb == 0 || nt == 0) return false;

    // Fast path: 1 single slab (nb == 1 && nt == 1 with identical x-interval!) — true for most 1-disk cells.
    if (nb == 1 && nt == 1 &&
        std::abs(bots[0].x0 - tops[0].x0) <= 1e-14 &&
        std::abs(bots[0].x1 - tops[0].x1) <= 1e-14) {
        const double a = bots[0].x0;
        const double b = bots[0].x1;
        if (b > a) {
            const MonotoneEdge& eb = bots[0];
            const MonotoneEdge& et = tops[0];
            const double ha = et.eval_y(a, D2) - eb.eval_y(a, D2);
            const double hb = et.eval_y(b, D2) - eb.eval_y(b, D2);
            const double bwa = eb.is_arc ? eb.eval_w(a, D2) : 0.0;
            const double twa = et.is_arc ? et.eval_w(a, D2) : 0.0;
            const double sa = slab_cdf(eb, et, a, b, ha, bwa, twa, D2);
            if (sa > 0.0 && std::abs(sa - lp.area) <= 1e-7 * std::max(sa, lp.area)) {
                const double target = u1 * sa;
                if (!eb.is_arc && !et.is_arc) {
                    out_x = a + u1 * (b - a);
                    out_y = eb.y_const + u2 * (et.y_const - eb.y_const);
                    return true;
                }
                double lo = a, hi = b;
                double x = a + u1 * (b - a);
                const double w = b - a;
                const double dh = hb - ha;
                const double trap_tot = 0.5 * (ha + hb) * w;
                if (std::abs(dh) > 1e-12 * (ha + hb) && trap_tot > 0.0) {
                    const double rad = ha * ha + 2.0 * dh * (u1 * trap_tot) / w;
                    if (rad >= 0.0) {
                        const double dx_init = (std::sqrt(rad) - ha) * (w / dh);
                        if (dx_init > 0.0 && dx_init < w) x = a + dx_init;
                    }
                }
                const double x_tol = 1e-14 * w;
                const double a_tol = 1e-14 * sa;
                for (int it = 0; it < 48; ++it) {
                    double hx_cur = 0.0;
                    const double gx = slab_cdf(eb, et, a, x, ha, bwa, twa, D2, &hx_cur);
                    const double diff = gx - target;
                    if (diff < 0.0) lo = x;
                    else hi = x;
                    if (std::abs(diff) <= a_tol || (hi - lo) <= x_tol) break;
                    double nxt = (hx_cur > 0.0) ? (x - diff / hx_cur) : (0.5 * (lo + hi));
                    if (!(nxt > lo && nxt < hi)) nxt = 0.5 * (lo + hi);
                    x = nxt;
                }
                const double yb = eb.eval_y(x, D2);
                const double yt = et.eval_y(x, D2);
                if (yt > yb) {
                    out_x = x;
                    out_y = yb + u2 * (yt - yb);
                    return true;
                }
            }
        }
    }

    std::sort(xs, xs + nx);
    // Deduplicate breakpoints
    int nu = 0;
    for (int i = 0; i < nx; ++i) {
        if (nu == 0 || xs[i] - xs[nu - 1] > 1e-15) {
            xs[nu++] = xs[i];
        }
    }
    if (nu < 2) return false;

    struct Slab {
        double a, b;
        int bi, ti;
        double ha, hb, bot_wa, top_wa;
        double area;
    };
    static constexpr int kMaxSlabs = kMaxMono * 2;
    Slab slabs[kMaxSlabs];
    int n_slabs = 0;
    double total_slab_area = 0.0;

    for (int r = 0; r < nu - 1; ++r) {
        const double a = xs[r], b = xs[r + 1];
        const double xm = 0.5 * (a + b);
        int ab[16], at[16];
        double yb[16], yt[16];
        int nab = 0, nat = 0;
        for (int i = 0; i < nb; ++i) {
            if (bots[i].x0 < xm && xm < bots[i].x1) {
                if (nab >= 16) return false;
                ab[nab] = i;
                yb[nab] = bots[i].eval_y(xm, D2);
                ++nab;
            }
        }
        for (int i = 0; i < nt; ++i) {
            if (tops[i].x0 < xm && xm < tops[i].x1) {
                if (nat >= 16) return false;
                at[nat] = i;
                yt[nat] = tops[i].eval_y(xm, D2);
                ++nat;
            }
        }
        if (nab != nat) return false;
        if (nab == 0) continue;
        // Sort active bottom/top ascending by y(xm)
        for (int i = 1; i < nab; ++i) {
            int ki = ab[i]; double ky = yb[i]; int j = i - 1;
            while (j >= 0 && yb[j] > ky) { ab[j + 1] = ab[j]; yb[j + 1] = yb[j]; --j; }
            ab[j + 1] = ki; yb[j + 1] = ky;
        }
        for (int i = 1; i < nat; ++i) {
            int ki = at[i]; double ky = yt[i]; int j = i - 1;
            while (j >= 0 && yt[j] > ky) { at[j + 1] = at[j]; yt[j + 1] = yt[j]; --j; }
            at[j + 1] = ki; yt[j + 1] = ky;
        }
        for (int k = 0; k < nab; ++k) {
            if (yt[k] <= yb[k]) return false;
            if (n_slabs >= kMaxSlabs) return false;
            const MonotoneEdge& eb = bots[ab[k]];
            const MonotoneEdge& et = tops[at[k]];
            const double ha = et.eval_y(a, D2) - eb.eval_y(a, D2);
            const double hb = et.eval_y(b, D2) - eb.eval_y(b, D2);
            const double bwa = eb.is_arc ? eb.eval_w(a, D2) : 0.0;
            const double twa = et.is_arc ? et.eval_w(a, D2) : 0.0;
            const double sa = slab_cdf(eb, et, a, b, ha, bwa, twa, D2);
            if (!(sa > 0.0)) return false;
            slabs[n_slabs++] = Slab{a, b, ab[k], at[k], ha, hb, bwa, twa, sa};
            total_slab_area += sa;
        }
    }

    if (n_slabs == 0 || !(total_slab_area > 0.0)) return false;
    // Cross-check slab area sum against Green's theorem loop area.
    if (std::abs(total_slab_area - lp.area) > 1e-7 * std::max(total_slab_area, lp.area)) {
        return false;
    }

    // Select slab proportionally to area
    double target = u1 * total_slab_area;
    int chosen = n_slabs - 1;
    for (int s = 0; s < n_slabs; ++s) {
        if (target <= slabs[s].area || s == n_slabs - 1) {
            chosen = s;
            break;
        }
        target -= slabs[s].area;
    }
    const Slab& sl = slabs[chosen];
    if (target < 0.0) target = 0.0;
    if (target > sl.area) target = sl.area;

    const MonotoneEdge& eb = bots[sl.bi];
    const MonotoneEdge& et = tops[sl.ti];

    // Fast path: straight rectangle (both edges linear)
    if (!eb.is_arc && !et.is_arc) {
        out_x = sl.a + (target / sl.area) * (sl.b - sl.a);
        out_y = eb.y_const + u2 * (et.y_const - eb.y_const);
        return true;
    }

    // Solve G(x) = target on [a, b] via safeguarded Newton-bisection.
    // Initial guess from trapezoid approximation (quadratic inverse CDF)
    double lo = sl.a, hi = sl.b;
    double x = sl.a + (target / sl.area) * (sl.b - sl.a);
    {
        const double w = sl.b - sl.a;
        const double dh = sl.hb - sl.ha;
        const double t_frac = target / sl.area;
        const double trap_tot = 0.5 * (sl.ha + sl.hb) * w;
        if (std::abs(dh) > 1e-12 * (sl.ha + sl.hb) && trap_tot > 0.0) {
            const double rad = sl.ha * sl.ha + 2.0 * dh * (t_frac * trap_tot) / w;
            if (rad >= 0.0) {
                const double dx_init = (std::sqrt(rad) - sl.ha) * (w / dh);
                if (dx_init > 0.0 && dx_init < w) x = sl.a + dx_init;
            }
        }
    }

    const double x_tol = 1e-14 * (sl.b - sl.a);
    const double a_tol = 1e-14 * sl.area;
    for (int it = 0; it < 48; ++it) {
        double hx_cur = 0.0;
        const double gx = slab_cdf(eb, et, sl.a, x, sl.ha, sl.bot_wa, sl.top_wa, D2, &hx_cur);
        const double diff = gx - target;
        if (diff < 0.0) lo = x;
        else hi = x;
        if (std::abs(diff) <= a_tol || (hi - lo) <= x_tol) break;
        double nxt = (hx_cur > 0.0) ? (x - diff / hx_cur) : (0.5 * (lo + hi));
        if (!(nxt > lo && nxt < hi)) nxt = 0.5 * (lo + hi);
        x = nxt;
    }

    const double yb = eb.eval_y(x, D2);
    const double yt = et.eval_y(x, D2);
    if (!(yt > yb)) return false;
    out_x = x;
    out_y = yb + u2 * (yt - yb);
    return true;
}

} // namespace disk_rf
