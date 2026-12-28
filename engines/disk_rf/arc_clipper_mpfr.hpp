#pragma once

#include "arc_clipper.hpp"

#include <mpfr.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace disk_rf {

// ============================================================================
// MPFR fallback for circular-arc clipping and sampling
// ============================================================================
// Invoked ONLY when the fast double clipper or slab sampler flags ClipStatus::Uncertain
// (near-tangency, vertex-on-circle, tiny pocket < 1e-12 cell area, or sub-micron sliver).
// Do not discard a pocket based on a small positive area.

namespace mpfr_detail {

struct Mp {
    mpfr_t v;
    explicit Mp(mpfr_prec_t prec) { mpfr_init2(v, prec); mpfr_set_zero(v, 1); }
    Mp(mpfr_prec_t prec, double d) { mpfr_init2(v, prec); mpfr_set_d(v, d, MPFR_RNDN); }
    Mp(const Mp& o) { mpfr_init2(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
    Mp(Mp&& o) noexcept { v[0] = o.v[0]; o.v->_mpfr_d = nullptr; }
    Mp& operator=(const Mp& o) {
        if (this != &o) {
            if (mpfr_get_prec(v) != mpfr_get_prec(o.v)) mpfr_set_prec(v, mpfr_get_prec(o.v));
            mpfr_set(v, o.v, MPFR_RNDN);
        }
        return *this;
    }
    Mp& operator=(Mp&& o) noexcept {
        if (this != &o) {
            if (v->_mpfr_d) mpfr_clear(v);
            v[0] = o.v[0];
            o.v->_mpfr_d = nullptr;
        }
        return *this;
    }
    ~Mp() { if (v->_mpfr_d) mpfr_clear(v); }
};

inline Mp mp_add(const Mp& a, const Mp& b, mpfr_prec_t p) { Mp r(p); mpfr_add(r.v, a.v, b.v, MPFR_RNDN); return r; }
inline Mp mp_sub(const Mp& a, const Mp& b, mpfr_prec_t p) { Mp r(p); mpfr_sub(r.v, a.v, b.v, MPFR_RNDN); return r; }
inline Mp mp_mul(const Mp& a, const Mp& b, mpfr_prec_t p) { Mp r(p); mpfr_mul(r.v, a.v, b.v, MPFR_RNDN); return r; }
inline Mp mp_div(const Mp& a, const Mp& b, mpfr_prec_t p) { Mp r(p); mpfr_div(r.v, a.v, b.v, MPFR_RNDN); return r; }
inline Mp mp_neg(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_neg(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_abs(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_abs(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_sqrt(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_sqrt(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_asin(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_asin(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_atan2(const Mp& y, const Mp& x, mpfr_prec_t p) { Mp r(p); mpfr_atan2(r.v, y.v, x.v, MPFR_RNDN); return r; }
inline Mp mp_cos(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_cos(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_sin(const Mp& a, mpfr_prec_t p) { Mp r(p); mpfr_sin(r.v, a.v, MPFR_RNDN); return r; }
inline Mp mp_pi(mpfr_prec_t p) { Mp r(p); mpfr_const_pi(r.v, MPFR_RNDN); return r; }
inline bool mp_lt(const Mp& a, const Mp& b) { return mpfr_less_p(a.v, b.v) != 0; }
inline bool mp_gt(const Mp& a, const Mp& b) { return mpfr_greater_p(a.v, b.v) != 0; }
inline bool mp_le(const Mp& a, const Mp& b) { return mpfr_lessequal_p(a.v, b.v) != 0; }
inline int mp_sgn(const Mp& a) { return mpfr_sgn(a.v); }

struct MpEdge {
    bool is_arc;
    Mp x0, y0, x1, y1, cx, cy;
};

struct MpLoop {
    std::vector<MpEdge> e;
    Mp area;
    explicit MpLoop(mpfr_prec_t p) : area(p) {}
};

// Exact circular segment area 0.5 * D^2 * (dtheta - sin(dtheta)) = D^2 * (asin(s) - s*sqrt(1-s^2))
inline Mp mp_seg_area(const Mp& chord2, const Mp& D2, mpfr_prec_t p) {
    if (mp_sgn(chord2) <= 0) return Mp(p, 0.0);
    Mp four(p, 4.0);
    Mp u = mp_div(chord2, mp_mul(four, D2, p), p);
    Mp one(p, 1.0);
    if (!mp_lt(u, one)) {
        Mp half(p, 0.5);
        return mp_mul(mp_mul(half, mp_pi(p), p), D2, p);
    }
    Mp s = mp_sqrt(u, p);
    // Exact in 256-bit / 512-bit precision; for ultra-tiny u < 2^-80 use exact 4-term Taylor
    Mp tiny(p); mpfr_set_ui_2exp(tiny.v, 1, -80, MPFR_RNDN);
    if (mp_lt(u, tiny)) {
        Mp c0(p, 1.0 / 3.0), c1(p, 1.0 / 10.0), c2(p, 3.0 / 56.0), c3(p, 5.0 / 144.0);
        Mp poly = mp_add(c0, mp_mul(u, mp_add(c1, mp_mul(u, mp_add(c2, mp_mul(u, c3, p), p), p), p), p), p);
        Mp two(p, 2.0);
        return mp_mul(mp_mul(two, D2, p), mp_mul(mp_mul(u, s, p), poly, p), p);
    }
    Mp term = mp_sub(mp_asin(s, p), mp_mul(s, mp_sqrt(mp_sub(one, u, p), p), p), p);
    return mp_mul(D2, term, p);
}

inline Mp mp_loop_area(const std::vector<MpEdge>& edges, const Mp& D2, mpfr_prec_t p) {
    if (edges.size() < 2) return Mp(p, 0.0);
    const Mp& ox = edges[0].x0;
    const Mp& oy = edges[0].y0;
    Mp poly2(p, 0.0);
    Mp seg_sum(p, 0.0);
    for (const auto& ed : edges) {
        Mp ax = mp_sub(ed.x0, ox, p), ay = mp_sub(ed.y0, oy, p);
        Mp bx = mp_sub(ed.x1, ox, p), by = mp_sub(ed.y1, oy, p);
        poly2 = mp_add(poly2, mp_sub(mp_mul(ax, by, p), mp_mul(ay, bx, p), p), p);
        if (ed.is_arc) {
            Mp dx = mp_sub(ed.x1, ed.x0, p), dy = mp_sub(ed.y1, ed.y0, p);
            Mp ch2 = mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p);
            seg_sum = mp_add(seg_sum, mp_seg_area(ch2, D2, p), p);
        }
    }
    Mp half(p, 0.5);
    return mp_sub(mp_mul(half, poly2, p), seg_sum, p);
}

// Clip a single MpLoop by open disk B^o((cx, cy), D).
// Returns false ONLY if precision `p` still hit an ambiguity within `eps_tol` (triggers 512-bit escalation).
inline bool mp_clip_single_loop(
    const MpLoop& lp,
    const Mp& cx, const Mp& cy,
    const Mp& D, const Mp& D2,
    const Mp& eps_tol,
    mpfr_prec_t p,
    std::vector<MpLoop>& out
) {
    Mp zero(p, 0.0), one(p, 1.0), half(p, 0.5), two(p, 2.0), four(p, 4.0);
    Mp tol_d2 = mp_mul(eps_tol, D2, p);

    // Check all vertices inside
    bool all_in = true;
    for (const auto& ed : lp.e) {
        Mp dx = mp_sub(ed.x0, cx, p), dy = mp_sub(ed.y0, cy, p);
        Mp diff = mp_sub(mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p), D2, p);
        if (mp_gt(diff, tol_d2)) {
            all_in = false;
            break;
        }
    }
    if (all_in) {
        // Double-check every edge midpoint too (handles exact tangency at vertices!)
        bool any_mid_out = false;
        for (const auto& ed : lp.e) {
            Mp xm(p, 0.0), ym(p, 0.0);
            if (!ed.is_arc) {
                xm = mp_mul(half, mp_add(ed.x0, ed.x1, p), p);
                ym = mp_mul(half, mp_add(ed.y0, ed.y1, p), p);
            } else {
                Mp sx = mp_add(mp_sub(ed.x0, ed.cx, p), mp_sub(ed.x1, ed.cx, p), p);
                Mp sy = mp_add(mp_sub(ed.y0, ed.cy, p), mp_sub(ed.y1, ed.cy, p), p);
                Mp sn = mp_sqrt(mp_add(mp_mul(sx, sx, p), mp_mul(sy, sy, p), p), p);
                if (mp_sgn(sn) <= 0) continue;
                Mp sc = mp_div(D, sn, p);
                xm = mp_add(ed.cx, mp_mul(sx, sc, p), p);
                ym = mp_add(ed.cy, mp_mul(sy, sc, p), p);
            }
            Mp dx = mp_sub(xm, cx, p), dy = mp_sub(ym, cy, p);
            Mp diff = mp_sub(mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p), D2, p);
            if (mp_gt(diff, zero)) { any_mid_out = true; break; }
        }
        if (!any_mid_out) return true; // strictly killed!
    }

    struct SubEdge { MpEdge ed; bool out; };
    std::vector<SubEdge> subs;
    subs.reserve(lp.e.size() * 3);

    for (const auto& ed : lp.e) {
        if (!ed.is_arc) {
            Mp dx = mp_sub(ed.x1, ed.x0, p), dy = mp_sub(ed.y1, ed.y0, p);
            Mp fx = mp_sub(ed.x0, cx, p), fy = mp_sub(ed.y0, cy, p);
            Mp A = mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p);
            if (mp_sgn(A) <= 0) continue;
            Mp B = mp_add(mp_mul(fx, dx, p), mp_mul(fy, dy, p), p);
            Mp C = mp_sub(mp_add(mp_mul(fx, fx, p), mp_mul(fy, fy, p), p), D2, p);
            Mp disc = mp_sub(mp_mul(B, B, p), mp_mul(A, C, p), p);

            std::vector<Mp> ts;
            ts.push_back(zero);
            if (mp_gt(disc, zero)) {
                Mp s = mp_sqrt(disc, p);
                Mp t1 = mp_div(mp_sub(mp_neg(B, p), s, p), A, p);
                Mp t2 = mp_div(mp_add(mp_neg(B, p), s, p), A, p);
                if (mp_gt(t1, eps_tol) && mp_lt(t1, mp_sub(one, eps_tol, p))) ts.push_back(t1);
                if (mp_gt(t2, eps_tol) && mp_lt(t2, mp_sub(one, eps_tol, p))) {
                    if (ts.size() == 1 || mp_gt(mp_sub(t2, ts.back(), p), eps_tol)) ts.push_back(t2);
                }
            }
            ts.push_back(one);

            for (size_t k = 0; k + 1 < ts.size(); ++k) {
                const Mp& ta = ts[k];
                const Mp& tb = ts[k + 1];
                if (!mp_gt(mp_sub(tb, ta, p), zero)) continue;
                Mp tm = mp_mul(half, mp_add(ta, tb, p), p);
                Mp xm = mp_add(ed.x0, mp_mul(tm, dx, p), p);
                Mp ym = mp_add(ed.y0, mp_mul(tm, dy, p), p);
                Mp md = mp_sub(mp_add(mp_mul(mp_sub(xm, cx, p), mp_sub(xm, cx, p), p),
                                      mp_mul(mp_sub(ym, cy, p), mp_sub(ym, cy, p), p), p), D2, p);
                Mp xa = (k == 0) ? ed.x0 : mp_add(ed.x0, mp_mul(ta, dx, p), p);
                Mp ya = (k == 0) ? ed.y0 : mp_add(ed.y0, mp_mul(ta, dy, p), p);
                Mp xb = (k + 2 == ts.size()) ? ed.x1 : mp_add(ed.x0, mp_mul(tb, dx, p), p);
                Mp yb = (k + 2 == ts.size()) ? ed.y1 : mp_add(ed.y0, mp_mul(tb, dy, p), p);
                subs.push_back(SubEdge{MpEdge{false, xa, ya, xb, yb, zero, zero}, mp_sgn(md) >= 0});
            }
        } else {
            Mp dcx = mp_sub(cx, ed.cx, p), dcy = mp_sub(cy, ed.cy, p);
            Mp r2 = mp_add(mp_mul(dcx, dcx, p), mp_mul(dcy, dcy, p), p);
            Mp rem = mp_sub(mp_mul(four, D2, p), r2, p);

            std::vector<std::pair<Mp, Mp>> pts;
            pts.emplace_back(ed.x0, ed.y0);

            if (mp_gt(r2, zero) && mp_gt(rem, zero)) {
                Mp mx = mp_mul(half, mp_add(ed.cx, cx, p), p);
                Mp my = mp_mul(half, mp_add(ed.cy, cy, p), p);
                Mp hp = mp_mul(half, mp_sqrt(mp_div(rem, r2, p), p), p);
                Mp cand_x[2] = {mp_sub(mx, mp_mul(hp, dcy, p), p), mp_add(mx, mp_mul(hp, dcy, p), p)};
                Mp cand_y[2] = {mp_add(my, mp_mul(hp, dcx, p), p), mp_sub(my, mp_mul(hp, dcx, p), p)};
                Mp u0x = mp_sub(ed.x0, ed.cx, p), u0y = mp_sub(ed.y0, ed.cy, p);
                Mp u1x = mp_sub(ed.x1, ed.cx, p), u1y = mp_sub(ed.y1, ed.cy, p);

                std::vector<std::pair<Mp, Mp>> hits;
                for (int c = 0; c < 2; ++c) {
                    Mp wx = mp_sub(cand_x[c], ed.cx, p), wy = mp_sub(cand_y[c], ed.cy, p);
                    Mp cr0 = mp_sub(mp_mul(u0x, wy, p), mp_mul(u0y, wx, p), p);
                    Mp cr1 = mp_sub(mp_mul(wx, u1y, p), mp_mul(wy, u1x, p), p);
                    if (mp_lt(cr0, mp_neg(tol_d2, p)) && mp_lt(cr1, mp_neg(tol_d2, p))) {
                        hits.emplace_back(cand_x[c], cand_y[c]);
                    }
                }
                if (hits.size() == 2) {
                    Mp w0x = mp_sub(hits[0].first, ed.cx, p), w0y = mp_sub(hits[0].second, ed.cy, p);
                    Mp w1x = mp_sub(hits[1].first, ed.cx, p), w1y = mp_sub(hits[1].second, ed.cy, p);
                    Mp cr = mp_sub(mp_mul(w0x, w1y, p), mp_mul(w0y, w1x, p), p);
                    if (mp_gt(cr, zero)) std::swap(hits[0], hits[1]);
                }
                for (auto& hpt : hits) pts.push_back(std::move(hpt));
            }
            pts.emplace_back(ed.x1, ed.y1);

            for (size_t k = 0; k + 1 < pts.size(); ++k) {
                Mp sx = mp_add(mp_sub(pts[k].first, ed.cx, p), mp_sub(pts[k + 1].first, ed.cx, p), p);
                Mp sy = mp_add(mp_sub(pts[k].second, ed.cy, p), mp_sub(pts[k + 1].second, ed.cy, p), p);
                Mp sn = mp_sqrt(mp_add(mp_mul(sx, sx, p), mp_mul(sy, sy, p), p), p);
                if (mp_sgn(sn) <= 0) continue;
                Mp sc = mp_div(D, sn, p);
                Mp xm = mp_add(ed.cx, mp_mul(sx, sc, p), p);
                Mp ym = mp_add(ed.cy, mp_mul(sy, sc, p), p);
                Mp md = mp_sub(mp_add(mp_mul(mp_sub(xm, cx, p), mp_sub(xm, cx, p), p),
                                      mp_mul(mp_sub(ym, cy, p), mp_sub(ym, cy, p), p), p), D2, p);
                subs.push_back(SubEdge{MpEdge{true, pts[k].first, pts[k].second,
                                              pts[k + 1].first, pts[k + 1].second, ed.cx, ed.cy},
                                       mp_sgn(md) >= 0});
            }
        }
    }

    bool any_in = false, any_out = false;
    for (const auto& s : subs) { if (s.out) any_out = true; else any_in = true; }
    if (!any_in) { out.push_back(lp); return true; }
    if (!any_out) { return true; }

    const size_t ns = subs.size();
    size_t start_idx = ns;
    for (size_t i = 0; i < ns; ++i) {
        size_t prev = (i == 0) ? (ns - 1) : (i - 1);
        if (subs[i].out && !subs[prev].out) { start_idx = i; break; }
    }
    if (start_idx == ns) return false;

    std::vector<std::vector<MpEdge>> chains;
    for (size_t i = 0; i < ns;) {
        size_t idx = (start_idx + i) % ns;
        if (subs[idx].out) {
            std::vector<MpEdge> ch;
            while (i < ns && subs[(start_idx + i) % ns].out) {
                ch.push_back(subs[(start_idx + i) % ns].ed);
                ++i;
            }
            chains.push_back(std::move(ch));
        } else {
            ++i;
        }
    }

    const size_t nc = chains.size();
    if (nc == 1) {
        MpLoop dst(p);
        dst.e = std::move(chains[0]);
        const Mp& ax = dst.e.back().x1; const Mp& ay = dst.e.back().y1;
        const Mp& ex = dst.e.front().x0; const Mp& ey = dst.e.front().y0;
        Mp dx = mp_sub(ex, ax, p), dy = mp_sub(ey, ay, p);
        Mp ch2 = mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p);
        if (mp_gt(ch2, mp_mul(tol_d2, eps_tol, p))) {
            dst.e.push_back(MpEdge{true, ax, ay, ex, ey, cx, cy});
        }
        dst.area = mp_loop_area(dst.e, D2, p);
        if (mp_gt(dst.area, zero)) out.push_back(std::move(dst));
        return true;
    }

    // Sort all 2*nc entry/exit events by exact atan2 in DECREASING (CW) order.
    struct MpEv { Mp ang; int is_exit; size_t cid; };
    std::vector<MpEv> evs;
    evs.reserve(2 * nc);
    for (size_t c = 0; c < nc; ++c) {
        const auto& ch = chains[c];
        evs.push_back(MpEv{mp_atan2(mp_sub(ch.back().y1, cy, p), mp_sub(ch.back().x1, cx, p), p), 0, c});
        evs.push_back(MpEv{mp_atan2(mp_sub(ch.front().y0, cy, p), mp_sub(ch.front().x0, cx, p), p), 1, c});
    }
    std::sort(evs.begin(), evs.end(), [](const MpEv& a, const MpEv& b) {
        int cmp = mpfr_cmp(a.ang.v, b.ang.v);
        if (cmp != 0) return cmp > 0; // decreasing angle = CW
        return a.is_exit < b.is_exit; // ENTRY(0) before EXIT(1) on exact pinch tie
    });

    std::vector<size_t> next_ch(nc, nc);
    const size_t ne = evs.size();
    for (size_t i = 0; i < ne; ++i) {
        if (evs[i].is_exit == 0) {
            const auto& nxt = evs[(i + 1) % ne];
            if (nxt.is_exit != 1) return false;
            next_ch[evs[i].cid] = nxt.cid;
        }
    }

    std::vector<bool> vis(nc, false);
    for (size_t c = 0; c < nc; ++c) {
        if (vis[c]) continue;
        MpLoop dst(p);
        size_t cur = c;
        while (!vis[cur]) {
            vis[cur] = true;
            for (const auto& ed : chains[cur]) dst.e.push_back(ed);
            size_t nxt = next_ch[cur];
            if (nxt >= nc) return false;
            const Mp& ax = dst.e.back().x1; const Mp& ay = dst.e.back().y1;
            const Mp& ex = chains[nxt].front().x0; const Mp& ey = chains[nxt].front().y0;
            Mp dx = mp_sub(ex, ax, p), dy = mp_sub(ey, ay, p);
            Mp ch2 = mp_add(mp_mul(dx, dx, p), mp_mul(dy, dy, p), p);
            if (mp_gt(ch2, mp_mul(tol_d2, eps_tol, p))) {
                dst.e.push_back(MpEdge{true, ax, ay, ex, ey, cx, cy});
            }
            cur = nxt;
        }
        dst.area = mp_loop_area(dst.e, D2, p);
        if (mp_gt(dst.area, zero)) out.push_back(std::move(dst));
    }
    return true;
}

struct MpMono {
    bool is_arc;
    Mp x0, x1, y_const, cx, cy;
    int sign; // +1 bottom arc, -1 top arc

    Mp eval_y(const Mp& x, const Mp& D2, mpfr_prec_t p) const {
        if (!is_arc) return y_const;
        Mp u = mp_sub(x, cx, p);
        Mp rad = mp_sub(D2, mp_mul(u, u, p), p);
        Mp w = (mp_sgn(rad) > 0) ? mp_sqrt(rad, p) : Mp(p, 0.0);
        return (sign > 0) ? mp_add(cy, w, p) : mp_sub(cy, w, p);
    }

    Mp eval_w(const Mp& x, const Mp& D2, mpfr_prec_t p) const {
        Mp u = mp_sub(x, cx, p);
        Mp rad = mp_sub(D2, mp_mul(u, u, p), p);
        return (mp_sgn(rad) > 0) ? mp_sqrt(rad, p) : Mp(p, 0.0);
    }
};

inline Mp mp_slab_cdf(
    const MpMono& bot, const MpMono& top,
    const Mp& a, const Mp& x,
    const Mp& ha, const Mp& bwa, const Mp& twa,
    const Mp& D2, mpfr_prec_t p
) {
    Mp dx = mp_sub(x, a, p);
    if (mp_sgn(dx) <= 0) return Mp(p, 0.0);
    Mp yb = bot.eval_y(x, D2, p);
    Mp yt = top.eval_y(x, D2, p);
    Mp hx = mp_sub(yt, yb, p);
    Mp half(p, 0.5);
    Mp area = mp_mul(mp_mul(half, mp_add(ha, hx, p), p), dx, p);
    if (top.is_arc) {
        Mp wx = top.eval_w(x, D2, p);
        Mp dw = mp_sub(wx, twa, p);
        Mp ch2 = mp_add(mp_mul(dx, dx, p), mp_mul(dw, dw, p), p);
        area = mp_sub(area, mp_seg_area(ch2, D2, p), p);
    }
    if (bot.is_arc) {
        Mp wx = bot.eval_w(x, D2, p);
        Mp dw = mp_sub(wx, bwa, p);
        Mp ch2 = mp_add(mp_mul(dx, dx, p), mp_mul(dw, dw, p), p);
        area = mp_sub(area, mp_seg_area(ch2, D2, p), p);
    }
    return area;
}

inline bool mp_sample_loop_slabs(
    const MpLoop& lp,
    const Mp& D, const Mp& D2,
    double u1_d, double u2_d,
    mpfr_prec_t p,
    Mp& out_x, Mp& out_y
) {
    Mp zero(p, 0.0), half(p, 0.5);
    std::vector<MpMono> bots, tops;
    std::vector<Mp> xs;

    for (const auto& ed : lp.e) {
        if (!ed.is_arc) {
            int cmp = mpfr_cmp(ed.x0.v, ed.x1.v);
            if (cmp == 0) continue;
            if (cmp < 0) {
                bots.push_back(MpMono{false, ed.x0, ed.x1, ed.y0, zero, zero, 0});
                xs.push_back(ed.x0); xs.push_back(ed.x1);
            } else {
                tops.push_back(MpMono{false, ed.x1, ed.x0, ed.y0, zero, zero, 0});
                xs.push_back(ed.x1); xs.push_back(ed.x0);
            }
        } else {
            Mp u0y = mp_sub(ed.y0, ed.cy, p);
            Mp u1y = mp_sub(ed.y1, ed.cy, p);
            if (mp_sgn(u0y) > 0 && mp_sgn(u1y) < 0) {
                Mp xr = mp_add(ed.cx, D, p);
                bots.push_back(MpMono{true, ed.x0, xr, zero, ed.cx, ed.cy, +1});
                tops.push_back(MpMono{true, ed.x1, xr, zero, ed.cx, ed.cy, -1});
                xs.push_back(ed.x0); xs.push_back(ed.x1); xs.push_back(xr);
            } else if (mp_sgn(u0y) < 0 && mp_sgn(u1y) > 0) {
                Mp xl = mp_sub(ed.cx, D, p);
                tops.push_back(MpMono{true, xl, ed.x0, zero, ed.cx, ed.cy, -1});
                bots.push_back(MpMono{true, xl, ed.x1, zero, ed.cx, ed.cy, +1});
                xs.push_back(xl); xs.push_back(ed.x0); xs.push_back(ed.x1);
            } else {
                int cmp = mpfr_cmp(ed.x0.v, ed.x1.v);
                if (cmp < 0) {
                    bots.push_back(MpMono{true, ed.x0, ed.x1, zero, ed.cx, ed.cy, +1});
                    xs.push_back(ed.x0); xs.push_back(ed.x1);
                } else if (cmp > 0) {
                    tops.push_back(MpMono{true, ed.x1, ed.x0, zero, ed.cx, ed.cy, -1});
                    xs.push_back(ed.x1); xs.push_back(ed.x0);
                }
            }
        }
    }
    if (xs.size() < 2 || bots.empty() || tops.empty()) return false;

    std::sort(xs.begin(), xs.end(), [](const Mp& a, const Mp& b) { return mp_lt(a, b); });
    std::vector<Mp> ux;
    Mp dedup_eps(p);
    mpfr_set_ui_2exp(dedup_eps.v, 1, -(p - 32), MPFR_RNDN);
    for (const auto& x : xs) {
        if (ux.empty() || mp_gt(mp_sub(x, ux.back(), p), dedup_eps)) ux.push_back(x);
    }
    if (ux.size() < 2) return false;

    struct MpSlab { Mp a, b, ha, bwa, twa, area; size_t bi, ti; };
    std::vector<MpSlab> slabs;
    Mp total_area(p, 0.0);

    for (size_t r = 0; r + 1 < ux.size(); ++r) {
        const Mp& a = ux[r]; const Mp& b = ux[r + 1];
        Mp xm = mp_mul(half, mp_add(a, b, p), p);
        std::vector<std::pair<Mp, size_t>> ab, at;
        for (size_t i = 0; i < bots.size(); ++i) {
            if (mp_lt(bots[i].x0, xm) && mp_lt(xm, bots[i].x1))
                ab.emplace_back(bots[i].eval_y(xm, D2, p), i);
        }
        for (size_t i = 0; i < tops.size(); ++i) {
            if (mp_lt(tops[i].x0, xm) && mp_lt(xm, tops[i].x1))
                at.emplace_back(tops[i].eval_y(xm, D2, p), i);
        }
        if (ab.size() != at.size()) return false;
        if (ab.empty()) continue;
        std::sort(ab.begin(), ab.end(), [](const auto& A, const auto& B) { return mp_lt(A.first, B.first); });
        std::sort(at.begin(), at.end(), [](const auto& A, const auto& B) { return mp_lt(A.first, B.first); });
        for (size_t k = 0; k < ab.size(); ++k) {
            const auto& eb = bots[ab[k].second];
            const auto& et = tops[at[k].second];
            Mp ha = mp_sub(et.eval_y(a, D2, p), eb.eval_y(a, D2, p), p);
            Mp bwa = eb.is_arc ? eb.eval_w(a, D2, p) : zero;
            Mp twa = et.is_arc ? et.eval_w(a, D2, p) : zero;
            Mp sa = mp_slab_cdf(eb, et, a, b, ha, bwa, twa, D2, p);
            if (mp_sgn(sa) <= 0) continue;
            total_area = mp_add(total_area, sa, p);
            slabs.push_back(MpSlab{a, b, ha, bwa, twa, sa, ab[k].second, at[k].second});
        }
    }
    if (slabs.empty() || mp_sgn(total_area) <= 0) return false;

    Mp target = mp_mul(Mp(p, u1_d), total_area, p);
    size_t chosen = slabs.size() - 1;
    for (size_t s = 0; s < slabs.size(); ++s) {
        if (mp_le(target, slabs[s].area) || s + 1 == slabs.size()) { chosen = s; break; }
        target = mp_sub(target, slabs[s].area, p);
    }
    const MpSlab& sl = slabs[chosen];
    if (mp_sgn(target) < 0) target = zero;
    if (mp_gt(target, sl.area)) target = sl.area;

    const auto& eb = bots[sl.bi];
    const auto& et = tops[sl.ti];
    Mp lo = sl.a, hi = sl.b;
    Mp x = mp_mul(half, mp_add(lo, hi, p), p);
    Mp x_tol = mp_mul(mp_sub(sl.b, sl.a, p), dedup_eps, p);
    Mp a_tol = mp_mul(sl.area, dedup_eps, p);

    for (int it = 0; it < 160; ++it) {
        Mp gx = mp_slab_cdf(eb, et, sl.a, x, sl.ha, sl.bwa, sl.twa, D2, p);
        Mp diff = mp_sub(gx, target, p);
        if (mp_sgn(diff) < 0) lo = x;
        else hi = x;
        if (mp_le(mp_abs(diff, p), a_tol) || mp_le(mp_sub(hi, lo, p), x_tol)) break;
        Mp hx_cur = mp_sub(et.eval_y(x, D2, p), eb.eval_y(x, D2, p), p);
        Mp nxt = mp_mul(half, mp_add(lo, hi, p), p);
        if (mp_sgn(hx_cur) > 0) {
            Mp cand = mp_sub(x, mp_div(diff, hx_cur, p), p);
            if (mp_gt(cand, lo) && mp_lt(cand, hi)) nxt = cand;
        }
        x = nxt;
    }

    Mp yb = eb.eval_y(x, D2, p);
    Mp yt = et.eval_y(x, D2, p);
    if (!mp_gt(yt, yb)) return false;
    out_x = x;
    out_y = mp_add(yb, mp_mul(Mp(p, u2_d), mp_sub(yt, yb, p), p), p);
    return true;
}

} // namespace mpfr_detail

struct MpfrCellResult {
    bool ok = false;
    bool empty = true;
    double area = 0.0;
    bool sampled = false;
    double sx = 0.0;
    double sy = 0.0;
};

// Exact MPFR clip of square [-hx, hx]^2 by local disks (with automatic 256 -> 512 bit escalation).
// If `want_sample` is true and area > 0, also samples (sx, sy) uniformly via exact curved slabs.
inline MpfrCellResult clip_and_maybe_sample_mpfr(
    double hx_d,
    const DiskLocal* disks, int n_disks,
    double D_d, double D2_d,
    bool want_sample,
    double u_loop, double u1, double u2
) {
    using namespace mpfr_detail;
    for (mpfr_prec_t prec : {mpfr_prec_t{256}, mpfr_prec_t{512}}) {
        Mp hx(prec, hx_d), neg_hx = mp_neg(hx, prec);
        Mp D(prec, D_d);
        // Compute exact D^2 = D * D in high precision matching double D_d (or exact D2_d)
        // Use exact D2_d so the threshold |x - c|^2 < D2 matches double predicate exactly.
        Mp D2(prec, D2_d);
        D = mp_sqrt(D2, prec);
        Mp zero(prec, 0.0);
        Mp eps_tol(prec);
        mpfr_set_ui_2exp(eps_tol.v, 1, -(prec - 48), MPFR_RNDN);

        std::vector<MpLoop> cur;
        {
            MpLoop sq(prec);
            sq.e.push_back(MpEdge{false, neg_hx, neg_hx, hx, neg_hx, zero, zero});
            sq.e.push_back(MpEdge{false, hx, neg_hx, hx, hx, zero, zero});
            sq.e.push_back(MpEdge{false, hx, hx, neg_hx, hx, zero, zero});
            sq.e.push_back(MpEdge{false, neg_hx, hx, neg_hx, neg_hx, zero, zero});
            sq.area = mp_mul(Mp(prec, 4.0), mp_mul(hx, hx, prec), prec);
            cur.push_back(std::move(sq));
        }

        bool failed = false;
        for (int d = 0; d < n_disks && !cur.empty(); ++d) {
            Mp cx(prec, disks[d].cx), cy(prec, disks[d].cy);
            std::vector<MpLoop> nxt;
            for (const auto& lp : cur) {
                if (!mp_clip_single_loop(lp, cx, cy, D, D2, eps_tol, prec, nxt)) {
                    failed = true;
                    break;
                }
            }
            if (failed) break;
            cur.swap(nxt);
        }
        if (failed) continue;

        Mp tot(prec, 0.0);
        for (const auto& lp : cur) {
            if (mp_sgn(lp.area) > 0) tot = mp_add(tot, lp.area, prec);
        }

        MpfrCellResult res;
        res.ok = true;
        if (cur.empty() || mp_sgn(tot) <= 0) {
            res.empty = true;
            res.area = 0.0;
            return res;
        }
        res.empty = false;
        res.area = mpfr_get_d(tot.v, MPFR_RNDN);
        // Preserve tiny positive subnormal/underflow non-zero indicator if MPFR area > 0
        if (res.area == 0.0 && mp_sgn(tot) > 0) {
            res.area = std::numeric_limits<double>::min();
        }
        if (!want_sample) return res;

        // Pick loop proportional to exact MPFR area
        Mp target = mp_mul(Mp(prec, u_loop), tot, prec);
        size_t chosen = cur.size() - 1;
        for (size_t i = 0; i < cur.size(); ++i) {
            if (mp_le(target, cur[i].area) || i + 1 == cur.size()) { chosen = i; break; }
            target = mp_sub(target, cur[i].area, prec);
        }
        Mp sx(prec, 0.0), sy(prec, 0.0);
        if (!mp_sample_loop_slabs(cur[chosen], D, D2, u1, u2, prec, sx, sy)) {
            continue; // escalate precision
        }
        res.sampled = true;
        res.sx = mpfr_get_d(sx.v, MPFR_RNDN);
        res.sy = mpfr_get_d(sy.v, MPFR_RNDN);
        return res;
    }
    return MpfrCellResult{};
}

} // namespace disk_rf
