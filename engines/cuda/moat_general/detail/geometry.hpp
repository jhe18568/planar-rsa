#pragma once

#include "frozen_shapes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// Independent FLINT Arb Geometry Predicates (ArcSpline + 36-Capsule C-ring)
// ============================================================================

struct Pose { double x, y, t_half; int chart; };

struct Box3D {
    double x0, x1, y0, y1, t0, t1;
    double xm, ym, hx, hy, tm;
    int chart;
};

Box3D make_box3d(uint32_t ix, uint32_t iy, uint32_t it, uint8_t lx, uint8_t ly, uint8_t lt,
                 double B_root, bool is_disk) {
    const double S = 2.0 * B_root;
    const double dx = std::ldexp(S, -int(lx));
    const double dy = std::ldexp(S, -int(ly));
    const double x0 = -B_root + double(ix) * dx, x1 = -B_root + double(ix + 1u) * dx;
    const double y0 = -B_root + double(iy) * dy, y1 = -B_root + double(iy + 1u) * dy;
    if (is_disk) {
        return {x0, x1, y0, y1, 0.0, 0.0, 0.5*(x0+x1), 0.5*(y0+y1), 0.5*dx, 0.5*dy, 0.0, +1};
    }
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const int chart = ((it >> lt) == 0u) ? +1 : -1;
    const uint32_t lit = it & mask;
    const double dt = std::ldexp(1.0, 1 - int(lt));
    const double t0 = -1.0 + double(lit) * dt, t1 = -1.0 + double(lit + 1u) * dt;
    return {x0, x1, y0, y1, t0, t1, 0.5*(x0+x1), 0.5*(y0+y1), 0.5*dx, 0.5*dy, 0.5*(t0+t1), chart};
}

B half_angle_chord_b(double t0, double t1) {
    if (t0 == t1) return B(0);
    const double tm = 0.5 * (t0 + t1);
    const double rad = 0.5 * (t1 - t0);
    const double tmin = (t0 <= 0.0 && t1 >= 0.0) ? 0.0 : std::min(std::abs(t0), std::abs(t1));
    const B den = sqrt_b((B(1) + B(tmin)*B(tmin)) * (B(1) + B(tm)*B(tm)));
    return min_b(B(2), (B(2) * B(rad)) / den);
}

// Certified Arb M(p) + R_* <= R_out (pose or voxel with sweep e_box)
bool arb_exterior_safe(
    const VerifiedShape& sh,
    const B& x, const B& y,
    const V2<B>& cs,
    const B& sweep,
    double R_out
) {
    const B rmax(sh.r_max_arb);
    const B rout(R_out);
    const B rad_x = hypot_b(x, y);
    if (rad_x + sweep + B(2)*rmax <= rout) return true;
    if (sh.is_disk) return false;

    B M_hi(0);
    if (!sh.arcs.empty()) {
        for (size_t i = 0; i < sh.arcs.size(); ++i) {
            const auto& ar = sh.arcs[i];
            const bool last = (i + 1 == sh.arcs.size());
            const V2<B> C = V2<B>{x, y} + rot(V2<B>{B(ar.x), B(ar.y)}, cs);
            const V2<B> u0 = rot(unit_b(B(ar.lo)), cs);
            const V2<B> u1 = rot(last ? V2<B>{B(1), B(0)} : unit_b(B(ar.hi)), cs);
            const B R(ar.r);
            M_hi = max_b(M_hi, norm_b(C + V2<B>{R*u0.x, R*u0.y}));
            M_hi = max_b(M_hi, norm_b(C + V2<B>{R*u1.x, R*u1.y}));
            if (!outside_cone_b(u0, u1, C)) {
                M_hi = max_b(M_hi, norm_b(C) + R);
            }
        }
    } else {
        for (const auto& c : sh.capsules) {
            const B r(c.r);
            for (const auto& pt : {c.a, c.b}) {
                const V2<B> q = V2<B>{x, y} + rot(V2<B>{B(pt.x), B(pt.y)}, cs);
                M_hi = max_b(M_hi, norm_b(q) + r);
            }
        }
    }
    return (M_hi + sweep + rmax) <= rout;
}

bool arb_box_out_of_window(const Box3D& box, double R_W) {
    const double dx = (box.x0 <= 0.0 && box.x1 >= 0.0) ? 0.0 : std::min(std::abs(box.x0), std::abs(box.x1));
    const double dy = (box.y0 <= 0.0 && box.y1 >= 0.0) ? 0.0 : std::min(std::abs(box.y0), std::abs(box.y1));
    return (B(dx)*B(dx) + B(dy)*B(dy)) > B(R_W)*B(R_W);
}

// --- ArcSpline Arb support, separation, and penetration ---

struct LocalArcB {
    V2<B> c, u0, u1;
    B R, raw_R, lo, hi;
    bool last;
};

struct ArcTableB {
    B pi, turn;
    std::vector<LocalArcB> pieces;
    explicit ArcTableB(const VerifiedShape& sh) : pi(pi_b()), turn(B(2) * pi_b()) {
        for (size_t i = 0; i < sh.arcs.size(); ++i) {
            const auto& ar = sh.arcs[i];
            const bool last = (i + 1 == sh.arcs.size());
            B R(ar.r), raw = R;
            if (last) {
                const B gap = turn - B(ar.hi);
                raw = R - R * gap * gap * B(0.5);
            }
            pieces.push_back({
                {B(ar.x), B(ar.y)}, unit_b(B(ar.lo)),
                last ? V2<B>{B(1), B(0)} : unit_b(B(ar.hi)),
                R, raw, B(ar.lo), last ? turn : B(ar.hi), last
            });
        }
    }
};

struct OrientedArcB {
    struct P { V2<B> c, u0, u1; };
    struct S { size_t idx; B lo, hi; };
    std::vector<P> pieces;
    std::vector<S> sectors;
    OrientedArcB(const ArcTableB& tab, double t_half, int chart, double delta_half, bool negate) {
        B ang; arb_atan(ang.v, B(t_half).v, g_prec);
        ang = ang + ang;
        if (chart < 0) ang = ang + tab.pi;
        if (delta_half != 0.0) {
            B dang; arb_atan(dang.v, B(delta_half).v, g_prec);
            ang = ang + dang + dang;
        }
        if (negate) ang = ang + tab.pi;
        V2<B> cs = arm_rot(B(t_half), chart, B(delta_half));
        if (negate) cs = -cs;
        pieces.reserve(tab.pieces.size());
        for (const auto& a : tab.pieces) {
            pieces.push_back({rot(a.c, cs), rot(a.u0, cs), rot(a.u1, cs)});
        }
        for (int k = -3; k <= 2; ++k) {
            const B off = ang + B(double(k)) * tab.turn;
            for (size_t i = 0; i < tab.pieces.size(); ++i) {
                B lo = off + tab.pieces[i].lo, hi = off + tab.pieces[i].hi;
                if (arb_is_negative(hi.v) || lo > tab.turn) continue;
                sectors.push_back({i, std::move(lo), std::move(hi)});
            }
        }
    }
};

B arc_support_upper_b(const ArcTableB& tab, const OrientedArcB& body, const V2<B>& u) {
    B res;
    for (size_t i = 0; i < body.pieces.size(); ++i) {
        const auto& p = body.pieces[i];
        B h = tab.pieces[i].R;
        if (outside_cone_b(p.u0, p.u1, u)) h = h * max_b(dot(p.u0, u), dot(p.u1, u));
        h = h + dot(p.c, u);
        res = (i == 0) ? h : max_b(res, h);
    }
    return res;
}

bool arc_positive_b(const ArcTableB& tab, const OrientedArcB& a, const OrientedArcB& b,
                    const V2<B>& d, const B& delta) {
    size_t first = 0;
    for (const auto& sa : a.sectors) {
        while (first < b.sectors.size() && b.sectors[first].hi < sa.lo) ++first;
        for (size_t j = first; j < b.sectors.size() && !(b.sectors[j].lo > sa.hi); ++j) {
            const auto& sb = b.sectors[j];
            const auto& x = a.pieces[sa.idx];
            const auto& y = b.pieces[sb.idx];
            const V2<B> w = x.c + y.c - d;
            const B off = tab.pieces[sa.idx].raw_R + tab.pieces[sb.idx].raw_R - delta;
            if (arb_is_positive(off.v) && off * off > norm2(w)) continue;
            const V2<B> mw = -w;
            if (!outside_cone_b(x.u0, x.u1, mw) && !outside_cone_b(y.u0, y.u1, mw)) return false;
            auto pass = [&](const V2<B>& u) { return arb_is_positive((dot(w, u) + off).v); };
            if (!(sa.lo < sb.lo) && !pass(x.u0)) return false;
            if (!(sb.lo < sa.lo) && !pass(y.u0)) return false;
            if (!(sa.hi > sb.hi) && !pass(x.u1)) return false;
            if (!(sb.hi > sa.hi) && !pass(y.u1)) return false;
        }
    }
    return true;
}

// Certify separation PD(K1, K2) <= -margin (margin >= 0) for ArcSpline in Arb!
bool arc_separated_b(const VerifiedShape& sh, const ArcTableB& tab,
                     const Pose& p1, const Pose& p2, double delta_half, const B& margin) {
    const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
    const B rmax_cut = B(2) * B(sh.r_max_arb) + margin;
    if (norm2(d) >= rmax_cut * rmax_cut) return true;
    if (sh.is_disk) return false;

    const OrientedArcB a(tab, p1.t_half, p1.chart, delta_half, false);
    const OrientedArcB b(tab, p2.t_half, p2.chart, delta_half, true);

    auto test_dir = [&](const V2<B>& u) {
        return arc_support_upper_b(tab, a, u) + arc_support_upper_b(tab, b, u) + margin <= dot(d, u);
    };

    // Build trial directions from d, arc endpoints, and feature differences (all re-verified in Arb!)
    const V2<double> dv{arb_mid_d(d.x), arb_mid_d(d.y)};
    auto try_vec = [&](double vx, double vy) -> bool {
        const double l = std::hypot(vx, vy);
        if (!(l > 1e-18)) return false;
        const B ang(std::atan2(vy, vx));
        return test_dir(unit_b(ang));
    };
    if (try_vec(dv.x, dv.y)) return true;

    struct Trial { double gap; double ang; };
    std::vector<Trial> trials;
    auto eval_approx = [&](double vx, double vy) {
        const double l = std::hypot(vx, vy);
        if (!(l > 1e-18)) return;
        const double ang = std::atan2(vy, vx);
        const double ux = std::cos(ang), uy = std::sin(ang);
        auto supp_d = [&](const OrientedArcB& o) {
            double best = -1e300;
            for (size_t i = 0; i < o.pieces.size(); ++i) {
                const double u0x = arb_mid_d(o.pieces[i].u0.x), u0y = arb_mid_d(o.pieces[i].u0.y);
                const double u1x = arb_mid_d(o.pieces[i].u1.x), u1y = arb_mid_d(o.pieces[i].u1.y);
                const double cx = arb_mid_d(o.pieces[i].c.x), cy = arb_mid_d(o.pieces[i].c.y);
                const double r = sh.arcs[i].r;
                const bool in = (u0x*uy >= u0y*ux) && (ux*u1y >= uy*u1x);
                const double rad = in ? 1.0 : std::max(u0x*ux + u0y*uy, u1x*ux + u1y*uy);
                best = std::max(best, cx*ux + cy*uy + r*rad);
            }
            return best;
        };
        trials.push_back({supp_d(a) + supp_d(b) - (dv.x*ux + dv.y*uy), ang});
    };
    for (size_t i = 0; i < a.pieces.size(); ++i) {
        eval_approx(arb_mid_d(a.pieces[i].u0.x), arb_mid_d(a.pieces[i].u0.y));
        eval_approx(arb_mid_d(a.pieces[i].u1.x), arb_mid_d(a.pieces[i].u1.y));
        for (size_t j = 0; j < b.pieces.size(); ++j) {
            eval_approx(dv.x - arb_mid_d(a.pieces[i].c.x) - arb_mid_d(b.pieces[j].c.x),
                        dv.y - arb_mid_d(a.pieces[i].c.y) - arb_mid_d(b.pieces[j].c.y));
        }
    }
    for (size_t j = 0; j < b.pieces.size(); ++j) {
        eval_approx(arb_mid_d(b.pieces[j].u0.x), arb_mid_d(b.pieces[j].u0.y));
        eval_approx(arb_mid_d(b.pieces[j].u1.x), arb_mid_d(b.pieces[j].u1.y));
    }
    std::sort(trials.begin(), trials.end(), [](const Trial& x, const Trial& y) { return x.gap < y.gap; });
    for (size_t k = 0; k < std::min<size_t>(trials.size(), 64); ++k) {
        if (test_dir(unit_b(B(trials[k].ang)))) return true;
    }
    // Exact feature normal fallback (handles grazing separation!)
    for (const auto& t : trials) {
        if (test_dir(unit_b(B(t.ang)))) return true;
    }
    return false;
}

// --- Capsule-Capsule Arb + exact Q classification ---

enum class CapVerdict { Separated, Overlap, Undecided };

template <class T>
T cap_clearance(const V2<T>& w, const V2<T>& e, const T& d, const T& sa, const T& r2) {
    const T proj = dot(w, e);
    T over;
    if constexpr (std::is_same_v<T, B>) {
        over = max_b(B(0), max_b(-proj, proj - d));
    } else {
        over = std::max(Q(0), std::max(-proj, proj - d));
    }
    return sa * sa + over * over - r2 * d;
}

template <class T>
CapVerdict classify_capsule_pair(const V2<T>& a0, const V2<T>& a1,
                                 const V2<T>& b0, const V2<T>& b1, const T& r2) {
    const auto ea = a1 - a0, eb = b1 - b0;
    const auto w0 = b0 - a0, w1 = b1 - a0, v0 = -w0, v1 = a1 - b0;
    const T sa0 = cross(ea, w0), sa1 = cross(ea, w1), sb0 = cross(eb, v0), sb1 = cross(eb, v1);
    const T sides_a = sa0 * sa1, sides_b = sb0 * sb1, zero(0);
    if (sides_a < zero && sides_b < zero) return CapVerdict::Overlap;
    const T aa = norm2(ea), bb = norm2(eb);
    const std::array<T, 4> ms{
        cap_clearance(w0, ea, aa, sa0, r2), cap_clearance(w1, ea, aa, sa1, r2),
        cap_clearance(v0, eb, bb, sb0, r2), cap_clearance(v1, eb, bb, sb1, r2)
    };
    bool sep = (sides_a >= zero || sides_b >= zero);
    for (const auto& m : ms) {
        if (m < zero) return CapVerdict::Overlap;
        sep = sep && (m >= zero);
    }
    return sep ? CapVerdict::Separated : CapVerdict::Undecided;
}

// Certify point-pair OVERLAP with adaptive precision 64 -> 128 -> 256 -> 512 (and exact Q fallback)!
bool certify_pair_overlap(const VerifiedShape& sh, const Pose& p1, const Pose& p2, double delta_half) {
    if (!sh.capsules.empty()) {
        // Fast pure-double hint to pick candidate overlapping capsule pairs FIRST (zero trust: every hit verified in Arb!)
        auto fp_rot = [&](double t, int ch) {
            const double den = 1.0 + t * t;
            double c = ch * (1.0 - t * t) / den, s = ch * (2.0 * t) / den;
            if (delta_half != 0.0) {
                const double dd = 1.0 + delta_half * delta_half;
                const double cd = (1.0 - delta_half * delta_half) / dd, sd = (2.0 * delta_half) / dd;
                const double nc = c * cd - s * sd, ns = s * cd + c * sd;
                c = nc; s = ns;
            }
            return std::pair<double, double>{c, s};
        };
        const auto [c1, s1] = fp_rot(p1.t_half, p1.chart);
        const auto [c2, s2] = fp_rot(p2.t_half, p2.chart);
        const double dx = p2.x - p1.x, dy = p2.y - p1.y;
        const size_t nc = sh.capsules.size();
        struct Cand { size_t i, j; double score; };
        std::vector<Cand> cands;
        cands.reserve(64);
        double amx[64], amy[64], ar[64], bmx[64], bmy[64], br[64];
        for (size_t i = 0; i < nc; ++i) {
            const auto& ca = sh.capsules[i];
            const double mx = 0.5 * (ca.a.x + ca.b.x), my = 0.5 * (ca.a.y + ca.b.y);
            const double hl = 0.5 * std::hypot(ca.b.x - ca.a.x, ca.b.y - ca.a.y);
            amx[i] = c1 * mx - s1 * my; amy[i] = s1 * mx + c1 * my; ar[i] = ca.r + hl + 1e-4;
            bmx[i] = c2 * mx - s2 * my + dx; bmy[i] = s2 * mx + c2 * my + dy; br[i] = ca.r + hl + 1e-4;
        }
        for (size_t i = 0; i < nc; ++i) {
            for (size_t j = 0; j < nc; ++j) {
                const double rsum = ar[i] + br[j];
                const double vx = bmx[j] - amx[i], vy = bmy[j] - amy[i];
                const double d2 = vx * vx + vy * vy;
                if (d2 <= rsum * rsum) cands.push_back({i, j, d2 - rsum * rsum});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& u, const Cand& v) { return u.score < v.score; });

        for (slong bits : {64, 128, 256, 512}) {
            g_prec = bits;
            const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
            const V2<B> cs1 = arm_rot(B(p1.t_half), p1.chart, B(delta_half));
            const V2<B> cs2 = arm_rot(B(p2.t_half), p2.chart, B(delta_half));
            // Test sorted candidate pairs first (hits on #1 almost always!)
            for (const auto& cd : cands) {
                const auto& ca = sh.capsules[cd.i];
                const auto& cb = sh.capsules[cd.j];
                const V2<B> a0 = rot(V2<B>{B(ca.a.x), B(ca.a.y)}, cs1);
                const V2<B> a1 = rot(V2<B>{B(ca.b.x), B(ca.b.y)}, cs1);
                const V2<B> b0 = rot(V2<B>{B(cb.a.x), B(cb.a.y)}, cs2) + d;
                const V2<B> b1 = rot(V2<B>{B(cb.b.x), B(cb.b.y)}, cs2) + d;
                const B r = B(ca.r) + B(cb.r);
                auto v = classify_capsule_pair(a0, a1, b0, b1, r * r);
                if (v == CapVerdict::Overlap) return true;
                if (v == CapVerdict::Undecided && bits == 512) {
                    const V2<Q> qd{Q(p2.x) - Q(p1.x), Q(p2.y) - Q(p1.y)};
                    const V2<Q> qcs1 = arm_rot(Q(p1.t_half), p1.chart, Q(delta_half));
                    const V2<Q> qcs2 = arm_rot(Q(p2.t_half), p2.chart, Q(delta_half));
                    const V2<Q> qa0 = rot(V2<Q>{Q(ca.a.x), Q(ca.a.y)}, qcs1);
                    const V2<Q> qa1 = rot(V2<Q>{Q(ca.b.x), Q(ca.b.y)}, qcs1);
                    const V2<Q> qb0 = rot(V2<Q>{Q(cb.a.x), Q(cb.a.y)}, qcs2) + qd;
                    const V2<Q> qb1 = rot(V2<Q>{Q(cb.b.x), Q(cb.b.y)}, qcs2) + qd;
                    const Q qr = Q(ca.r) + Q(cb.r);
                    if (classify_capsule_pair(qa0, qa1, qb0, qb1, qr * qr) == CapVerdict::Overlap) return true;
                }
            }
        }
        return false;
    }

    for (slong bits : {64, 128, 256, 512}) {
        g_prec = bits;
        const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
        if (sh.is_disk) {
            const B diam = B(2) * B(sh.r_max_arb);
            if (norm2(d) < diam * diam) return true;
        } else {
            const ArcTableB tab(sh);
            const OrientedArcB a(tab, p1.t_half, p1.chart, delta_half, false);
            const OrientedArcB b(tab, p2.t_half, p2.chart, delta_half, true);
            if (arc_positive_b(tab, a, b, d, B(0))) return true;
        }
    }
    return false;
}

bool certify_voxels_disjoint(
    const VerifiedShape& sh,
    const Pose& p1, const B& h1_in, const B& ch1_in,
    const Pose& p2, const B& h2_in, const B& ch2_in,
    double delta_half
) {
    for (slong bits : {64, 128, 256, 512}) {
        g_prec = bits;
        const B h1(h1_in), ch1(ch1_in), h2(h2_in), ch2(ch2_in);
        const V2<B> d{B(p2.x) - B(p1.x), B(p2.y) - B(p1.y)};
        const B margin = h1 + B(sh.r_max_arb)*ch1 + h2 + B(sh.r_max_arb)*ch2;
        const B rsep = B(2)*B(sh.r_max_arb) + margin;
        if (norm2(d) >= rsep * rsep) return true;

        if (sh.is_disk) return false;
        if (!sh.arcs.empty()) {
            const ArcTableB tab(sh);
            if (arc_separated_b(sh, tab, p1, p2, delta_half, margin)) return true;
        } else {
            const V2<B> cs1 = arm_rot(B(p1.t_half), p1.chart, B(delta_half));
            const V2<B> cs2 = arm_rot(B(p2.t_half), p2.chart, B(delta_half));
            const size_t nc = sh.capsules.size();
            // Precompute all rotated capsule endpoints, midpoints & certified Arb bounding-sphere radii ONCE!
            struct RotCap { V2<B> p0, p1, mid; B r_eff, bnd_rad; };
            std::vector<RotCap> ra, rb;
            ra.reserve(nc); rb.reserve(nc);
            const B half(0.5);
            const bool zero_box = arb_is_zero(h1.v) && arb_is_zero(h2.v) &&
                                  arb_is_zero(ch1.v) && arb_is_zero(ch2.v);
            for (size_t i = 0; i < nc; ++i) {
                const auto& ca = sh.capsules[i];
                const V2<B> la0{B(ca.a.x), B(ca.a.y)}, la1{B(ca.b.x), B(ca.b.y)};
                const B rca = zero_box ? B(0) : max_b(norm_b(la0), norm_b(la1));
                const B hl  = half * norm_b(la1 - la0);
                const V2<B> a0 = rot(la0, cs1), a1 = rot(la1, cs1);
                const B re_a = B(ca.r) + h1 + rca * ch1;
                ra.push_back({a0, a1, {half*(a0.x+a1.x), half*(a0.y+a1.y)}, re_a, re_a + hl});

                const V2<B> b0 = rot(la0, cs2) + d, b1 = rot(la1, cs2) + d;
                const B re_b = B(ca.r) + h2 + rca * ch2;
                rb.push_back({b0, b1, {half*(b0.x+b1.x), half*(b0.y+b1.y)}, re_b, re_b + hl});
            }
            bool all_sep = true;
            for (size_t i = 0; i < nc && all_sep; ++i) {
                for (size_t j = 0; j < nc && all_sep; ++j) {
                    // Certified Arb bounding-disk broad-phase (eliminates ~95% of 1296 pairs instantly!)
                    const B bsum = ra[i].bnd_rad + rb[j].bnd_rad;
                    const B mdx = rb[j].mid.x - ra[i].mid.x;
                    if (abs_b(mdx) >= bsum) continue;
                    const B mdy = rb[j].mid.y - ra[i].mid.y;
                    if (abs_b(mdy) >= bsum) continue;
                    if (mdx * mdx + mdy * mdy >= bsum * bsum) continue;

                    const B r = ra[i].r_eff + rb[j].r_eff;
                    auto v = classify_capsule_pair(ra[i].p0, ra[i].p1, rb[j].p0, rb[j].p1, r * r);
                    if (v == CapVerdict::Undecided && bits == 512 && zero_box) {
                        const auto& ca = sh.capsules[i];
                        const auto& cb = sh.capsules[j];
                        const V2<Q> qd{Q(p2.x) - Q(p1.x), Q(p2.y) - Q(p1.y)};
                        const V2<Q> qcs1 = arm_rot(Q(p1.t_half), p1.chart, Q(delta_half));
                        const V2<Q> qcs2 = arm_rot(Q(p2.t_half), p2.chart, Q(delta_half));
                        const V2<Q> qa0 = rot(V2<Q>{Q(ca.a.x), Q(ca.a.y)}, qcs1);
                        const V2<Q> qa1 = rot(V2<Q>{Q(ca.b.x), Q(ca.b.y)}, qcs1);
                        const V2<Q> qb0 = rot(V2<Q>{Q(cb.a.x), Q(cb.a.y)}, qcs2) + qd;
                        const V2<Q> qb1 = rot(V2<Q>{Q(cb.b.x), Q(cb.b.y)}, qcs2) + qd;
                        const Q qr = Q(ca.r) + Q(cb.r);
                        v = classify_capsule_pair(qa0, qa1, qb0, qb1, qr * qr);
                    }
                    if (v != CapVerdict::Separated) all_sep = false;
                }
            }
            if (all_sep) return true;
        }
    }
    return false;
}

// Certify that a single blocker strictly eliminates an entire 3D dyadic box
// (SingleOwner = 1 or FourCornerConvex = 2; fixes exact (pa, pb) for C-ring!)
bool certify_leaf_elim(
    const VerifiedShape& sh,
    const Box3D& box,
    const Pose& blocker,
    double delta_half,
    uint8_t leaf_kind,
    uint16_t pa,
    uint16_t pb
) {
    require(leaf_kind == 1 || leaf_kind == 2, "invalid blocker leaf_kind");
    for (slong bits : {128, 256, 512}) {
        g_prec = bits;
        const B h_xy = sqrt_b(B(box.hx)*B(box.hx) + B(box.hy)*B(box.hy));
        const B chord = sh.is_disk ? B(0) : half_angle_chord_b(box.t0, box.t1);

        if (sh.is_disk) {
            const B diam = B(2) * B(sh.r_max_arb);
            if (leaf_kind == 1) {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B eff = diam - h_xy;
                if (arb_is_positive(eff.v) && norm2(d) < eff * eff) return true;
            }
            // Also 4 corners of spatial rectangle cover by convexity of disk!
            bool ok4 = true;
            for (double cx : {box.x0, box.x1}) {
                for (double cy : {box.y0, box.y1}) {
                    const V2<B> d{B(blocker.x) - B(cx), B(blocker.y) - B(cy)};
                    if (!(norm2(d) < diam * diam)) ok4 = false;
                }
            }
            if (ok4) return true;
            continue;
        }

        if (!sh.arcs.empty()) {
            const ArcTableB tab(sh);
            const OrientedArcB b(tab, blocker.t_half, blocker.chart, delta_half, true);
            const B diam_in = B(2) * B(sh.r_in_arb);
            // Inscribed disk quick kill
            {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B eff = diam_in - h_xy;
                if (arb_is_positive(eff.v) && norm2(d) < eff * eff) return true;
            }
            const OrientedArcB a(tab, box.tm, box.chart, delta_half, false);
            if (leaf_kind == 1) {
                const V2<B> d{B(blocker.x) - B(box.xm), B(blocker.y) - B(box.ym)};
                const B delta = h_xy + B(sh.r_max_arb) * chord;
                if (arc_positive_b(tab, a, b, d, delta)) return true;
            }
            // Four-corner convexity for fixed angle interval [t0, t1]
            const B delta_ang = B(sh.r_max_arb) * chord;
            bool ok4 = true;
            for (double cx : {box.x0, box.x1}) {
                for (double cy : {box.y0, box.y1}) {
                    const V2<B> d{B(blocker.x) - B(cx), B(blocker.y) - B(cy)};
                    if (!arc_positive_b(tab, a, b, d, delta_ang)) { ok4 = false; break; }
                }
                if (!ok4) break;
            }
            if (ok4) return true;
            continue;
        }

        // Mode B: 36-capsule C-ring -> MUST fix the EXACT SAME capsule pair (pa, pb)!
        require(pa < sh.capsules.size() && pb < sh.capsules.size(), "C-ring leaf missing valid fixed (pa,pb)");
        const Capsule& ca = sh.capsules[pa];
        const Capsule& cb = sh.capsules[pb];
        const B rsum = B(ca.r) + B(cb.r);
        const V2<B> cs2 = arm_rot(B(blocker.t_half), blocker.chart, B(delta_half));
        const V2<B> b0_w = rot(V2<B>{B(cb.a.x), B(cb.a.y)}, cs2) + V2<B>{B(blocker.x), B(blocker.y)};
        const V2<B> b1_w = rot(V2<B>{B(cb.b.x), B(cb.b.y)}, cs2) + V2<B>{B(blocker.x), B(blocker.y)};
        const V2<B> a0_loc{B(ca.a.x), B(ca.a.y)}, a1_loc{B(ca.b.x), B(ca.b.y)};
        const B rcore_a = max_b(sqrt_b(norm2(a0_loc)), sqrt_b(norm2(a1_loc)));
        const V2<B> cs1 = arm_rot(B(box.tm), box.chart, B(delta_half));

        auto test_corner_cap = [&](double cx, double cy, const B& delta_c) -> bool {
            const V2<B> a0 = rot(a0_loc, cs1) + V2<B>{B(cx), B(cy)};
            const V2<B> a1 = rot(a1_loc, cs1) + V2<B>{B(cx), B(cy)};
            const B eff = rsum - delta_c;
            if (arb_is_positive(eff.v)) {
                if (classify_capsule_pair(a0, a1, b0_w, b1_w, eff * eff) == CapVerdict::Overlap) return true;
            }
            // Core crossing case (eff <= 0): check exact parallelogram core depth > -eff
            if (!arb_is_positive(eff.v)) {
                const B need = -eff;
                const V2<B> ea = a1 - a0, eb = b1_w - b0_w, dd = b0_w - a0;
                const B la = sqrt_b(norm2(ea)), lb = sqrt_b(norm2(eb));
                auto margin = [&](const V2<B>& e, const V2<B>& v, const V2<B>& f, const B& l) {
                    const B h = cross(e, v), k = cross(e, f);
                    const B mn = min_b(h, h + k), mx = max_b(h, h + k);
                    return min_b(-mn, mx) / l;
                };
                if (min_b(margin(ea, dd, eb, la), margin(eb, -dd, ea, lb)) > need) return true;
            }
            return false;
        };

        if (leaf_kind == 1) {
            const B delta_all = h_xy + rcore_a * chord;
            if (test_corner_cap(box.xm, box.ym, delta_all)) return true;
        }
        // Four-corner convexity with the EXACT SAME capsule pair (pa, pb) at all 4 spatial corners!
        const B delta_ang = rcore_a * chord;
        if (test_corner_cap(box.x0, box.y0, delta_ang) &&
            test_corner_cap(box.x1, box.y0, delta_ang) &&
            test_corner_cap(box.x0, box.y1, delta_ang) &&
            test_corner_cap(box.x1, box.y1, delta_ang)) {
            return true;
        }
    }
    return false;
}

} // namespace
