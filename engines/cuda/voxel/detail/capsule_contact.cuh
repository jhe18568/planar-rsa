#pragma once

// Floating-point and interval tests for disk and capsule pairs.

#include "shape.cuh"

namespace rsa_voxel {

VX_HD VX_INLINE double dist2_point_seg_fp64(Vec2 p, Vec2 a, Vec2 b) noexcept {
    const Vec2 e = v2_sub(b, a);
    const Vec2 w = v2_sub(p, a);
    const double ee = v2_norm2(e);
    if (ee == 0.0) return v2_norm2(w);
    const double t = v2_dot(w, e) / ee;
    if (t <= 0.0) return v2_norm2(w);
    if (t >= 1.0) return v2_norm2(v2_sub(p, b));
    const Vec2 d = v2_sub(w, v2_scale(t, e));
    return v2_norm2(d);
}

VX_HD VX_INLINE double cap_core_depth_fp64(Vec2 a, Vec2 ea, Vec2 b, Vec2 eb) noexcept {
    const double la = vx_sqrt(v2_norm2(ea));
    const double lb = vx_sqrt(v2_norm2(eb));
    if (la <= 0.0 || lb <= 0.0) return -1e300;
    const Vec2 d = v2_sub(b, a);
    auto margin = [](Vec2 e, Vec2 v, Vec2 f, double inv_len) noexcept -> double {
        const double h = v2_cross(e, v);
        const double k = v2_cross(e, f);
        const double mn = (h < h + k) ? h : (h + k);
        const double mx = (h > h + k) ? h : (h + k);
        const double m = (-mn < mx) ? -mn : mx;
        return m * inv_len;
    };
    const double ma = margin(ea, d, eb, 1.0 / la);
    const double mb = margin(eb, {-d.x, -d.y}, ea, 1.0 / lb);
    return (ma < mb) ? ma : mb;
}

// Fast guarded FP64 Tri-State Disk-Disk PD > delta
VX_HD VX_INLINE TriBool disk_disk_pd_gt_tri(
    Vec2 a, double ra, Vec2 b, double rb, Vec2 shift, double delta, double sq_guard
) noexcept {
    const double r = (ra + rb) - delta;
    if (r < -1e-15) return TriBool::CertainFalse;
    if (r <= 0.0) return TriBool::Ambiguous;
    const double dx = (b.x + shift.x) - a.x;
    const double dy = (b.y + shift.y) - a.y;
    const double gap = r * r - (dx * dx + dy * dy);
    if (gap > sq_guard) return TriBool::CertainTrue;
    if (gap < -sq_guard) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified Iv Disk-Disk PD > delta
VX_HD VX_INLINE TriBool disk_disk_pd_gt_iv(
    IvVec2 a, Iv ra, IvVec2 b, Iv rb, IvVec2 shift, Iv delta
) noexcept {
    const Iv r_eff = rsa_iv::sub(rsa_iv::add(ra, rb), delta);
    if (r_eff.hi <= 0.0) return TriBool::CertainFalse;
    const Iv dx = rsa_iv::sub(rsa_iv::add(b.x, shift.x), a.x);
    const Iv dy = rsa_iv::sub(rsa_iv::add(b.y, shift.y), a.y);
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    if (r_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(r_eff.lo)).lo) return TriBool::CertainTrue;
    if (d2.lo >= rsa_iv::sqr(Iv(r_eff.hi)).hi) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified Iv point on segment [p0, p1] at scalar parameter u clamped to [0, 1]
VX_HD VX_INLINE IvVec2 iv_seg_point(IvVec2 p0, IvVec2 p1, double u) noexcept {
    if (u <= 0.0) return p0;
    if (u >= 1.0) return p1;
    const Iv iu(u);
    const Iv omu = rsa_iv::sub(Iv(1.0), iu);
    return IvVec2{
        rsa_iv::add(rsa_iv::mul(omu, p0.x), rsa_iv::mul(iu, p1.x)),
        rsa_iv::add(rsa_iv::mul(omu, p0.y), rsa_iv::mul(iu, p1.y))
    };
}

// Certified Iv Disk-Capsule / Capsule-Capsule PD > delta!
// Primal witness: clamped convex-combination points (p in A, q in B) with ||p-q||^2 < thr_lo^2.
// Dual witness: separating direction w with min(w.A) - max(w.B) >= thr_hi * ||w||.
// Core-intersection case (thr.lo <= 0): exact parallelogram 4-facet depth in Iv!
VX_HD VX_NOINLINE TriBool capsule_capsule_pd_gt_iv(
    IvVec2 a0, IvVec2 a1, bool a_disk, Iv ra,
    IvVec2 b0, IvVec2 b1, bool b_disk, Iv rb,
    IvVec2 shift, Iv delta
) noexcept {
    if (a_disk && b_disk) {
        return disk_disk_pd_gt_iv(a0, ra, b0, rb, shift, delta);
    }

    const IvVec2 bs0{rsa_iv::add(b0.x, shift.x), rsa_iv::add(b0.y, shift.y)};
    const IvVec2 bs1 = b_disk ? bs0 : IvVec2{rsa_iv::add(b1.x, shift.x), rsa_iv::add(b1.y, shift.y)};
    const Iv thr = rsa_iv::sub(rsa_iv::add(ra, rb), delta);

    if (thr.hi <= 0.0) {
        if (a_disk || b_disk) return TriBool::CertainFalse;
        // Two segments must strictly cross with core_PD > need = -thr >= 0
        const Iv need = rsa_iv::neg(thr);
        const IvVec2 ea{rsa_iv::sub(a1.x, a0.x), rsa_iv::sub(a1.y, a0.y)};
        const IvVec2 eb{rsa_iv::sub(bs1.x, bs0.x), rsa_iv::sub(bs1.y, bs0.y)};
        const Iv la = rsa_iv::hypot_iv(ea.x, ea.y);
        const Iv lb = rsa_iv::hypot_iv(eb.x, eb.y);
        if (la.lo <= 0.0 || lb.lo <= 0.0) return TriBool::Ambiguous;
        const IvVec2 d{rsa_iv::sub(bs0.x, a0.x), rsa_iv::sub(bs0.y, a0.y)};

        auto check_axis = [&](IvVec2 e, IvVec2 v, IvVec2 f, Iv len) noexcept -> Iv {
            const Iv h = rsa_iv::sub(rsa_iv::mul(e.x, v.y), rsa_iv::mul(e.y, v.x));
            const Iv k = rsa_iv::sub(rsa_iv::mul(e.x, f.y), rsa_iv::mul(e.y, f.x));
            const Iv hk = rsa_iv::add(h, k);
            const Iv mn = rsa_iv::min_iv(h, hk);
            const Iv mx = rsa_iv::max_iv(h, hk);
            return rsa_iv::div(rsa_iv::min_iv(rsa_iv::neg(mn), mx), len);
        };
        const Iv ma = check_axis(ea, d, eb, la);
        const Iv mb = check_axis(eb, IvVec2{rsa_iv::neg(d.x), rsa_iv::neg(d.y)}, ea, lb);
        const Iv core_pd = rsa_iv::min_iv(ma, mb);
        if (core_pd.lo > need.hi) return TriBool::CertainTrue;
        if (core_pd.hi <= need.lo) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Midpoint scalar coordinates for proposing primal/dual witnesses (never trusted!)
    const Vec2 am0{a0.x.mid(), a0.y.mid()};
    const Vec2 am1 = a_disk ? am0 : Vec2{a1.x.mid(), a1.y.mid()};
    const Vec2 bm0{bs0.x.mid(), bs0.y.mid()};
    const Vec2 bm1 = b_disk ? bm0 : Vec2{bs1.x.mid(), bs1.y.mid()};

    double best_u = 0.0, best_v = 0.0;
    double best_d2 = 1e300;
    auto try_uv = [&](double u, double v) noexcept {
        if (u < 0.0) u = 0.0;
        if (u > 1.0) u = 1.0;
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        const double px = am0.x + u * (am1.x - am0.x);
        const double py = am0.y + u * (am1.y - am0.y);
        const double qx = bm0.x + v * (bm1.x - bm0.x);
        const double qy = bm0.y + v * (bm1.y - bm0.y);
        const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
        if (d2 < best_d2) { best_d2 = d2; best_u = u; best_v = v; }
    };

    const Vec2 ea = v2_sub(am1, am0);
    const Vec2 eb = v2_sub(bm1, bm0);
    const double eaa = v2_norm2(ea);
    const double ebb = v2_norm2(eb);

    // Candidate 1: segment-segment intersection
    if (!a_disk && !b_disk) {
        const double det = v2_cross(ea, eb);
        if (rsa_iv::detail::abs_d(det) > 1e-30) {
            const Vec2 w = v2_sub(bm0, am0);
            const double u = v2_cross(w, eb) / det;
            const double v = v2_cross(w, ea) / det;
            if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) try_uv(u, v);
        }
    }
    // Candidate 2: endpoint projections
    if (!b_disk && ebb > 0.0) {
        try_uv(0.0, v2_dot(v2_sub(am0, bm0), eb) / ebb);
        if (!a_disk) try_uv(1.0, v2_dot(v2_sub(am1, bm0), eb) / ebb);
    } else {
        try_uv(0.0, 0.0);
        if (!a_disk) try_uv(1.0, 0.0);
    }
    if (!a_disk && eaa > 0.0) {
        try_uv(v2_dot(v2_sub(bm0, am0), ea) / eaa, 0.0);
        if (!b_disk) try_uv(v2_dot(v2_sub(bm1, am0), ea) / eaa, 1.0);
    }

    // 1. Primal Iv certification (CertainTrue)
    const IvVec2 pa = a_disk ? a0 : iv_seg_point(a0, a1, best_u);
    const IvVec2 pb = b_disk ? bs0 : iv_seg_point(bs0, bs1, best_v);
    const Iv dx = rsa_iv::sub(pa.x, pb.x);
    const Iv dy = rsa_iv::sub(pa.y, pb.y);
    const Iv d2_iv = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    if (thr.lo > 0.0 && d2_iv.hi < rsa_iv::sqr(Iv(thr.lo)).lo) {
        return TriBool::CertainTrue;
    }

    // 2. Dual Iv Hahn-Banach separation certification (CertainFalse)
    const double wx = pa.x.mid() - pb.x.mid();
    const double wy = pa.y.mid() - pb.y.mid();
    if (wx != 0.0 || wy != 0.0) {
        const Iv iwx(wx), iwy(wy);
        const Iv da0 = rsa_iv::add(rsa_iv::mul(iwx, a0.x), rsa_iv::mul(iwy, a0.y));
        const Iv min_a = a_disk ? da0 : rsa_iv::min_iv(da0, rsa_iv::add(rsa_iv::mul(iwx, a1.x), rsa_iv::mul(iwy, a1.y)));
        const Iv db0 = rsa_iv::add(rsa_iv::mul(iwx, bs0.x), rsa_iv::mul(iwy, bs0.y));
        const Iv max_b = b_disk ? db0 : rsa_iv::max_iv(db0, rsa_iv::add(rsa_iv::mul(iwx, bs1.x), rsa_iv::mul(iwy, bs1.y)));
        const Iv gap = rsa_iv::sub(min_a, max_b);
        const Iv req = rsa_iv::mul(Iv(thr.hi), rsa_iv::hypot_iv(iwx, iwy));
        if (gap.lo >= req.hi) {
            return TriBool::CertainFalse;
        }
    }
    return TriBool::Ambiguous;
}

// Fast guarded FP64 Capsule-Capsule / Disk-Capsule Tri-State PD > delta
VX_HD VX_INLINE TriBool capsule_capsule_pd_gt_tri(
    Vec2 a0, Vec2 a1, bool a_disk, double ra, double bra,
    Vec2 b0, Vec2 b1, bool b_disk, double rb, double brb,
    Vec2 shift, double delta, double guard, double sq_guard
) noexcept {
    const Vec2 abc = a_disk ? a0 : Vec2{0.5 * (a0.x + a1.x), 0.5 * (a0.y + a1.y)};
    const Vec2 bbc = b_disk ? b0 : Vec2{0.5 * (b0.x + b1.x), 0.5 * (b0.y + b1.y)};
    const double cdx = (bbc.x + shift.x) - abc.x;
    const double cdy = (bbc.y + shift.y) - abc.y;
    const double cd2 = cdx * cdx + cdy * cdy;
    const double outer = (bra + brb) - delta;
    if (outer <= 0.0 || cd2 >= (outer + guard) * (outer + guard)) return TriBool::CertainFalse;
    const double inner = (ra + rb - delta) - guard;
    if (inner > 0.0 && cd2 < inner * inner) return TriBool::CertainTrue;
    if (a_disk && b_disk) return disk_disk_pd_gt_tri(a0, ra, b0, rb, shift, delta, sq_guard);

    const double thr = (ra + rb) - delta;
    if (thr < -guard && (a_disk || b_disk)) return TriBool::CertainFalse;

    const Vec2 bs0 = v2_add(b0, shift);
    const Vec2 bs1 = v2_add(b1, shift);
    if (a_disk) {
        const double d2 = dist2_point_seg_fp64(a0, bs0, bs1);
        if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
        const double hi = (thr > 0.0 ? thr : 0.0) + guard;
        if (d2 > hi * hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }
    if (b_disk) {
        const double d2 = dist2_point_seg_fp64(bs0, a0, a1);
        if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
        const double hi = (thr > 0.0 ? thr : 0.0) + guard;
        if (d2 > hi * hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Both capsules: fast AABB reject
    const double a_minx = (a0.x < a1.x) ? a0.x : a1.x;
    const double a_maxx = (a0.x > a1.x) ? a0.x : a1.x;
    const double a_miny = (a0.y < a1.y) ? a0.y : a1.y;
    const double a_maxy = (a0.y > a1.y) ? a0.y : a1.y;
    const double b_minx = (bs0.x < bs1.x) ? bs0.x : bs1.x;
    const double b_maxx = (bs0.x > bs1.x) ? bs0.x : bs1.x;
    const double b_miny = (bs0.y < bs1.y) ? bs0.y : bs1.y;
    const double b_maxy = (bs0.y > bs1.y) ? bs0.y : bs1.y;
    const double pad = (thr > 0.0 ? thr : 0.0) + guard;
    if (a_maxx + pad < b_minx || b_maxx + pad < a_minx ||
        a_maxy + pad < b_miny || b_maxy + pad < a_miny) {
        return TriBool::CertainFalse;
    }

    double d2 = 1e300;
    if (thr > guard) {
        const double in2 = (thr - guard) * (thr - guard);
        d2 = dist2_point_seg_fp64(a0, bs0, bs1);
        if (d2 < in2) return TriBool::CertainTrue;
        const double d2b = dist2_point_seg_fp64(a1, bs0, bs1);
        if (d2b < in2) return TriBool::CertainTrue;
        if (d2b < d2) d2 = d2b;
        const double d2c = dist2_point_seg_fp64(bs0, a0, a1);
        if (d2c < in2) return TriBool::CertainTrue;
        if (d2c < d2) d2 = d2c;
        const double d2d = dist2_point_seg_fp64(bs1, a0, a1);
        if (d2d < in2) return TriBool::CertainTrue;
        if (d2d < d2) d2 = d2d;
    }
    const double core = cap_core_depth_fp64(a0, v2_sub(a1, a0), bs0, v2_sub(bs1, bs0));
    if (core > guard && core + thr > guard) return TriBool::CertainTrue;
    if (core >= -guard || thr <= guard) {
        if (core + thr < -guard) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }
    if (thr > guard && d2 < (thr - guard) * (thr - guard)) return TriBool::CertainTrue;
    const double hi = (thr > 0.0 ? thr : 0.0) + guard;
    if (d2 > hi * hi) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

} // namespace rsa_voxel
