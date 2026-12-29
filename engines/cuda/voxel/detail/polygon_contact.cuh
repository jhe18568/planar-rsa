#pragma once

#include "capsule_contact.cuh"

namespace rsa_voxel {

// Certified Iv Poly-Poly / Capsule-Poly / Disk-Poly PD > delta!
// Works directly from read-only Shape2D primitive indices (pa, pb) with zero dynamic memory.
VX_HD VX_NOINLINE TriBool poly_prim_pd_gt_iv(
    const Shape2D& sh, int pa, int pb,
    Iv c1, Iv s1, Iv c2, Iv s2,
    IvVec2 shift, Iv delta
) noexcept {
    const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
    const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const Iv ra(sh.prim_r[pa]);
    const Iv rb(sh.prim_r[pb]);

    auto get_va = [&](int idx) noexcept -> IvVec2 {
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + idx;
            return rsa_iv::rotate_point_iv(Iv(sh.poly_vx[o]), Iv(sh.poly_vy[o]), c1, s1);
        }
        const double lx = (idx == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
        const double ly = (idx == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
        return rsa_iv::rotate_point_iv(Iv(lx), Iv(ly), c1, s1);
    };
    auto get_vb = [&](int idx) noexcept -> IvVec2 {
        IvVec2 r;
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + idx;
            r = rsa_iv::rotate_point_iv(Iv(sh.poly_vx[o]), Iv(sh.poly_vy[o]), c2, s2);
        } else {
            const double lx = (idx == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
            const double ly = (idx == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
            r = rsa_iv::rotate_point_iv(Iv(lx), Iv(ly), c2, s2);
        }
        return IvVec2{rsa_iv::add(r.x, shift.x), rsa_iv::add(r.y, shift.y)};
    };

    // Bounding / inscribed circle quick filter in Iv (covers Disk, Capsule, and Poly!)
    const IvVec2 bca = rsa_iv::rotate_point_iv(Iv(sh.prim_bcx[pa]), Iv(sh.prim_bcy[pa]), c1, s1);
    const IvVec2 bcb0 = rsa_iv::rotate_point_iv(Iv(sh.prim_bcx[pb]), Iv(sh.prim_bcy[pb]), c2, s2);
    const IvVec2 dbc{rsa_iv::sub(rsa_iv::add(bcb0.x, shift.x), bca.x),
                     rsa_iv::sub(rsa_iv::add(bcb0.y, shift.y), bca.y)};
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dbc.x), rsa_iv::sqr(dbc.y));
    const Iv outer = rsa_iv::sub(rsa_iv::add(Iv(sh.prim_br[pa]), Iv(sh.prim_br[pb])), delta);
    if (outer.hi <= 0.0 || d2.lo >= rsa_iv::sqr(Iv(outer.hi)).hi) return TriBool::CertainFalse;
    const Iv inner = rsa_iv::sub(rsa_iv::add(Iv(sh.prim_rin[pa]), Iv(sh.prim_rin[pb])), delta);
    if (inner.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(inner.lo)).lo) return TriBool::CertainTrue;

    // Fast Disk/Capsule specialization
    if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
        if (ka == PrimKind::Disk && kb == PrimKind::Disk) {
            return disk_disk_pd_gt_iv(bca, ra, bcb0, rb, shift, delta);
        }
        const IvVec2 a0 = (ka == PrimKind::Disk) ? bca : get_va(0);
        const IvVec2 a1 = (ka == PrimKind::Disk) ? bca : get_va(1);
        const IvVec2 b0_un = (kb == PrimKind::Disk) ? bcb0 : rsa_iv::rotate_point_iv(Iv(sh.prim_x0[pb]), Iv(sh.prim_y0[pb]), c2, s2);
        const IvVec2 b1_un = (kb == PrimKind::Disk) ? bcb0 : rsa_iv::rotate_point_iv(Iv(sh.prim_x1[pb]), Iv(sh.prim_y1[pb]), c2, s2);
        return capsule_capsule_pd_gt_iv(a0, a1, ka == PrimKind::Disk, ra,
                                        b0_un, b1_un, kb == PrimKind::Disk, rb, shift, delta);
    }

    const Iv rsum = rsa_iv::add(ra, rb);
    const Iv need = rsa_iv::sub(delta, rsum); // core_PD must be > need

    // Helper: compute exact outward normal of edge i of Poly p directly from rotated vertices
    // (avoids trusting stored normal rounding when checking exact polygon overlap!)
    auto poly_edge_normal_iv = [&](const IvVec2& v0, const IvVec2& v1) noexcept -> IvVec2 {
        // CCW polygon: outward normal is (dy, -dx)
        return IvVec2{rsa_iv::sub(v1.y, v0.y), rsa_iv::sub(v0.x, v1.x)};
    };

    // Case 1: need.lo >= 0.0 (cores MUST intersect with core_PD > need >= 0)
    // Pure exact SAT over all edges of A and B!
    if (need.lo >= 0.0) {
        if (ka == PrimKind::Disk || kb == PrimKind::Disk) return TriBool::CertainFalse;
        bool all_strict_pos = true;

        auto test_axis_sat = [&](IvVec2 u_raw) noexcept -> int {
            const Iv ulen = rsa_iv::hypot_iv(u_raw.x, u_raw.y);
            if (ulen.lo <= 0.0) return 0; // ambiguous degenerate edge
            // h_A(u) = max_i u.v_a[i], h_{-B}(u) = max_j (-u).v_b[j] = -min_j u.v_b[j]
            // Core penetration along u/||u|| > need iff (h_A(u) - min_B(u)) > need * ||u||!
            Iv max_a = rsa_iv::add(rsa_iv::mul(u_raw.x, get_va(0).x), rsa_iv::mul(u_raw.y, get_va(0).y));
            for (int k = 1; k < nva; ++k) {
                const IvVec2 vk = get_va(k);
                max_a = rsa_iv::max_iv(max_a, rsa_iv::add(rsa_iv::mul(u_raw.x, vk.x), rsa_iv::mul(u_raw.y, vk.y)));
            }
            Iv min_b = rsa_iv::add(rsa_iv::mul(u_raw.x, get_vb(0).x), rsa_iv::mul(u_raw.y, get_vb(0).y));
            for (int k = 1; k < nvb; ++k) {
                const IvVec2 vk = get_vb(k);
                min_b = rsa_iv::min_iv(min_b, rsa_iv::add(rsa_iv::mul(u_raw.x, vk.x), rsa_iv::mul(u_raw.y, vk.y)));
            }
            const Iv lhs = rsa_iv::sub(max_a, min_b);
            const Iv rhs = rsa_iv::mul(need, ulen);
            if (lhs.hi <= rhs.lo) return -1; // strictly separated / insufficient depth
            if (lhs.lo > rhs.hi) return +1;  // strictly greater
            return 0;                        // ambiguous
        };

        // Edges of A
        const int ea_n = (ka == PrimKind::Poly) ? nva : 1;
        for (int i = 0; i < ea_n; ++i) {
            const IvVec2 v0 = get_va(i);
            const IvVec2 v1 = get_va((i + 1) % nva);
            const IvVec2 u = poly_edge_normal_iv(v0, v1);
            const int r1 = test_axis_sat(u);
            if (r1 < 0) return TriBool::CertainFalse;
            if (r1 == 0) all_strict_pos = false;
            if (ka == PrimKind::Capsule) {
                const int r2 = test_axis_sat(IvVec2{rsa_iv::neg(u.x), rsa_iv::neg(u.y)});
                if (r2 < 0) return TriBool::CertainFalse;
                if (r2 == 0) all_strict_pos = false;
            }
        }
        // Edges of B
        const int eb_n = (kb == PrimKind::Poly) ? nvb : 1;
        for (int i = 0; i < eb_n; ++i) {
            const IvVec2 v0 = get_vb(i);
            const IvVec2 v1 = get_vb((i + 1) % nvb);
            const IvVec2 m = poly_edge_normal_iv(v0, v1);
            const IvVec2 neg_m{rsa_iv::neg(m.x), rsa_iv::neg(m.y)};
            const int r1 = test_axis_sat(neg_m);
            if (r1 < 0) return TriBool::CertainFalse;
            if (r1 == 0) all_strict_pos = false;
            if (kb == PrimKind::Capsule) {
                const int r2 = test_axis_sat(m);
                if (r2 < 0) return TriBool::CertainFalse;
                if (r2 == 0) all_strict_pos = false;
            }
        }
        return all_strict_pos ? TriBool::CertainTrue : TriBool::Ambiguous;
    }

    // Case 2: thr = rsum - delta > 0 (or straddling 0).
    // Need dist(core_A, core_B) < thr!
    // Use midpoint GJK to propose EITHER:
    //   (a) a witness triangle of M = core_A - core_B containing 0 (certified in Iv -> CertainTrue),
    //   (b) a pair of closest points (p in A, q in B) with ||p-q||^2 < thr_lo^2 (certified -> CertainTrue),
    //   (c) a separating direction w with min(w.A) - max(w.B) >= thr_hi * ||w|| (certified -> CertainFalse).
    const Iv thr = rsa_iv::neg(need);
    const double cm1 = c1.mid(), sm1 = s1.mid();
    const double cm2 = c2.mid(), sm2 = s2.mid();
    const double shx = shift.x.mid(), shy = shift.y.mid();

    auto supp_a_idx = [&](Vec2 dir) noexcept -> int {
        double best = -1e300;
        int bi = 0;
        for (int i = 0; i < nva; ++i) {
            double lx, ly;
            if (ka == PrimKind::Poly) {
                const int o = static_cast<int>(sh.prim_voff[pa]) + i;
                lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
            } else {
                lx = (i == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
                ly = (i == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
            }
            const double rx = lx * cm1 - ly * sm1;
            const double ry = lx * sm1 + ly * cm1;
            const double val = rx * dir.x + ry * dir.y;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto supp_b_idx = [&](Vec2 dir) noexcept -> int {
        double best = -1e300;
        int bi = 0;
        for (int i = 0; i < nvb; ++i) {
            double lx, ly;
            if (kb == PrimKind::Poly) {
                const int o = static_cast<int>(sh.prim_voff[pb]) + i;
                lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
            } else {
                lx = (i == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
                ly = (i == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
            }
            const double rx = lx * cm2 - ly * sm2;
            const double ry = lx * sm2 + ly * cm2;
            const double val = rx * dir.x + ry * dir.y;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto get_va_mid = [&](int idx) noexcept -> Vec2 {
        double lx, ly;
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + idx;
            lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
        } else {
            lx = (idx == 0) ? sh.prim_x0[pa] : sh.prim_x1[pa];
            ly = (idx == 0) ? sh.prim_y0[pa] : sh.prim_y1[pa];
        }
        return {lx * cm1 - ly * sm1, lx * sm1 + ly * cm1};
    };
    auto get_vb_mid = [&](int idx) noexcept -> Vec2 {
        double lx, ly;
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + idx;
            lx = sh.poly_vx[o]; ly = sh.poly_vy[o];
        } else {
            lx = (idx == 0) ? sh.prim_x0[pb] : sh.prim_x1[pb];
            ly = (idx == 0) ? sh.prim_y0[pb] : sh.prim_y1[pb];
        }
        return {lx * cm2 - ly * sm2 + shx, lx * sm2 + ly * cm2 + shy};
    };

    // GJK tracking simplex vertex indices (ia[k], ib[k]) in A and B!
    int sia[3]{0, 0, 0}, sib[3]{0, 0, 0};
    Vec2 sp[3]{};
    Vec2 dir = (d2.mid() > 1e-24) ? Vec2{dbc.x.mid(), dbc.y.mid()} : Vec2{1.0, 0.0};
    sia[0] = supp_a_idx(dir);
    sib[0] = supp_b_idx({-dir.x, -dir.y});
    sp[0] = v2_sub(get_va_mid(sia[0]), get_vb_mid(sib[0]));
    int n_simp = 1;
    Vec2 v = sp[0];
    double lam = 0.0; // convex weight along segment [sp[0], sp[1]] when n_simp == 2

    auto certify_simplex_dist = [&]() noexcept -> bool {
        if (thr.lo <= 0.0) return false;
        IvVec2 pa_w, pb_w;
        if (n_simp == 1) {
            pa_w = get_va(sia[0]);
            pb_w = get_vb(sib[0]);
        } else {
            pa_w = iv_seg_point(get_va(sia[0]), get_va(sia[1]), lam);
            pb_w = iv_seg_point(get_vb(sib[0]), get_vb(sib[1]), lam);
        }
        const Iv dx = rsa_iv::sub(pa_w.x, pb_w.x);
        const Iv dy = rsa_iv::sub(pa_w.y, pb_w.y);
        const Iv d2w = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
        return d2w.hi < rsa_iv::sqr(Iv(thr.lo)).lo;
    };

    auto certify_dual_sep = [&](Vec2 wdir) noexcept -> bool {
        if (wdir.x == 0.0 && wdir.y == 0.0) return false;
        const Iv wx(wdir.x), wy(wdir.y);
        Iv min_a = rsa_iv::add(rsa_iv::mul(wx, get_va(0).x), rsa_iv::mul(wy, get_va(0).y));
        for (int i = 1; i < nva; ++i) {
            const IvVec2 vi = get_va(i);
            min_a = rsa_iv::min_iv(min_a, rsa_iv::add(rsa_iv::mul(wx, vi.x), rsa_iv::mul(wy, vi.y)));
        }
        Iv max_b = rsa_iv::add(rsa_iv::mul(wx, get_vb(0).x), rsa_iv::mul(wy, get_vb(0).y));
        for (int i = 1; i < nvb; ++i) {
            const IvVec2 vi = get_vb(i);
            max_b = rsa_iv::max_iv(max_b, rsa_iv::add(rsa_iv::mul(wx, vi.x), rsa_iv::mul(wy, vi.y)));
        }
        const Iv gap = rsa_iv::sub(min_a, max_b);
        const Iv req = (thr.hi <= 0.0) ? Iv(0.0) : rsa_iv::mul(Iv(thr.hi), rsa_iv::hypot_iv(wx, wy));
        return gap.lo >= req.hi;
    };

    auto certify_origin_in_tri = [&](int i0a, int i0b, int i1a, int i1b, int i2a, int i2b) noexcept -> bool {
        if (thr.lo <= 0.0) return false;
        const IvVec2 p0{rsa_iv::sub(get_va(i0a).x, get_vb(i0b).x), rsa_iv::sub(get_va(i0a).y, get_vb(i0b).y)};
        const IvVec2 p1{rsa_iv::sub(get_va(i1a).x, get_vb(i1b).x), rsa_iv::sub(get_va(i1a).y, get_vb(i1b).y)};
        const IvVec2 p2{rsa_iv::sub(get_va(i2a).x, get_vb(i2b).x), rsa_iv::sub(get_va(i2a).y, get_vb(i2b).y)};
        // Check if all 3 edges have consistent strict sign around origin (0,0)
        auto edge_cross = [](IvVec2 a, IvVec2 b) noexcept -> Iv {
            // cross(b - a, -a) = -(b.x - a.x)*a.y + (b.y - a.y)*a.x = a.x*b.y - a.y*b.x
            return rsa_iv::sub(rsa_iv::mul(a.x, b.y), rsa_iv::mul(a.y, b.x));
        };
        const Iv c0 = edge_cross(p0, p1);
        const Iv c1e = edge_cross(p1, p2);
        const Iv c2e = edge_cross(p2, p0);
        if (c0.lo > 0.0 && c1e.lo > 0.0 && c2e.lo > 0.0) return true;
        if (c0.hi < 0.0 && c1e.hi < 0.0 && c2e.hi < 0.0) return true;
        return false;
    };

    for (int iter = 0; iter < 20; ++iter) {
        if (certify_simplex_dist()) return TriBool::CertainTrue;
        const double v2 = v2_norm2(v);
        if (v2 == 0.0) break;

        const int wa = supp_a_idx({-v.x, -v.y});
        const int wb = supp_b_idx(v);
        const Vec2 w = v2_sub(get_va_mid(wa), get_vb_mid(wb));
        const double wv = v2_dot(w, v);
        if (wv > 0.0 && certify_dual_sep(v)) return TriBool::CertainFalse;
        if (v2 - wv <= 1e-13 * v2) break;

        if (n_simp == 1) {
            const Vec2 e = v2_sub(w, sp[0]);
            const double ee = v2_norm2(e);
            if (ee <= 1e-30) break;
            const double t = -v2_dot(sp[0], e) / ee;
            if (t <= 0.0) {
                v = sp[0]; n_simp = 1; lam = 0.0;
            } else if (t >= 1.0) {
                sia[0] = wa; sib[0] = wb; sp[0] = w; v = w; n_simp = 1; lam = 0.0;
            } else {
                sia[1] = wa; sib[1] = wb; sp[1] = w; lam = t;
                v = v2_add(sp[0], v2_scale(t, e));
                n_simp = 2;
            }
        } else {
            if (certify_origin_in_tri(sia[0], sib[0], sia[1], sib[1], wa, wb)) {
                return TriBool::CertainTrue;
            }
            auto proj_seg = [](Vec2 p0, Vec2 p1, Vec2& ov, double& ot) noexcept -> double {
                const Vec2 e = v2_sub(p1, p0);
                const double ee = v2_norm2(e);
                if (ee <= 1e-30) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                const double t = -v2_dot(p0, e) / ee;
                if (t <= 0.0) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                if (t >= 1.0) { ot = 1.0; ov = p1; return v2_norm2(p1); }
                ot = t; ov = v2_add(p0, v2_scale(t, e)); return v2_norm2(ov);
            };
            Vec2 vA, vB;
            double tA = 0.0, tB = 0.0;
            const double d2A = proj_seg(sp[0], w, vA, tA);
            const double d2B = proj_seg(sp[1], w, vB, tB);
            if (d2A <= d2B) {
                v = vA;
                if (tA <= 0.0) { n_simp = 1; lam = 0.0; }
                else if (tA >= 1.0) { sia[0] = wa; sib[0] = wb; sp[0] = w; n_simp = 1; lam = 0.0; }
                else { sia[1] = wa; sib[1] = wb; sp[1] = w; lam = tA; n_simp = 2; }
            } else {
                v = vB;
                if (tB <= 0.0) { sia[0] = sia[1]; sib[0] = sib[1]; sp[0] = sp[1]; n_simp = 1; lam = 0.0; }
                else if (tB >= 1.0) { sia[0] = wa; sib[0] = wb; sp[0] = w; n_simp = 1; lam = 0.0; }
                else { sia[0] = sia[1]; sib[0] = sib[1]; sp[0] = sp[1]; sia[1] = wa; sib[1] = wb; sp[1] = w; lam = tB; n_simp = 2; }
            }
        }
    }
    if (certify_simplex_dist()) return TriBool::CertainTrue;
    if (certify_dual_sep(v)) return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Fast inline sharp Poly-Poly SAT with precomputed relative rotation and shifts
// This path is specific to polygon pairs.
VX_HD VX_INLINE TriBool poly_poly_sat_pre_fp64(
    const Shape2D& sh, int pa, int pb,
    double cr, double sr,
    double shAx, double shAy,
    double shBx, double shBy,
    double delta
) noexcept {
    const double guard = sh.geom_guard;
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const int oa = static_cast<int>(sh.prim_voff[pa]);
    const int ob = static_cast<int>(sh.prim_voff[pb]);
    bool any_ambig = false;

    for (int i = 0; i < nva; ++i) {
        const double nAx = sh.poly_nx[oa + i];
        const double nAy = sh.poly_ny[oa + i];
        const double hA = sh.poly_vx[oa + i] * nAx + sh.poly_vy[oa + i] * nAy;
        const double uBx = -(cr * nAx + sr * nAy);
        const double uBy = sr * nAx - cr * nAy;
        double best_b = sh.poly_vx[ob] * uBx + sh.poly_vy[ob] * uBy;
        for (int j = 1; j < nvb; ++j) {
            const double val = sh.poly_vx[ob + j] * uBx + sh.poly_vy[ob + j] * uBy;
            if (val > best_b) best_b = val;
        }
        const double m = (hA + best_b - (shAx * nAx + shAy * nAy)) - delta;
        if (m < -guard) return TriBool::CertainFalse;
        if (m <= guard) any_ambig = true;
    }
    for (int i = 0; i < nvb; ++i) {
        const double nBx = sh.poly_nx[ob + i];
        const double nBy = sh.poly_ny[ob + i];
        const double hB = (sh.poly_vx[ob + i] * nBx + sh.poly_vy[ob + i] * nBy) +
                          (shBx * nBx + shBy * nBy);
        const double uAx = -(cr * nBx - sr * nBy);
        const double uAy = -(sr * nBx + cr * nBy);
        double best_a = sh.poly_vx[oa] * uAx + sh.poly_vy[oa] * uAy;
        for (int j = 1; j < nva; ++j) {
            const double val = sh.poly_vx[oa + j] * uAx + sh.poly_vy[oa + j] * uAy;
            if (val > best_a) best_a = val;
        }
        const double m = (best_a + hB) - delta;
        if (m < -guard) return TriBool::CertainFalse;
        if (m <= guard) any_ambig = true;
    }
    return any_ambig ? TriBool::Ambiguous : TriBool::CertainTrue;
}

// Single-pass exact 4-corner SAT for sharp convex Poly-Poly over rectangle [cx-hx, cx+hx] x [cy-hy, cy+hy].
// Exact mathematical identity: min_{4 corners} min_k f_k(d) == min_k (f_k(center) - |u_kx|*hx - |u_ky|*hy).
// Test all four corners in a single pass over the edges.
VX_HD VX_INLINE bool poly_poly_box4c_kill_fp64(
    const Shape2D& sh, int pa, int pb,
    double c1, double s1, double c2, double s2,
    double cr, double sr,
    double shAx, double shAy,
    double shBx, double shBy,
    double hx, double hy,
    double delta_4c
) noexcept {
    const double req = delta_4c + sh.geom_guard + 1e-12;
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const int oa = static_cast<int>(sh.prim_voff[pa]);
    const int ob = static_cast<int>(sh.prim_voff[pb]);

    for (int i = 0; i < nva; ++i) {
        const double nAx = sh.poly_nx[oa + i];
        const double nAy = sh.poly_ny[oa + i];
        const double hA = sh.poly_vx[oa + i] * nAx + sh.poly_vy[oa + i] * nAy;
        const double uBx = -(cr * nAx + sr * nAy);
        const double uBy = sr * nAx - cr * nAy;
        double best_b = sh.poly_vx[ob] * uBx + sh.poly_vy[ob] * uBy;
        for (int j = 1; j < nvb; ++j) {
            const double val = sh.poly_vx[ob + j] * uBx + sh.poly_vy[ob + j] * uBy;
            if (val > best_b) best_b = val;
        }
        const double ux_w = c1 * nAx - s1 * nAy;
        const double uy_w = s1 * nAx + c1 * nAy;
        const double box_rad = rsa_iv::detail::abs_d(ux_w) * hx + rsa_iv::detail::abs_d(uy_w) * hy;
        const double m_min = hA + best_b - (shAx * nAx + shAy * nAy) - box_rad;
        if (!(m_min > req)) return false;
    }
    for (int i = 0; i < nvb; ++i) {
        const double nBx = sh.poly_nx[ob + i];
        const double nBy = sh.poly_ny[ob + i];
        const double hB = (sh.poly_vx[ob + i] * nBx + sh.poly_vy[ob + i] * nBy) +
                          (shBx * nBx + shBy * nBy);
        const double uAx = -(cr * nBx - sr * nBy);
        const double uAy = -(sr * nBx + cr * nBy);
        double best_a = sh.poly_vx[oa] * uAx + sh.poly_vy[oa] * uAy;
        for (int j = 1; j < nva; ++j) {
            const double val = sh.poly_vx[oa + j] * uAx + sh.poly_vy[oa + j] * uAy;
            if (val > best_a) best_a = val;
        }
        const double vx_w = c2 * nBx - s2 * nBy;
        const double vy_w = s2 * nBx + c2 * nBy;
        const double box_rad = rsa_iv::detail::abs_d(vx_w) * hx + rsa_iv::detail::abs_d(vy_w) * hy;
        const double m_min = best_a + hB - box_rad;
        if (!(m_min > req)) return false;
    }
    return true;
}

// Fast guarded FP64 Tri-State Poly-Poly / Capsule-Poly / Disk-Poly PD > delta
VX_HD VX_NOINLINE TriBool poly_prim_pd_gt_tri(
    const Shape2D& sh, int pa, int pb,
    double c1, double s1, double c2, double s2,
    Vec2 shift, double delta
) noexcept {
    const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
    const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
    const double ra = sh.prim_r[pa];
    const double rb = sh.prim_r[pb];

    if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
        const Vec2 a0 = v2_rot({sh.prim_x0[pa], sh.prim_y0[pa]}, c1, s1);
        const Vec2 a1 = (ka == PrimKind::Disk) ? a0 : v2_rot({sh.prim_x1[pa], sh.prim_y1[pa]}, c1, s1);
        const Vec2 b0 = v2_rot({sh.prim_x0[pb], sh.prim_y0[pb]}, c2, s2);
        const Vec2 b1 = (kb == PrimKind::Disk) ? b0 : v2_rot({sh.prim_x1[pb], sh.prim_y1[pb]}, c2, s2);
        return capsule_capsule_pd_gt_tri(a0, a1, ka == PrimKind::Disk, ra, sh.prim_br[pa],
                                         b0, b1, kb == PrimKind::Disk, rb, sh.prim_br[pb],
                                         shift, delta, sh.geom_guard, sh.squared_guard);
    }

    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, c1, s1);
    const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, c2, s2);
    const Vec2 dbc{(bcb.x + shift.x) - bca.x, (bcb.y + shift.y) - bca.y};
    const double d2 = v2_norm2(dbc);
    const double guard = sh.geom_guard;
    const double outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta;
    if (outer <= 0.0 || d2 >= (outer + guard) * (outer + guard)) return TriBool::CertainFalse;
    const double inner = (sh.prim_rin[pa] + sh.prim_rin[pb]) - delta - guard;
    if (inner > 0.0 && d2 < inner * inner) return TriBool::CertainTrue;

    const double rsum = ra + rb;
    const double need = delta - rsum;
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);

    auto get_va = [&](int i) noexcept -> Vec2 {
        if (ka == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pa]) + i;
            return v2_rot({sh.poly_vx[o], sh.poly_vy[o]}, c1, s1);
        }
        return v2_rot({i == 0 ? sh.prim_x0[pa] : sh.prim_x1[pa], i == 0 ? sh.prim_y0[pa] : sh.prim_y1[pa]}, c1, s1);
    };
    auto get_vb = [&](int i) noexcept -> Vec2 {
        if (kb == PrimKind::Poly) {
            const int o = static_cast<int>(sh.prim_voff[pb]) + i;
            return v2_rot({sh.poly_vx[o], sh.poly_vy[o]}, c2, s2);
        }
        return v2_rot({i == 0 ? sh.prim_x0[pb] : sh.prim_x1[pb], i == 0 ? sh.prim_y0[pb] : sh.prim_y1[pb]}, c2, s2);
    };

    if (need >= 0.0) {
        if (ka == PrimKind::Disk || kb == PrimKind::Disk) return TriBool::CertainFalse;
        // Rotate the test normal into the other polygon's frame.
        const double cr = c1 * c2 + s1 * s2; // cos(t2 - t1)
        const double sr = c1 * s2 - s1 * c2; // sin(t2 - t1)
        const double shAx = c1 * shift.x + s1 * shift.y;
        const double shAy = -s1 * shift.x + c1 * shift.y;
        const double shBx = c2 * shift.x + s2 * shift.y;
        const double shBy = -s2 * shift.x + c2 * shift.y;
        auto supp_a_loc = [&](double ux, double uy) noexcept -> double {
            if (ka == PrimKind::Poly) {
                const int oa = static_cast<int>(sh.prim_voff[pa]);
                double best = sh.poly_vx[oa] * ux + sh.poly_vy[oa] * uy;
                for (int i = 1; i < nva; ++i) {
                    const double val = sh.poly_vx[oa + i] * ux + sh.poly_vy[oa + i] * uy;
                    if (val > best) best = val;
                }
                return best;
            }
            const double v0 = sh.prim_x0[pa] * ux + sh.prim_y0[pa] * uy;
            const double v1 = sh.prim_x1[pa] * ux + sh.prim_y1[pa] * uy;
            return (v0 > v1) ? v0 : v1;
        };
        auto supp_b_loc = [&](double ux, double uy) noexcept -> double {
            if (kb == PrimKind::Poly) {
                const int ob = static_cast<int>(sh.prim_voff[pb]);
                double best = sh.poly_vx[ob] * ux + sh.poly_vy[ob] * uy;
                for (int i = 1; i < nvb; ++i) {
                    const double val = sh.poly_vx[ob + i] * ux + sh.poly_vy[ob + i] * uy;
                    if (val > best) best = val;
                }
                return best;
            }
            const double v0 = sh.prim_x0[pb] * ux + sh.prim_y0[pb] * uy;
            const double v1 = sh.prim_x1[pb] * ux + sh.prim_y1[pb] * uy;
            return (v0 > v1) ? v0 : v1;
        };
        bool any_ambig = false;
        if (ka == PrimKind::Poly) {
            const int oa = static_cast<int>(sh.prim_voff[pa]);
            for (int i = 0; i < nva; ++i) {
                const double nAx = sh.poly_nx[oa + i];
                const double nAy = sh.poly_ny[oa + i];
                const double hA = sh.poly_vx[oa + i] * nAx + sh.poly_vy[oa + i] * nAy;
                // -u in B's local frame = -R(t1 - t2) nA
                const double uBx = -(cr * nAx + sr * nAy);
                const double uBy = sr * nAx - cr * nAy;
                const double hBn = supp_b_loc(uBx, uBy) - (shAx * nAx + shAy * nAy);
                const double m = (hA + hBn) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        } else {
            const double ex = sh.prim_x1[pa] - sh.prim_x0[pa];
            const double ey = sh.prim_y1[pa] - sh.prim_y0[pa];
            const double len = vx_sqrt(ex * ex + ey * ey);
            if (len <= 1e-30) return TriBool::Ambiguous;
            const double nAx = ey / len;
            const double nAy = -ex / len;
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                const double ux = sgn * nAx;
                const double uy = sgn * nAy;
                const double uBx = -(cr * ux + sr * uy);
                const double uBy = sr * ux - cr * uy;
                const double m = (supp_a_loc(ux, uy) + supp_b_loc(uBx, uBy) - (shAx * ux + shAy * uy)) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        }
        if (kb == PrimKind::Poly) {
            const int ob = static_cast<int>(sh.prim_voff[pb]);
            for (int i = 0; i < nvb; ++i) {
                const double nBx = sh.poly_nx[ob + i];
                const double nBy = sh.poly_ny[ob + i];
                const double hB = (sh.poly_vx[ob + i] * nBx + sh.poly_vy[ob + i] * nBy) +
                                  (shBx * nBx + shBy * nBy);
                // -u in A's local frame = -R(t2 - t1) nB
                const double uAx = -(cr * nBx - sr * nBy);
                const double uAy = -(sr * nBx + cr * nBy);
                const double hAn = supp_a_loc(uAx, uAy);
                const double m = (hAn + hB) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        } else {
            const double ex = sh.prim_x1[pb] - sh.prim_x0[pb];
            const double ey = sh.prim_y1[pb] - sh.prim_y0[pb];
            const double len = vx_sqrt(ex * ex + ey * ey);
            if (len <= 1e-30) return TriBool::Ambiguous;
            const double nBx = ey / len;
            const double nBy = -ex / len;
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                const double ux = sgn * nBx;
                const double uy = sgn * nBy;
                const double uAx = -(cr * ux - sr * uy);
                const double uAy = -(sr * ux + cr * uy);
                const double m = (supp_a_loc(uAx, uAy) + supp_b_loc(ux, uy) + (shBx * ux + shBy * uy)) - need;
                if (m < -guard) return TriBool::CertainFalse;
                if (m <= guard) any_ambig = true;
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainTrue;
    }

    // Case B: need < 0 -> delegate to fast Disk-Poly or GJK
    if (ka == PrimKind::Disk || kb == PrimKind::Disk) {
        const bool a_is_d = (ka == PrimKind::Disk);
        const Vec2 q = a_is_d ? v2_sub(get_va(0), shift) : v2_add(get_vb(0), shift);
        const int poly_p = a_is_d ? pb : pa;
        const double cp = a_is_d ? c2 : c1;
        const double sp = a_is_d ? s2 : s1;
        const int nv = static_cast<int>(sh.prim_nv[poly_p]);
        const int op = static_cast<int>(sh.prim_voff[poly_p]);
        double max_s = -1e300;
        for (int i = 0; i < nv; ++i) {
            const Vec2 vi = v2_rot({sh.poly_vx[op + i], sh.poly_vy[op + i]}, cp, sp);
            const Vec2 ni = v2_rot({sh.poly_nx[op + i], sh.poly_ny[op + i]}, cp, sp);
            const double s = v2_dot(v2_sub(q, vi), ni);
            if (s > max_s) max_s = s;
        }
        double pd = 0.0;
        if (max_s <= -guard) {
            pd = (-max_s) + rsum;
        } else if (max_s >= guard) {
            double best_d2 = 1e300;
            for (int i = 0; i < nv; ++i) {
                const int j = (i + 1 == nv) ? 0 : (i + 1);
                const Vec2 vi = v2_rot({sh.poly_vx[op + i], sh.poly_vy[op + i]}, cp, sp);
                const Vec2 vj = v2_rot({sh.poly_vx[op + j], sh.poly_vy[op + j]}, cp, sp);
                const double sd2 = dist2_point_seg_fp64(q, vi, vj);
                if (sd2 < best_d2) best_d2 = sd2;
            }
            pd = rsum - vx_sqrt(best_d2);
        } else {
            return TriBool::Ambiguous;
        }
        if (pd - delta > guard) return TriBool::CertainTrue;
        if (pd - delta < -guard) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Rounded Poly-Poly / Capsule-Poly with thr = rsum - delta > 0: GJK
    const double thr = -need;
    const double lo_t = (thr > guard) ? (thr - guard) : 0.0;
    const double hi_t = thr + guard;
    auto supp_pt_a = [&](Vec2 u) noexcept -> Vec2 {
        Vec2 bp = get_va(0);
        double best = v2_dot(bp, u);
        for (int i = 1; i < nva; ++i) {
            const Vec2 p = get_va(i);
            const double val = v2_dot(p, u);
            if (val > best) { best = val; bp = p; }
        }
        return bp;
    };
    auto supp_pt_b = [&](Vec2 u) noexcept -> Vec2 {
        Vec2 bp = get_vb(0);
        double best = v2_dot(bp, u);
        for (int i = 1; i < nvb; ++i) {
            const Vec2 p = get_vb(i);
            const double val = v2_dot(p, u);
            if (val > best) { best = val; bp = p; }
        }
        return bp;
    };
    auto gjk_s = [&](Vec2 d) noexcept -> Vec2 {
        const Vec2 a = supp_pt_a(d);
        const Vec2 b = supp_pt_b({-d.x, -d.y});
        return {a.x - b.x - shift.x, a.y - b.y - shift.y};
    };

    Vec2 s0 = gjk_s((d2 > 1e-24) ? dbc : Vec2{1.0, 0.0});
    Vec2 s1p{0.0, 0.0};
    Vec2 v = s0;
    int ns = 1;
    for (int it = 0; it < 20; ++it) {
        const double v2 = v2_norm2(v);
        if (v2 < lo_t * lo_t) return TriBool::CertainTrue;
        const Vec2 w = gjk_s({-v.x, -v.y});
        const double wv = v2_dot(w, v);
        if (wv > 0.0 && wv * wv > hi_t * hi_t * v2) return TriBool::CertainFalse;
        if (v2 - wv <= 1e-13 * v2) return TriBool::Ambiguous;
        if (ns == 1) {
            const Vec2 e = v2_sub(w, s0);
            const double ee = v2_norm2(e);
            if (ee <= 1e-28) return TriBool::Ambiguous;
            const double t = -v2_dot(s0, e) / ee;
            if (t <= 0.0) { v = s0; ns = 1; }
            else if (t >= 1.0) { s0 = w; v = w; ns = 1; }
            else { s1p = w; v = v2_add(s0, v2_scale(t, e)); ns = 2; }
        } else {
            const double cr = v2_cross(v2_sub(s1p, s0), v2_sub(w, s0));
            if (rsa_iv::detail::abs_d(cr) > 1e-26) {
                Vec2 t0 = s0, t1p = s1p, t2 = w;
                if (cr < 0.0) { const Vec2 tmp = t0; t0 = t1p; t1p = tmp; }
                auto in_e = [&](Vec2 p, Vec2 q) noexcept -> bool {
                    const Vec2 e = v2_sub(q, p);
                    return v2_cross(e, {-p.x, -p.y}) >
                           guard * (rsa_iv::detail::abs_d(e.x) + rsa_iv::detail::abs_d(e.y) +
                                    rsa_iv::detail::abs_d(p.x) + rsa_iv::detail::abs_d(p.y));
                };
                if (in_e(t0, t1p) && in_e(t1p, t2) && in_e(t2, t0)) return TriBool::CertainTrue;
            }
            auto proj = [](Vec2 p0, Vec2 p1, Vec2& ov, double& ot) noexcept -> double {
                const Vec2 e = v2_sub(p1, p0);
                const double ee = v2_norm2(e);
                if (ee <= 1e-28) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                const double t = -v2_dot(p0, e) / ee;
                if (t <= 0.0) { ot = 0.0; ov = p0; return v2_norm2(p0); }
                if (t >= 1.0) { ot = 1.0; ov = p1; return v2_norm2(p1); }
                ot = t; ov = v2_add(p0, v2_scale(t, e)); return v2_norm2(ov);
            };
            Vec2 vA, vB; double tA = 0.0, tB = 0.0;
            const double d2A = proj(s0, w, vA, tA);
            const double d2B = proj(s1p, w, vB, tB);
            if (d2A <= d2B) {
                v = vA;
                if (tA <= 0.0) ns = 1;
                else if (tA >= 1.0) { s0 = w; ns = 1; }
                else { s1p = w; ns = 2; }
            } else {
                v = vB;
                if (tB <= 0.0) { s0 = s1p; ns = 1; }
                else if (tB >= 1.0) { s0 = w; ns = 1; }
                else { s0 = s1p; s1p = w; ns = 2; }
            }
        }
    }
    return TriBool::Ambiguous;
}

} // namespace rsa_voxel
