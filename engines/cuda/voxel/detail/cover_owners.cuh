#pragma once

// Bound rotation and construct material-ball and polygon constraints.

#include "grid_view.cuh"
#include "dyadic.cuh"
#include "capsule_contact.cuh"
#include "affine_cover.cuh"

#include <cstdint>

namespace rsa_voxel {

// Rotation linearization parameters for a box t_box (either HalfAngleRational or ThetaAngle):
//   R(t) u = R(tm) u + (t - tm) * omega_m * J * (R(tm) u) + e_2(t),
//   ||e_2(t)|| <= e2_coeff * ||u||,
//   ||R(t) u - R(tm) u|| <= chord_hi * ||u||.
struct RotLinIv {
    IvSinCos cs_mid;
    Iv omega_m;   // d(theta)/d(param) at midpoint: 2/(1+tm^2) for half-angle, 1.0 for theta
    Iv e2_coeff;  // quadratic Taylor remainder factor: 2*ht^2/(1+tmin^2)^(3/2) or 0.5*ht^2
    Iv chord;     // exact chord bound 2*sin(|dtheta|/2)
    double ht;
};

VX_HD VX_INLINE RotLinIv compute_rot_lin_iv(Iv t_box, int chart_sign, bool half_angle_mode, bool is_disk) noexcept {
    RotLinIv r{};
    if (is_disk) {
        r.cs_mid = IvSinCos{Iv(1.0, 1.0), Iv(0.0, 0.0)};
        r.omega_m = Iv(0.0);
        r.e2_coeff = Iv(0.0);
        r.chord = Iv(0.0);
        r.ht = 0.0;
        return r;
    }
    const double tm = t_box.mid();
    const double ht = t_box.radius();
    r.ht = ht;
    if (half_angle_mode) {
        r.cs_mid = rsa_iv::half_angle_sincos(Iv(tm), chart_sign);
        r.omega_m = rsa_iv::div(Iv(2.0), rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tm))));
        const double tmin = t_box.mig();
        const Iv base = rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tmin)));
        const Iv den = rsa_iv::mul(base, rsa_iv::sqrt_iv(base)); // (1 + tmin^2)^(3/2)
        const Iv ht2 = rsa_iv::sqr(Iv(ht));
        r.e2_coeff = rsa_iv::div(rsa_iv::mul(Iv(2.0), ht2), den);
        r.chord = half_angle_rot_chord_iv(t_box);
    } else {
        r.cs_mid = iv_trig::sincos_point_iv(tm);
        r.omega_m = Iv(1.0);
        r.e2_coeff = rsa_iv::mul(Iv(0.5), rsa_iv::sqr(Iv(ht)));
        r.chord = Iv(0.0, rsa_iv::detail::min_nan(2.0, ht));
    }
    return r;
}

// Certified rsa_iv::Iv Material Ball Owner (for Disk/Capsule/rounded pairs, and Disk-Hull arcs!)
// Device code avoids x87 long double.
VX_HD VX_NOINLINE bool build_material_ball_owner_iv(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    const DyadicBoxIv& box,
    const RotLinIv& rlin,
    const DevicePose& p_placed,
    int8_t sx, int8_t sy, double L,
    bool half_angle_mode,
    CoverOwnerIv& owner
) noexcept {
    owner.count = 0;
    owner.pa = pa;
    owner.pb = pb;
    owner.sx = sx;
    owner.sy = sy;
    owner.owner_mode = 0u;

    const IvSinCos cs_b = sh.is_centered_disk
        ? IvSinCos{Iv(1.0), Iv(0.0)}
        : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p_placed.t), p_placed.chart_sign)
                           : iv_trig::sincos_point_iv(p_placed.t));

    // Extract local cores (at most 2 endpoints for Capsule, 1 for Disk/Arc) and radii
    double ax0 = 0.0, ay0 = 0.0, ax1 = 0.0, ay1 = 0.0, ra = 0.0;
    double bx0 = 0.0, by0 = 0.0, bx1 = 0.0, by1 = 0.0, rb = 0.0;
    bool a_seg = false, b_seg = false;

    if (sh.mode == ShapeMode::ArcSpline) {
        if (pa == 0xFFFFu || pb == 0xFFFFu) {
            ra = sh.is_centered_disk ? sh.arc_rad[0] : sh.r_in;
            rb = ra;
        } else if (sh.is_disk_hull && pa < static_cast<uint16_t>(sh.n_arcs) && pb < static_cast<uint16_t>(sh.n_arcs)) {
            ax0 = sh.arc_cx[pa]; ay0 = sh.arc_cy[pa]; ra = sh.arc_rad[pa];
            bx0 = sh.arc_cx[pb]; by0 = sh.arc_cy[pb]; rb = sh.arc_rad[pb];
        } else {
            return false;
        }
    } else {
        const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
        const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
        ra = sh.prim_r[pa];
        rb = sh.prim_r[pb];
        if (ra + rb <= 0.0) return false;
        if (ka == PrimKind::Disk) {
            ax0 = sh.prim_x0[pa]; ay0 = sh.prim_y0[pa];
        } else if (ka == PrimKind::Capsule) {
            ax0 = sh.prim_x0[pa]; ay0 = sh.prim_y0[pa];
            ax1 = sh.prim_x1[pa]; ay1 = sh.prim_y1[pa];
            a_seg = true;
        } else {
            return false;
        }
        if (kb == PrimKind::Disk) {
            bx0 = sh.prim_x0[pb]; by0 = sh.prim_y0[pb];
        } else if (kb == PrimKind::Capsule) {
            bx0 = sh.prim_x0[pb]; by0 = sh.prim_y0[pb];
            bx1 = sh.prim_x1[pb]; by1 = sh.prim_y1[pb];
            b_seg = true;
        } else {
            return false;
        }
    }

    const Iv R = rsa_iv::add(Iv(ra), Iv(rb));
    if (R.lo <= 0.0) return false;

    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv shift_x = rsa_iv::add(rsa_iv::sub(Iv(p_placed.x), Iv(xm)),
                                   rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
    const Iv shift_y = rsa_iv::add(rsa_iv::sub(Iv(p_placed.y), Iv(ym)),
                                   rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));

    // Choose witness convex parameters (lam_a, lam_b) in [0, 1] at midpoint (never trusted — only proposes points in cores!)
    double lam_a = 0.0, lam_b = 0.0;
    if (a_seg || b_seg) {
        const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
        const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
        const double sxm = shift_x.mid(), sym = shift_y.mid();
        const Vec2 A0 = v2_rot({ax0, ay0}, cm1, sm1);
        const Vec2 A1 = a_seg ? v2_rot({ax1, ay1}, cm1, sm1) : A0;
        const Vec2 B0 = v2_add(v2_rot({bx0, by0}, cm2, sm2), {sxm, sym});
        const Vec2 B1 = b_seg ? v2_add(v2_rot({bx1, by1}, cm2, sm2), {sxm, sym}) : B0;
        double best_d2 = 1e300;
        auto try_uv = [&](double u, double v) noexcept {
            if (u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
            const double px = A0.x + u * (A1.x - A0.x);
            const double py = A0.y + u * (A1.y - A0.y);
            const double qx = B0.x + v * (B1.x - B0.x);
            const double qy = B0.y + v * (B1.y - B0.y);
            const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
            if (d2 < best_d2) { best_d2 = d2; lam_a = u; lam_b = v; }
        };
        const Vec2 ea = v2_sub(A1, A0), eb = v2_sub(B1, B0);
        const double eaa = v2_norm2(ea), ebb = v2_norm2(eb);
        if (a_seg && b_seg) {
            const double det = v2_cross(ea, eb);
            if (rsa_iv::detail::abs_d(det) > 1e-30) {
                const Vec2 w = v2_sub(B0, A0);
                const double u = v2_cross(w, eb) / det;
                const double v = v2_cross(w, ea) / det;
                if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) try_uv(u, v);
            }
        }
        if (b_seg && ebb > 0.0) {
            try_uv(0.0, v2_dot(v2_sub(A0, B0), eb) / ebb);
            if (a_seg) try_uv(1.0, v2_dot(v2_sub(A1, B0), eb) / ebb);
        } else {
            try_uv(0.0, 0.0);
            if (a_seg) try_uv(1.0, 0.0);
        }
        if (a_seg && eaa > 0.0) {
            try_uv(v2_dot(v2_sub(B0, A0), ea) / eaa, 0.0);
            if (b_seg) try_uv(v2_dot(v2_sub(B1, A0), ea) / eaa, 1.0);
        }
    }

    // Certified Iv enclosures of the two local material points U_a in C_a, U_b in C_b
    const IvVec2 Ua = a_seg ? iv_seg_point(IvVec2{Iv(ax0), Iv(ay0)}, IvVec2{Iv(ax1), Iv(ay1)}, lam_a)
                            : IvVec2{Iv(ax0), Iv(ay0)};
    const IvVec2 Ub = b_seg ? iv_seg_point(IvVec2{Iv(bx0), Iv(by0)}, IvVec2{Iv(bx1), Iv(by1)}, lam_b)
                            : IvVec2{Iv(bx0), Iv(by0)};

    const IvVec2 pa_rot = rsa_iv::rotate_point_iv(Ua.x, Ua.y, rlin.cs_mid.c, rlin.cs_mid.s);
    const IvVec2 pb_rot = rsa_iv::rotate_point_iv(Ub.x, Ub.y, cs_b.c, cs_b.s);
    const IvVec2 d0{rsa_iv::sub(rsa_iv::add(shift_x, pb_rot.x), pa_rot.x),
                    rsa_iv::sub(rsa_iv::add(shift_y, pb_rot.y), pa_rot.y)};

    // Velocity v_t = omega_m * (-pa_rot.y, +pa_rot.x)
    const IvVec2 vt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(pa_rot.y)),
                    rsa_iv::mul(rlin.omega_m, pa_rot.x)};
    const Iv lever = rsa_iv::hypot_iv(Ua.x, Ua.y);
    const Iv E2 = rsa_iv::mul(rlin.e2_coeff, lever);
    const Iv R_eff = rsa_iv::sub(R, E2);
    if (R_eff.lo <= 0.0) return false;

    const Iv step_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
    const Iv step_t = rsa_iv::mul(Iv(rlin.ht), rsa_iv::mul(rlin.omega_m, lever));
    const Iv L_max = rsa_iv::add(step_xy, step_t);

    const Iv d0_sq = rsa_iv::add(rsa_iv::sqr(d0.x), rsa_iv::sqr(d0.y));
    const Iv M_iv = rsa_iv::sub(rsa_iv::sub(rsa_iv::sqr(Iv(R_eff.lo)), d0_sq), rsa_iv::sqr(L_max));
    const Iv Nx_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.x, Iv(hx)));
    const Iv Ny_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.y, Iv(hy)));
    const Iv d0_dot_vt = rsa_iv::add(rsa_iv::mul(d0.x, vt.x), rsa_iv::mul(d0.y, vt.y));
    const Iv Nt_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0_dot_vt, Iv(rlin.ht)));

    return add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv);
}

// Certified rsa_iv::Iv Polygon-Polygon Owner (for Mode B Poly-Poly, r >= 0; works with r==0 exact!)
VX_HD VX_NOINLINE bool build_polygon_owner_iv(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    const DyadicBoxIv& box,
    const RotLinIv& rlin,
    const DevicePose& p_placed,
    int8_t sx, int8_t sy, double L,
    bool half_angle_mode,
    CoverOwnerIv& owner
) noexcept {
    owner.count = 0;
    owner.pa = pa;
    owner.pb = pb;
    owner.sx = sx;
    owner.sy = sy;
    owner.owner_mode = 1u;

    if (sh.mode != ShapeMode::PrimitiveUnion) return false;
    if (static_cast<PrimKind>(sh.prim_kind[pa]) != PrimKind::Poly ||
        static_cast<PrimKind>(sh.prim_kind[pb]) != PrimKind::Poly) {
        return false;
    }
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const int oa = static_cast<int>(sh.prim_voff[pa]);
    const int ob = static_cast<int>(sh.prim_voff[pb]);
    const double rsum = sh.prim_r[pa] + sh.prim_r[pb];
    // For unrounded convex polygons (rsum == 0), exact unnormalized edge normals have ZERO rounding error!
    // For rounded polygons (rsum > 0), also valid as inner polygon core (still 100% sound lower bound!).
    (void)rsum;

    const IvSinCos cs_b = half_angle_mode
        ? rsa_iv::half_angle_sincos(Iv(p_placed.t), p_placed.chart_sign)
        : iv_trig::sincos_point_iv(p_placed.t);

    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv shift_x = rsa_iv::add(rsa_iv::sub(Iv(p_placed.x), Iv(xm)),
                                   rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
    const Iv shift_y = rsa_iv::add(rsa_iv::sub(Iv(p_placed.y), Iv(ym)),
                                   rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));

    const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
    const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
    const Iv hxy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));

    // Helper: pick best support vertex index of A or B at midpoint (only chooses a valid vertex!)
    auto pick_va_idx = [&](double ux, double uy) noexcept -> int {
        double best = -1e300; int bi = 0;
        for (int i = 0; i < nva; ++i) {
            const Vec2 rv = v2_rot({sh.poly_vx[oa + i], sh.poly_vy[oa + i]}, cm1, sm1);
            const double val = rv.x * ux + rv.y * uy;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };
    auto pick_vb_idx = [&](double ux, double uy) noexcept -> int {
        double best = -1e300; int bi = 0;
        for (int i = 0; i < nvb; ++i) {
            const Vec2 rv = v2_rot({sh.poly_vx[ob + i], sh.poly_vy[ob + i]}, cm2, sm2);
            const double val = rv.x * ux + rv.y * uy;
            if (val > best) { best = val; bi = i; }
        }
        return bi;
    };

    // 1. Rotating edge normals of A: u_local = -(dy, -dx) = (-dy, +dx) = inward normal of A
    for (int i = 0; i < nva; ++i) {
        const int i2 = (i + 1 == nva) ? 0 : (i + 1);
        const Iv vx0(sh.poly_vx[oa + i]), vy0(sh.poly_vy[oa + i]);
        const Iv vx1(sh.poly_vx[oa + i2]), vy1(sh.poly_vy[oa + i2]);
        // Exact unnormalized inward normal of A in local frame: n_in = (-(vy1 - vy0), +(vx1 - vx0))
        const Iv nloc_x = rsa_iv::sub(vy0, vy1);
        const Iv nloc_y = rsa_iv::sub(vx1, vx0);
        const Iv n_norm = rsa_iv::hypot_iv(nloc_x, nloc_y);
        if (n_norm.lo <= 0.0) return false;

        // Rotate into world frame at midpoint: u_mid = R(tm) n_in
        const IvVec2 u_mid = rsa_iv::rotate_point_iv(nloc_x, nloc_y, rlin.cs_mid.c, rlin.cs_mid.s);
        // Constant term: u(t) . (-R(t) v_a[i]) = -n_in . v_a[i]
        const Iv const_a = rsa_iv::neg(rsa_iv::add(rsa_iv::mul(nloc_x, vx0), rsa_iv::mul(nloc_y, vy0)));

        // Pick support vertex of B along u_mid
        const int kb = pick_vb_idx(u_mid.x.mid(), u_mid.y.mid());
        const IvVec2 vb_rot = rsa_iv::rotate_point_iv(Iv(sh.poly_vx[ob + kb]), Iv(sh.poly_vy[ob + kb]), cs_b.c, cs_b.s);
        const IvVec2 W{rsa_iv::add(shift_x, vb_rot.x), rsa_iv::add(shift_y, vb_rot.y)};

        // Linearization: u(t) . (W - (hx zx, hy zy)) + const_a
        //   u'(tm) = omega_m * (-u_mid.y, u_mid.x)
        const IvVec2 u_dt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(u_mid.y)),
                          rsa_iv::mul(rlin.omega_m, u_mid.x)};
        const Iv W_norm = rsa_iv::hypot_iv(W.x, W.y);
        const Iv rem_rot = rsa_iv::mul(rsa_iv::mul(rlin.e2_coeff, n_norm), W_norm);
        const Iv rem_cross = rsa_iv::mul(rsa_iv::mul(rlin.chord, n_norm), hxy);
        const Iv M0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(u_mid.x, W.x), rsa_iv::mul(u_mid.y, W.y)), const_a);
        const Iv M_iv = rsa_iv::sub(rsa_iv::sub(M0, rem_rot), rem_cross);
        const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(u_mid.x), Iv(hx));
        const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(u_mid.y), Iv(hy));
        const Iv Nt_iv = rsa_iv::mul(Iv(rlin.ht), rsa_iv::add(rsa_iv::mul(u_dt.x, W.x), rsa_iv::mul(u_dt.y, W.y)));

        if (!add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
    }

    // 2. Fixed outward edge normals of B: m_world = R(tb) (dy, -dx)
    for (int j = 0; j < nvb; ++j) {
        const int j2 = (j + 1 == nvb) ? 0 : (j + 1);
        const Iv vx0(sh.poly_vx[ob + j]), vy0(sh.poly_vy[ob + j]);
        const Iv vx1(sh.poly_vx[ob + j2]), vy1(sh.poly_vy[ob + j2]);
        const Iv mloc_x = rsa_iv::sub(vy1, vy0);
        const Iv mloc_y = rsa_iv::sub(vx0, vx1);
        const Iv m_norm = rsa_iv::hypot_iv(mloc_x, mloc_y);
        if (m_norm.lo <= 0.0) return false;

        const IvVec2 m_w = rsa_iv::rotate_point_iv(mloc_x, mloc_y, cs_b.c, cs_b.s);
        const IvVec2 vb_rot = rsa_iv::rotate_point_iv(vx0, vy0, cs_b.c, cs_b.s);

        // Pick support vertex of A maximizing (-m_w) . R(tm) v_a[k]
        const int ka = pick_va_idx(-m_w.x.mid(), -m_w.y.mid());
        const Iv lva_x(sh.poly_vx[oa + ka]), lva_y(sh.poly_vy[oa + ka]);
        const IvVec2 va_rot = rsa_iv::rotate_point_iv(lva_x, lva_y, rlin.cs_mid.c, rlin.cs_mid.s);
        const IvVec2 va_dt{rsa_iv::mul(rlin.omega_m, rsa_iv::neg(va_rot.y)),
                           rsa_iv::mul(rlin.omega_m, va_rot.x)};
        const Iv lever = rsa_iv::hypot_iv(lva_x, lva_y);

        const IvVec2 diff{rsa_iv::sub(rsa_iv::add(shift_x, vb_rot.x), va_rot.x),
                          rsa_iv::sub(rsa_iv::add(shift_y, vb_rot.y), va_rot.y)};
        const Iv rem_rot = rsa_iv::mul(m_norm, rsa_iv::mul(rlin.e2_coeff, lever));
        const Iv M0 = rsa_iv::add(rsa_iv::mul(m_w.x, diff.x), rsa_iv::mul(m_w.y, diff.y));
        const Iv M_iv = rsa_iv::sub(M0, rem_rot);
        const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(m_w.x), Iv(hx));
        const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(m_w.y), Iv(hy));
        const Iv Nt_iv = rsa_iv::mul(Iv(rlin.ht), rsa_iv::neg(rsa_iv::add(rsa_iv::mul(m_w.x, va_dt.x),
                                                                          rsa_iv::mul(m_w.y, va_dt.y))));

        if (!add_cover_plane_iv(owner, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
    }
    return true;
}

} // namespace rsa_voxel
