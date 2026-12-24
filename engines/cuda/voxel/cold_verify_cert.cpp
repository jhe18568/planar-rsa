// ============================================================================
// GPU-STRICT-2D: Standalone Independent C++20 Cold Verifier (cold_verify_cert)
//
// ZERO Python! ZERO trust in GPU solver! Does NOT include voxel_strict_kernels.cuh!
// Independently verifies every binary *.rsa_cert file:
//   1. FIPS 180-4 SHA-256 integrity + Shape2D & pose domain sanity;
//   2. Exhaustive pairwise zero-overlap audit on ALL placed particles
//      (strict rsa_iv::Iv + exact cpp_rational / 256-bit MPFR);
//   3. Exact 100% partition & coverage of T_L^2 x ([-1, 1] x charts)
//      (exact cpp_rational volume sum == n_charts AND O(N log N) exact recursive
//       dyadic partition check proving 0 gaps and 0 overlapping leaves);
//   4. Independent leaf-by-leaf witness check in strict FE_UPWARD rsa_iv::Iv
//      and exact cpp_rational / 256-bit MPFR for SingleOwner, FourCornerConvex,
//      MultiBodyFarkas, and ExactRationalFallback!
//
// Compile:
//   g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -pthread
//       -Wall -Wextra -Werror cold_verify_cert.cpp -lgmp -lmpfr -o cold_verify_cert
// ============================================================================

#include "exact_fallback_gmp.hpp"
#include "voxel_geometry.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include "voxel_host_threads.hpp"
#include <vector>

namespace cold_verifier {

using rsa_iv::Iv;
using rsa_iv::IvSinCos;
using rsa_iv::IvVec2;
using rsa_voxel::CertHeader;
using rsa_voxel::CertLeaf;
using rsa_voxel::CertPose;
using rsa_voxel::DyadicBoxIv;
using rsa_voxel::PrimKind;
using rsa_voxel::Shape2D;
using rsa_voxel::ShapeMode;
using rsa_voxel::TriBool;
using rsa_voxel::Vec2;
using rsa_voxel::WitnessKind;

// ============================================================================
// Independent Certified Affine Farkas Cut Builders (No dependency on solver!)
// ============================================================================

struct ColdPlane {
    double nx, ny, nt, m;
};

struct ColdOwner {
    ColdPlane cuts[4];
    int count = 0;
};

inline bool cold_add_plane(ColdOwner& ow, Iv M_iv, Iv Nx_iv, Iv Ny_iv, Iv Nt_iv) noexcept {
    if (M_iv.is_nan() || Nx_iv.is_nan() || Ny_iv.is_nan() || Nt_iv.is_nan()) return false;
    if (!M_iv.is_finite() || !Nx_iv.is_finite() || !Ny_iv.is_finite() || !Nt_iv.is_finite()) return false;

    const double nx = Nx_iv.mid();
    const double ny = Ny_iv.mid();
    const double nt = Nt_iv.mid();
    const double rad = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(Nx_iv.radius(), Ny_iv.radius()),
        Nt_iv.radius());
    const double m_cert = rsa_iv::detail::sub_rd(M_iv.lo, rad);
    const double rng_hi = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(rsa_iv::detail::abs_d(nx), rsa_iv::detail::abs_d(ny)),
        rsa_iv::detail::abs_d(nt));

    if (m_cert > rng_hi) return true;
    if (rsa_iv::detail::add_ru(m_cert, rng_hi) <= 0.0) return false;
    if (ow.count >= 4) return false;

    double scale = rsa_iv::detail::abs_d(nx);
    if (rsa_iv::detail::abs_d(ny) > scale) scale = rsa_iv::detail::abs_d(ny);
    if (rsa_iv::detail::abs_d(nt) > scale) scale = rsa_iv::detail::abs_d(nt);
    if (!(scale > 0.0)) return false;

    const Iv inv_s = rsa_iv::div(Iv(1.0), Iv(scale));
    const Iv snx = rsa_iv::mul(Iv(nx), inv_s);
    const Iv sny = rsa_iv::mul(Iv(ny), inv_s);
    const Iv snt = rsa_iv::mul(Iv(nt), inv_s);
    const Iv sm  = rsa_iv::mul(Iv(m_cert), inv_s);
    const double srad = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(snx.radius(), sny.radius()),
        snt.radius());
    const double fm = rsa_iv::detail::sub_rd(sm.lo, srad);
    if (!rsa_iv::detail::isfinite_d(fm)) return false;

    ow.cuts[ow.count++] = ColdPlane{snx.mid(), sny.mid(), snt.mid(), fm};
    return true;
}

inline bool cold_check_farkas_weights(const ColdPlane* const* p, const double* w, int k) noexcept {
    if (k < 2 || k > 4) return false;
    Iv M_sum(0.0), X_sum(0.0), Y_sum(0.0), T_sum(0.0);
    double sum_w = 0.0;
    for (int i = 0; i < k; ++i) {
        if (!(w[i] >= 0.0) || !rsa_iv::detail::isfinite_d(w[i])) return false;
        sum_w += w[i];
        const Iv iw(w[i]);
        M_sum = rsa_iv::add(M_sum, rsa_iv::mul(iw, Iv(p[i]->m)));
        X_sum = rsa_iv::add(X_sum, rsa_iv::mul(iw, Iv(p[i]->nx)));
        Y_sum = rsa_iv::add(Y_sum, rsa_iv::mul(iw, Iv(p[i]->ny)));
        T_sum = rsa_iv::add(T_sum, rsa_iv::mul(iw, Iv(p[i]->nt)));
    }
    if (!(sum_w > 0.0)) return false;
    const Iv rhs = rsa_iv::add(rsa_iv::add(rsa_iv::abs_iv(X_sum), rsa_iv::abs_iv(Y_sum)),
                               rsa_iv::abs_iv(T_sum));
    return M_sum.lo > rhs.hi;
}

inline double cold_det3(const ColdPlane& a, const ColdPlane& b, const ColdPlane& c) noexcept {
    return a.nx * (b.ny * c.nt - b.nt * c.ny) +
           a.ny * (b.nt * c.nx - b.nx * c.nt) +
           a.nt * (b.nx * c.ny - b.ny * c.nx);
}

inline bool cold_pos_comb_try(const ColdPlane* const* p, const double* raw_w, int k) noexcept {
    const double sgn = (raw_w[0] >= 0.0) ? 1.0 : -1.0;
    double w[4]{0.0, 0.0, 0.0, 0.0};
    double mx = 0.0;
    for (int i = 0; i < k; ++i) {
        const double wi = sgn * raw_w[i];
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        if (wi > mx) mx = wi;
        w[i] = wi;
    }
    if (!(mx > 0.0)) return false;
    for (int i = 0; i < k; ++i) w[i] /= mx;
    return cold_check_farkas_weights(p, w, k);
}

inline bool cold_contradiction(const ColdPlane* const* sel, int depth) noexcept {
    const ColdPlane* d = sel[depth - 1];
    for (int i = 0; i + 1 < depth; ++i) {
        const ColdPlane* a = sel[i];
        const ColdPlane* p2[2] = {a, d};
        const double an[3] = {a->nx, a->ny, a->nt};
        const double dn[3] = {d->nx, d->ny, d->nt};
        for (int h = 0; h < 3; ++h) {
            const double w[2] = {dn[h], -an[h]};
            if (cold_pos_comb_try(p2, w, 2)) return true;
        }
        {
            const double w[2] = {1.0, 1.0};
            if (cold_pos_comb_try(p2, w, 2)) return true;
        }
        for (int j = i + 1; j + 1 < depth; ++j) {
            const ColdPlane* b = sel[j];
            const ColdPlane* p3[3] = {a, b, d};
            const double bn[3] = {b->nx, b->ny, b->nt};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[3] = {
                    bn[u] * dn[v] - bn[v] * dn[u],
                    dn[u] * an[v] - dn[v] * an[u],
                    an[u] * bn[v] - an[v] * bn[u]
                };
                if (cold_pos_comb_try(p3, w, 3)) return true;
            }
            for (int l = j + 1; l + 1 < depth; ++l) {
                const ColdPlane* c = sel[l];
                const ColdPlane* p4[4] = {a, b, c, d};
                const double w[4] = {
                    cold_det3(*b, *c, *d), -cold_det3(*a, *c, *d),
                    cold_det3(*a, *b, *d), -cold_det3(*a, *b, *c)
                };
                if (cold_pos_comb_try(p4, w, 4)) return true;
            }
        }
    }
    return false;
}

inline bool cold_all_failures_excluded(const ColdOwner* ow, int n) noexcept {
    if (n < 2 || n > 4) return false;
    for (int i = 0; i < n; ++i) {
        if (ow[i].count <= 0 || ow[i].count > 4) return false;
    }
    const ColdPlane* sel[4];
    int budget = 128;
    for (int k0 = 0; k0 < ow[0].count; ++k0) {
        sel[0] = &ow[0].cuts[k0];
        for (int k1 = 0; k1 < ow[1].count; ++k1) {
            if (--budget < 0) return false;
            sel[1] = &ow[1].cuts[k1];
            if (cold_contradiction(sel, 2)) continue;
            if (n == 2) return false;
            for (int k2 = 0; k2 < ow[2].count; ++k2) {
                if (--budget < 0) return false;
                sel[2] = &ow[2].cuts[k2];
                if (cold_contradiction(sel, 3)) continue;
                if (n == 3) return false;
                for (int k3 = 0; k3 < ow[3].count; ++k3) {
                    if (--budget < 0) return false;
                    sel[3] = &ow[3].cuts[k3];
                    if (!cold_contradiction(sel, 4)) return false;
                }
            }
        }
    }
    return true;
}

inline bool cold_build_owner(
    const Shape2D& sh,
    const DyadicBoxIv& box,
    const CertPose& p,
    int8_t sx, int8_t sy,
    uint16_t pa, uint16_t pb,
    uint8_t owner_mode,
    double L,
    ColdOwner& out_ow
) noexcept {
    out_ow.count = 0;
    const bool is_disk = (sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
    const double hx = box.x.radius(), hy = box.y.radius(), ht = is_disk ? 0.0 : box.t.radius();
    const IvSinCos cs_m = is_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(tm), box.chart_sign);
    const IvSinCos cs_b = is_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign);
    const Iv omega_m = is_disk ? Iv(0.0) : rsa_iv::div(Iv(2.0), rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tm))));
    Iv e2_coeff(0.0);
    Iv chord(0.0);
    if (!is_disk) {
        const double tmin = box.t.mig();
        const Iv base = rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tmin)));
        const Iv den = rsa_iv::mul(base, rsa_iv::sqrt_iv(base));
        e2_coeff = rsa_iv::div(rsa_iv::mul(Iv(2.0), rsa_iv::sqr(Iv(ht))), den);
        chord = rsa_voxel::half_angle_rot_chord_iv(box.t);
    }

    const Iv shift_x = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xm)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
    const Iv shift_y = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ym)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));

    if (owner_mode == 0u) {
        // Material ball owner
        double ax0 = 0.0, ay0 = 0.0, ax1 = 0.0, ay1 = 0.0, ra = 0.0;
        double bx0 = 0.0, by0 = 0.0, bx1 = 0.0, by1 = 0.0, rb = 0.0;
        bool a_seg = false, b_seg = false;
        if (sh.mode == ShapeMode::ArcSpline) {
            if (pa == 0xFFFFu || pb == 0xFFFFu) {
                ra = is_disk ? sh.arc_rad[0] : sh.r_in;
                rb = ra;
            } else if (sh.is_disk_hull && pa < static_cast<uint16_t>(sh.n_arcs) && pb < static_cast<uint16_t>(sh.n_arcs)) {
                ax0 = sh.arc_cx[pa]; ay0 = sh.arc_cy[pa]; ra = sh.arc_rad[pa];
                bx0 = sh.arc_cx[pb]; by0 = sh.arc_cy[pb]; rb = sh.arc_rad[pb];
            } else {
                return false;
            }
        } else {
            if (pa >= static_cast<uint16_t>(sh.n_prims) || pb >= static_cast<uint16_t>(sh.n_prims)) return false;
            const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
            const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
            if (ka == PrimKind::Poly || kb == PrimKind::Poly) return false;
            ra = sh.prim_r[pa]; rb = sh.prim_r[pb];
            ax0 = sh.prim_x0[pa]; ay0 = sh.prim_y0[pa];
            if (ka == PrimKind::Capsule) { ax1 = sh.prim_x1[pa]; ay1 = sh.prim_y1[pa]; a_seg = true; }
            bx0 = sh.prim_x0[pb]; by0 = sh.prim_y0[pb];
            if (kb == PrimKind::Capsule) { bx1 = sh.prim_x1[pb]; by1 = sh.prim_y1[pb]; b_seg = true; }
        }
        const Iv R = rsa_iv::add(Iv(ra), Iv(rb));
        if (R.lo <= 0.0) return false;

        double lam_a = 0.0, lam_b = 0.0;
        if (a_seg || b_seg) {
            const double cm1 = cs_m.c.mid(), sm1 = cs_m.s.mid();
            const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
            const Vec2 A0 = rsa_voxel::v2_rot({ax0, ay0}, cm1, sm1);
            const Vec2 A1 = a_seg ? rsa_voxel::v2_rot({ax1, ay1}, cm1, sm1) : A0;
            const Vec2 B0 = rsa_voxel::v2_add(rsa_voxel::v2_rot({bx0, by0}, cm2, sm2), {shift_x.mid(), shift_y.mid()});
            const Vec2 B1 = b_seg ? rsa_voxel::v2_add(rsa_voxel::v2_rot({bx1, by1}, cm2, sm2), {shift_x.mid(), shift_y.mid()}) : B0;
            double best_d2 = 1e300;
            auto try_uv = [&](double u, double v) noexcept {
                if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
                if (v < 0.0) v = 0.0; else if (v > 1.0) v = 1.0;
                const double px = A0.x + u * (A1.x - A0.x), py = A0.y + u * (A1.y - A0.y);
                const double qx = B0.x + v * (B1.x - B0.x), qy = B0.y + v * (B1.y - B0.y);
                const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
                if (d2 < best_d2) { best_d2 = d2; lam_a = u; lam_b = v; }
            };
            const Vec2 ea = rsa_voxel::v2_sub(A1, A0), eb = rsa_voxel::v2_sub(B1, B0);
            const double eaa = rsa_voxel::v2_norm2(ea), ebb = rsa_voxel::v2_norm2(eb);
            if (a_seg && b_seg) {
                const double det = rsa_voxel::v2_cross(ea, eb);
                if (rsa_iv::detail::abs_d(det) > 1e-30) {
                    const Vec2 w = rsa_voxel::v2_sub(B0, A0);
                    const double u = rsa_voxel::v2_cross(w, eb) / det;
                    const double v = rsa_voxel::v2_cross(w, ea) / det;
                    if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) try_uv(u, v);
                }
            }
            if (b_seg && ebb > 0.0) {
                try_uv(0.0, rsa_voxel::v2_dot(rsa_voxel::v2_sub(A0, B0), eb) / ebb);
                if (a_seg) try_uv(1.0, rsa_voxel::v2_dot(rsa_voxel::v2_sub(A1, B0), eb) / ebb);
            } else {
                try_uv(0.0, 0.0);
                if (a_seg) try_uv(1.0, 0.0);
            }
            if (a_seg && eaa > 0.0) {
                try_uv(rsa_voxel::v2_dot(rsa_voxel::v2_sub(B0, A0), ea) / eaa, 0.0);
                if (b_seg) try_uv(rsa_voxel::v2_dot(rsa_voxel::v2_sub(B1, A0), ea) / eaa, 1.0);
            }
        }

        const IvVec2 Ua = a_seg ? rsa_voxel::iv_seg_point(IvVec2{Iv(ax0), Iv(ay0)}, IvVec2{Iv(ax1), Iv(ay1)}, lam_a)
                                : IvVec2{Iv(ax0), Iv(ay0)};
        const IvVec2 Ub = b_seg ? rsa_voxel::iv_seg_point(IvVec2{Iv(bx0), Iv(by0)}, IvVec2{Iv(bx1), Iv(by1)}, lam_b)
                                : IvVec2{Iv(bx0), Iv(by0)};
        const IvVec2 pa_r = rsa_iv::rotate_point_iv(Ua.x, Ua.y, cs_m.c, cs_m.s);
        const IvVec2 pb_r = rsa_iv::rotate_point_iv(Ub.x, Ub.y, cs_b.c, cs_b.s);
        const IvVec2 d0{rsa_iv::sub(rsa_iv::add(shift_x, pb_r.x), pa_r.x),
                        rsa_iv::sub(rsa_iv::add(shift_y, pb_r.y), pa_r.y)};
        const IvVec2 vt{rsa_iv::mul(omega_m, rsa_iv::neg(pa_r.y)), rsa_iv::mul(omega_m, pa_r.x)};
        const Iv lever = rsa_iv::hypot_iv(Ua.x, Ua.y);
        const Iv R_eff = rsa_iv::sub(R, rsa_iv::mul(e2_coeff, lever));
        if (R_eff.lo <= 0.0) return false;
        const Iv L_max = rsa_iv::add(rsa_iv::hypot_iv(Iv(hx), Iv(hy)),
                                     rsa_iv::mul(Iv(ht), rsa_iv::mul(omega_m, lever)));
        const Iv d0_sq = rsa_iv::add(rsa_iv::sqr(d0.x), rsa_iv::sqr(d0.y));
        const Iv M_iv = rsa_iv::sub(rsa_iv::sub(rsa_iv::sqr(Iv(R_eff.lo)), d0_sq), rsa_iv::sqr(L_max));
        const Iv Nx_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.x, Iv(hx)));
        const Iv Ny_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(d0.y, Iv(hy)));
        const Iv Nt_iv = rsa_iv::mul(Iv(2.0), rsa_iv::mul(rsa_iv::add(rsa_iv::mul(d0.x, vt.x), rsa_iv::mul(d0.y, vt.y)), Iv(ht)));
        return cold_add_plane(out_ow, M_iv, Nx_iv, Ny_iv, Nt_iv);
    }

    if (owner_mode == 1u) {
        if (sh.mode != ShapeMode::PrimitiveUnion) return false;
        if (pa >= static_cast<uint16_t>(sh.n_prims) || pb >= static_cast<uint16_t>(sh.n_prims)) return false;
        if (static_cast<PrimKind>(sh.prim_kind[pa]) != PrimKind::Poly ||
            static_cast<PrimKind>(sh.prim_kind[pb]) != PrimKind::Poly) return false;
        const int nva = static_cast<int>(sh.prim_nv[pa]);
        const int nvb = static_cast<int>(sh.prim_nv[pb]);
        const int oa = static_cast<int>(sh.prim_voff[pa]);
        const int ob = static_cast<int>(sh.prim_voff[pb]);
        const double cm1 = cs_m.c.mid(), sm1 = cs_m.s.mid();
        const double cm2 = cs_b.c.mid(), sm2 = cs_b.s.mid();
        const Iv hxy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));

        auto pick_va = [&](double ux, double uy) noexcept -> int {
            double best = -1e300; int bi = 0;
            for (int i = 0; i < nva; ++i) {
                const Vec2 rv = rsa_voxel::v2_rot({sh.poly_vx[oa + i], sh.poly_vy[oa + i]}, cm1, sm1);
                const double val = rv.x * ux + rv.y * uy;
                if (val > best) { best = val; bi = i; }
            }
            return bi;
        };
        auto pick_vb = [&](double ux, double uy) noexcept -> int {
            double best = -1e300; int bi = 0;
            for (int i = 0; i < nvb; ++i) {
                const Vec2 rv = rsa_voxel::v2_rot({sh.poly_vx[ob + i], sh.poly_vy[ob + i]}, cm2, sm2);
                const double val = rv.x * ux + rv.y * uy;
                if (val > best) { best = val; bi = i; }
            }
            return bi;
        };

        for (int i = 0; i < nva; ++i) {
            const int i2 = (i + 1 == nva) ? 0 : (i + 1);
            const Iv vx0(sh.poly_vx[oa + i]), vy0(sh.poly_vy[oa + i]);
            const Iv vx1(sh.poly_vx[oa + i2]), vy1(sh.poly_vy[oa + i2]);
            const Iv nloc_x = rsa_iv::sub(vy0, vy1), nloc_y = rsa_iv::sub(vx1, vx0);
            const Iv n_norm = rsa_iv::hypot_iv(nloc_x, nloc_y);
            if (n_norm.lo <= 0.0) return false;
            const IvVec2 u_mid = rsa_iv::rotate_point_iv(nloc_x, nloc_y, cs_m.c, cs_m.s);
            const Iv const_a = rsa_iv::neg(rsa_iv::add(rsa_iv::mul(nloc_x, vx0), rsa_iv::mul(nloc_y, vy0)));
            const int kb = pick_vb(u_mid.x.mid(), u_mid.y.mid());
            const IvVec2 vb_r = rsa_iv::rotate_point_iv(Iv(sh.poly_vx[ob + kb]), Iv(sh.poly_vy[ob + kb]), cs_b.c, cs_b.s);
            const IvVec2 W{rsa_iv::add(shift_x, vb_r.x), rsa_iv::add(shift_y, vb_r.y)};
            const IvVec2 u_dt{rsa_iv::mul(omega_m, rsa_iv::neg(u_mid.y)), rsa_iv::mul(omega_m, u_mid.x)};
            const Iv rem_rot = rsa_iv::mul(rsa_iv::mul(e2_coeff, n_norm), rsa_iv::hypot_iv(W.x, W.y));
            const Iv rem_cr = rsa_iv::mul(rsa_iv::mul(chord, n_norm), hxy);
            const Iv M_iv = rsa_iv::sub(rsa_iv::sub(rsa_iv::add(rsa_iv::add(rsa_iv::mul(u_mid.x, W.x), rsa_iv::mul(u_mid.y, W.y)), const_a), rem_rot), rem_cr);
            const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(u_mid.x), Iv(hx));
            const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(u_mid.y), Iv(hy));
            const Iv Nt_iv = rsa_iv::mul(Iv(ht), rsa_iv::add(rsa_iv::mul(u_dt.x, W.x), rsa_iv::mul(u_dt.y, W.y)));
            if (!cold_add_plane(out_ow, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
        }
        for (int j = 0; j < nvb; ++j) {
            const int j2 = (j + 1 == nvb) ? 0 : (j + 1);
            const Iv vx0(sh.poly_vx[ob + j]), vy0(sh.poly_vy[ob + j]);
            const Iv vx1(sh.poly_vx[ob + j2]), vy1(sh.poly_vy[ob + j2]);
            const Iv mloc_x = rsa_iv::sub(vy1, vy0), mloc_y = rsa_iv::sub(vx0, vx1);
            const Iv m_norm = rsa_iv::hypot_iv(mloc_x, mloc_y);
            if (m_norm.lo <= 0.0) return false;
            const IvVec2 m_w = rsa_iv::rotate_point_iv(mloc_x, mloc_y, cs_b.c, cs_b.s);
            const IvVec2 vb_r = rsa_iv::rotate_point_iv(vx0, vy0, cs_b.c, cs_b.s);
            const int ka = pick_va(-m_w.x.mid(), -m_w.y.mid());
            const Iv lva_x(sh.poly_vx[oa + ka]), lva_y(sh.poly_vy[oa + ka]);
            const IvVec2 va_r = rsa_iv::rotate_point_iv(lva_x, lva_y, cs_m.c, cs_m.s);
            const IvVec2 va_dt{rsa_iv::mul(omega_m, rsa_iv::neg(va_r.y)), rsa_iv::mul(omega_m, va_r.x)};
            const IvVec2 diff{rsa_iv::sub(rsa_iv::add(shift_x, vb_r.x), va_r.x),
                              rsa_iv::sub(rsa_iv::add(shift_y, vb_r.y), va_r.y)};
            const Iv rem_rot = rsa_iv::mul(m_norm, rsa_iv::mul(e2_coeff, rsa_iv::hypot_iv(lva_x, lva_y)));
            const Iv M_iv = rsa_iv::sub(rsa_iv::add(rsa_iv::mul(m_w.x, diff.x), rsa_iv::mul(m_w.y, diff.y)), rem_rot);
            const Iv Nx_iv = rsa_iv::mul(rsa_iv::neg(m_w.x), Iv(hx));
            const Iv Ny_iv = rsa_iv::mul(rsa_iv::neg(m_w.y), Iv(hy));
            const Iv Nt_iv = rsa_iv::mul(Iv(ht), rsa_iv::neg(rsa_iv::add(rsa_iv::mul(m_w.x, va_dt.x), rsa_iv::mul(m_w.y, va_dt.y))));
            if (!cold_add_plane(out_ow, M_iv, Nx_iv, Ny_iv, Nt_iv)) return false;
        }
        return true;
    }
    return false;
}

struct ColdVerifySummary {
    bool passed = false;
    std::string error;
    std::string sha256;
    std::string shape_name;
    double L = 0.0;
    uint32_t n_placed = 0;
    uint64_t n_leaves = 0;
    uint64_t n_single = 0;
    uint64_t n_farkas = 0;
    uint64_t n_corner = 0;
    uint64_t n_exact_fallback = 0;
    uint64_t n_mpfr_leaf_escalations = 0;
    uint64_t overlap_pairs = 0;
    double coverage = 0.0;
    double wall_ms = 0.0;
};

inline ColdVerifySummary verify_certificate_file(const std::string& path, const Shape2D& sh,
                                                  std::optional<double> expected_L = {},
                                                  std::optional<uint64_t> expected_seed = {},
                                                  int threads = 1) {
    const auto t0 = std::chrono::steady_clock::now();
    ColdVerifySummary out{};
    const int n_threads = std::clamp(threads, 1, rsa_voxel::detect_affinity_cpus());

    CertHeader hdr{};
    Shape2D embedded{};
    std::vector<CertPose> poses;
    std::vector<CertLeaf> leaves;
    std::string io_err;
    if (!rsa_exact::read_rsa_cert_file(path, hdr, embedded, poses, leaves, io_err, &out.sha256)) {
        out.error = io_err;
        return out;
    }

    // Match every byte of the frozen binary64 geometry before interpreting any
    // certificate-supplied flags, indices or strings. Replay uses only sh.
    if (std::memcmp(&embedded, &sh, sizeof(sh)) != 0) {
        out.error = "Certificate geometry differs from external frozen shape";
        return out;
    }
    if ((expected_L && hdr.L != *expected_L) || (expected_seed && hdr.seed != *expected_seed)) {
        out.error = "Certificate L or seed differs from requested task";
        return out;
    }
    out.shape_name = sh.name;
    out.L = hdr.L;
    out.n_placed = hdr.n_placed;
    out.n_leaves = hdr.n_leaves;
    out.coverage = (static_cast<double>(hdr.n_placed) * sh.area) / (hdr.L * hdr.L);

    // 1. Validate header, shape, and pose domain bounds
    if (!(hdr.L > 0.0) || !std::isfinite(hdr.L) || !(sh.area > 0.0) || !(sh.r_max > 0.0)) {
        out.error = "Invalid L or Shape2D area/r_max";
        return out;
    }
    if (hdr.is_centered_disk != sh.is_centered_disk) {
        out.error = "Header/Shape is_centered_disk mismatch";
        return out;
    }
    if (sh.strict_n_charts() != static_cast<int32_t>(hdr.n_charts)) {
        out.error = "Header n_charts does not match shape rotational symmetry (would leave S^1 uncovered!)";
        return out;
    }
    for (size_t i = 0; i < poses.size(); ++i) {
        const auto& p = poses[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.t) ||
            p.x < 0.0 || p.x >= hdr.L || p.y < 0.0 || p.y >= hdr.L ||
            p.t < -1.0 || p.t > 1.0 || (p.chart_sign != +1 && p.chart_sign != -1)) {
            out.error = "Placed pose out of exact domain bounds at index " + std::to_string(i);
            return out;
        }
    }

    // 2. Exact 100% dyadic partition & coverage check (cpp_rational volume == n_charts + O(N log N) exact tree)
    {
        std::string part_err;
        if (!rsa_exact::verify_exact_dyadic_partition(leaves, hdr.n_charts, sh.is_centered_disk != 0, part_err)) {
            out.error = "PARTITION CHECK FAILED: " + part_err;
            return out;
        }
    }

    // 3. Exhaustive Pairwise Zero-Overlap Audit on ALL placed particles
    int plim;
    Iv diameter;
    {
        rsa_iv::FpuRoundUpGuard guard;
        diameter = rsa_iv::mul(Iv(2.0), Iv(sh.r_max));
        const double reach = std::ceil(rsa_iv::div(diameter, Iv(hdr.L)).hi);
        if (!(reach < std::numeric_limits<int>::max())) {
            out.error = "Periodic image range exceeds verifier capacity";
            return out;
        }
        plim = std::max(1, static_cast<int>(reach));
    }
    const size_t N = poses.size();
    rsa_voxel::HostThreadPool pool(n_threads);

    if (hdr.L <= diameter.hi) {
        for (size_t i = 0; i < N; ++i) {
            for (int sx = -plim; sx <= plim; ++sx) {
                for (int sy = -plim; sy <= plim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (rsa_exact::exact_poses_overlap_strict(sh, poses[i], poses[i], sx, sy, hdr.L) != 0) {
                        out.overlap_pairs += 1;
                        out.error = "Self periodic overlap detected on particle " + std::to_string(i);
                        return out;
                    }
                }
            }
        }
    }

    {
        // Fast rsa_iv::Iv pass under FE_UPWARD (deterministic parallel over i),
        // escalating every close/ambiguous pair to exact cpp_rational/MPFR!
        const size_t P_pair = (n_threads > 1 && N >= 32)
            ? std::min<size_t>(static_cast<size_t>(n_threads), std::max<size_t>(1, N / 16))
            : size_t{1};
        std::vector<std::vector<std::array<int, 4>>> exact_queues(P_pair);
        std::vector<std::string> pair_errs(P_pair);
        std::vector<uint64_t> pair_ovs(P_pair, 0ULL);
        std::atomic<bool> stop_pair{false};

        auto run_pair_worker = [&](size_t tid) {
            rsa_iv::FpuRoundUpGuard guard;
            if (!rsa_iv::verify_round_up_active()) {
                pair_errs[tid] = "CPU FE_UPWARD directed rounding self-check FAILED!";
                stop_pair.store(true, std::memory_order_relaxed);
                return;
            }
            const Iv cutoff2 = rsa_iv::sqr(diameter);
            auto& eq = exact_queues[tid];
            for (size_t i = tid; i < N; i += P_pair) {
                if (stop_pair.load(std::memory_order_relaxed)) return;
                const auto& a = poses[i];
                const IvSinCos cs1 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)}
                                                         : rsa_iv::half_angle_sincos(Iv(a.t), a.chart_sign);
                for (size_t j = i + 1; j < N; ++j) {
                    const auto& b = poses[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(b.x), Iv(a.x)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(hdr.L)));
                        const Iv dx2 = rsa_iv::sqr(dx);
                        if (dx2.lo > cutoff2.hi) continue;
                        for (int sy = -plim; sy <= plim; ++sy) {
                            const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(b.y), Iv(a.y)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(hdr.L)));
                            if (rsa_iv::add(dx2, rsa_iv::sqr(dy)).lo > cutoff2.hi) continue;
                            const IvSinCos cs2 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)}
                                                                     : rsa_iv::half_angle_sincos(Iv(b.t), b.chart_sign);
                            const TriBool r = rsa_voxel::shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
                            if (r == TriBool::CertainTrue) {
                                pair_ovs[tid] += 1ULL;
                                pair_errs[tid] = "OVERLAP DETECTED between particles " + std::to_string(i) + " and " + std::to_string(j);
                                stop_pair.store(true, std::memory_order_relaxed);
                                return;
                            }
                            if (r == TriBool::Ambiguous) {
                                eq.push_back({static_cast<int>(i), static_cast<int>(j), sx, sy});
                            }
                        }
                    }
                }
            }
        };

        pool.for_each_group(P_pair, run_pair_worker);
        for (size_t t = 0; t < P_pair; ++t) {
            if (!pair_errs[t].empty()) {
                out.overlap_pairs += pair_ovs[t];
                out.error = pair_errs[t];
                return out;
            }
        }

        std::vector<std::array<int, 4>> exact_queue;
        for (size_t t = 0; t < P_pair; ++t) {
            exact_queue.insert(exact_queue.end(), exact_queues[t].begin(), exact_queues[t].end());
        }
        std::sort(exact_queue.begin(), exact_queue.end());

        // Resolve every ambiguous pair outside FpuRoundUpGuard via exact cpp_rational / 256-bit MPFR
        for (const auto& q : exact_queue) {
            const int ex = rsa_exact::exact_poses_overlap_strict(
                sh, poses[static_cast<size_t>(q[0])], poses[static_cast<size_t>(q[1])], q[2], q[3], hdr.L);
            if (ex != 0) {
                out.overlap_pairs += 1;
                out.error = "EXACT OVERLAP/AMBIGUITY DETECTED between particles " +
                            std::to_string(q[0]) + " and " + std::to_string(q[1]);
                return out;
            }
        }
    }

    // 4. Independent Leaf-by-Leaf Witness Verification (Zero Trust in Solver, Deterministic Parallel!)
    std::vector<size_t> exact_leaf_queue;
    {
        const size_t M = leaves.size();
        const size_t P_leaf = (n_threads > 1 && M >= 256)
            ? std::min<size_t>(static_cast<size_t>(n_threads), std::max<size_t>(1, M / 128))
            : size_t{1};
        std::vector<std::vector<size_t>> local_exact(P_leaf);
        std::vector<std::string> leaf_errs(P_leaf);
        std::vector<std::array<uint64_t, 4>> local_cnts(P_leaf, {0, 0, 0, 0});
        std::atomic<bool> stop_leaf{false};

        auto run_leaf_worker = [&](size_t tid) {
            rsa_iv::FpuRoundUpGuard guard;
            if (!rsa_iv::verify_round_up_active()) {
                leaf_errs[tid] = "CPU FE_UPWARD directed rounding self-check FAILED before leaf pass!";
                stop_leaf.store(true, std::memory_order_relaxed);
                return;
            }
            const size_t b = (M * tid) / P_leaf;
            const size_t e = (M * (tid + 1)) / P_leaf;
            auto& eq = local_exact[tid];
            auto& cnts = local_cnts[tid];
            for (size_t i = b; i < e; ++i) {
                if (stop_leaf.load(std::memory_order_relaxed)) return;
                const auto& lf = leaves[i];
                const WitnessKind wk = static_cast<WitnessKind>(lf.witness_kind);
                const DyadicBoxIv box = rsa_voxel::dyadic_box_half_angle_iv(
                    lf.ix, lf.iy, lf.it, lf.lx, lf.ly, lf.lt, hdr.L, sh.is_centered_disk != 0);

                if (wk == WitnessKind::SingleOwner) {
                    ++cnts[0];
                    if (lf.pid[0] >= hdr.n_placed) {
                        leaf_errs[tid] = "SingleOwner invalid pid at leaf " + std::to_string(i);
                        stop_leaf.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const auto& p = poses[lf.pid[0]];
                    const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
                    const Iv hxy = rsa_iv::hypot_iv(Iv(box.x.radius()), Iv(box.y.radius()));
                    const Iv chord = sh.is_centered_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(box.t);
                    const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xm)), rsa_iv::mul(Iv(static_cast<double>(lf.sx[0])), Iv(hdr.L)));
                    const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ym)), rsa_iv::mul(Iv(static_cast<double>(lf.sy[0])), Iv(hdr.L)));

                    bool ok = false;
                    if (lf.pa[0] == 0xFFFFu && sh.r_in > 0.0) {
                        const Iv in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), hxy);
                        if (in_eff.lo > 0.0 && rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy)).hi < rsa_iv::sqr(Iv(in_eff.lo)).lo) {
                            ok = true;
                        }
                    }
                    if (!ok) {
                        const IvSinCos cs1 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(tm), box.chart_sign);
                        const IvSinCos cs2 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign);
                        if (sh.mode == ShapeMode::ArcSpline) {
                            const Iv delta = rsa_iv::add(hxy, rsa_iv::mul(Iv(sh.r_max), chord));
                            ok = (rsa_voxel::arc_spline_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, delta) == TriBool::CertainTrue);
                        } else if (lf.pa[0] < static_cast<uint16_t>(sh.n_prims) && lf.pb[0] < static_cast<uint16_t>(sh.n_prims)) {
                            const Iv delta_a = rsa_iv::add(hxy, rsa_iv::mul(Iv(sh.prim_rcore[lf.pa[0]]), chord));
                            ok = (rsa_voxel::poly_prim_pd_gt_iv(sh, lf.pa[0], lf.pb[0], cs1.c, cs1.s, cs2.c, cs2.s, IvVec2{dx, dy}, delta_a) == TriBool::CertainTrue);
                        }
                    }
                    if (!ok) eq.push_back(i);
                } else if (wk == WitnessKind::FourCornerConvex) {
                    ++cnts[2];
                    if (lf.pid[0] >= hdr.n_placed) {
                        leaf_errs[tid] = "FourCorner invalid pid at leaf " + std::to_string(i);
                        stop_leaf.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const auto& p = poses[lf.pid[0]];
                    const Iv chord = sh.is_centered_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(box.t);
                    const IvSinCos cs1 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(box.t.mid()), box.chart_sign);
                    const IvSinCos cs2 = sh.is_centered_disk ? IvSinCos{Iv(1.0), Iv(0.0)} : rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign);
                    const double xs[2] = {box.x.lo, box.x.hi};
                    const double ys[2] = {box.y.lo, box.y.hi};
                    bool all4 = true;
                    for (int a = 0; a < 2 && all4; ++a) {
                        for (int bb = 0; bb < 2 && all4; ++bb) {
                            const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xs[a])), rsa_iv::mul(Iv(static_cast<double>(lf.sx[0])), Iv(hdr.L)));
                            const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ys[bb])), rsa_iv::mul(Iv(static_cast<double>(lf.sy[0])), Iv(hdr.L)));
                            if (sh.mode == ShapeMode::ArcSpline) {
                                const Iv delta = rsa_iv::mul(Iv(sh.r_max), chord);
                                if (rsa_voxel::arc_spline_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, delta) != TriBool::CertainTrue) all4 = false;
                            } else if (lf.pa[0] < static_cast<uint16_t>(sh.n_prims) && lf.pb[0] < static_cast<uint16_t>(sh.n_prims)) {
                                const Iv delta_a = rsa_iv::mul(Iv(sh.prim_rcore[lf.pa[0]]), chord);
                                if (rsa_voxel::poly_prim_pd_gt_iv(sh, lf.pa[0], lf.pb[0], cs1.c, cs1.s, cs2.c, cs2.s, IvVec2{dx, dy}, delta_a) != TriBool::CertainTrue) all4 = false;
                            } else {
                                all4 = false;
                            }
                        }
                    }
                    if (!all4) eq.push_back(i);
                } else if (wk == WitnessKind::MultiBodyFarkas) {
                    ++cnts[1];
                    if (lf.k < 1u || lf.k > 4u) {
                        leaf_errs[tid] = "Invalid Farkas k at leaf " + std::to_string(i);
                        stop_leaf.store(true, std::memory_order_relaxed);
                        return;
                    }
                    ColdOwner ows[4];
                    bool any_global = false;
                    for (uint8_t j = 0; j < lf.k; ++j) {
                        if (lf.pid[j] >= hdr.n_placed) {
                            leaf_errs[tid] = "Invalid Farkas pid at leaf " + std::to_string(i);
                            stop_leaf.store(true, std::memory_order_relaxed);
                            return;
                        }
                        if (!cold_build_owner(sh, box, poses[lf.pid[j]], lf.sx[j], lf.sy[j],
                                              lf.pa[j], lf.pb[j], lf.owner_mode[j], hdr.L, ows[j])) {
                            leaf_errs[tid] = "Failed rebuilding certified Farkas owner at leaf " + std::to_string(i);
                            stop_leaf.store(true, std::memory_order_relaxed);
                            return;
                        }
                        if (ows[j].count == 0) any_global = true;
                    }
                    if (any_global) continue; // Globally covered by one owner's certified cuts!

                    bool fk_ok = false;
                    if (lf.sub_kind == 0u && lf.k >= 2u) {
                        // Direct O(1) weighted single-cut Farkas verification!
                        bool all_single = true;
                        const ColdPlane* ptrs[4];
                        for (uint8_t j = 0; j < lf.k; ++j) {
                            if (ows[j].count != 1) { all_single = false; break; }
                            ptrs[j] = &ows[j].cuts[0];
                        }
                        if (all_single) {
                            fk_ok = cold_check_farkas_weights(ptrs, lf.weight, static_cast<int>(lf.k));
                        }
                    }
                    if (!fk_ok && lf.k >= 2u) {
                        // General multi-cut Farkas verification across ONLY these k <= 4 owners
                        fk_ok = cold_all_failures_excluded(ows, static_cast<int>(lf.k));
                    }
                    if (!fk_ok) {
                        leaf_errs[tid] = "FARKAS VERIFICATION FAILED at leaf " + std::to_string(i);
                        stop_leaf.store(true, std::memory_order_relaxed);
                        return;
                    }
                } else if (wk == WitnessKind::ExactRationalFallback) {
                    ++cnts[3];
                    eq.push_back(i);
                } else {
                    leaf_errs[tid] = "Unknown witness_kind at leaf " + std::to_string(i);
                    stop_leaf.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        };

        pool.for_each_group(P_leaf, run_leaf_worker);
        for (size_t t = 0; t < P_leaf; ++t) {
            out.n_single += local_cnts[t][0];
            out.n_farkas += local_cnts[t][1];
            out.n_corner += local_cnts[t][2];
            out.n_exact_fallback += local_cnts[t][3];
        }
        for (size_t t = 0; t < P_leaf; ++t) {
            if (!leaf_errs[t].empty()) {
                out.error = leaf_errs[t];
                return out;
            }
        }
        for (size_t t = 0; t < P_leaf; ++t) {
            exact_leaf_queue.insert(exact_leaf_queue.end(), local_exact[t].begin(), local_exact[t].end());
        }
    }

    // Resolve ExactRationalFallback and any borderline Iv leaves via 256-bit MPFR / exact cpp_rational
    out.n_mpfr_leaf_escalations = exact_leaf_queue.size();
    {
        const size_t Q_sz = exact_leaf_queue.size();
        const size_t P_ex = (n_threads > 1 && Q_sz >= 4)
            ? std::min<size_t>(static_cast<size_t>(n_threads), Q_sz)
            : size_t{1};
        std::vector<std::string> ex_errs(P_ex);
        std::atomic<bool> stop_ex{false};
        auto run_ex_worker = [&](size_t tid) {
            const size_t b = (Q_sz * tid) / P_ex;
            const size_t e = (Q_sz * (tid + 1)) / P_ex;
            for (size_t pos = b; pos < e; ++pos) {
                if (stop_ex.load(std::memory_order_relaxed)) return;
                const size_t idx = exact_leaf_queue[pos];
                const auto& lf = leaves[idx];
                if (lf.pid[0] >= hdr.n_placed) {
                    ex_errs[tid] = "Invalid exact fallback pid at leaf " + std::to_string(idx);
                    stop_ex.store(true, std::memory_order_relaxed);
                    return;
                }
                const auto& p = poses[lf.pid[0]];
                const WitnessKind wk = static_cast<WitnessKind>(lf.witness_kind);
                bool ok = false;
                if (wk == WitnessKind::FourCornerConvex || (wk == WitnessKind::ExactRationalFallback && lf.sub_kind == 1u)) {
                    ok = rsa_exact::verify_four_corner_exact_mpfr(sh, lf, p, hdr.L);
                } else {
                    ok = rsa_exact::verify_single_owner_exact_mpfr(sh, lf, p, hdr.L);
                }
                if (!ok) {
                    ex_errs[tid] = "EXACT RATIONAL / MPFR LEAF VERIFICATION FAILED at leaf " + std::to_string(idx);
                    stop_ex.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        };
        pool.for_each_group(P_ex, run_ex_worker);
        for (size_t t = 0; t < P_ex; ++t) {
            if (!ex_errs[t].empty()) {
                out.error = ex_errs[t];
                return out;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.wall_ms = std::max(1e-6, std::chrono::duration<double, std::milli>(t1 - t0).count());
    out.passed = true;
    return out;
}

} // namespace cold_verifier

#if !defined(COLD_VERIFY_AS_LIBRARY)
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: cold_verify_cert FILE [--shape BUILTIN | --shape-json FILE] [--threads N] [--json] (default shape: disk)\n";
        return 2;
    }
    const std::string path = argv[1];
    bool json_out = false;
    std::string spec = "disk";
    bool use_json_spec = false, supplied_spec = false;
    int threads = rsa_voxel::detect_affinity_cpus();
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json") json_out = true;
        else if (arg == "--threads" && i + 1 < argc) {
            const std::string value = argv[++i];
            size_t used = 0;
            try {
                threads = std::stoi(value, &used);
            } catch (const std::exception&) {
                threads = 0;
            }
            if (threads < 1 || used != value.size()) {
                std::cerr << "Invalid --threads value (must be >= 1)\n";
                return 2;
            }
        }
        else if ((arg == "--shape" || arg == "--shape-json") && !supplied_spec && i+1 < argc) {
            supplied_spec = true;
            use_json_spec = arg == "--shape-json";
            spec = argv[++i];
        } else {
            std::cerr << "Invalid verifier option: " << arg << "\n";
            return 2;
        }
    }
    cold_verifier::ColdVerifySummary res;
    try {
        const auto frozen = use_json_spec ? rsa_voxel::load_shape_json_file(spec)
                                          : rsa_voxel::make_builtin_shape(spec);
        res = cold_verifier::verify_certificate_file(path, frozen, {}, {}, threads);
    } catch (const std::exception& ex) {
        res.error = ex.what();
    }
    if (json_out) {
        std::cout << std::fixed << std::setprecision(8)
                  << "{\"verdict\":\"" << (res.passed ? "STRICT_SATURATED" : "FAILED") << "\""
                  << ",\"shape\":\"" << rsa_devices::detail::json_escape(res.shape_name) << "\""
                  << ",\"L\":" << res.L
                  << ",\"n_placed\":" << res.n_placed
                  << ",\"coverage\":" << res.coverage
                  << ",\"overlap_pairs\":" << res.overlap_pairs
                  << ",\"n_leaves\":" << res.n_leaves
                  << ",\"n_single_owner\":" << res.n_single
                  << ",\"n_farkas\":" << res.n_farkas
                  << ",\"n_four_corner\":" << res.n_corner
                  << ",\"n_exact_fallback\":" << res.n_exact_fallback
                  << ",\"mpfr_escalations\":" << res.n_mpfr_leaf_escalations
                  << ",\"cold_verify_ms\":" << res.wall_ms
                  << ",\"sha256\":\"" << res.sha256 << "\""
                  << ",\"error\":\"" << rsa_devices::detail::json_escape(res.error) << "\"}\n";
    } else if (res.passed) {
        const double inv_l = (res.n_leaves > 0) ? (100.0 / static_cast<double>(res.n_leaves)) : 0.0;
        std::cout << "VERDICT: STRICT_SATURATED\n"
                  << "  shape=" << res.shape_name
                  << " L=" << res.L
                  << " N=" << res.n_placed
                  << " theta=" << std::fixed << std::setprecision(6) << res.coverage
                  << " overlaps=" << res.overlap_pairs << "\n"
                  << "  leaves=" << res.n_leaves
                  << " (single=" << res.n_single << " [" << std::setprecision(2) << (res.n_single * inv_l) << "%]"
                  << ", farkas=" << res.n_farkas << " [" << (res.n_farkas * inv_l) << "%]"
                  << ", corner=" << res.n_corner << " [" << (res.n_corner * inv_l) << "%]"
                  << ", exact_fallback=" << res.n_exact_fallback << " [" << (res.n_exact_fallback * inv_l) << "%])\n"
                  << "  cold_verify_ms=" << std::setprecision(3) << res.wall_ms
                  << " sha256=" << res.sha256 << "\n";
    } else {
        std::cerr << "VERDICT: FAILED\n  error=" << res.error << "\n";
    }
    return res.passed ? 0 : 1;
}
#endif
