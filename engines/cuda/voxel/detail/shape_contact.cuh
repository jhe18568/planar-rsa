#pragma once

#include "arc_contact.cuh"
#include "polygon_contact.cuh"

#include <cstdint>

namespace rsa_voxel {

// ============================================================================
// Unified Whole-Shape Overlap & Elimination Predicates (Mode A + Mode B)
//    On-the-fly 2-level cluster pruning -> ZERO local arrays on the device.
// ============================================================================

// Fast FP64 Tri-State overlap check between two posed shapes (dx = x2 - x1, dy = y2 - y1).
template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_INLINE TriBool shape_overlap_tri_fp64(
    const Shape2D& sh,
    double dx, double dy,
    double t1, double c1, double s1,
    double t2, double c2, double s2
) noexcept {
    const double d2 = dx * dx + dy * dy;
    const double rmax2 = 2.0 * sh.r_max + sh.geom_guard;
    if (d2 >= rmax2 * rmax2) return TriBool::CertainFalse;
    if constexpr (Kind == ShapeDispatch::Disk) {
        (void)t1; (void)c1; (void)s1; (void)t2; (void)c2; (void)s2;
        return disk_disk_pd_gt_tri({0.0, 0.0}, sh.arc_rad[0], {0.0, 0.0}, sh.arc_rad[0],
                                   {dx, dy}, 0.0, sh.squared_guard);
    } else {
        if (sh.r_in > sh.geom_guard) {
            const double rin2 = 2.0 * sh.r_in - sh.geom_guard;
            if (d2 < rin2 * rin2) return TriBool::CertainTrue;
        }
        if constexpr (Kind == ShapeDispatch::ArcSpline) {
            const double g = sh.geom_guard + 2.0 * sh.arc_junction_eps;
            const double pd = arc_spline_min_support_sum_fp64(sh, dx, dy, t1, c1, s1, t2, c2, s2, -g);
            if (pd > g) return TriBool::CertainTrue;
            if (pd < -g) return TriBool::CertainFalse;
            return TriBool::Ambiguous;
        } else if constexpr (Kind == ShapeDispatch::Any) {
            if (sh.mode == ShapeMode::ArcSpline) {
                if (sh.is_centered_disk) {
                    return disk_disk_pd_gt_tri({0.0, 0.0}, sh.arc_rad[0], {0.0, 0.0}, sh.arc_rad[0],
                                               {dx, dy}, 0.0, sh.squared_guard);
                }
                const double g = sh.geom_guard + 2.0 * sh.arc_junction_eps;
                const double pd = arc_spline_min_support_sum_fp64(sh, dx, dy, t1, c1, s1, t2, c2, s2, -g);
                if (pd > g) return TriBool::CertainTrue;
                if (pd < -g) return TriBool::CertainFalse;
                return TriBool::Ambiguous;
            }
        }
        // Mode B: PrimitiveUnion with on-the-fly 2-level cluster pruning + hoisted sharp-poly SAT
        (void)t1; (void)t2;
        bool any_ambig = false;
        const Vec2 shift{dx, dy};
        const double cr = c1 * c2 + s1 * s2;
        const double sr = c1 * s2 - s1 * c2;
        const double shAx = c1 * dx + s1 * dy;
        const double shAy = -s1 * dx + c1 * dy;
        const double shBx = c2 * dx + s2 * dy;
        const double shBy = -s2 * dx + c2 * dy;
        const double guard = sh.geom_guard;
        auto eval_pair_ab = [&](int a, int b, const Vec2& bca) noexcept -> TriBool {
            if (static_cast<PrimKind>(sh.prim_kind[a]) == PrimKind::Poly &&
                static_cast<PrimKind>(sh.prim_kind[b]) == PrimKind::Poly &&
                sh.prim_r[a] == 0.0 && sh.prim_r[b] == 0.0) {
                const Vec2 bcb = v2_rot({sh.prim_bcx[b], sh.prim_bcy[b]}, c2, s2);
                const double pdx = (bcb.x + dx) - bca.x;
                const double pdy = (bcb.y + dy) - bca.y;
                const double pd2 = pdx * pdx + pdy * pdy;
                const double outer = sh.prim_br[a] + sh.prim_br[b] + guard;
                if (pd2 >= outer * outer) return TriBool::CertainFalse;
                const double inner = sh.prim_rin[a] + sh.prim_rin[b] - guard;
                if (inner > 0.0 && pd2 < inner * inner) return TriBool::CertainTrue;
                return poly_poly_sat_pre_fp64(sh, a, b, cr, sr, shAx, shAy, shBx, shBy, 0.0);
            }
            return poly_prim_pd_gt_tri(sh, a, b, c1, s1, c2, s2, shift, 0.0);
        };
        if (sh.use_clusters) {
            const int G = sh.n_clusters;
            for (int gA = 0; gA < G; ++gA) {
                const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, c1, s1);
                const double rA = sh.cl_R[gA];
                const int a0 = sh.cl_start[gA];
                const int a1 = a0 + sh.cl_count[gA];
                for (int gB = 0; gB < G; ++gB) {
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, c2, s2);
                    const double cdx = (cB.x + dx) - cA.x;
                    const double cdy = (cB.y + dy) - cA.y;
                    const double cR = rA + sh.cl_R[gB];
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const int b0 = sh.cl_start[gB];
                    const int b1 = b0 + sh.cl_count[gB];
                    for (int a = a0; a < a1; ++a) {
                        const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, c1, s1);
                        for (int b = b0; b < b1; ++b) {
                            const TriBool r = eval_pair_ab(a, b, bca);
                            if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
                            if (r == TriBool::Ambiguous) any_ambig = true;
                        }
                    }
                }
            }
            return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
        }

        const int m = sh.n_prims;
        for (int a = 0; a < m; ++a) {
            const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, c1, s1);
            for (int b = 0; b < m; ++b) {
                const TriBool r = eval_pair_ab(a, b, bca);
                if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
                if (r == TriBool::Ambiguous) any_ambig = true;
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
    }
}

// Certified rsa_iv::Iv Tri-State overlap / elimination test!
// When delta_per_core_rad > 0 (voxel sweep): tests whether PD(K_a, K_b) > h_xy + r_core[a] * rot_chord.
// Outputs winning primitive pair (out_pa, out_pb) when CertainTrue (0xFFFF for ArcSpline/inscribed).
template<bool OnlyCertTrue = false>
VX_HD VX_INLINE TriBool shape_pd_gt_iv(
    const Shape2D& sh,
    Iv dx, Iv dy,
    Iv c1, Iv s1,
    Iv c2, Iv s2,
    Iv h_xy, Iv rot_chord,
    uint16_t* out_pa = nullptr,
    uint16_t* out_pb = nullptr
) noexcept {
    // Fast global bounding / inscribed filters in Iv
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    const Iv r_max_iv(sh.r_max);
    const Iv outer_full = rsa_iv::mul(Iv(2.0), r_max_iv);
    if (d2.lo >= rsa_iv::sqr(Iv(outer_full.hi)).hi) return TriBool::CertainFalse;

    // Theta-independent inscribed-circle kill: needs dist < 2*r_in - h_xy
    if (sh.r_in > 0.0) {
        const Iv in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), h_xy);
        if (in_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(in_eff.lo)).lo) {
            if (out_pa) *out_pa = 0xFFFFu;
            if (out_pb) *out_pb = 0xFFFFu;
            return TriBool::CertainTrue;
        }
    }

    if (sh.mode == ShapeMode::ArcSpline) {
        const Iv delta = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.r_max), rot_chord));
        const TriBool res = arc_spline_pd_gt_iv<OnlyCertTrue>(sh, dx, dy, c1, s1, c2, s2, delta);
        if (res == TriBool::CertainTrue) {
            if (out_pa) *out_pa = 0xFFFFu;
            if (out_pb) *out_pb = 0xFFFFu;
        }
        return res;
    }

    // Mode B: PrimitiveUnion with certified Iv 2-level cluster pruning!
    bool any_ambig = false;
    const IvVec2 shift{dx, dy};
    if (sh.use_clusters) {
        const int G = sh.n_clusters;
        for (int gA = 0; gA < G; ++gA) {
            const IvVec2 cA = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gA]), Iv(sh.cl_cy[gA]), c1, s1);
            const int a0 = sh.cl_start[gA];
            const int a1 = a0 + sh.cl_count[gA];
            // Minimum possible delta inside cluster gA (lower bound for safe cluster rejection)
            double min_rcore_a = sh.prim_rcore[a0];
            for (int a = a0 + 1; a < a1; ++a) {
                if (sh.prim_rcore[a] < min_rcore_a) min_rcore_a = sh.prim_rcore[a];
            }
            const Iv cl_min_delta = rsa_iv::add(h_xy, rsa_iv::mul(Iv(min_rcore_a), rot_chord));
            const Iv rA_eff = rsa_iv::sub(Iv(sh.cl_R[gA]), Iv(cl_min_delta.lo));
            for (int gB = 0; gB < G; ++gB) {
                const Iv cR = rsa_iv::add(rA_eff, Iv(sh.cl_R[gB]));
                if (cR.hi <= 0.0) continue;
                const IvVec2 cB = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gB]), Iv(sh.cl_cy[gB]), c2, s2);
                const Iv cdx = rsa_iv::sub(rsa_iv::add(cB.x, dx), cA.x);
                const Iv cdy = rsa_iv::sub(rsa_iv::add(cB.y, dy), cA.y);
                const Iv cd2 = rsa_iv::add(rsa_iv::sqr(cdx), rsa_iv::sqr(cdy));
                if (cd2.lo >= rsa_iv::sqr(Iv(cR.hi)).hi) continue;
                const int b0 = sh.cl_start[gB];
                const int b1 = b0 + sh.cl_count[gB];
                for (int a = a0; a < a1; ++a) {
                    const Iv delta_a = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.prim_rcore[a]), rot_chord));
                    for (int b = b0; b < b1; ++b) {
                        const TriBool r = poly_prim_pd_gt_iv(sh, a, b, c1, s1, c2, s2, shift, delta_a);
                        if (r == TriBool::CertainTrue) {
                            if (out_pa) *out_pa = static_cast<uint16_t>(a);
                            if (out_pb) *out_pb = static_cast<uint16_t>(b);
                            return TriBool::CertainTrue;
                        }
                        if (r == TriBool::Ambiguous) any_ambig = true;
                    }
                }
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
    }

    const int m = sh.n_prims;
    for (int a = 0; a < m; ++a) {
        const Iv delta_a = rsa_iv::add(h_xy, rsa_iv::mul(Iv(sh.prim_rcore[a]), rot_chord));
        for (int b = 0; b < m; ++b) {
            const TriBool r = poly_prim_pd_gt_iv(sh, a, b, c1, s1, c2, s2, shift, delta_a);
            if (r == TriBool::CertainTrue) {
                if (out_pa) *out_pa = static_cast<uint16_t>(a);
                if (out_pb) *out_pb = static_cast<uint16_t>(b);
                return TriBool::CertainTrue;
            }
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
    }
    return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
}

} // namespace rsa_voxel
