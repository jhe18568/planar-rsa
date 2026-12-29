#pragma once

// Check whether one placed particle blocks an entire voxel.

#include "grid_view.cuh"
#include "dyadic.cuh"
#include "shape_contact.cuh"

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

namespace rsa_voxel {

VX_HD VX_INLINE DyadicBoxIv voxel_to_box_iv(
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    double L, double theta_period,
    bool half_angle_mode, bool is_disk
) noexcept {
    if (half_angle_mode) {
        return dyadic_box_half_angle_iv(v.ix, v.iy, v.it, lx, ly, lt, L, is_disk);
    }
    const double sx = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double sy = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const Iv xb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(v.ix), sx)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(v.ix + 1u), sx)));
    const Iv yb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(v.iy), sy)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(v.iy + 1u), sy)));
    if (is_disk) return DyadicBoxIv{xb, yb, Iv(0.0, 0.0), +1};
    const double st = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
    const Iv tb(rsa_iv::detail::mul_rd(theta_period, rsa_iv::detail::mul_rd(static_cast<double>(v.it), st)),
                rsa_iv::detail::mul_ru(theta_period, rsa_iv::detail::mul_ru(static_cast<double>(v.it + 1u), st)));
    return DyadicBoxIv{xb, yb, tb, +1};
}

// Tier A: Certified Single-Owner Voxel Elimination (returns true + fills CertLeaf witness!)
VX_HD VX_INLINE bool tier_a_single_owner_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    int32_t min_pid,
    CertLeaf& out_leaf
) noexcept {
    const DyadicBoxIv box = voxel_to_box_iv(v, lx, ly, lt, grid.L, sh.theta_period, half_angle_mode, sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const Iv h_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
    const Iv chord = sh.is_centered_disk
        ? Iv(0.0)
        : (half_angle_mode ? half_angle_rot_chord_iv(box.t) : Iv(0.0, rsa_iv::detail::min_nan(2.0, box.t.radius())));
    const IvSinCos cs1 = sh.is_centered_disk
        ? IvSinCos{Iv(1.0), Iv(0.0)}
        : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(tm), box.chart_sign)
                           : iv_trig::sincos_point_iv(tm));

    const double outer_fast = 2.0 * sh.r_max + 1e-3;
    const double outer_fast2 = outer_fast * outer_fast;

    auto test_particle_img = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double rdx = grid.shifted_delta(p.x, xm, sx);
        const double rdy = grid.shifted_delta(p.y, ym, sy);
        if (rdx * rdx + rdy * rdy >= outer_fast2) return false;
        const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xm)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
        const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ym)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
        const IvSinCos cs2 = sh.is_centered_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign)
                               : iv_trig::sincos_point_iv(p.t));
        uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
        if (shape_pd_gt_iv<true>(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, h_xy, chord, &pa, &pb) == TriBool::CertainTrue) {
            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::SingleOwner);
            out_leaf.k = 1u;
            out_leaf.sub_kind = 0u;
            out_leaf.pid[0] = static_cast<uint32_t>(pid);
            out_leaf.sx[0] = sx;
            out_leaf.sy[0] = sy;
            out_leaf.pa[0] = pa;
            out_leaf.pb[0] = pb;
            return true;
        }
        return false;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_particle_img(pid, sx, sy)) return true;
            }
            return false;
        }
        const int32_t cix = grid.cell_coord(xm);
        const int32_t ciy = grid.cell_coord(ym);
        for (int32_t dyc = -rad_cells; dyc <= rad_cells; ++dyc) {
            int32_t ny = (ciy + dyc) % grid.nc;
            if (ny < 0) ny += grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -rad_cells; dxc <= rad_cells; ++dxc) {
                int32_t nx = (cix + dxc) % grid.nc;
                if (nx < 0) nx += grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    if (pid < min_pid) continue;
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_particle_img(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    // Small-box multi-image scan
    for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_particle_img(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

// Fast Guarded FP64 Single-Owner Voxel Elimination against an explicit slice of
// newly placed particles (used directly in incremental Phase A pruning and from
// shared memory in kernel_tier_a_prune_inc_fp64, avoiding 9-25 CSR grid lookups).
template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_INLINE bool tier_a_single_owner_kill_pose_slice_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    const DevicePose* poses_slice,
    int32_t n_slice
) noexcept {
    if (n_slice <= 0) return false;
    const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hx = 0.5 * dx_step;
    const double hy = 0.5 * dy_step;
    const double h_xy = vx_sqrt(hx * hx + hy * hy);

    const double safety = sh.geom_guard + 2.0 * sh.arc_junction_eps + 1e-11;
    const double outer = 2.0 * sh.r_max + 1e-6;
    const double outer2 = outer * outer;
    const double in_eff = 2.0 * sh.r_in - h_xy - safety;
    const double in_eff2 = (in_eff > 0.0) ? (in_eff * in_eff) : -1.0;

    // Reject by separation before computing the rotation.
    if (grid.use_grid) {
        bool any_near = false;
        for (int32_t i = 0; i < n_slice; ++i) {
            const DevicePose& p = poses_slice[i];
            const int8_t sx = grid.min_img_shift(p.x, xm);
            const int8_t sy = grid.min_img_shift(p.y, ym);
            const double dx = grid.shifted_delta(p.x, xm, sx);
            const double dy = grid.shifted_delta(p.y, ym, sy);
            const double d2 = dx * dx + dy * dy;
            if (d2 < outer2) {
                if (in_eff2 > 0.0 && d2 < in_eff2) return true;
                any_near = true;
            }
        }
        if constexpr (Kind == ShapeDispatch::Disk) {
            (void)lt;
            return false;
        }
        if (!any_near || sh.is_centered_disk) return false;
    } else if constexpr (Kind == ShapeDispatch::Disk) {
        (void)lt;
        if (in_eff2 <= 0.0) return false;
        for (int32_t i = 0; i < n_slice; ++i) {
            const DevicePose& p = poses_slice[i];
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    const double dx = grid.shifted_delta(p.x, xm, static_cast<int8_t>(sx));
                    const double dy = grid.shifted_delta(p.y, ym, static_cast<int8_t>(sy));
                    if (dx * dx + dy * dy < in_eff2) return true;
                }
            }
        }
        return false;
    }

    if constexpr (Kind != ShapeDispatch::Disk) {
        double tm = 0.0, cm1 = 1.0, sm1 = 0.0, chord = 0.0;
        if (!sh.is_centered_disk) {
            const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
            tm = (static_cast<double>(v.it) + 0.5) * dt_step;
            chord = (0.5 * dt_step < 2.0) ? (0.5 * dt_step) : 2.0;
            vx_sincos_fp64(tm, cm1, sm1);
        }

        auto test_pose_img = [&](const DevicePose& p, int8_t sx, int8_t sy) noexcept -> bool {
            const double dx = grid.shifted_delta(p.x, xm, sx);
            const double dy = grid.shifted_delta(p.y, ym, sy);
            const double d2 = dx * dx + dy * dy;
            if (d2 >= outer2) return false;
            if (in_eff2 > 0.0 && d2 < in_eff2) return true;

            if constexpr (Kind == ShapeDispatch::ArcSpline) {
                const double delta = h_xy + sh.r_max * chord + safety;
                return arc_spline_min_support_sum_fp64(sh, dx, dy, tm, cm1, sm1, p.t, p.ct, p.st, delta) > delta;
            } else {
                if constexpr (Kind == ShapeDispatch::Any) {
                    if (sh.mode == ShapeMode::ArcSpline) {
                        if (sh.is_centered_disk) return false;
                        const double delta = h_xy + sh.r_max * chord + safety;
                        return arc_spline_min_support_sum_fp64(sh, dx, dy, tm, cm1, sm1, p.t, p.ct, p.st, delta) > delta;
                    }
                }
                const Vec2 shift{dx, dy};
                const double cr = cm1 * p.ct + sm1 * p.st;
                const double sr = cm1 * p.st - sm1 * p.ct;
                const double shAx = cm1 * dx + sm1 * dy;
                const double shAy = -sm1 * dx + cm1 * dy;
                const double shBx = p.ct * dx + p.st * dy;
                const double shBy = -p.st * dx + p.ct * dy;
                const double guard = sh.geom_guard;
                auto eval_ta_ab = [&](int a, int b, const Vec2& bca, double da) noexcept -> bool {
                    if (static_cast<PrimKind>(sh.prim_kind[a]) == PrimKind::Poly &&
                        static_cast<PrimKind>(sh.prim_kind[b]) == PrimKind::Poly &&
                        sh.prim_r[a] == 0.0 && sh.prim_r[b] == 0.0) {
                        const Vec2 bcb = v2_rot({sh.prim_bcx[b], sh.prim_bcy[b]}, p.ct, p.st);
                        const double pdx = (bcb.x + dx) - bca.x;
                        const double pdy = (bcb.y + dy) - bca.y;
                        const double pd2 = pdx * pdx + pdy * pdy;
                        const double outer = (sh.prim_br[a] + sh.prim_br[b]) - da;
                        if (outer <= 0.0 || pd2 >= (outer + guard) * (outer + guard)) return false;
                        const double inner = (sh.prim_rin[a] + sh.prim_rin[b]) - da - guard;
                        if (inner > 0.0 && pd2 < inner * inner) return true;
                        return poly_poly_sat_pre_fp64(sh, a, b, cr, sr, shAx, shAy, shBx, shBy, da) == TriBool::CertainTrue;
                    }
                    return poly_prim_pd_gt_tri(sh, a, b, cm1, sm1, p.ct, p.st, shift, da) == TriBool::CertainTrue;
                };
                if (sh.use_clusters) {
                    const int G = sh.n_clusters;
                    for (int gA = 0; gA < G; ++gA) {
                        const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                        const int a0 = sh.cl_start[gA];
                        const int a1 = a0 + sh.cl_count[gA];
                        double min_rc = sh.prim_rcore[a0];
                        for (int a = a0 + 1; a < a1; ++a) if (sh.prim_rcore[a] < min_rc) min_rc = sh.prim_rcore[a];
                        const double rA_eff = sh.cl_R[gA] - (h_xy + min_rc * chord);
                        for (int gB = 0; gB < G; ++gB) {
                            const double cR = rA_eff + sh.cl_R[gB];
                            if (cR <= 0.0) continue;
                            const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, p.ct, p.st);
                            const double cdx = (cB.x + dx) - cA.x;
                            const double cdy = (cB.y + dy) - cA.y;
                            if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                            const int b0 = sh.cl_start[gB];
                            const int b1 = b0 + sh.cl_count[gB];
                            for (int a = a0; a < a1; ++a) {
                                const double da = h_xy + sh.prim_rcore[a] * chord + safety;
                                const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, cm1, sm1);
                                for (int b = b0; b < b1; ++b) {
                                    if (eval_ta_ab(a, b, bca, da)) return true;
                                }
                            }
                        }
                    }
                    return false;
                }
                for (int a = 0; a < sh.n_prims; ++a) {
                    const double da = h_xy + sh.prim_rcore[a] * chord + safety;
                    const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, cm1, sm1);
                    for (int b = 0; b < sh.n_prims; ++b) {
                        if (eval_ta_ab(a, b, bca, da)) return true;
                    }
                }
                return false;
            }
        };

        if (grid.use_grid) {
            for (int32_t i = 0; i < n_slice; ++i) {
                const DevicePose& p = poses_slice[i];
                const int8_t sx = grid.min_img_shift(p.x, xm);
                const int8_t sy = grid.min_img_shift(p.y, ym);
                if (test_pose_img(p, sx, sy)) return true;
            }
            return false;
        }
        for (int32_t i = 0; i < n_slice; ++i) {
            const DevicePose& p = poses_slice[i];
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    if (test_pose_img(p, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
                }
            }
        }
        return false;
    }
    return false;
}

// Fast Guarded FP64 Single-Owner Voxel Elimination (ONLY used in non-strict voxel_eliminated_fp64 mode!)
// NEVER called when --strict-cert is enabled (which uses pure outward-rounded rsa_iv::Iv).
template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_INLINE bool tier_a_single_owner_kill_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    int32_t min_pid
) noexcept {
    if (min_pid > 0 && grid.n_placed > min_pid && (grid.n_placed - min_pid) <= 64) {
        return tier_a_single_owner_kill_pose_slice_fp64<Kind>(
            sh, grid, v, lx, ly, lt, grid.placed + min_pid, grid.n_placed - min_pid);
    }
    const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hx = 0.5 * dx_step;
    const double hy = 0.5 * dy_step;
    const double h_xy = vx_sqrt(hx * hx + hy * hy);

    double tm = 0.0, cm1 = 1.0, sm1 = 0.0, chord = 0.0;
    if constexpr (Kind != ShapeDispatch::Disk) {
        if (!sh.is_centered_disk) {
            const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
            tm = (static_cast<double>(v.it) + 0.5) * dt_step;
            chord = (0.5 * dt_step < 2.0) ? (0.5 * dt_step) : 2.0;
            vx_sincos_fp64(tm, cm1, sm1);
        }
    } else {
        (void)lt;
    }

    const double safety = sh.geom_guard + 2.0 * sh.arc_junction_eps + 1e-11;
    const double outer = 2.0 * sh.r_max + 1e-6;
    const double outer2 = outer * outer;
    const double in_eff = 2.0 * sh.r_in - h_xy - safety;
    const double in_eff2 = (in_eff > 0.0) ? (in_eff * in_eff) : -1.0;

    auto test_img = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double dx = grid.shifted_delta(p.x, xm, sx);
        const double dy = grid.shifted_delta(p.y, ym, sy);
        const double d2 = dx * dx + dy * dy;
        if constexpr (Kind == ShapeDispatch::Disk) {
            return in_eff2 > 0.0 && d2 < in_eff2;
        } else {
            if (d2 >= outer2) return false;
            if (in_eff2 > 0.0 && d2 < in_eff2) return true;
            if constexpr (Kind == ShapeDispatch::ArcSpline) {
                const double delta = h_xy + sh.r_max * chord + safety;
                return arc_spline_min_support_sum_fp64(sh, dx, dy, tm, cm1, sm1, p.t, p.ct, p.st, delta) > delta;
            } else {
                if constexpr (Kind == ShapeDispatch::Any) {
                    if (sh.mode == ShapeMode::ArcSpline) {
                        if (sh.is_centered_disk) return false;
                        const double delta = h_xy + sh.r_max * chord + safety;
                        return arc_spline_min_support_sum_fp64(sh, dx, dy, tm, cm1, sm1, p.t, p.ct, p.st, delta) > delta;
                    }
                }
                const Vec2 shift{dx, dy};
                const double cr = cm1 * p.ct + sm1 * p.st;
                const double sr = cm1 * p.st - sm1 * p.ct;
                const double shAx = cm1 * dx + sm1 * dy;
                const double shAy = -sm1 * dx + cm1 * dy;
                const double shBx = p.ct * dx + p.st * dy;
                const double shBy = -p.st * dx + p.ct * dy;
                const double guard = sh.geom_guard;
                auto eval_ta_ab = [&](int a, int b, const Vec2& bca, double da) noexcept -> bool {
                    if (static_cast<PrimKind>(sh.prim_kind[a]) == PrimKind::Poly &&
                        static_cast<PrimKind>(sh.prim_kind[b]) == PrimKind::Poly &&
                        sh.prim_r[a] == 0.0 && sh.prim_r[b] == 0.0) {
                        const Vec2 bcb = v2_rot({sh.prim_bcx[b], sh.prim_bcy[b]}, p.ct, p.st);
                        const double pdx = (bcb.x + dx) - bca.x;
                        const double pdy = (bcb.y + dy) - bca.y;
                        const double pd2 = pdx * pdx + pdy * pdy;
                        const double outer = (sh.prim_br[a] + sh.prim_br[b]) - da;
                        if (outer <= 0.0 || pd2 >= (outer + guard) * (outer + guard)) return false;
                        const double inner = (sh.prim_rin[a] + sh.prim_rin[b]) - da - guard;
                        if (inner > 0.0 && pd2 < inner * inner) return true;
                        return poly_poly_sat_pre_fp64(sh, a, b, cr, sr, shAx, shAy, shBx, shBy, da) == TriBool::CertainTrue;
                    }
                    return poly_prim_pd_gt_tri(sh, a, b, cm1, sm1, p.ct, p.st, shift, da) == TriBool::CertainTrue;
                };
                if (sh.use_clusters) {
                    const int G = sh.n_clusters;
                    for (int gA = 0; gA < G; ++gA) {
                        const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                        const int a0 = sh.cl_start[gA];
                        const int a1 = a0 + sh.cl_count[gA];
                        double min_rc = sh.prim_rcore[a0];
                        for (int a = a0 + 1; a < a1; ++a) if (sh.prim_rcore[a] < min_rc) min_rc = sh.prim_rcore[a];
                        const double rA_eff = sh.cl_R[gA] - (h_xy + min_rc * chord);
                        for (int gB = 0; gB < G; ++gB) {
                            const double cR = rA_eff + sh.cl_R[gB];
                            if (cR <= 0.0) continue;
                            const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, p.ct, p.st);
                            const double cdx = (cB.x + dx) - cA.x;
                            const double cdy = (cB.y + dy) - cA.y;
                            if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                            const int b0 = sh.cl_start[gB];
                            const int b1 = b0 + sh.cl_count[gB];
                            for (int a = a0; a < a1; ++a) {
                                const double da = h_xy + sh.prim_rcore[a] * chord + safety;
                                const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, cm1, sm1);
                                for (int b = b0; b < b1; ++b) {
                                    if (eval_ta_ab(a, b, bca, da)) return true;
                                }
                            }
                        }
                    }
                    return false;
                }
                for (int a = 0; a < sh.n_prims; ++a) {
                    const double da = h_xy + sh.prim_rcore[a] * chord + safety;
                    const Vec2 bca = v2_rot({sh.prim_bcx[a], sh.prim_bcy[a]}, cm1, sm1);
                    for (int b = 0; b < sh.n_prims; ++b) {
                        if (eval_ta_ab(a, b, bca, da)) return true;
                    }
                }
                return false;
            }
        }
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_img(pid, sx, sy)) return true;
            }
            return false;
        }
        const int32_t cix = grid.cell_coord(xm);
        const int32_t ciy = grid.cell_coord(ym);
        for (int32_t dyc = -rad_cells; dyc <= rad_cells; ++dyc) {
            int32_t ny = (ciy + dyc) % grid.nc;
            if (ny < 0) ny += grid.nc;
            const int32_t row = ny * grid.nc;
            for (int32_t dxc = -rad_cells; dxc <= rad_cells; ++dxc) {
                int32_t nx = (cix + dxc) % grid.nc;
                if (nx < 0) nx += grid.nc;
                const int32_t cidx = row + nx;
                for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                    const int32_t pid = grid.cell_pids[ptr];
                    if (pid < min_pid) continue;
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_img(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    for (int32_t pid = min_pid; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_img(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

} // namespace rsa_voxel
