#pragma once

// Check all four corners or certify coverage by a combination of owners.

#include "cover_owners.cuh"
#include "single_owner.cuh"

#include <cstdint>

namespace rsa_voxel {

// Tier B-1: Certified 4-Corner Convex-Translation Owner (VX_HD, strict rsa_iv::Iv!)
VX_HD VX_NOINLINE bool tier_b_four_corner_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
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
    const double xs[2] = {box.x.lo, box.x.hi};
    const double ys[2] = {box.y.lo, box.y.hi};

    auto test_pair_4corners = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double cx = grid.shifted_delta(p.x, xm, sx);
        const double cy = grid.shifted_delta(p.y, ym, sy);
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        if (cx * cx + cy * cy >= reach * reach) return false;

        const IvSinCos cs2 = sh.is_centered_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : (half_angle_mode ? rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign)
                               : iv_trig::sincos_point_iv(p.t));

        if (sh.mode == ShapeMode::ArcSpline) {
            const Iv delta = rsa_iv::mul(Iv(sh.r_max), chord);
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xs[a])), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
                    const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ys[b])), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
                    if (arc_spline_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, delta) != TriBool::CertainTrue) {
                        return false;
                    }
                }
            }
            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::FourCornerConvex);
            out_leaf.k = 1u; out_leaf.sub_kind = 0u;
            out_leaf.pid[0] = static_cast<uint32_t>(pid);
            out_leaf.sx[0] = sx; out_leaf.sy[0] = sy;
            out_leaf.pa[0] = 0xFFFFu; out_leaf.pb[0] = 0xFFFFu;
            return true;
        }

        // Mode B: Fixed primitive pair (pa, pb) must cover all 4 spatial corners!
        const int G = sh.use_clusters ? sh.n_clusters : 1;
        for (int gA = 0; gA < G; ++gA) {
            const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
            const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
            for (int gB = 0; gB < G; ++gB) {
                if (sh.use_clusters) {
                    const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cs1.c.mid(), cs1.s.mid());
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, cs2.c.mid(), cs2.s.mid());
                    const double cdx = (cB.x + cx) - cA.x;
                    const double cdy = (cB.y + cy) - cA.y;
                    const double cR = sh.cl_R[gA] + sh.cl_R[gB] + h_xy.hi + 1e-6;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                }
                const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                for (int pa = a0; pa < a1; ++pa) {
                    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cs1.c.mid(), cs1.s.mid());
                    const Iv delta_a = rsa_iv::mul(Iv(sh.prim_rcore[pa]), chord);
                    for (int pb = b0; pb < b1; ++pb) {
                        // Cheap broad-phase primitive filter before 4-corner Iv check!
                        const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, cs2.c.mid(), cs2.s.mid());
                        const double pdx = (bcb.x + cx) - bca.x;
                        const double pdy = (bcb.y + cy) - bca.y;
                        const double p_outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta_a.lo + h_xy.hi + 1e-6;
                        if (p_outer <= 0.0 || pdx * pdx + pdy * pdy >= p_outer * p_outer) continue;
                        bool all4 = true;
                        for (int a = 0; a < 2 && all4; ++a) {
                            for (int b = 0; b < 2 && all4; ++b) {
                                const IvVec2 shf{
                                    rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(xs[a])), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L))),
                                    rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(ys[b])), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)))
                                };
                                if (poly_prim_pd_gt_iv(sh, pa, pb, cs1.c, cs1.s, cs2.c, cs2.s, shf, delta_a) != TriBool::CertainTrue) {
                                    all4 = false;
                                }
                            }
                        }
                        if (all4) {
                            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::FourCornerConvex);
                            out_leaf.k = 1u; out_leaf.sub_kind = 0u;
                            out_leaf.pid[0] = static_cast<uint32_t>(pid);
                            out_leaf.sx[0] = sx; out_leaf.sy[0] = sy;
                            out_leaf.pa[0] = static_cast<uint16_t>(pa);
                            out_leaf.pb[0] = static_cast<uint16_t>(pb);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + h_xy.hi + 1e-6;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (test_pair_4corners(pid, sx, sy)) return true;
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
                    const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                    const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                    if (test_pair_4corners(pid, sx, sy)) return true;
                }
            }
        }
        return false;
    }

    for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (test_pair_4corners(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
            }
        }
    }
    return false;
}

// Tier B-2: Certified Multi-Body Affine Farkas Voxel Elimination (VX_HD, strict rsa_iv::Iv!)
// Eliminates multi-particle contact pockets (2/3/4 neighbors) WITHOUT subdividing to 10^-12!
VX_HD VX_NOINLINE bool tier_b_farkas_kill_iv(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    CertLeaf& out_leaf
) noexcept {
    const DyadicBoxIv box = voxel_to_box_iv(v, lx, ly, lt, grid.L, sh.theta_period, half_angle_mode, sh.is_centered_disk != 0);
    const double xm = box.x.mid(), ym = box.y.mid();
    const double hx = box.x.radius(), hy = box.y.radius();
    const RotLinIv rlin = compute_rot_lin_iv(box.t, box.chart_sign, half_angle_mode, sh.is_centered_disk != 0);
    const double sweep = hx + hy + rlin.chord.hi * sh.r_core_max + 1e-6;

    CoverOwnerIv owners[6];
    int n_owners = 0;
    int attempts = 0;

    auto collect_particle = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> int {
        // Returns +1 if single owner covered the whole box (count==0!), 0 otherwise
        const DevicePose& b = grid.placed[pid];
        const double dx = grid.shifted_delta(b.x, xm, sx);
        const double dy = grid.shifted_delta(b.y, ym, sy);
        const double reach_global = 2.0 * sh.r_max + sweep;
        if (dx * dx + dy * dy >= reach_global * reach_global) return 0;

        if (sh.mode == ShapeMode::ArcSpline) {
            auto emit_arc_farkas_single = [&](const CoverOwnerIv& ow) noexcept {
                out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                out_leaf.k = 1u; out_leaf.sub_kind = 1u;
                out_leaf.pid[0] = ow.pid; out_leaf.sx[0] = ow.sx; out_leaf.sy[0] = ow.sy;
                out_leaf.pa[0] = ow.pa; out_leaf.pb[0] = ow.pb;
                out_leaf.owner_mode[0] = ow.owner_mode;
                out_leaf.cut_idx[0] = 0u;
                out_leaf.weight[0] = 1.0;
            };
            if (sh.is_centered_disk) {
                CoverOwnerIv ow{};
                ow.pid = static_cast<uint32_t>(pid);
                if (build_material_ball_owner_iv(sh, 0xFFFFu, 0xFFFFu, box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                    if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                    if (n_owners < 6) owners[n_owners++] = ow;
                }
                return 0;
            }
            if (sh.is_disk_hull) {
                // Check unique distinct disks (arc centers with rad > 0)
                for (int ia = 0; ia < sh.n_arcs && n_owners < 6 && attempts < 96; ++ia) {
                    if (sh.arc_rad[ia] <= 0.0) continue;
                    if (ia > 0 && sh.arc_cx[ia] == sh.arc_cx[ia - 1] && sh.arc_cy[ia] == sh.arc_cy[ia - 1] && sh.arc_rad[ia] == sh.arc_rad[ia - 1]) continue;
                    for (int ib = 0; ib < sh.n_arcs && n_owners < 6 && attempts < 96; ++ib) {
                        if (sh.arc_rad[ib] <= 0.0) continue;
                        if (ib > 0 && sh.arc_cx[ib] == sh.arc_cx[ib - 1] && sh.arc_cy[ib] == sh.arc_cy[ib - 1] && sh.arc_rad[ib] == sh.arc_rad[ib - 1]) continue;
                        ++attempts;
                        CoverOwnerIv ow{};
                        ow.pid = static_cast<uint32_t>(pid);
                        if (build_material_ball_owner_iv(sh, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib),
                                                         box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                            if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                            owners[n_owners++] = ow;
                        }
                    }
                }
            } else if (sh.r_in > 0.0) {
                // Inscribed disk fallback owner for general smooth ArcSpline
                CoverOwnerIv ow{};
                ow.pid = static_cast<uint32_t>(pid);
                if (build_material_ball_owner_iv(sh, 0xFFFFu, 0xFFFFu, box, rlin, b, sx, sy, grid.L, half_angle_mode, ow)) {
                    if (ow.count == 0) { emit_arc_farkas_single(ow); return +1; }
                    if (n_owners < 6) owners[n_owners++] = ow;
                }
            }
            return 0;
        }

        // Mode B: PrimitiveUnion
        const double cm1 = rlin.cs_mid.c.mid(), sm1 = rlin.cs_mid.s.mid();
        const double cm2 = b.ct, sm2 = b.st;
        const int G = sh.use_clusters ? sh.n_clusters : 1;
        for (int gA = 0; gA < G && n_owners < 6 && attempts < 128; ++gA) {
            const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
            const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
            for (int gB = 0; gB < G && n_owners < 6 && attempts < 128; ++gB) {
                if (sh.use_clusters) {
                    const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                    const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, cm2, sm2);
                    const double cdx = (cB.x + dx) - cA.x;
                    const double cdy = (cB.y + dy) - cA.y;
                    const double cR = sh.cl_R[gA] + sh.cl_R[gB] + sweep;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                }
                const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                for (int pa = a0; pa < a1 && n_owners < 6 && attempts < 128; ++pa) {
                    const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cm1, sm1);
                    for (int pb = b0; pb < b1 && n_owners < 6 && attempts < 128; ++pb) {
                        const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, cm2, sm2);
                        const double pdx = (bcb.x + dx) - bca.x;
                        const double pdy = (bcb.y + dy) - bca.y;
                        const double pR = sh.prim_br[pa] + sh.prim_br[pb] + sweep;
                        if (pdx * pdx + pdy * pdy >= pR * pR) continue;
                        ++attempts;
                        CoverOwnerIv ow{};
                        ow.pid = static_cast<uint32_t>(pid);
                        const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
                        const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
                        bool ok = false;
                        if (ka == PrimKind::Poly && kb == PrimKind::Poly) {
                            ok = build_polygon_owner_iv(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                        box, rlin, b, sx, sy, grid.L, half_angle_mode, ow);
                        } else if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
                            ok = build_material_ball_owner_iv(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                              box, rlin, b, sx, sy, grid.L, half_angle_mode, ow);
                        }
                        if (!ok) continue;
                        if (ow.count == 0) {
                            // Single owner proved globally positive on the whole box via Farkas cuts!
                            out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                            out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                            out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                            out_leaf.k = 1u;
                            out_leaf.sub_kind = 1u; // verified by single owner's certified cuts!
                            out_leaf.pid[0] = ow.pid; out_leaf.sx[0] = ow.sx; out_leaf.sy[0] = ow.sy;
                            out_leaf.pa[0] = ow.pa; out_leaf.pb[0] = ow.pb;
                            out_leaf.owner_mode[0] = ow.owner_mode;
                            out_leaf.cut_idx[0] = 0u;
                            out_leaf.weight[0] = 1.0;
                            return +1;
                        }
                        owners[n_owners++] = ow;
                    }
                }
            }
        }
        return 0;
    };

    if (grid.use_grid) {
        const double reach = 2.0 * sh.r_max + sweep;
        int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = 0; pid < grid.n_placed && n_owners < 6 && attempts < 128; ++pid) {
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                if (collect_particle(pid, sx, sy) > 0) return true;
            }
        } else {
            const int32_t cix = grid.cell_coord(xm);
            const int32_t ciy = grid.cell_coord(ym);
            for (int32_t dyc = -rad_cells; dyc <= rad_cells && n_owners < 6 && attempts < 128; ++dyc) {
                int32_t ny = (ciy + dyc) % grid.nc;
                if (ny < 0) ny += grid.nc;
                const int32_t row = ny * grid.nc;
                for (int32_t dxc = -rad_cells; dxc <= rad_cells && n_owners < 6 && attempts < 128; ++dxc) {
                    int32_t nx = (cix + dxc) % grid.nc;
                    if (nx < 0) nx += grid.nc;
                    const int32_t cidx = row + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1] && n_owners < 6 && attempts < 128; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        const int8_t sx = grid.min_img_shift(grid.placed[pid].x, xm);
                        const int8_t sy = grid.min_img_shift(grid.placed[pid].y, ym);
                        if (collect_particle(pid, sx, sy) > 0) return true;
                    }
                }
            }
        }
    } else {
        for (int32_t pid = 0; pid < grid.n_placed && n_owners < 6 && attempts < 128; ++pid) {
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim && n_owners < 6; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim && n_owners < 6; ++sy) {
                    if (collect_particle(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy)) > 0) return true;
                }
            }
        }
    }

    if (n_owners < 2) return false;

    // 1. Fast path: try single-cut owners (count == 1) directly for O(1) weighted Farkas certificate!
    {
        const CoverPlaneIv* sel[6];
        int32_t sel_o[6];
        uint8_t sel_c[6];
        int m_single = 0;
        for (int i = 0; i < n_owners; ++i) {
            if (owners[i].count == 1) {
                sel[m_single] = &owners[i].cuts[0];
                sel_o[m_single] = i;
                sel_c[m_single] = 0u;
                ++m_single;
                if (m_single >= 2) {
                    FarkasSolution sol{};
                    if (cover_contradiction_iv(sel, sel_o, sel_c, m_single, &sol)) {
                        out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
                        out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
                        out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
                        out_leaf.k = static_cast<uint8_t>(sol.k);
                        out_leaf.sub_kind = 0u; // Direct weighted single-cut Farkas!
                        for (int j = 0; j < 4; ++j) {
                            if (j < sol.k) {
                                const auto& ow = owners[sol.owner_idx[j]];
                                out_leaf.pid[j] = ow.pid;
                                out_leaf.sx[j] = ow.sx;
                                out_leaf.sy[j] = ow.sy;
                                out_leaf.pa[j] = ow.pa;
                                out_leaf.pb[j] = ow.pb;
                                out_leaf.owner_mode[j] = ow.owner_mode;
                                out_leaf.cut_idx[j] = sol.cut_idx[j];
                                out_leaf.weight[j] = sol.weight[j];
                            } else {
                                out_leaf.pid[j] = 0u; out_leaf.sx[j] = 0; out_leaf.sy[j] = 0;
                                out_leaf.pa[j] = 0u; out_leaf.pb[j] = 0u; out_leaf.owner_mode[j] = 0u;
                                out_leaf.cut_idx[j] = 0u; out_leaf.weight[j] = 0.0;
                            }
                        }
                        return true;
                    }
                }
            }
        }
    }

    // 2. General multi-cut polygon Farkas over up to 4 owners (k <= 4 so CertLeaf stores all k owners!)
    const int n_try = (n_owners > 4) ? 4 : n_owners;
    if (all_failures_excluded_iv(owners, n_try)) {
        out_leaf.ix = v.ix; out_leaf.iy = v.iy; out_leaf.it = v.it;
        out_leaf.lx = lx; out_leaf.ly = ly; out_leaf.lt = lt;
        out_leaf.witness_kind = static_cast<uint8_t>(WitnessKind::MultiBodyFarkas);
        out_leaf.k = static_cast<uint8_t>(n_try);
        out_leaf.sub_kind = 1u; // General multi-cut Farkas across these k <= 4 owners!
        for (int j = 0; j < 4; ++j) {
            if (j < n_try) {
                const auto& ow = owners[j];
                out_leaf.pid[j] = ow.pid;
                out_leaf.sx[j] = ow.sx;
                out_leaf.sy[j] = ow.sy;
                out_leaf.pa[j] = ow.pa;
                out_leaf.pb[j] = ow.pb;
                out_leaf.owner_mode[j] = ow.owner_mode;
                out_leaf.cut_idx[j] = 0u;
                out_leaf.weight[j] = 1.0;
            } else {
                out_leaf.pid[j] = 0u; out_leaf.sx[j] = 0; out_leaf.sy[j] = 0;
                out_leaf.pa[j] = 0u; out_leaf.pb[j] = 0u; out_leaf.owner_mode[j] = 0u;
                out_leaf.cut_idx[j] = 0u; out_leaf.weight[j] = 0.0;
            }
        }
        return true;
    }
    return false;
}

} // namespace rsa_voxel
