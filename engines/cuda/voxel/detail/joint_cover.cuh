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
                    if (arc_spline_pd_gt_iv<true>(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, delta) != TriBool::CertainTrue) {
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

// Fast Guarded FP64 Multi-Body Affine Farkas Elimination (non-strict voxel_eliminated_fp64 mode).
// Uses strict conservative FP64 margins (1e-10 * scale + geom_guard) and zero interval arithmetic,
// keeping --strict-cert on outward-rounded tier_b_farkas_kill_iv.
struct CoverPlaneFp64 {
    double nx;
    double ny;
    double nt;
    double m;
};

struct CoverOwnerFp64 {
    CoverPlaneFp64 cuts[4];
    int32_t count;
};

VX_HD VX_INLINE bool add_cover_plane_fp64(
    CoverOwnerFp64& owner,
    double M, double Nx, double Ny, double Nt, double err_margin
) noexcept {
    if (!rsa_iv::detail::isfinite_d(M) || !rsa_iv::detail::isfinite_d(Nx) ||
        !rsa_iv::detail::isfinite_d(Ny) || !rsa_iv::detail::isfinite_d(Nt)) {
        return false;
    }
    const double ax = rsa_iv::detail::abs_d(Nx);
    const double ay = rsa_iv::detail::abs_d(Ny);
    const double at = rsa_iv::detail::abs_d(Nt);
    const double m_cert = M - err_margin;
    const double range = ax + ay + at;
    if (m_cert > range * (1.0 + 1e-12) + 1e-13) return true;
    if (m_cert + range <= 0.0) return false;
    if (owner.count >= 4) return false;
    double max_n = ax;
    if (ay > max_n) max_n = ay;
    if (at > max_n) max_n = at;
    if (!(max_n > 0.0)) return false;
    const double inv_s = 1.0 / max_n;
    const double fm = m_cert * inv_s - 1e-11;
    if (!rsa_iv::detail::isfinite_d(fm)) return false;
    owner.cuts[owner.count++] = CoverPlaneFp64{Nx * inv_s, Ny * inv_s, Nt * inv_s, fm};
    return true;
}

VX_HD VX_INLINE bool positive_combination_fp64(
    const CoverPlaneFp64* const* p,
    const double* raw_weights,
    int k
) noexcept {
    if (k < 2 || k > 4) return false;
    const double sgn = (raw_weights[0] >= 0.0) ? 1.0 : -1.0;
    double max_w = 0.0;
    for (int i = 0; i < k; ++i) {
        const double wi = sgn * raw_weights[i];
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        if (wi > max_w) max_w = wi;
    }
    if (!(max_w > 0.0)) return false;
    const double inv_w = 1.0 / max_w;
    double M_sum = 0.0, X_sum = 0.0, Y_sum = 0.0, T_sum = 0.0, scale = 0.0;
    for (int i = 0; i < k; ++i) {
        const double wi = (sgn * raw_weights[i]) * inv_w;
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        const CoverPlaneFp64& pl = *p[i];
        M_sum += wi * pl.m;
        X_sum += wi * pl.nx;
        Y_sum += wi * pl.ny;
        T_sum += wi * pl.nt;
        scale += wi * (rsa_iv::detail::abs_d(pl.m) + rsa_iv::detail::abs_d(pl.nx) +
                       rsa_iv::detail::abs_d(pl.ny) + rsa_iv::detail::abs_d(pl.nt) + 1.0);
    }
    const double rhs = rsa_iv::detail::abs_d(X_sum) + rsa_iv::detail::abs_d(Y_sum) + rsa_iv::detail::abs_d(T_sum);
    return M_sum > rhs + 1e-10 * scale;
}

VX_HD VX_INLINE double det3_plane_fp64(const CoverPlaneFp64& a, const CoverPlaneFp64& b, const CoverPlaneFp64& c) noexcept {
    return a.nx * (b.ny * c.nt - b.nt * c.ny) +
           a.ny * (b.nt * c.nx - b.nx * c.nt) +
           a.nt * (b.nx * c.ny - b.ny * c.nx);
}

VX_HD VX_INLINE bool cover_contradiction_fp64(
    const CoverPlaneFp64* const* sel,
    int depth
) noexcept {
    const CoverPlaneFp64* d = sel[depth - 1];
    const double dn[3] = {d->nx, d->ny, d->nt};
    for (int i = 0; i + 1 < depth; ++i) {
        const CoverPlaneFp64* a = sel[i];
        const CoverPlaneFp64* p2[2] = {a, d};
        const double an[3] = {a->nx, a->ny, a->nt};
        for (int h = 0; h < 3; ++h) {
            const double w[2] = {dn[h], -an[h]};
            if (positive_combination_fp64(p2, w, 2)) return true;
        }
        {
            const double w[2] = {1.0, 1.0};
            if (positive_combination_fp64(p2, w, 2)) return true;
        }
        for (int j = i + 1; j + 1 < depth; ++j) {
            const CoverPlaneFp64* b = sel[j];
            const CoverPlaneFp64* p3[3] = {a, b, d};
            const double bn[3] = {b->nx, b->ny, b->nt};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[3] = {
                    bn[u] * dn[v] - bn[v] * dn[u],
                    dn[u] * an[v] - dn[v] * an[u],
                    an[u] * bn[v] - an[v] * bn[u]
                };
                if (positive_combination_fp64(p3, w, 3)) return true;
            }
            for (int l = j + 1; l + 1 < depth; ++l) {
                const CoverPlaneFp64* c = sel[l];
                const CoverPlaneFp64* p4[4] = {a, b, c, d};
                const double w[4] = {
                    det3_plane_fp64(*b, *c, *d),
                    -det3_plane_fp64(*a, *c, *d),
                    det3_plane_fp64(*a, *b, *d),
                    -det3_plane_fp64(*a, *b, *c)
                };
                if (positive_combination_fp64(p4, w, 4)) return true;
            }
        }
    }
    return false;
}

VX_HD VX_INLINE bool all_failures_excluded_fp64(
    const CoverOwnerFp64* owners,
    int n_owners
) noexcept {
    if (n_owners < 2 || n_owners > 4) return false;
    for (int i = 0; i < n_owners; ++i) {
        if (owners[i].count <= 0 || owners[i].count > 4) return false;
    }
    const CoverPlaneFp64* sel[4];
    int budget = 128;
    for (int k0 = 0; k0 < owners[0].count; ++k0) {
        sel[0] = &owners[0].cuts[k0];
        for (int k1 = 0; k1 < owners[1].count; ++k1) {
            if (--budget < 0) return false;
            sel[1] = &owners[1].cuts[k1];
            if (cover_contradiction_fp64(sel, 2)) continue;
            if (n_owners == 2) return false;
            for (int k2 = 0; k2 < owners[2].count; ++k2) {
                if (--budget < 0) return false;
                sel[2] = &owners[2].cuts[k2];
                if (cover_contradiction_fp64(sel, 3)) continue;
                if (n_owners == 3) return false;
                for (int k3 = 0; k3 < owners[3].count; ++k3) {
                    if (--budget < 0) return false;
                    sel[3] = &owners[3].cuts[k3];
                    if (!cover_contradiction_fp64(sel, 4)) return false;
                }
            }
        }
    }
    return true;
}

VX_HD VX_INLINE bool build_material_ball_owner_fp64(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    double xm, double ym, double hx, double hy, double hxy,
    double cm1, double sm1, double ht, double e2_coeff,
    const DevicePose& b, int8_t sx, int8_t sy, double L,
    CoverOwnerFp64& owner
) noexcept {
    owner.count = 0;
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

    const double R = ra + rb;
    if (R <= 0.0) return false;
    const double shift_x = (b.x - xm) + static_cast<double>(sx) * L;
    const double shift_y = (b.y - ym) + static_cast<double>(sy) * L;
    const double cm2 = b.ct, sm2 = b.st;

    double lam_a = 0.0, lam_b = 0.0;
    if (a_seg || b_seg) {
        const Vec2 A0 = v2_rot({ax0, ay0}, cm1, sm1);
        const Vec2 A1 = a_seg ? v2_rot({ax1, ay1}, cm1, sm1) : A0;
        const Vec2 B0 = v2_add(v2_rot({bx0, by0}, cm2, sm2), {shift_x, shift_y});
        const Vec2 B1 = b_seg ? v2_add(v2_rot({bx1, by1}, cm2, sm2), {shift_x, shift_y}) : B0;
        double best_d2 = 1e300;
        auto try_uv = [&](double u, double vv) noexcept {
            if (u < 0.0) u = 0.0;
            if (u > 1.0) u = 1.0;
            if (vv < 0.0) vv = 0.0;
            if (vv > 1.0) vv = 1.0;
            const double px = A0.x + u * (A1.x - A0.x);
            const double py = A0.y + u * (A1.y - A0.y);
            const double qx = B0.x + vv * (B1.x - B0.x);
            const double qy = B0.y + vv * (B1.y - B0.y);
            const double d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
            if (d2 < best_d2) { best_d2 = d2; lam_a = u; lam_b = vv; }
        };
        const Vec2 ea = v2_sub(A1, A0), eb = v2_sub(B1, B0);
        const double eaa = v2_norm2(ea), ebb = v2_norm2(eb);
        if (a_seg && b_seg) {
            const double det = v2_cross(ea, eb);
            if (rsa_iv::detail::abs_d(det) > 1e-30) {
                const Vec2 w = v2_sub(B0, A0);
                const double u = v2_cross(w, eb) / det;
                const double vv = v2_cross(w, ea) / det;
                if (u >= 0.0 && u <= 1.0 && vv >= 0.0 && vv <= 1.0) try_uv(u, vv);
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

    const double uax = a_seg ? (ax0 + lam_a * (ax1 - ax0)) : ax0;
    const double uay = a_seg ? (ay0 + lam_a * (ay1 - ay0)) : ay0;
    const double ubx = b_seg ? (bx0 + lam_b * (bx1 - bx0)) : bx0;
    const double uby = b_seg ? (by0 + lam_b * (by1 - by0)) : by0;
    const Vec2 pa_rot = v2_rot({uax, uay}, cm1, sm1);
    const Vec2 pb_rot = v2_rot({ubx, uby}, cm2, sm2);
    const double d0x = (shift_x + pb_rot.x) - pa_rot.x;
    const double d0y = (shift_y + pb_rot.y) - pa_rot.y;

    const double lever = vx_sqrt(uax * uax + uay * uay);
    const double safety = sh.geom_guard + 1e-11;
    const double R_eff = R - e2_coeff * lever - safety;
    if (R_eff <= 0.0) return false;
    const double L_max = hxy + ht * lever;
    const double d0_sq = d0x * d0x + d0y * d0y;
    const double M = R_eff * R_eff - d0_sq - L_max * L_max;
    const double Nx = 2.0 * d0x * hx;
    const double Ny = 2.0 * d0y * hy;
    const double Nt = 2.0 * (d0x * (-pa_rot.y) + d0y * pa_rot.x) * ht;
    const double err = 1e-10 * (R_eff * R_eff + d0_sq + L_max * L_max + 1.0);
    return add_cover_plane_fp64(owner, M, Nx, Ny, Nt, err);
}

VX_HD VX_INLINE bool build_polygon_owner_fp64(
    const Shape2D& sh,
    uint16_t pa, uint16_t pb,
    double xm, double ym, double hx, double hy, double hxy,
    double cm1, double sm1, double ht, double e2_coeff, double chord,
    const DevicePose& b, int8_t sx, int8_t sy, double L,
    CoverOwnerFp64& owner
) noexcept {
    owner.count = 0;
    if (static_cast<PrimKind>(sh.prim_kind[pa]) != PrimKind::Poly ||
        static_cast<PrimKind>(sh.prim_kind[pb]) != PrimKind::Poly) {
        return false;
    }
    const int nva = static_cast<int>(sh.prim_nv[pa]);
    const int nvb = static_cast<int>(sh.prim_nv[pb]);
    const int oa = static_cast<int>(sh.prim_voff[pa]);
    const int ob = static_cast<int>(sh.prim_voff[pb]);
    const double shift_x = (b.x - xm) + static_cast<double>(sx) * L;
    const double shift_y = (b.y - ym) + static_cast<double>(sy) * L;
    const double cm2 = b.ct, sm2 = b.st;
    const double cr = cm1 * cm2 + sm1 * sm2;
    const double sr = cm1 * sm2 - sm1 * cm2;

    // 1. Rotating edge normals of A: inward normal n_in = (vy0 - vy1, vx1 - vx0)
    for (int i = 0; i < nva; ++i) {
        const int i2 = (i + 1 == nva) ? 0 : (i + 1);
        const double vx0 = sh.poly_vx[oa + i], vy0 = sh.poly_vy[oa + i];
        const double nloc_x = vy0 - sh.poly_vy[oa + i2];
        const double nloc_y = sh.poly_vx[oa + i2] - vx0;
        const double n_norm = vx_sqrt(nloc_x * nloc_x + nloc_y * nloc_y);
        if (n_norm <= 0.0) return false;
        const Vec2 u_mid = v2_rot({nloc_x, nloc_y}, cm1, sm1);
        const double const_a = -(nloc_x * vx0 + nloc_y * vy0);

        // Support vertex of B along u_mid in B's local frame: R(t1 - t2) nloc
        const double uBx = cr * nloc_x + sr * nloc_y;
        const double uBy = -sr * nloc_x + cr * nloc_y;
        int kb = 0;
        double best_b = sh.poly_vx[ob] * uBx + sh.poly_vy[ob] * uBy;
        for (int k = 1; k < nvb; ++k) {
            const double val = sh.poly_vx[ob + k] * uBx + sh.poly_vy[ob + k] * uBy;
            if (val > best_b) { best_b = val; kb = k; }
        }
        const Vec2 vb_rot = v2_rot({sh.poly_vx[ob + kb], sh.poly_vy[ob + kb]}, cm2, sm2);
        const double Wx = shift_x + vb_rot.x;
        const double Wy = shift_y + vb_rot.y;
        const double W_norm = vx_sqrt(Wx * Wx + Wy * Wy);
        const double rem_rot = e2_coeff * n_norm * W_norm;
        const double rem_cross = chord * n_norm * hxy;
        const double M0 = (u_mid.x * Wx + u_mid.y * Wy) + const_a;
        const double M = M0 - rem_rot - rem_cross;
        const double Nx = -u_mid.x * hx;
        const double Ny = -u_mid.y * hy;
        const double Nt = ht * ((-u_mid.y) * Wx + u_mid.x * Wy);
        const double err = n_norm * (sh.geom_guard + 1e-11) +
                           1e-10 * (n_norm * (W_norm + hxy + 1.0) + rsa_iv::detail::abs_d(M0) + 1.0);
        if (!add_cover_plane_fp64(owner, M, Nx, Ny, Nt, err)) return false;
    }

    // 2. Fixed outward edge normals of B: m_loc = (vy1 - vy0, vx0 - vx1)
    for (int j = 0; j < nvb; ++j) {
        const int j2 = (j + 1 == nvb) ? 0 : (j + 1);
        const double vx0 = sh.poly_vx[ob + j], vy0 = sh.poly_vy[ob + j];
        const double mloc_x = sh.poly_vy[ob + j2] - vy0;
        const double mloc_y = vx0 - sh.poly_vx[ob + j2];
        const double m_norm = vx_sqrt(mloc_x * mloc_x + mloc_y * mloc_y);
        if (m_norm <= 0.0) return false;
        const Vec2 m_w = v2_rot({mloc_x, mloc_y}, cm2, sm2);
        const Vec2 vb_rot = v2_rot({vx0, vy0}, cm2, sm2);

        // Support vertex of A maximizing (-m_w) . R(tm) v_a = (-R(t2 - t1) m_loc) . v_a
        const double uAx = -(cr * mloc_x - sr * mloc_y);
        const double uAy = -(sr * mloc_x + cr * mloc_y);
        int ka = 0;
        double best_a = sh.poly_vx[oa] * uAx + sh.poly_vy[oa] * uAy;
        for (int k = 1; k < nva; ++k) {
            const double val = sh.poly_vx[oa + k] * uAx + sh.poly_vy[oa + k] * uAy;
            if (val > best_a) { best_a = val; ka = k; }
        }
        const double lvax = sh.poly_vx[oa + ka], lvay = sh.poly_vy[oa + ka];
        const Vec2 va_rot = v2_rot({lvax, lvay}, cm1, sm1);
        const double lever = vx_sqrt(lvax * lvax + lvay * lvay);
        const double diffx = (shift_x + vb_rot.x) - va_rot.x;
        const double diffy = (shift_y + vb_rot.y) - va_rot.y;
        const double rem_rot = m_norm * e2_coeff * lever;
        const double M0 = m_w.x * diffx + m_w.y * diffy;
        const double M = M0 - rem_rot;
        const double Nx = -m_w.x * hx;
        const double Ny = -m_w.y * hy;
        const double Nt = -ht * (m_w.x * (-va_rot.y) + m_w.y * va_rot.x);
        const double err = m_norm * (sh.geom_guard + 1e-11) +
                           1e-10 * (m_norm * (lever + hxy + 1.0) + rsa_iv::detail::abs_d(M0) + 1.0);
        if (!add_cover_plane_fp64(owner, M, Nx, Ny, Nt, err)) return false;
    }
    return true;
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_NOINLINE bool tier_b_farkas_kill_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt
) noexcept {
    const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hx = 0.5 * dx_step;
    const double hy = 0.5 * dy_step;
    const double hxy = vx_sqrt(hx * hx + hy * hy);

    // Disks have no angular coordinate. Use the two-dimensional test.
    if constexpr (Kind == ShapeDispatch::Disk) {
        (void)lt;
        struct Plane2D { double nx, ny, m; };
        Plane2D planes[6];
        int n_pl = 0;
        const double safety = sh.geom_guard + 1e-11;
        const double R_eff = 2.0 * sh.arc_rad[0] - safety;
        if (R_eff <= 0.0) return false;
        const double R_eff2 = R_eff * R_eff;
        const double h2 = hx * hx + hy * hy;
        const double reach = 2.0 * sh.r_max + hx + hy + 1e-6;
        const double reach2 = reach * reach;

        auto check_2d_combo = [&](const Plane2D* const* pl, const double* rw, int k) noexcept -> bool {
            const double sgn = (rw[0] >= 0.0) ? 1.0 : -1.0;
            double mw = 0.0;
            for (int i = 0; i < k; ++i) {
                const double w = sgn * rw[i];
                if (!(w >= 0.0) || !rsa_iv::detail::isfinite_d(w)) return false;
                if (w > mw) mw = w;
            }
            if (!(mw > 0.0)) return false;
            const double inv = 1.0 / mw;
            double ms = 0.0, xs = 0.0, ys = 0.0, sc = 0.0;
            for (int i = 0; i < k; ++i) {
                const double w = (sgn * rw[i]) * inv;
                ms += w * pl[i]->m;
                xs += w * pl[i]->nx;
                ys += w * pl[i]->ny;
                sc += w * (rsa_iv::detail::abs_d(pl[i]->m) + rsa_iv::detail::abs_d(pl[i]->nx) +
                           rsa_iv::detail::abs_d(pl[i]->ny) + 1.0);
            }
            return ms > rsa_iv::detail::abs_d(xs) + rsa_iv::detail::abs_d(ys) + 1e-10 * sc;
        };

        auto add_disk = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
            const DevicePose& p = grid.placed[pid];
            const double dx = grid.shifted_delta(p.x, xm, sx);
            const double dy = grid.shifted_delta(p.y, ym, sy);
            const double d2 = dx * dx + dy * dy;
            if (d2 >= reach2) return false;
            const double M = (R_eff2 - d2 - h2) - 1e-10 * (R_eff2 + d2 + h2 + 1.0);
            const double Nx = 2.0 * dx * hx;
            const double Ny = 2.0 * dy * hy;
            const double ax = rsa_iv::detail::abs_d(Nx);
            const double ay = rsa_iv::detail::abs_d(Ny);
            const double range = ax + ay;
            if (M > range * (1.0 + 1e-12) + 1e-13) return true;
            if (M + range <= 0.0) return false;
            const double mn = (ax > ay) ? ax : ay;
            if (!(mn > 0.0) || n_pl >= 6) return false;
            const double inv = 1.0 / mn;
            const Plane2D cur{Nx * inv, Ny * inv, M * inv - 1e-11};
            planes[n_pl] = cur;
            // Check each additional plane against the preceding ones.
            const Plane2D* d = &planes[n_pl];
            for (int i = 0; i < n_pl; ++i) {
                const Plane2D* a = &planes[i];
                const Plane2D* p2[2] = {a, d};
                const double w0[2] = {d->nx, -a->nx};
                const double w1[2] = {d->ny, -a->ny};
                const double w2[2] = {1.0, 1.0};
                if (check_2d_combo(p2, w0, 2) || check_2d_combo(p2, w1, 2) || check_2d_combo(p2, w2, 2)) {
                    return true;
                }
                for (int j = i + 1; j < n_pl; ++j) {
                    const Plane2D* b = &planes[j];
                    const Plane2D* p3[3] = {a, b, d};
                    const double w3[3] = {
                        b->nx * d->ny - b->ny * d->nx,
                        d->nx * a->ny - d->ny * a->nx,
                        a->nx * b->ny - a->ny * b->nx
                    };
                    if (check_2d_combo(p3, w3, 3)) return true;
                }
            }
            ++n_pl;
            return false;
        };

        if (grid.use_grid) {
            int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
            if (rad_cells < 1) rad_cells = 1;
            if (2 * rad_cells + 1 >= grid.nc) {
                for (int32_t pid = 0; pid < grid.n_placed && n_pl < 6; ++pid) {
                    if (add_disk(pid, grid.min_img_shift(grid.placed[pid].x, xm),
                                 grid.min_img_shift(grid.placed[pid].y, ym))) return true;
                }
                return false;
            }
            const int32_t cix = grid.cell_coord(xm);
            const int32_t ciy = grid.cell_coord(ym);
            for (int32_t dyc = -rad_cells; dyc <= rad_cells && n_pl < 6; ++dyc) {
                int32_t ny = (ciy + dyc) % grid.nc;
                if (ny < 0) ny += grid.nc;
                const int32_t row = ny * grid.nc;
                for (int32_t dxc = -rad_cells; dxc <= rad_cells && n_pl < 6; ++dxc) {
                    int32_t nx = (cix + dxc) % grid.nc;
                    if (nx < 0) nx += grid.nc;
                    const int32_t cidx = row + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1] && n_pl < 6; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        if (add_disk(pid, grid.min_img_shift(grid.placed[pid].x, xm),
                                     grid.min_img_shift(grid.placed[pid].y, ym))) return true;
                    }
                }
            }
            return false;
        }
        for (int32_t pid = 0; pid < grid.n_placed && n_pl < 6; ++pid) {
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim && n_pl < 6; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim && n_pl < 6; ++sy) {
                    if (add_disk(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return true;
                }
            }
        }
        return false;
    } else {
        if constexpr (Kind == ShapeDispatch::Any) {
            if (sh.is_centered_disk) {
                return tier_b_farkas_kill_fp64<ShapeDispatch::Disk>(sh, grid, v, lx, ly, lt);
            }
        }
        const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
        const double tm = (static_cast<double>(v.it) + 0.5) * dt_step;
        const double ht = 0.5 * dt_step;
        const double e2_coeff = 0.5 * ht * ht;
        const double chord = (ht < 2.0) ? ht : 2.0;
        double cm1 = 1.0, sm1 = 0.0;
        vx_sincos_fp64(tm, cm1, sm1);

        const double sweep = hx + hy + chord * sh.r_core_max + 1e-6;
        const double reach = 2.0 * sh.r_max + sweep;
        const double reach2 = reach * reach;

        CoverOwnerFp64 owners[6];
        int n_owners = 0;
        int attempts = 0;

        auto collect_particle = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> int {
            const DevicePose& b = grid.placed[pid];
            const double dx = grid.shifted_delta(b.x, xm, sx);
            const double dy = grid.shifted_delta(b.y, ym, sy);
            if (dx * dx + dy * dy >= reach2) return 0;

            if constexpr (Kind == ShapeDispatch::ArcSpline) {
                if (sh.is_disk_hull) {
                    for (int ia = 0; ia < sh.n_arcs && n_owners < 6 && attempts < 96; ++ia) {
                        if (sh.arc_rad[ia] <= 0.0) continue;
                        if (ia > 0 && sh.arc_cx[ia] == sh.arc_cx[ia - 1] && sh.arc_cy[ia] == sh.arc_cy[ia - 1] && sh.arc_rad[ia] == sh.arc_rad[ia - 1]) continue;
                        for (int ib = 0; ib < sh.n_arcs && n_owners < 6 && attempts < 96; ++ib) {
                            if (sh.arc_rad[ib] <= 0.0) continue;
                            if (ib > 0 && sh.arc_cx[ib] == sh.arc_cx[ib - 1] && sh.arc_cy[ib] == sh.arc_cy[ib - 1] && sh.arc_rad[ib] == sh.arc_rad[ib - 1]) continue;
                            ++attempts;
                            CoverOwnerFp64 ow{};
                            if (build_material_ball_owner_fp64(sh, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib),
                                                               xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff,
                                                               b, sx, sy, grid.L, ow)) {
                                if (ow.count == 0) return +1;
                                owners[n_owners++] = ow;
                            }
                        }
                    }
                } else if (sh.r_in > 0.0) {
                    CoverOwnerFp64 ow{};
                    if (build_material_ball_owner_fp64(sh, 0xFFFFu, 0xFFFFu,
                                                       xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff,
                                                       b, sx, sy, grid.L, ow)) {
                        if (ow.count == 0) return +1;
                        if (n_owners < 6) owners[n_owners++] = ow;
                    }
                }
                return 0;
            } else {
                if constexpr (Kind == ShapeDispatch::Any) {
                    if (sh.mode == ShapeMode::ArcSpline) {
                        if (sh.is_disk_hull) {
                            for (int ia = 0; ia < sh.n_arcs && n_owners < 6 && attempts < 96; ++ia) {
                                if (sh.arc_rad[ia] <= 0.0) continue;
                                if (ia > 0 && sh.arc_cx[ia] == sh.arc_cx[ia - 1] && sh.arc_cy[ia] == sh.arc_cy[ia - 1] && sh.arc_rad[ia] == sh.arc_rad[ia - 1]) continue;
                                for (int ib = 0; ib < sh.n_arcs && n_owners < 6 && attempts < 96; ++ib) {
                                    if (sh.arc_rad[ib] <= 0.0) continue;
                                    if (ib > 0 && sh.arc_cx[ib] == sh.arc_cx[ib - 1] && sh.arc_cy[ib] == sh.arc_cy[ib - 1] && sh.arc_rad[ib] == sh.arc_rad[ib - 1]) continue;
                                    ++attempts;
                                    CoverOwnerFp64 ow{};
                                    if (build_material_ball_owner_fp64(sh, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib),
                                                                       xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff,
                                                                       b, sx, sy, grid.L, ow)) {
                                        if (ow.count == 0) return +1;
                                        owners[n_owners++] = ow;
                                    }
                                }
                            }
                        } else if (sh.r_in > 0.0) {
                            CoverOwnerFp64 ow{};
                            if (build_material_ball_owner_fp64(sh, 0xFFFFu, 0xFFFFu,
                                                               xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff,
                                                               b, sx, sy, grid.L, ow)) {
                                if (ow.count == 0) return +1;
                                if (n_owners < 6) owners[n_owners++] = ow;
                            }
                        }
                        return 0;
                    }
                }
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
                                CoverOwnerFp64 ow{};
                                const PrimKind ka = static_cast<PrimKind>(sh.prim_kind[pa]);
                                const PrimKind kb = static_cast<PrimKind>(sh.prim_kind[pb]);
                                bool ok = false;
                                if (ka == PrimKind::Poly && kb == PrimKind::Poly) {
                                    ok = build_polygon_owner_fp64(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                                  xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff, chord,
                                                                  b, sx, sy, grid.L, ow);
                                } else if (ka != PrimKind::Poly && kb != PrimKind::Poly) {
                                    ok = build_material_ball_owner_fp64(sh, static_cast<uint16_t>(pa), static_cast<uint16_t>(pb),
                                                                        xm, ym, hx, hy, hxy, cm1, sm1, ht, e2_coeff,
                                                                        b, sx, sy, grid.L, ow);
                                }
                                if (!ok) continue;
                                if (ow.count == 0) return +1;
                                owners[n_owners++] = ow;
                            }
                        }
                    }
                }
                return 0;
            }
        };

        if (grid.use_grid) {
            int32_t rad_cells = static_cast<int32_t>(reach * grid.inv_cell) + 1;
            if (rad_cells < 1) rad_cells = 1;
            if (2 * rad_cells + 1 >= grid.nc) {
                for (int32_t pid = 0; pid < grid.n_placed && n_owners < 6 && attempts < 128; ++pid) {
                    if (collect_particle(pid, grid.min_img_shift(grid.placed[pid].x, xm),
                                         grid.min_img_shift(grid.placed[pid].y, ym)) > 0) return true;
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
                            if (collect_particle(pid, grid.min_img_shift(grid.placed[pid].x, xm),
                                                 grid.min_img_shift(grid.placed[pid].y, ym)) > 0) return true;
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

        // 1. Fast single-cut owners path
        {
            const CoverPlaneFp64* sel[6];
            int m_single = 0;
            for (int i = 0; i < n_owners; ++i) {
                if (owners[i].count == 1) {
                    sel[m_single++] = &owners[i].cuts[0];
                    if (m_single >= 2 && cover_contradiction_fp64(sel, m_single)) return true;
                }
            }
        }
        // 2. General multi-cut Farkas over up to 4 owners
        const int n_try = (n_owners > 4) ? 4 : n_owners;
        return all_failures_excluded_fp64(owners, n_try);
    }
}

// Test a convex component at the four corners in FP64 mode.
// Uses the exact same conservative FP64 safety guard as tier_a_single_owner_kill_fp64.
template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_NOINLINE bool tier_b_four_corner_kill_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt
) noexcept {
    const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double x0 = static_cast<double>(v.ix) * dx_step;
    const double x1 = static_cast<double>(v.ix + 1u) * dx_step;
    const double y0 = static_cast<double>(v.iy) * dy_step;
    const double y1 = static_cast<double>(v.iy + 1u) * dy_step;
    const double xm = 0.5 * (x0 + x1);
    const double ym = 0.5 * (y0 + y1);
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
    const double xs[2] = {x0, x1};
    const double ys[2] = {y0, y1};
    const double reach = 2.0 * sh.r_max + h_xy + 1e-6;
    const double reach2 = reach * reach;

    auto test_pair_4corners = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> bool {
        const DevicePose& p = grid.placed[pid];
        const double cx = grid.shifted_delta(p.x, xm, sx);
        const double cy = grid.shifted_delta(p.y, ym, sy);
        if (cx * cx + cy * cy >= reach2) return false;

        // Test farthest spatial corner from placed center first for fast rejection.
        const int a_far = (cx > 0.0) ? 0 : 1;
        const int b_far = (cy > 0.0) ? 0 : 1;
        const int a_ord[2] = {a_far, 1 - a_far};
        const int b_ord[2] = {b_far, 1 - b_far};
        const double sh_lx = static_cast<double>(sx) * grid.L;
        const double sh_ly = static_cast<double>(sy) * grid.L;

        if constexpr (Kind == ShapeDispatch::Disk) {
            const double r_eff = 2.0 * sh.arc_rad[0] - safety;
            if (r_eff <= 0.0) return false;
            const double r_eff2 = r_eff * r_eff;
            for (int ia = 0; ia < 2; ++ia) {
                const double dx = (p.x - xs[a_ord[ia]]) + sh_lx;
                for (int ib = 0; ib < 2; ++ib) {
                    const double dy = (p.y - ys[b_ord[ib]]) + sh_ly;
                    if (!(dx * dx + dy * dy < r_eff2)) return false;
                }
            }
            return true;
        } else if constexpr (Kind == ShapeDispatch::ArcSpline) {
            const double delta = sh.r_max * chord + safety;
            return arc_spline_box4c_kill_fp64(sh, cx, cy, hx, hy, h_xy, tm, cm1, sm1, p.t, p.ct, p.st, delta);
        } else {
            if constexpr (Kind == ShapeDispatch::Any) {
                if (sh.mode == ShapeMode::ArcSpline) {
                    if (sh.is_centered_disk) {
                        const double r_eff = 2.0 * sh.arc_rad[0] - safety;
                        if (r_eff <= 0.0) return false;
                        const double r_eff2 = r_eff * r_eff;
                        for (int ia = 0; ia < 2; ++ia) {
                            const double dx = (p.x - xs[a_ord[ia]]) + sh_lx;
                            for (int ib = 0; ib < 2; ++ib) {
                                const double dy = (p.y - ys[b_ord[ib]]) + sh_ly;
                                if (!(dx * dx + dy * dy < r_eff2)) return false;
                            }
                        }
                        return true;
                    }
                    const double delta = sh.r_max * chord + safety;
                    return arc_spline_box4c_kill_fp64(sh, cx, cy, hx, hy, h_xy, tm, cm1, sm1, p.t, p.ct, p.st, delta);
                }
            }

            const double cr = cm1 * p.ct + sm1 * p.st;
            const double sr = cm1 * p.st - sm1 * p.ct;
            const double shAx = cm1 * cx + sm1 * cy;
            const double shAy = -sm1 * cx + cm1 * cy;
            const double shBx = p.ct * cx + p.st * cy;
            const double shBy = -p.st * cx + p.ct * cy;
            const int G = sh.use_clusters ? sh.n_clusters : 1;
            for (int gA = 0; gA < G; ++gA) {
                const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
                const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
                for (int gB = 0; gB < G; ++gB) {
                    if (sh.use_clusters) {
                        const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cm1, sm1);
                        const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, p.ct, p.st);
                        const double cdx = (cB.x + cx) - cA.x;
                        const double cdy = (cB.y + cy) - cA.y;
                        const double cR = sh.cl_R[gA] + sh.cl_R[gB] + h_xy + 1e-6;
                        if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    }
                    const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                    const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                    for (int pa = a0; pa < a1; ++pa) {
                        const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cm1, sm1);
                        const double delta_a = sh.prim_rcore[pa] * chord + safety;
                        const bool a_sharp_poly = (static_cast<PrimKind>(sh.prim_kind[pa]) == PrimKind::Poly && sh.prim_r[pa] == 0.0);
                        for (int pb = b0; pb < b1; ++pb) {
                            const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, p.ct, p.st);
                            const double pdx = (bcb.x + cx) - bca.x;
                            const double pdy = (bcb.y + cy) - bca.y;
                            const double p_outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta_a + h_xy + 1e-6;
                            if (p_outer <= 0.0 || pdx * pdx + pdy * pdy >= p_outer * p_outer) continue;
                            if (a_sharp_poly && static_cast<PrimKind>(sh.prim_kind[pb]) == PrimKind::Poly && sh.prim_r[pb] == 0.0) {
                                if (poly_poly_box4c_kill_fp64(sh, pa, pb, cm1, sm1, p.ct, p.st, cr, sr,
                                                              shAx, shAy, shBx, shBy, hx, hy, delta_a)) {
                                    return true;
                                }
                                continue;
                            }
                            bool all4 = true;
                            for (int ia = 0; ia < 2 && all4; ++ia) {
                                const double dx = (p.x - xs[a_ord[ia]]) + sh_lx;
                                for (int ib = 0; ib < 2 && all4; ++ib) {
                                    const double dy = (p.y - ys[b_ord[ib]]) + sh_ly;
                                    if (poly_prim_pd_gt_tri(sh, pa, pb, cm1, sm1, p.ct, p.st, {dx, dy}, delta_a) != TriBool::CertainTrue) {
                                        all4 = false;
                                    }
                                }
                            }
                            if (all4) return true;
                        }
                    }
                }
            }
            return false;
        }
    };

    if (grid.use_grid) {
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

// Device-safe split axis selector for non-strict FP64 iterative DFS.
VX_HD VX_INLINE int choose_local_split_axis_fp64(
    const Shape2D& sh,
    double L,
    uint8_t lx, uint8_t ly, uint8_t lt,
    uint8_t max_axis_level = 30u
) noexcept {
    const double hx = 0.5 * L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double hy = 0.5 * L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double hxy = vx_sqrt(hx * hx + hy * hy);
    const double red_x = (lx < max_axis_level) ? (hxy - vx_sqrt(0.25 * hx * hx + hy * hy)) : -1.0;
    const double red_y = (ly < max_axis_level) ? (hxy - vx_sqrt(hx * hx + 0.25 * hy * hy)) : -1.0;
    const double red_t = (sh.is_centered_disk || lt >= max_axis_level)
        ? -1.0
        : (sh.r_core_max * 0.25 * sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt)));
    int axis = -1;
    double best = -1.0;
    if (red_x > best) { best = red_x; axis = 0; }
    if (red_y > best) { best = red_y; axis = 1; }
    if (red_t > best) { best = red_t; axis = 2; }
    return axis;
}

// Zero-recursion guarded FP64 private DFS (runs identically on GPU and host CPU in non-strict mode).
// Uses a root local neighbor shortlist, subtree distance-bitmask pruning, cached orientation
// sin/cos across X/Y splits, move-to-front last-killer hint, and fused Tier-A + concave-center-gated 4-corner.
template<ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_NOINLINE bool private_dfs_prove_voxel_fp64(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    int budget,
    int max_depth,
    bool skip_root_checks = true
) noexcept {
    struct LocalNb {
        double px, py, t, ct, st;
    };
    constexpr int MAX_LOCAL_NB = 24;
    LocalNb nbs[MAX_LOCAL_NB];
    int n_nb = 0;
    bool nb_overflow = false;

    const double root_dx = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double root_dy = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const double root_xm = (static_cast<double>(v.ix) + 0.5) * root_dx;
    const double root_ym = (static_cast<double>(v.iy) + 0.5) * root_dy;
    const double root_hxy = 0.5 * vx_sqrt(root_dx * root_dx + root_dy * root_dy);
    const double root_reach = 2.0 * sh.r_max + root_hxy + 1e-6;
    const double root_reach2 = root_reach * root_reach;

    auto try_add_nb = [&](int32_t pid, int8_t sx, int8_t sy) noexcept {
        const DevicePose& p = grid.placed[pid];
        const double px = p.x + static_cast<double>(sx) * grid.L;
        const double py = p.y + static_cast<double>(sy) * grid.L;
        const double dx = px - root_xm;
        const double dy = py - root_ym;
        if (dx * dx + dy * dy >= root_reach2) return;
        if (n_nb < MAX_LOCAL_NB) {
            nbs[n_nb++] = LocalNb{px, py, p.t, p.ct, p.st};
        } else {
            nb_overflow = true;
        }
    };

    if (grid.use_grid) {
        int32_t rad_cells = static_cast<int32_t>(root_reach * grid.inv_cell) + 1;
        if (rad_cells < 1) rad_cells = 1;
        if (2 * rad_cells + 1 >= grid.nc) {
            for (int32_t pid = 0; pid < grid.n_placed && !nb_overflow; ++pid) {
                try_add_nb(pid, grid.min_img_shift(grid.placed[pid].x, root_xm),
                           grid.min_img_shift(grid.placed[pid].y, root_ym));
            }
        } else {
            const int32_t cix = grid.cell_coord(root_xm);
            const int32_t ciy = grid.cell_coord(root_ym);
            for (int32_t dyc = -rad_cells; dyc <= rad_cells && !nb_overflow; ++dyc) {
                int32_t ny = (ciy + dyc) % grid.nc;
                if (ny < 0) ny += grid.nc;
                const int32_t row = ny * grid.nc;
                for (int32_t dxc = -rad_cells; dxc <= rad_cells && !nb_overflow; ++dxc) {
                    int32_t nx = (cix + dxc) % grid.nc;
                    if (nx < 0) nx += grid.nc;
                    const int32_t cidx = row + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1] && !nb_overflow; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        try_add_nb(pid, grid.min_img_shift(grid.placed[pid].x, root_xm),
                                   grid.min_img_shift(grid.placed[pid].y, root_ym));
                    }
                }
            }
        }
    } else {
        for (int32_t pid = 0; pid < grid.n_placed && !nb_overflow; ++pid) {
            for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim && !nb_overflow; ++sx) {
                for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim && !nb_overflow; ++sy) {
                    try_add_nb(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy));
                }
            }
        }
    }

    if (nb_overflow) {
        // Rare dense-overlap fallback: exact CSR path
        struct SlowFrame { DyadicVoxel v; uint8_t lx, ly, lt, depth; };
        SlowFrame stk[16];
        int sp = 0;
        stk[sp++] = {v, lx, ly, lt, 0u};
        while (sp > 0) {
            if (budget <= 0) return false;
            --budget;
            const SlowFrame cur = stk[--sp];
            if (!skip_root_checks || cur.depth > 0u) {
                if (tier_a_single_owner_kill_fp64<Kind>(sh, grid, cur.v, cur.lx, cur.ly, cur.lt, 0)) continue;
                if (tier_b_four_corner_kill_fp64<Kind>(sh, grid, cur.v, cur.lx, cur.ly, cur.lt)) continue;
            }
            if (cur.depth >= static_cast<uint8_t>(max_depth) || budget < 2 || sp + 2 > 16) return false;
            const int axis = choose_local_split_axis_fp64(sh, grid.L, cur.lx, cur.ly, cur.lt, 30u);
            if (axis < 0) return false;
            DyadicVoxel c0 = cur.v, c1 = cur.v;
            uint8_t nlx = cur.lx, nly = cur.ly, nlt = cur.lt;
            if (axis == 0) { c0.ix = (cur.v.ix << 1); c1.ix = c0.ix | 1u; ++nlx; }
            else if (axis == 1) { c0.iy = (cur.v.iy << 1); c1.iy = c0.iy | 1u; ++nly; }
            else { c0.it = (cur.v.it << 1); c1.it = c0.it | 1u; ++nlt; }
            const uint8_t nd = static_cast<uint8_t>(cur.depth + 1u);
            stk[sp++] = {c1, nlx, nly, nlt, nd};
            stk[sp++] = {c0, nlx, nly, nlt, nd};
        }
        return true;
    }

    if (n_nb == 0) return false;

    const double safety = sh.geom_guard + 2.0 * sh.arc_junction_eps + 1e-11;

    struct DfsFrame {
        DyadicVoxel v;
        uint32_t nb_mask;
        double tm, cm1, sm1, chord;
        uint8_t lx, ly, lt, depth;
    };

    double root_tm = 0.0, root_cm1 = 1.0, root_sm1 = 0.0, root_chord = 0.0;
    if constexpr (Kind != ShapeDispatch::Disk) {
        if (!sh.is_centered_disk) {
            const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
            root_tm = (static_cast<double>(v.it) + 0.5) * dt_step;
            root_chord = (0.5 * dt_step < 2.0) ? (0.5 * dt_step) : 2.0;
            vx_sincos_fp64(root_tm, root_cm1, root_sm1);
        }
    }

    DfsFrame stk[16];
    int sp = 0;
    const uint32_t init_mask = (n_nb >= 32) ? 0xFFFFFFFFu : ((1u << n_nb) - 1u);
    stk[sp++] = {v, init_mask, root_tm, root_cm1, root_sm1, root_chord, lx, ly, lt, 0u};
    int last_killer = -1;

    while (sp > 0) {
        if (budget <= 0) return false;
        --budget;
        const DfsFrame cur = stk[--sp];
        uint32_t child_mask = cur.nb_mask;

        if (!skip_root_checks || cur.depth > 0u) {
            const double dx_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(cur.lx));
            const double dy_step = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(cur.ly));
            const double x0 = static_cast<double>(cur.v.ix) * dx_step;
            const double x1 = static_cast<double>(cur.v.ix + 1u) * dx_step;
            const double y0 = static_cast<double>(cur.v.iy) * dy_step;
            const double y1 = static_cast<double>(cur.v.iy + 1u) * dy_step;
            const double xm = 0.5 * (x0 + x1);
            const double ym = 0.5 * (y0 + y1);
            const double h_xy = 0.5 * vx_sqrt(dx_step * dx_step + dy_step * dy_step);
            const double reach = 2.0 * sh.r_max + h_xy + 1e-6;
            const double reach2 = reach * reach;
            const double in_eff = 2.0 * sh.r_in - h_xy - safety;
            const double in_eff2 = (in_eff > 0.0) ? (in_eff * in_eff) : -1.0;
            const double xs[2] = {x0, x1};
            const double ys[2] = {y0, y1};

            auto test_local_nb = [&](int j) noexcept -> bool {
                const LocalNb& nb = nbs[j];
                const double cx = nb.px - xm;
                const double cy = nb.py - ym;
                const double d2 = cx * cx + cy * cy;
                if (d2 >= reach2) {
                    child_mask &= ~(1u << j);
                    return false;
                }
                if (in_eff2 > 0.0 && d2 < in_eff2) return true;

                const int a_far = (cx > 0.0) ? 0 : 1;
                const int b_far = (cy > 0.0) ? 0 : 1;
                const int a_ord[2] = {a_far, 1 - a_far};
                const int b_ord[2] = {b_far, 1 - b_far};

                if constexpr (Kind == ShapeDispatch::Disk) {
                    const double r_eff = 2.0 * sh.arc_rad[0] - safety;
                    if (r_eff <= 0.0) return false;
                    const double r_eff2 = r_eff * r_eff;
                    for (int ia = 0; ia < 2; ++ia) {
                        const double dx = nb.px - xs[a_ord[ia]];
                        for (int ib = 0; ib < 2; ++ib) {
                            const double dy = nb.py - ys[b_ord[ib]];
                            if (!(dx * dx + dy * dy < r_eff2)) return false;
                        }
                    }
                    return true;
                } else if constexpr (Kind == ShapeDispatch::ArcSpline) {
                    const double delta_4c = sh.r_max * cur.chord + safety;
                    return arc_spline_box4c_kill_fp64(
                        sh, cx, cy, 0.5 * dx_step, 0.5 * dy_step, h_xy,
                        cur.tm, cur.cm1, cur.sm1, nb.t, nb.ct, nb.st, delta_4c);
                } else {
                    if constexpr (Kind == ShapeDispatch::Any) {
                        if (sh.mode == ShapeMode::ArcSpline) {
                            if (sh.is_centered_disk) {
                                const double r_eff = 2.0 * sh.arc_rad[0] - safety;
                                if (r_eff <= 0.0) return false;
                                const double r_eff2 = r_eff * r_eff;
                                for (int ia = 0; ia < 2; ++ia) {
                                    const double dx = nb.px - xs[a_ord[ia]];
                                    for (int ib = 0; ib < 2; ++ib) {
                                        const double dy = nb.py - ys[b_ord[ib]];
                                        if (!(dx * dx + dy * dy < r_eff2)) return false;
                                    }
                                }
                                return true;
                            }
                            const double delta_4c = sh.r_max * cur.chord + safety;
                            return arc_spline_box4c_kill_fp64(
                                sh, cx, cy, 0.5 * dx_step, 0.5 * dy_step, h_xy,
                                cur.tm, cur.cm1, cur.sm1, nb.t, nb.ct, nb.st, delta_4c);
                        }
                    }
                    // Test sharp polygons along each separating axis once.
                    const double hx = 0.5 * dx_step;
                    const double hy = 0.5 * dy_step;
                    const double cr = cur.cm1 * nb.ct + cur.sm1 * nb.st;
                    const double sr = cur.cm1 * nb.st - cur.sm1 * nb.ct;
                    const double shAx = cur.cm1 * cx + cur.sm1 * cy;
                    const double shAy = -cur.sm1 * cx + cur.cm1 * cy;
                    const double shBx = nb.ct * cx + nb.st * cy;
                    const double shBy = -nb.st * cx + nb.ct * cy;
                    const int G = sh.use_clusters ? sh.n_clusters : 1;
                    for (int gA = 0; gA < G; ++gA) {
                        const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
                        const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
                        for (int gB = 0; gB < G; ++gB) {
                            if (sh.use_clusters) {
                                const Vec2 cA = v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, cur.cm1, cur.sm1);
                                const Vec2 cB = v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, nb.ct, nb.st);
                                const double cdx = (cB.x + cx) - cA.x;
                                const double cdy = (cB.y + cy) - cA.y;
                                const double cR = sh.cl_R[gA] + sh.cl_R[gB] + h_xy + 1e-6;
                                if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                            }
                            const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
                            const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
                            for (int pa = a0; pa < a1; ++pa) {
                                const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cur.cm1, cur.sm1);
                                const double delta_4c = sh.prim_rcore[pa] * cur.chord + safety;
                                const double delta_a = delta_4c + h_xy;
                                const bool a_sharp_poly = (static_cast<PrimKind>(sh.prim_kind[pa]) == PrimKind::Poly && sh.prim_r[pa] == 0.0);
                                for (int pb = b0; pb < b1; ++pb) {
                                    const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, nb.ct, nb.st);
                                    const double pdx = (bcb.x + cx) - bca.x;
                                    const double pdy = (bcb.y + cy) - bca.y;
                                    const double p_outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta_4c + h_xy + 1e-6;
                                    if (p_outer <= 0.0 || pdx * pdx + pdy * pdy >= p_outer * p_outer) continue;
                                    if (a_sharp_poly && static_cast<PrimKind>(sh.prim_kind[pb]) == PrimKind::Poly && sh.prim_r[pb] == 0.0) {
                                        if (poly_poly_box4c_kill_fp64(sh, pa, pb, cur.cm1, cur.sm1, nb.ct, nb.st, cr, sr,
                                                                      shAx, shAy, shBx, shBy, hx, hy, delta_4c)) {
                                            return true;
                                        }
                                        continue;
                                    }
                                    // Test center at delta_4c first (concavity gate); if true, check Tier-A then 4 corners.
                                    if (poly_prim_pd_gt_tri(sh, pa, pb, cur.cm1, cur.sm1, nb.ct, nb.st, {cx, cy}, delta_4c) != TriBool::CertainTrue) {
                                        continue;
                                    }
                                    if (poly_prim_pd_gt_tri(sh, pa, pb, cur.cm1, cur.sm1, nb.ct, nb.st, {cx, cy}, delta_a) == TriBool::CertainTrue) {
                                        return true;
                                    }
                                    bool all4 = true;
                                    for (int ia = 0; ia < 2 && all4; ++ia) {
                                        const double dx = nb.px - xs[a_ord[ia]];
                                        for (int ib = 0; ib < 2 && all4; ++ib) {
                                            const double dy = nb.py - ys[b_ord[ib]];
                                            if (poly_prim_pd_gt_tri(sh, pa, pb, cur.cm1, cur.sm1, nb.ct, nb.st, {dx, dy}, delta_4c) != TriBool::CertainTrue) {
                                                all4 = false;
                                            }
                                        }
                                    }
                                    if (all4) return true;
                                }
                            }
                        }
                    }
                    return false;
                }
            };

            bool killed = false;
            if (last_killer >= 0 && (cur.nb_mask & (1u << last_killer)) != 0u) {
                if (test_local_nb(last_killer)) killed = true;
            }
            if (!killed) {
                uint32_t m = cur.nb_mask;
                if (last_killer >= 0) m &= ~(1u << last_killer);
                while (m != 0u) {
                    const int j = vx_ctz32(m);
                    m &= (m - 1u);
                    if (test_local_nb(j)) {
                        last_killer = j;
                        killed = true;
                        break;
                    }
                }
            }
            if (killed) continue;
            if (child_mask == 0u) return false;
        }

        if (cur.depth >= static_cast<uint8_t>(max_depth) || budget < 2 || sp + 2 > 16) return false;
        const int axis = choose_local_split_axis_fp64(sh, grid.L, cur.lx, cur.ly, cur.lt, 30u);
        if (axis < 0) return false;
        DyadicVoxel c0 = cur.v, c1 = cur.v;
        uint8_t nlx = cur.lx, nly = cur.ly, nlt = cur.lt;
        const uint8_t nd = static_cast<uint8_t>(cur.depth + 1u);
        if (axis == 0) {
            c0.ix = (cur.v.ix << 1); c1.ix = c0.ix | 1u; ++nlx;
            stk[sp++] = {c1, child_mask, cur.tm, cur.cm1, cur.sm1, cur.chord, nlx, nly, nlt, nd};
            stk[sp++] = {c0, child_mask, cur.tm, cur.cm1, cur.sm1, cur.chord, nlx, nly, nlt, nd};
        } else if (axis == 1) {
            c0.iy = (cur.v.iy << 1); c1.iy = c0.iy | 1u; ++nly;
            stk[sp++] = {c1, child_mask, cur.tm, cur.cm1, cur.sm1, cur.chord, nlx, nly, nlt, nd};
            stk[sp++] = {c0, child_mask, cur.tm, cur.cm1, cur.sm1, cur.chord, nlx, nly, nlt, nd};
        } else {
            c0.it = (cur.v.it << 1); c1.it = c0.it | 1u; ++nlt;
            const double dt_step = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(nlt));
            const double nchord = (0.5 * dt_step < 2.0) ? (0.5 * dt_step) : 2.0;
            const double tm0 = (static_cast<double>(c0.it) + 0.5) * dt_step;
            const double tm1 = (static_cast<double>(c1.it) + 0.5) * dt_step;
            double cm0 = 1.0, sm0 = 0.0, cm1_new = 1.0, sm1_new = 0.0;
            vx_sincos_fp64(tm0, cm0, sm0);
            vx_sincos_fp64(tm1, cm1_new, sm1_new);
            stk[sp++] = {c1, child_mask, tm1, cm1_new, sm1_new, nchord, nlx, nly, nlt, nd};
            stk[sp++] = {c0, child_mask, tm0, cm0, sm0, nchord, nlx, nly, nlt, nd};
        }
    }
    return true;
}

} // namespace rsa_voxel
