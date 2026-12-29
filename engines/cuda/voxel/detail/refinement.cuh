#pragma once

// Refine a voxel locally, then check residual leaves with exact arithmetic.

#if !defined(__CUDA_ARCH__)

#include "../exact_fallback_gmp.hpp"

#include "host_cells.cuh"
#include "joint_cover.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rsa_voxel {

// Local adaptive split-axis selector: maximizes exact local worst-case displacement
// reduction for THIS individual voxel (accounting for local half-angle speed 2/(1+t^2)).
inline int choose_local_split_axis(
    const Shape2D& sh,
    double L,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    uint8_t max_axis_level = 30u
) noexcept {
    const double hx = 0.5 * L * std::ldexp(1.0, -static_cast<int>(lx));
    const double hy = 0.5 * L * std::ldexp(1.0, -static_cast<int>(ly));
    const double hxy = std::hypot(hx, hy);
    const double red_x = (lx < max_axis_level) ? (hxy - std::hypot(0.5 * hx, hy)) : -1.0;
    const double red_y = (ly < max_axis_level) ? (hxy - std::hypot(hx, 0.5 * hy)) : -1.0;

    double red_t = -1.0;
    if (!sh.is_centered_disk && lt < max_axis_level) {
        if (half_angle_mode) {
            const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
            const uint32_t lit = v.it & mask;
            const double st = std::ldexp(2.0, -static_cast<int>(lt));
            const double t_lo = -1.0 + static_cast<double>(lit) * st;
            const double t_hi = -1.0 + static_cast<double>(lit + 1u) * st;
            const double tm = 0.5 * (t_lo + t_hi);
            auto local_chord = [](double a, double b) noexcept -> double {
                const double m = 0.5 * (a + b);
                const double r = 0.5 * (b - a);
                const double tmin = (a <= 0.0 && b >= 0.0) ? 0.0 : std::min(std::abs(a), std::abs(b));
                return std::min(2.0, (2.0 * r) / std::sqrt((1.0 + tmin * tmin) * (1.0 + m * m)));
            };
            const double c_cur = local_chord(t_lo, t_hi);
            const double c_child = std::max(local_chord(t_lo, tm), local_chord(tm, t_hi));
            red_t = sh.r_core_max * std::max(0.0, c_cur - c_child);
        } else {
            const double ht_eff = 0.5 * sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt));
            red_t = sh.r_core_max * 0.5 * ht_eff;
        }
    }

    int axis = -1;
    double best = -1.0;
    if (red_x > best) { best = red_x; axis = 0; }
    if (red_y > best) { best = red_y; axis = 1; }
    if (red_t > best) { best = red_t; axis = 2; }
    return axis;
}

// Bounded Private DFS for Tier B (records every proven sub-leaf for strict certificates!)
inline bool private_dfs_prove_voxel(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode,
    int& budget,
    int depth,
    int max_depth,
    std::vector<CertLeaf>& out_subleaves,
    bool skip_root_checks = false
) {
    if (budget <= 0) return false;
    --budget;

    if (!skip_root_checks || depth > 0) {
        if (!half_angle_mode) {
            if (tier_a_single_owner_kill_fp64(sh, grid, v, lx, ly, lt, 0)) return true;
            if (tier_b_four_corner_kill_fp64(sh, grid, v, lx, ly, lt)) return true;
            if (tier_b_farkas_kill_fp64(sh, grid, v, lx, ly, lt)) return true;
        } else {
            CertLeaf lf{};
            if (tier_a_single_owner_kill_iv(sh, grid, v, lx, ly, lt, true, 0, lf)) {
                out_subleaves.push_back(lf);
                return true;
            }
            if (tier_b_four_corner_kill_iv(sh, grid, v, lx, ly, lt, true, lf)) {
                out_subleaves.push_back(lf);
                return true;
            }
            if (tier_b_farkas_kill_iv(sh, grid, v, lx, ly, lt, true, lf)) {
                out_subleaves.push_back(lf);
                return true;
            }
        }
    }
    if (depth >= max_depth || budget < 2) return false;

    // Local adaptive split axis maximizing per-voxel displacement reduction (up to level 30)
    const int axis = choose_local_split_axis(sh, grid.L, v, lx, ly, lt, half_angle_mode, 30u);
    if (axis < 0) return false;

    const size_t mark = out_subleaves.size();
    for (uint32_t child_k = 0u; child_k < 2u; ++child_k) {
        DyadicVoxel cv = v;
        uint8_t nlx = lx, nly = ly, nlt = lt;
        if (axis == 0) { cv.ix = (v.ix << 1) | child_k; ++nlx; }
        else if (axis == 1) { cv.iy = (v.iy << 1) | child_k; ++nly; }
        else { cv.it = (v.it << 1) | child_k; ++nlt; }
        if (!private_dfs_prove_voxel(sh, grid, cv, nlx, nly, nlt, half_angle_mode, budget, depth + 1, max_depth, out_subleaves, false)) {
            out_subleaves.resize(mark);
            return false;
        }
    }
    return true;
}

// Tier C Host Exact GMP/MPFR Fallback Resolver for any deep residual leaf in --strict-cert mode!
// Runs outside FpuRoundUpGuard (MPFR manages its own exact directed rounding).
inline bool tier_c_resolve_leaf_exact_gmp(
    const Shape2D& sh,
    const HostCsrGrid& grid,
    const std::vector<DevicePose>& placed,
    const DyadicVoxel& v,
    uint8_t lx, uint8_t ly, uint8_t lt,
    int depth,
    int max_depth,
    std::vector<CertLeaf>& out_leaves
) {
    const double dx_step = grid.L * std::ldexp(1.0, -static_cast<int>(lx));
    const double dy_step = grid.L * std::ldexp(1.0, -static_cast<int>(ly));
    const double xm = (static_cast<double>(v.ix) + 0.5) * dx_step;
    const double ym = (static_cast<double>(v.iy) + 0.5) * dy_step;
    const double hxy_d = 0.5 * std::hypot(dx_step, dy_step);
    const double reach = 2.0 * sh.r_max + hxy_d + 1e-3;

    double cm1 = 1.0, sm1 = 0.0, rot_sweep = 0.0;
    if (!sh.is_centered_disk) {
        const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
        const uint32_t cidx = v.it >> lt;
        const uint32_t lit = v.it & mask;
        const double st = std::ldexp(2.0, -static_cast<int>(lt));
        const double tm = -1.0 + (static_cast<double>(lit) + 0.5) * st;
        const double t2 = tm * tm;
        const double sgn = (cidx == 0u) ? 1.0 : -1.0;
        cm1 = sgn * (1.0 - t2) / (1.0 + t2);
        sm1 = sgn * (2.0 * tm) / (1.0 + t2);
        rot_sweep = sh.r_core_max * std::min(2.0, st);
    }

    auto try_exact_with_pid = [&](int32_t pid, int8_t sx, int8_t sy) -> bool {
        const auto& p = placed[static_cast<size_t>(pid)];
        const double dx = (p.x - xm) + static_cast<double>(sx) * grid.L;
        const double dy = (p.y - ym) + static_cast<double>(sy) * grid.L;
        if (dx * dx + dy * dy >= reach * reach) return false;
        const CertPose cp{p.x, p.y, p.t, p.chart_sign, 0};

        CertLeaf lf{};
        lf.ix = v.ix; lf.iy = v.iy; lf.it = v.it;
        lf.lx = lx; lf.ly = ly; lf.lt = lt;
        lf.witness_kind = static_cast<uint8_t>(WitnessKind::ExactRationalFallback);
        lf.k = 1u;
        lf.pid[0] = static_cast<uint32_t>(pid);
        lf.sx[0] = sx;
        lf.sy[0] = sy;

        if (sh.mode == ShapeMode::ArcSpline) {
            lf.pa[0] = 0xFFFFu; lf.pb[0] = 0xFFFFu;
            lf.sub_kind = 0u;
            if (rsa_exact::verify_single_owner_exact_mpfr(sh, lf, cp, grid.L)) {
                out_leaves.push_back(lf);
                return true;
            }
            lf.sub_kind = 1u;
            if (rsa_exact::verify_four_corner_exact_mpfr(sh, lf, cp, grid.L)) {
                out_leaves.push_back(lf);
                return true;
            }
            return false;
        }

        // Broad-phase primitive pair filter (only skips pairs far too separated to cover the voxel)
        const double prim_pad = hxy_d + rot_sweep + 1e-3;
        for (int pa = 0; pa < sh.n_prims; ++pa) {
            const Vec2 bca = v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, cm1, sm1);
            for (int pb = 0; pb < sh.n_prims; ++pb) {
                const Vec2 bcb = v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, p.ct, p.st);
                const double pdx = (bcb.x + dx) - bca.x;
                const double pdy = (bcb.y + dy) - bca.y;
                const double p_reach = sh.prim_br[pa] + sh.prim_br[pb] + prim_pad;
                if (pdx * pdx + pdy * pdy >= p_reach * p_reach) continue;
                lf.pa[0] = static_cast<uint16_t>(pa);
                lf.pb[0] = static_cast<uint16_t>(pb);
                lf.sub_kind = 0u;
                if (rsa_exact::verify_single_owner_exact_mpfr(sh, lf, cp, grid.L)) {
                    out_leaves.push_back(lf);
                    return true;
                }
                lf.sub_kind = 1u;
                if (rsa_exact::verify_four_corner_exact_mpfr(sh, lf, cp, grid.L)) {
                    out_leaves.push_back(lf);
                    return true;
                }
            }
        }
        return false;
    };

    for (int32_t pid = 0; pid < static_cast<int32_t>(placed.size()); ++pid) {
        if (grid.use_grid) {
            const int8_t sx = (placed[pid].x - xm > grid.half_L) ? -1 : ((placed[pid].x - xm < -grid.half_L) ? +1 : 0);
            const int8_t sy = (placed[pid].y - ym > grid.half_L) ? -1 : ((placed[pid].y - ym < -grid.half_L) ? +1 : 0);
            if (try_exact_with_pid(pid, sx, sy)) return true;
        } else {
            for (int8_t sx = static_cast<int8_t>(-grid.periodic_lim); sx <= grid.periodic_lim; ++sx) {
                for (int8_t sy = static_cast<int8_t>(-grid.periodic_lim); sy <= grid.periodic_lim; ++sy) {
                    if (try_exact_with_pid(pid, sx, sy)) return true;
                }
            }
        }
    }

    if (depth >= max_depth) return false;
    const int axis = choose_local_split_axis(sh, grid.L, v, lx, ly, lt, true, 30u);
    if (axis < 0) return false;

    const size_t mark = out_leaves.size();
    for (uint32_t ck = 0u; ck < 2u; ++ck) {
        DyadicVoxel cv = v;
        uint8_t nlx = lx, nly = ly, nlt = lt;
        if (axis == 0) { cv.ix = (v.ix << 1) | ck; ++nlx; }
        else if (axis == 1) { cv.iy = (v.iy << 1) | ck; ++nly; }
        else { cv.it = (v.it << 1) | ck; ++nlt; }
        if (!tier_c_resolve_leaf_exact_gmp(sh, grid, placed, cv, nlx, nly, nlt, depth + 1, max_depth, out_leaves)) {
            out_leaves.resize(mark);
            return false;
        }
    }
    return true;
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
