#pragma once

#include "sampling.cuh"
#include "grid_view.cuh"
#include "dyadic.cuh"
#include "shape_contact.cuh"

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

namespace rsa_voxel {

// ============================================================================
// Device-Safe Batched Proposal Evaluation (Speculative Phase A Kernel Core)
// ============================================================================

enum ProposalStatus : uint8_t {
    PROP_THINNED = 0,
    PROP_REJECTED = 1,
    PROP_SURVIVOR = 2,
    PROP_AMBIGUOUS = 3,
};

struct ProposalCandidate {
    DevicePose pose;
    uint64_t proposal_idx;
    uint32_t voxel_idx;
    int32_t killer_pid;
    uint8_t status; // ProposalStatus
    uint8_t pad[7];
};

// Test a single candidate pose against the frozen CSR cell list snapshot.
// Returns PROP_REJECTED (with killer_pid), PROP_SURVIVOR, or PROP_AMBIGUOUS.
template<bool Strict, ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_INLINE uint8_t eval_pose_against_grid(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DevicePose& cand,
    int32_t& out_killer
) noexcept {
    out_killer = -1;
    bool any_ambig = false;

    const IvSinCos cs1 = (Strict && !sh.is_centered_disk)
        ? rsa_iv::half_angle_sincos(Iv(cand.t), cand.chart_sign)
        : IvSinCos{Iv(cand.ct), Iv(cand.st)};

    const double outer_fast = 2.0 * sh.r_max + 1e-3;
    const double outer_fast2 = outer_fast * outer_fast;

    auto test_pair = [&](int32_t pid, int8_t sx, int8_t sy) noexcept -> TriBool {
        const DevicePose& p = grid.placed[pid];
        const double dx_f = grid.shifted_delta(p.x, cand.x, sx);
        const double dy_f = grid.shifted_delta(p.y, cand.y, sy);
        if (!Strict && dx_f * dx_f + dy_f * dy_f >= outer_fast2) return TriBool::CertainFalse;
        if constexpr (Strict) {
            const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(cand.x)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L)));
            const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(cand.y)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L)));
            const Iv cutoff = rsa_iv::sqr(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)));
            if (rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy)).lo > cutoff.hi) return TriBool::CertainFalse;
            const IvSinCos cs2 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(p.t), p.chart_sign);
            return shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
        } else {
            return shape_overlap_tri_fp64<Kind>(sh, dx_f, dy_f, cand.t, cand.ct, cand.st, p.t, p.ct, p.st);
        }
    };

    if (grid.use_grid) {
        const int32_t ix = grid.cell_coord(cand.x);
        const int32_t iy = grid.cell_coord(cand.y);
        // Spiral order: center cell (0,0) first, then 4 cardinal neighbors, then 4 diagonals.
        static constexpr int8_t kDxc[9] = { 0, -1, +1,  0,  0, -1, +1, -1, +1 };
        static constexpr int8_t kDyc[9] = { 0,  0,  0, -1, +1, -1, -1, +1, +1 };

        if constexpr (!Strict && Kind != ShapeDispatch::Disk) {
            if (!sh.is_centered_disk) {
                const double rin_eff = (sh.r_in > sh.geom_guard) ? (2.0 * sh.r_in - sh.geom_guard) : 0.0;
                const double rin2 = (rin_eff > 0.0) ? (rin_eff * rin_eff) : -1.0;
                // Pass 1 (distance-only): instant inscribed-disk reject + locate closest neighbor.
                // Recheck the same neighbors without storing a local array.
                double best_d2 = outer_fast2;
                int32_t best_pid = -1;
                double best_dx = 0.0, best_dy = 0.0;
                int near_cnt = 0;
                for (int c = 0; c < 9; ++c) {
                    int32_t ny = iy + static_cast<int32_t>(kDyc[c]);
                    if (ny < 0) ny += grid.nc;
                    else if (ny >= grid.nc) ny -= grid.nc;
                    int32_t nx = ix + static_cast<int32_t>(kDxc[c]);
                    if (nx < 0) nx += grid.nc;
                    else if (nx >= grid.nc) nx -= grid.nc;
                    const int32_t cidx = ny * grid.nc + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        const DevicePose& p = grid.placed[pid];
                        const int8_t sx = grid.min_img_shift(p.x, cand.x);
                        const int8_t sy = grid.min_img_shift(p.y, cand.y);
                        const double dx_f = grid.shifted_delta(p.x, cand.x, sx);
                        const double dy_f = grid.shifted_delta(p.y, cand.y, sy);
                        const double d2 = dx_f * dx_f + dy_f * dy_f;
                        if (d2 < outer_fast2) {
                            if (rin2 > 0.0 && d2 < rin2) {
                                out_killer = pid;
                                return PROP_REJECTED;
                            }
                            ++near_cnt;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_pid = pid;
                                best_dx = dx_f;
                                best_dy = dy_f;
                            }
                        }
                    }
                }
                if (near_cnt == 0) return PROP_SURVIVOR;
                // Try the nearest neighbor first.
                {
                    const DevicePose& bp = grid.placed[best_pid];
                    const TriBool r = shape_overlap_tri_fp64<Kind>(
                        sh, best_dx, best_dy, cand.t, cand.ct, cand.st, bp.t, bp.ct, bp.st);
                    if (r == TriBool::CertainTrue) { out_killer = best_pid; return PROP_REJECTED; }
                    if (r == TriBool::Ambiguous) any_ambig = true;
                }
                if (near_cnt == 1) return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
                // Pass 2: spiral scan remaining near neighbors, skipping best_pid.
                for (int c = 0; c < 9; ++c) {
                    int32_t ny = iy + static_cast<int32_t>(kDyc[c]);
                    if (ny < 0) ny += grid.nc;
                    else if (ny >= grid.nc) ny -= grid.nc;
                    int32_t nx = ix + static_cast<int32_t>(kDxc[c]);
                    if (nx < 0) nx += grid.nc;
                    else if (nx >= grid.nc) nx -= grid.nc;
                    const int32_t cidx = ny * grid.nc + nx;
                    for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                        const int32_t pid = grid.cell_pids[ptr];
                        if (pid == best_pid) continue;
                        const DevicePose& p = grid.placed[pid];
                        const int8_t sx = grid.min_img_shift(p.x, cand.x);
                        const int8_t sy = grid.min_img_shift(p.y, cand.y);
                        const double dx_f = grid.shifted_delta(p.x, cand.x, sx);
                        const double dy_f = grid.shifted_delta(p.y, cand.y, sy);
                        if (dx_f * dx_f + dy_f * dy_f >= outer_fast2) continue;
                        const TriBool r = shape_overlap_tri_fp64<Kind>(
                            sh, dx_f, dy_f, cand.t, cand.ct, cand.st, p.t, p.ct, p.st);
                        if (r == TriBool::CertainTrue) { out_killer = pid; return PROP_REJECTED; }
                        if (r == TriBool::Ambiguous) any_ambig = true;
                    }
                }
                return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
            }
        }

        for (int c = 0; c < 9; ++c) {
            int32_t ny = iy + static_cast<int32_t>(kDyc[c]);
            if (ny < 0) ny += grid.nc;
            else if (ny >= grid.nc) ny -= grid.nc;
            int32_t nx = ix + static_cast<int32_t>(kDxc[c]);
            if (nx < 0) nx += grid.nc;
            else if (nx >= grid.nc) nx -= grid.nc;
            const int32_t cidx = ny * grid.nc + nx;
            for (int32_t ptr = grid.cell_offsets[cidx]; ptr < grid.cell_offsets[cidx + 1]; ++ptr) {
                const int32_t pid = grid.cell_pids[ptr];
                const int8_t sx = grid.min_img_shift(grid.placed[pid].x, cand.x);
                const int8_t sy = grid.min_img_shift(grid.placed[pid].y, cand.y);
                const TriBool r = test_pair(pid, sx, sy);
                if (r == TriBool::CertainTrue) { out_killer = pid; return PROP_REJECTED; }
                if (r == TriBool::Ambiguous) any_ambig = true;
            }
        }
        return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
    }

    // Small-box self periodic overlap check
    for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
        for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
            if (sx == 0 && sy == 0) continue;
            TriBool r;
            if constexpr (Strict) {
                const Iv dx = rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(grid.L));
                const Iv dy = rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(grid.L));
                r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs1.c, cs1.s, Iv(0.0), Iv(0.0));
            } else {
                r = shape_overlap_tri_fp64<Kind>(sh, sx * grid.L, sy * grid.L, cand.t, cand.ct, cand.st, cand.t, cand.ct, cand.st);
            }
            if (r == TriBool::CertainTrue) { out_killer = -2; return PROP_REJECTED; }
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
    }
    for (int32_t pid = 0; pid < grid.n_placed; ++pid) {
        for (int32_t sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int32_t sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const TriBool r = test_pair(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy));
                if (r == TriBool::CertainTrue) { out_killer = pid; return PROP_REJECTED; }
                if (r == TriBool::Ambiguous) any_ambig = true;
            }
        }
    }
    return any_ambig ? PROP_AMBIGUOUS : PROP_SURVIVOR;
}

// Generate deterministic proposal `prop_idx` (either global prefill when active==nullptr, or active voxel Phase A!)
template<bool Strict, ShapeDispatch Kind = ShapeDispatch::Any>
VX_HD VX_INLINE void eval_batched_proposal_one(
    const Shape2D& sh,
    const CsrGridView& grid,
    const DyadicVoxel* active,
    uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt,
    uint64_t seed,
    uint64_t prop_idx,
    ProposalCandidate& out,
    RngKind rng = RngKind::SplitMix64
) noexcept {
    out.proposal_idx = prop_idx;
    double x = 0.0, y = 0.0, t = 0.0;
    int32_t chart_sign = +1;
    uint32_t vidx = 0u;

    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL, r4 = 0ULL, r5 = 0ULL;
    if (rng == RngKind::Philox4x32_10) {
        philox_u64_pair(seed, prop_idx, 0ULL, r0, r1);
        philox_u64_pair(seed, prop_idx, 1ULL, r2, r3);
        if constexpr (Strict) {
            if (!sh.is_centered_disk) {
                philox_u64_pair(seed, prop_idx, 2ULL, r4, r5);
            }
        }
    } else {
        r1 = cbrng_u64(seed, prop_idx, 1ULL, rng);
        r2 = cbrng_u64(seed, prop_idx, 2ULL, rng);
        r3 = cbrng_u64(seed, prop_idx, 3ULL, rng);
    }

    const double ux = u64_to_unit_double(r1);
    const double uy = u64_to_unit_double(r2);
    const double ut = u64_to_unit_double(r3);

    if (active == nullptr) {
        x = ux * grid.L;
        y = uy * grid.L;
        if (x >= grid.L) x = 0.0;
        if (y >= grid.L) y = 0.0;
        if (sh.is_centered_disk) {
            t = 0.0;
            chart_sign = +1;
        } else if constexpr (Strict) {
            const int32_t nc = sh.strict_n_charts();
            const uint64_t raw_ch = (rng == RngKind::Philox4x32_10) ? r4 : cbrng_u64(seed, prop_idx, 4ULL, rng);
            const uint64_t ch = (nc == 2) ? (raw_ch & 1ULL) : 0ULL;
            chart_sign = (ch == 0ULL) ? +1 : -1;
            t = -1.0 + 2.0 * ut;
            // Exact comparison of the two sampled binary64 values at the Haar threshold.
            const uint64_t raw_thin = (rng == RngKind::Philox4x32_10) ? r5 : cbrng_u64(seed, prop_idx, 5ULL, rng);
            const double u_thin = u64_to_unit_double(raw_thin);
            if (!haar_accept(t, u_thin)) {
                out.status = PROP_THINNED;
                out.killer_pid = -1;
                out.voxel_idx = 0u;
                return;
            }
        } else {
            t = ut * sh.theta_period;
            if (t >= sh.theta_period) t = 0.0;
            chart_sign = +1;
        }
    } else {
        if (rng == RngKind::Philox4x32_10 && n_active > 1u) {
            const uint64_t bound = static_cast<uint64_t>(n_active);
            const uint64_t threshold = (0ULL - bound) % bound;
            const uint64_t lo = r0 * bound;
            const uint64_t hi = mul_high_u64(r0, bound);
            vidx = (lo >= threshold)
                ? static_cast<uint32_t>(hi)
                : static_cast<uint32_t>(cbrng_index(seed, prop_idx, 0ULL, bound, rng));
        } else {
            vidx = static_cast<uint32_t>(cbrng_index(seed, prop_idx, 0ULL, static_cast<uint64_t>(n_active), rng));
        }
        const DyadicVoxel v = active[vidx];
        const double step_x = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
        const double step_y = grid.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
        x = (static_cast<double>(v.ix) + ux) * step_x;
        y = (static_cast<double>(v.iy) + uy) * step_y;
        if (x >= grid.L) x = 0.0;
        if (y >= grid.L) y = 0.0;
        if (sh.is_centered_disk) {
            t = 0.0;
            chart_sign = +1;
        } else if constexpr (Strict) {
            const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
            const uint32_t cidx = v.it >> lt;
            const uint32_t lit = v.it & mask;
            chart_sign = (cidx == 0u) ? +1 : -1;
            const double step_t = rsa_iv::detail::pow2_normal_exact(1 - static_cast<int>(lt));
            t = -1.0 + (static_cast<double>(lit) + ut) * step_t;
            if (t < -1.0) t = -1.0;
            if (t > 1.0) t = 1.0;
            const uint64_t raw_thin = (rng == RngKind::Philox4x32_10) ? r5 : cbrng_u64(seed, prop_idx, 5ULL, rng);
            const double u_thin = u64_to_unit_double(raw_thin);
            if (!haar_accept(t, u_thin)) {
                out.status = PROP_THINNED;
                out.killer_pid = -1;
                out.voxel_idx = vidx;
                return;
            }
        } else {
            const double step_t = sh.theta_period * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lt));
            t = (static_cast<double>(v.it) + ut) * step_t;
            if (t >= sh.theta_period) t = 0.0;
            chart_sign = +1;
        }
    }

    double ct = 1.0, st = 0.0;
    if constexpr (Kind != ShapeDispatch::Disk) {
        if (!sh.is_centered_disk) {
            if constexpr (Strict) {
                const double t2 = t * t;
                const double inv = 1.0 / (1.0 + t2);
                ct = static_cast<double>(chart_sign) * (1.0 - t2) * inv;
                st = static_cast<double>(chart_sign) * (2.0 * t) * inv;
            } else {
                vx_sincos_fp64(t, ct, st);
            }
        }
    }

    out.pose = DevicePose{x, y, t, ct, st, chart_sign, 0};
    out.voxel_idx = vidx;
    out.status = eval_pose_against_grid<Strict, Kind>(sh, grid, out.pose, out.killer_pid);
}

} // namespace rsa_voxel
