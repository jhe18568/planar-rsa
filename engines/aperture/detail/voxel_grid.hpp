#pragma once

#include "voxel_cover.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace keyhole_rsa {

// ============================================================================
// Task & Result Structures
// ============================================================================

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 48.0;
    uint64_t seed = 0;
    double tau_prefill = 128.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.20;
    int init_voxel_nt = 32;
    int max_voxel_levels = 108;
    size_t max_active_voxels = 12000000;
    bool dump_poses = false;
    bool dump_late_taus = true;
    double late_tau_frac = 0.75; // dump acceptance taus from floor(frac * N) .. N-1
    bool verify_overlap = true;
};

struct SimResult {
    std::string label;
    std::string shape_id;
    double L = 0.0;
    uint64_t seed = 0;
    std::string endpoint_status;
    int prefill_accepted = 0;
    double prefill_coverage = 0.0;
    uint64_t prefill_proposals = 0;
    uint64_t prefill_cached_rejections = 0;
    double prefill_wall_s = 0.0;
    int voxel_inserted = 0;
    int final_accepted = 0;
    double final_coverage = 0.0;
    uint64_t voxel_proposals = 0;
    double voxel_wall_s = 0.0;
    double total_wall_s = 0.0;
    uint64_t surviving_voxels = 0;
    double residual_voxel_fraction = 0.0;
    uint64_t peak_voxels = 0;
    uint64_t cover_checks = 0;
    uint64_t covered_voxels = 0;
    uint64_t zero_measure_critical_pruned_leaves = 0;
    int final_voxel_level = 0;
    int overlap_pairs = -1;
    double max_pair_pd = 0.0;
    double tau_90 = 0.0;
    double tau_95 = 0.0;
    double tau_98 = 0.0;
    double tau_99 = 0.0;
    double tau_995 = 0.0;
    double tau_last = 0.0;
    std::vector<std::pair<double, double>> tau_curve;
    int late_tau_start_idx = 0;
    std::vector<double> late_insert_taus;
    std::vector<std::array<double, 3>> poses;
};

static void prune_dead_groups(
    std::vector<Voxel>& active,
    std::array<double, 3> half,
    LocalCover& prover,
    SimResult& result
) {
    result.cover_checks += active.size();
    const size_t tile_size = std::min<size_t>(active.size(), 65536);
    std::vector<size_t> indices(tile_size);
    std::vector<uint8_t> covered(tile_size);
    size_t base = 0;

    auto visit = [&](auto&& self, size_t start, size_t end) -> void {
        std::array<double, 3> lo, hi, mid, radius, spread;
        for (int axis = 0; axis < 3; ++axis) {
            lo[axis] = hi[axis] = pose_coordinate(active[indices[start]], axis);
        }
        for (size_t k = start + 1; k < end; ++k) {
            const auto& v = active[indices[k]];
            for (int axis = 0; axis < 3; ++axis) {
                const double x = pose_coordinate(v, axis);
                lo[axis] = std::min(lo[axis], x);
                hi[axis] = std::max(hi[axis], x);
            }
        }
        for (int axis = 0; axis < 3; ++axis) {
            mid[axis] = std::midpoint(lo[axis], hi[axis]);
            spread[axis] = std::max(mid[axis] - lo[axis], hi[axis] - mid[axis]);
            const double w = spread[axis] + half[axis];
            radius[axis] = w + roundoff(w);
        }
        const int axis = longest_axis(spread, prover.sh.r_core_max);
        const bool one = (end - start == 1);
        if (one || (spread[axis] * (axis == 2 ? prover.sh.r_core_max : 1.0) <= 0.5 * prover.sh.r_max)) {
            int budget = one ? 31 : 1;
            bool used_crit = false;
            if (prover.prove({{mid[0], mid[1], mid[2]}, radius}, budget, &used_crit)) {
                for (size_t k = start; k < end; ++k) covered[indices[k] - base] = 1;
                if (used_crit) result.zero_measure_critical_pruned_leaves += (end - start);
                return;
            }
        }
        if (one) return;
        const size_t pivot = start + (end - start) / 2;
        std::nth_element(indices.begin() + static_cast<ptrdiff_t>(start),
                         indices.begin() + static_cast<ptrdiff_t>(pivot),
                         indices.begin() + static_cast<ptrdiff_t>(end),
                         [&](size_t a, size_t b) {
                             return pose_coordinate(active[a], axis) < pose_coordinate(active[b], axis);
                         });
        self(self, start, pivot);
        self(self, pivot, end);
    };

    size_t kept = 0;
    for (; base < active.size(); base += tile_size) {
        const size_t count = std::min(tile_size, active.size() - base);
        std::iota(indices.begin(), indices.begin() + static_cast<ptrdiff_t>(count), base);
        std::fill_n(covered.begin(), count, uint8_t{0});
        visit(visit, 0, count);
        for (size_t i = 0; i < count; ++i) {
            if (!covered[i]) active[kept++] = active[base + i];
        }
    }
    result.covered_voxels += active.size() - kept;
    active.resize(kept);
}

// ============================================================================
// Initial Voxel Grid (Serves Both Prefill Dead-Voxel Cache & Stage 2 Seed Grid)
// ============================================================================

struct InitialVoxelGrid {
    int nx = 1;
    int nt = 1;
    double dx = 1.0;
    double dt = TWO_PI;
    double inv_dx = 1.0;
    double inv_dt = 1.0 / TWO_PI;
    std::vector<uint32_t> masks;
    std::vector<RotatedPose> poses;

    InitialVoxelGrid(const KeyholeShape& sh, const SimTask& task) {
        nx = task.voxel_finish
            ? std::max(4, static_cast<int>(std::ceil(task.L / std::max(0.05, task.init_voxel_dx))))
            : 1;
        nt = (task.voxel_finish && !sh.is_isotropic)
            ? std::max(8, std::min(32, task.init_voxel_nt))
            : 1;
        dx = task.L / static_cast<double>(nx);
        dt = sh.theta_period / static_cast<double>(nt);
        inv_dx = static_cast<double>(nx) / task.L;
        inv_dt = static_cast<double>(nt) / sh.theta_period;
    }

    bool can_cache() const noexcept { return nt <= 32 && nx <= 1024; }

    bool excludes(double x, double y, double theta) const noexcept {
        if (masks.empty()) return false;
        const int ix = std::min(nx - 1, std::max(0, static_cast<int>(x * inv_dx)));
        const int iy = std::min(nx - 1, std::max(0, static_cast<int>(y * inv_dx)));
        const int it = std::min(nt - 1, std::max(0, static_cast<int>(theta * inv_dt)));
        return (masks[static_cast<size_t>(iy) * nx + ix] & (uint32_t{1} << it)) != 0;
    }

    void scan(
        const KeyholeShape& sh,
        const TorusCellList& grid,
        const std::vector<PlacedParticle>& placed,
        double guard,
        std::vector<Voxel>* live,
        uint64_t* crit_pruned_counter = nullptr
    ) {
        if (!live) masks.assign(static_cast<size_t>(nx) * nx, 0);
        if (poses.empty()) {
            poses.resize(static_cast<size_t>(nt));
            for (int it = 0; it < nt; ++it) {
                const double tc = (it + 0.5) * dt;
                build_rotated_pose(sh, tc, poses[it]);
            }
        }
        const uint32_t all_angles = (nt >= 32) ? UINT32_MAX : ((uint32_t{1} << nt) - 1U);
        const double hx = 0.5 * dx;
        const double ht = 0.5 * dt;
        const double h_xy = std::hypot(hx, hx);
        const double delta_safe = compute_delta_safe(sh, hx, hx, ht, guard);
        const double reach = sh.r_pair_safe + h_xy + guard;
        std::vector<int> nbs;
        nbs.reserve(64);

        for (int iy = 0; iy < nx; ++iy) {
            const double yc = (iy + 0.5) * dx;
            for (int ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy) * nx + ix;
                const uint32_t known = masks.empty() ? 0U : masks[idx];
                if (known == all_angles) continue;
                const double xc = (ix + 0.5) * dx;
                grid.gather_neighbors(placed, xc, yc, reach + roundoff(reach), nbs);
                int hint = nbs.empty() ? -1 : nbs.front();
                for (int it = 0; it < nt; ++it) {
                    const uint32_t bit = masks.empty() ? 0U : (uint32_t{1} << it);
                    if (known & bit) continue;
                    if (check_voxel_killed_by_list(sh, grid, placed, nbs, poses[it], xc, yc,
                                                   h_xy, ht, delta_safe, guard, hint, 0, crit_pruned_counter)) {
                        if (!live) masks[idx] |= bit;
                    } else if (live) {
                        live->push_back({xc, yc, (it + 0.5) * dt});
                    }
                }
            }
        }
    }
};

} // namespace keyhole_rsa
