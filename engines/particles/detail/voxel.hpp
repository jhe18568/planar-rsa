#pragma once

// Task settings, results and voxel checks against nearby particles.

#include "cell_list.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sphero_rsa {

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 30.0;
    uint64_t seed = 0;
    double tau_prefill = 4096.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 48;
    size_t max_active_voxels = 12000000;
    bool dump_poses = false;
    bool verify_overlap = true;
};

struct Voxel {
    double xc;
    double yc;
    double tc;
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
    int final_voxel_level = 0;
    int overlap_pairs = -1;
    int undecided_pairs = 0;
    uint64_t undecided_trials = 0;
    double max_pair_pd = 0.0;
    std::vector<std::pair<double, double>> tau_curve;
    std::vector<PlacedParticle> poses;
};

// Generic conservative check: returns true ONLY when a single neighbor in `nbs` certifies
// that EVERY pose in [xc +- hx] x [yc +- hy] x [tc +- ht] strictly overlaps that neighbor.
// Uncertain / Undecided checks MUST return false so voxels are NEVER falsely deleted.
template <class Geom>
inline bool check_voxel_killed_by_list_geom(
    const Geom& geom,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_vox, double s_vox,
    double hx, double hy, double ht,
    double delta_safe,
    int& hint_killer,
    VoxelKillInfo* out_kill = nullptr
) {
    if (grid.use_grid) {
        if (hint_killer >= 0 && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid == hint_killer) continue;
            const auto& p = placed[pid];
            double dx = grid.min_img(p.x - xc);
            double dy = grid.min_img(p.y - yc);
            if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    } else {
        // Small-box multi-image conservative elimination
        for (int pid : nbs) {
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    double dx = (p.x - xc) + sx * grid.L;
                    double dy = (p.y - yc) + sy * grid.L;
                    if (invoke_voxel_killed(geom, dx, dy, tc, c_vox, s_vox, p.theta, p.ct, p.st, hx, hy, ht, delta_safe, out_kill)) {
                        hint_killer = pid;
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

inline bool check_voxel_killed_by_list(
    const ShapeDef& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_vox, double s_vox,
    double delta_safe,
    int& hint_killer
) noexcept {
    return check_voxel_killed_by_list_geom(
        ShapeDefGeom{sh}, grid, placed, nbs, xc, yc, tc, c_vox, s_vox, 0.0, 0.0, 0.0, delta_safe, hint_killer, nullptr);
}

} // namespace sphero_rsa
