#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

enum class VoxelStrategy : uint8_t {
    Standard = 0,          // Uniform sampling over live cells (default and fallback)
    GlobalClock = 1,   // Global clock and joint cell elimination
    IndexedClock = 2,    // Immediate revisits using a spatial index
    SingleOwnerClock = 3,    // Global clock without mixed two-owner certificates
};

struct SimTask {
    std::string label;
    std::string shape_id;
    double L = 36.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 108;
    size_t max_active_voxels = 16000000;
    bool dump_poses = false;
    bool verify_overlap = true;
    VoxelStrategy voxel_strategy = VoxelStrategy::Standard;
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
    std::string requested_voxel_strategy = "standard";
    std::string actual_voxel_strategy = "standard";
    bool voxel_strategy_fallback = false;
    std::string voxel_strategy_fallback_reason;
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
    uint64_t cover_checks = 0, covered_voxels = 0;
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
    std::vector<std::array<double, 3>> poses;
    std::vector<double> arrival_taus;
    std::vector<int> pose_species;
    int n_L = 0;
    int n_R = 0;
};

} // namespace nonconvex_rsa
