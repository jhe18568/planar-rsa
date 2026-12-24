#pragma once

#include "strict_barrier/closed_barrier.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace strict_barrier {

struct AcceptedPoseRecord {
    mpq_class x, y, t;
    int branch = 1;
    double theta_rad = 0.0;
};

struct AcceptanceEventRecord {
    size_t particle_index = 0;
    uint64_t wait_proposals = 0;
    double wait_time = 0.0;
    double mu_U_before_accept = 0.0;
    uint64_t cumulative_proposals = 0;
    double cumulative_time = 0.0;
};

struct RsaFinishConfig {
    uint64_t seed = 0;
    int depth = 42;
    int64_t grid = 0;
    Rule rule = Rule::Vertex;
    int workers = 0;
    int refine_trigger = 64;
    int64_t max_steps = -1;            // < 0 means unlimited
    int64_t max_total_proposals = -1;  // < 0 means unlimited
    int64_t max_stalled_at_limit = 16384;
    int trace_active_cap = 0;
    double arrival_rate = 1.0;
    uint64_t k_prev = 0;
    double t_prev = -1.0;              // < 0 means sample Gamma(k_prev, 1/lambda) if k_prev > 0
    bool verify_final = true;
    int closed_depth = -1;
};

struct DetFinishConfig {
    int depth = 42;
    int64_t grid = 0;
    Rule rule = Rule::Vertex;
    int workers = 0;
    int64_t max_steps = -1;
    bool verify_final = true;
};

// Pure C++20 Soundness-layer conservative pruner & Haar-uniform RSA stepper.
// Zero Python runtime overhead: owns surviving cells, physical-angle Haar sampler,
// Geom_{>=1}(p_m) / Gamma(K_m, 1/lambda) waiting-time recovery, and incremental lifts.
class MeasurePreservingStepper {
public:
    MeasurePreservingStepper(
        const JsonValue& scene,
        uint64_t seed = 0,
        int depth = 42,
        int64_t grid_override = 0,
        Rule rule = Rule::Vertex,
        int workers = 0,
        double arrival_rate = 1.0,
        uint64_t k_prev = 0,
        double t_prev = -1.0,
        int trace_active_cap = 0);
    ~MeasurePreservingStepper();
    MeasurePreservingStepper(const MeasurePreservingStepper&) = delete;
    MeasurePreservingStepper& operator=(const MeasurePreservingStepper&) = delete;

    size_t num_cells() const noexcept { return cells_.size(); }
    double total_haar_volume() const noexcept { return total_vol_; }
    double mu_U() const noexcept;
    int64_t grid() const noexcept { return grid_; }
    size_t refinements() const noexcept { return refinements_; }
    size_t pruned_by_owner() const noexcept { return pruned_owner_; }
    size_t pruned_by_trace() const noexcept { return pruned_trace_; }
    size_t alive_at_limit() const noexcept { return alive_at_limit_; }
    uint64_t u_proposals_total() const noexcept { return u_proposals_total_; }
    uint64_t total_proposals() const noexcept { return total_proposals_; }
    uint64_t wait_proposals() const noexcept { return wait_proposals_; }
    double total_time() const noexcept { return total_time_; }
    double wait_time() const noexcept { return wait_time_; }
    const JsonValue& scene() const noexcept { return scene_; }
    const std::vector<AcceptedPoseRecord>& inserted_poses() const noexcept { return inserted_poses_; }
    const std::vector<AcceptanceEventRecord>& acceptance_events() const noexcept { return acceptance_events_; }

    // Samples 1 pose inside surviving cell union by exact physical-angle Haar volume.
    struct HaarSample {
        size_t cell_idx = 0;
        int branch = 1;
        mpq_class x, y, t;
        double theta_rad = 0.0;
    };
    HaarSample sample_haar_uniform_pose();

    // Runs 1 conservative refinement level across surviving cells and prunes dead cells.
    void refine_once(bool use_traces = true);

    // Executes up to batch_size Haar-uniform U_m-proposals without modifying U_m before acceptance.
    // Returns {accepted, used_u_proposals}.
    std::pair<bool, int> step_batch(int batch_size);

    // Non-mutating test of single Haar pose inside cell_idx (used by PGF statistical tests).
    bool test_single_candidate_free(const HaarSample& s);

    // Direct access to RNG for exact Theorem 2 PGF micro-benchmarks in C++ tests.
    std::mt19937_64& rng() noexcept { return rng_; }
    uint64_t draw_geom_ge1(double p_m);
    double draw_gamma_wait(uint64_t k_m);

private:
    struct AliveCell {
        int branch = 1;
        int64_t tile_j = 0;
        int depth = 0;
        Box box;
        double haar_vol = 0.0;
        std::vector<int> active_global_imgs;
    };

    JsonValue scene_;
    mpq_class period_;
    std::vector<Polygon> probes_;
    int64_t grid_ = 1;
    int depth_limit_ = 42;
    Rule rule_ = Rule::Vertex;
    int n_workers_ = 0;
    double arrival_rate_ = 1.0;
    int trace_active_cap_ = 0;
    double space_haar_volume_ = 0.0;

    std::mt19937_64 rng_;
    mpfr_t tmp_;
    BranchWorld world_pos_;
    BranchWorld world_neg_;
    std::vector<std::vector<int>> tile_imgs_;
    std::vector<AliveCell> cells_;
    std::vector<double> cum_vols_;
    double total_vol_ = 0.0;

    size_t refinements_ = 0;
    size_t pruned_owner_ = 0;
    size_t pruned_trace_ = 0;
    size_t alive_at_limit_ = 0;

    uint64_t total_proposals_ = 0;
    uint64_t wait_proposals_ = 0;
    double total_time_ = 0.0;
    double wait_time_ = 0.0;
    uint64_t u_proposals_total_ = 0;

    std::vector<AcceptedPoseRecord> inserted_poses_;
    std::vector<AcceptanceEventRecord> acceptance_events_;

    void rebuild_cum_vols();
    void prune_refine_impl(int max_splits, bool use_traces);
    static double compute_cell_haar_volume(const Box& b);
};

// Pure C++20 measure-preserving RSA finisher (Theorem 1-4, decoupled Soundness & Completeness).
JsonValue rsa_uniform_finish(const JsonValue& scene, const RsaFinishConfig& cfg = {});

// Pure C++20 isolated deterministic witness-plugging finisher (distribution_preserving = false).
JsonValue deterministic_finish(const JsonValue& scene, const DetFinishConfig& cfg = {});

}  // namespace strict_barrier
