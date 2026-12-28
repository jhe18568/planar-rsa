#pragma once

// Input and output records for adaptive sampling and the associated
// Poisson clock. Orientations use normalized angular measure. The total
// proposal rate in a square of side L is L².
// Check is_complete() before reporting a saturated configuration.

#include "../common/periodic_pairs.hpp"
#include "../disk_rf/arc_math.hpp"
#include "../disk_rf/poisson_clock.hpp"
#include "../particles/detail/predicates.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rf {

using disk_rf::NormalCache;
using disk_rf::Rng64;
using disk_rf::StepClockAccum;
using disk_rf::kTwoPi;
using disk_rf::wrap_periodic;
using sphero_rsa::PairAuditResult;
using sphero_rsa::PairVerdict;

enum class EndpointStatus : uint8_t {
    ExactArcSaturated = 0,
    ExactEnvelopeSaturated = 1,
    EnvelopeIncomplete = 2,
    UndecidedGeometry = 3,
    AuditOverlapFailed = 4,
    FallbackExtremeScale = 5,
    FallbackInvalidDomain = 6,
    FallbackOther = 7,
};

inline const char* endpoint_status_name(EndpointStatus st) noexcept {
    switch (st) {
        case EndpointStatus::ExactArcSaturated:      return "exact_arc_saturated";
        case EndpointStatus::ExactEnvelopeSaturated: return "exact_envelope_saturated";
        case EndpointStatus::EnvelopeIncomplete:     return "envelope_incomplete";
        case EndpointStatus::UndecidedGeometry:      return "undecided_geometry";
        case EndpointStatus::AuditOverlapFailed:     return "audit_overlap_failed";
        case EndpointStatus::FallbackExtremeScale:   return "fallback_extreme_scale";
        case EndpointStatus::FallbackInvalidDomain:  return "fallback_invalid_domain";
        case EndpointStatus::FallbackOther:          return "fallback_other";
    }
    return "fallback_other";
}

inline bool is_saturated_status_name(const std::string& st) noexcept {
    return st == "exact_envelope_saturated" || st == "exact_arc_saturated";
}

// These are work budgets, never geometric tolerances. Failing to prove a
// cover leaves the cell live. The same policy applies to sampling and replay.
struct EnvelopePolicy {
    static constexpr int max_depth = 126;
    static constexpr int default_depth = 120;
    static constexpr size_t default_active = 2000000;
    static constexpr int fine_misses = 2;
    static constexpr int coarse_misses = 1;
    static constexpr int max_misses = 255;
    static constexpr size_t prefill_min_capacity = 32768;

    // Depth is relative to the initial orientation grid, except in a sweep.
    static constexpr int pair_depth = 6;
    static constexpr int cover_depth = 22;
    static constexpr int two_hit_depth = 16;
    static constexpr int proof_depth = 28;
    static constexpr int child_depth = 24;
    static constexpr uint32_t crowded = 48;
    static constexpr uint32_t crowded_child = 64;
    static constexpr uint32_t congestion(uint32_t minimum, int root_angle_level) {
        const auto twice_slices = 2u * (1u << root_angle_level);
        return minimum > twice_slices ? minimum : twice_slices;
    }
    static constexpr size_t initial_sweep = 81920;
    static constexpr size_t min_sweep = 4096;
    static constexpr size_t sweep_growth = 16384;
    static constexpr uint32_t sweep_crowded = 8;
    static constexpr uint32_t sweep_proof = 24;
    static constexpr int sweep_absolute_depth = 6;

    struct Proof { int nodes, depth; };
    static constexpr Proof on_reject{15, 6};
    static constexpr Proof on_sweep{31, 10};
    static constexpr Proof on_limit{63, 12};
};

struct SolverConfig {
    double L = 32.0;
    uint64_t seed = 1200;
    bool track_clock = false;
    bool verify_overlap = true;
    bool verify_saturation = false; // optional extra independent saturation audit (disk)
    bool dump_poses = false;
    bool dump_events = false;

    // Initial uniform trials before building the adaptive envelope.
    //   < 0.0 : use the adapter's policy when the cell budget permits
    //   = 0.0 : pure Stage-2 envelope from tau = 0 (no Stage-1 prefill)
    //   > 0.0 : exact deterministic M_pre = llround(tau_prefill * L^2) proposals before Stage-2
    double tau_prefill = -1.0;

    // Layer 2 adaptive-envelope limits (1-axis binary splits: lx + ly + lt <= max_subdiv_levels)
    int max_subdiv_levels = EnvelopePolicy::default_depth;
    size_t max_active_cells = EnvelopePolicy::default_active;
    int split_misses_fine = EnvelopePolicy::fine_misses;
    size_t prune_trigger_cells = EnvelopePolicy::initial_sweep;

    std::vector<double> tau_milestones;
};

struct Pose3 {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
};

struct StepEvent {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double wait_trials = 0.0;
    double delta_tau = 0.0;
    double tau = 0.0;
    uint64_t wait_u64 = 0;
    bool wait_u64_overflow = false;
};

struct StepOutcome {
    bool accepted = false;
    bool error = false;
    std::string error_status;
    std::string detail_reason;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double wait_trials = 0.0;
    double delta_tau = 0.0;
    long double wait_ld = 0.0L;
    long double delta_tau_ld = 0.0L;
    uint64_t wait_u64 = 0;
    bool wait_u64_overflow = false;
};

struct SolverResult {
    std::string shape_id;
    std::string engine_path; // e.g. "disk_exact_arc" or "general_adaptive_envelope"
    double L = 0.0;
    uint64_t seed = 0;
    double theta_period = 0.0;
    std::string endpoint_status;
    bool needs_fallback = false;
    std::string fallback_reason;

    int final_accepted = 0;
    double final_coverage = 0.0;

    double init_wall_s = 0.0;
    double solve_wall_s = 0.0;
    double audit_wall_s = 0.0;
    double total_wall_s = 0.0;

    uint64_t envelope_draws = 0;
    uint64_t clean_accepts = 0;
    uint64_t dirty_accepts = 0;
    uint64_t lazy_cell_kills = 0;
    uint64_t column_inscribed_kills = 0;
    uint64_t ball_cell_kills = 0;
    uint64_t corner_cell_kills = 0;
    uint64_t multi_owner_kills = 0;
    uint64_t local_prove_kills = 0;
    uint64_t prune_passes = 0;
    uint64_t point_rejects = 0;
    uint64_t cell_splits = 0;
    uint64_t child_pruned = 0;
    uint64_t peak_live_cells = 0;
    uint64_t remaining_live_cells = 0;

    double final_tau = 0.0;
    double total_wait_trials = 0.0;
    uint64_t total_wait_u64 = 0;
    bool wait_u64_overflow = false;
    bool clock_fp64_overflow = false;

    int overlap_pairs = -1;
    int undecided_pairs = 0;
    double max_pair_pd = 0.0;

    bool saturation_audited = false;
    bool saturation_certified = false;
    int uncovered_vertices = 0;
    double min_hole_clearance = 0.0;

    std::vector<std::pair<double, double>> tau_curve;
    std::vector<Pose3> poses;
    std::vector<StepEvent> events;

    // Strict physical completion check: true ONLY when saturated with zero unresolved
    // cells, zero fallbacks, zero overlaps, zero undecided pairs, and (if audited) certified saturation.
    bool is_complete() const noexcept {
        if (!is_saturated_status_name(endpoint_status)) return false;
        if (needs_fallback) return false;
        if (remaining_live_cells != 0) return false;
        if (overlap_pairs > 0) return false;
        if (undecided_pairs != 0) return false;
        if (saturation_audited && (!saturation_certified || uncovered_vertices > 0)) return false;
        return true;
    }
};

struct OverlapAuditSummary {
    int overlap_pairs = 0;
    int undecided_pairs = 0;
    double max_pair_pd = 0.0;
};

// Unified independent Stage-3 periodic overlap audit reusing common/periodic_pairs.hpp.
template <class Adapter, class PlacedPose>
inline OverlapAuditSummary audit_placed_overlaps(
    const Adapter& adapter,
    const std::vector<PlacedPose>& placed,
    double L,
    bool single_image,
    int plim
) {
    OverlapAuditSummary sum;
    double max_pd = -1e9;
    const double half_L = 0.5 * L;
    const double r_max = adapter.r_max();
    const double rmax2_sq = (2.0 * r_max) * (2.0 * r_max);

    if (single_image) {
        planar_rsa::detail::periodic_candidates(placed, L, rmax2_sq,
            [&](const PlacedPose& a, const PlacedPose& b) {
                double dx = b.x - a.x;
                if (dx > half_L) dx -= L;
                else if (dx < -half_L) dx += L;
                double dy = b.y - a.y;
                if (dy > half_L) dy -= L;
                else if (dy < -half_L) dy += L;
                if (dx * dx + dy * dy >= rmax2_sq) return;
                const PairAuditResult ar = adapter.audit_pair(a, b, dx, dy);
                if (ar.verdict == PairVerdict::Overlap) ++sum.overlap_pairs;
                else if (ar.verdict == PairVerdict::Undecided) ++sum.undecided_pairs;
                if (ar.metric > max_pd) max_pd = ar.metric;
            });
    } else {
        const int n = static_cast<int>(placed.size());
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                for (int sx = -plim; sx <= plim; ++sx) {
                    for (int sy = -plim; sy <= plim; ++sy) {
                        if (i == j && sx == 0 && sy == 0) continue;
                        const double dx = (placed[static_cast<size_t>(j)].x - placed[static_cast<size_t>(i)].x) + sx * L;
                        const double dy = (placed[static_cast<size_t>(j)].y - placed[static_cast<size_t>(i)].y) + sy * L;
                        if (dx * dx + dy * dy >= rmax2_sq) continue;
                        const PairAuditResult ar = adapter.audit_pair(
                            placed[static_cast<size_t>(i)], placed[static_cast<size_t>(j)], dx, dy);
                        if (ar.verdict == PairVerdict::Overlap) ++sum.overlap_pairs;
                        else if (ar.verdict == PairVerdict::Undecided) ++sum.undecided_pairs;
                        if (ar.metric > max_pd) max_pd = ar.metric;
                    }
                }
            }
        }
    }
    sum.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    return sum;
}

} // namespace rf
