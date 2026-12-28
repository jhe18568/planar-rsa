#pragma once

// ============================================================================
// Thin Public C++20 Adapter: rsa_input::ParticleGeometry -> Unified RF Solver
// ============================================================================
// Parallel to include/rsa_particles.hpp, include/rsa_atlas.hpp, and
// include/rsa_voxel.hpp. Reuses rsa_input::ParticleGeometry and the existing
// geometry converters (to_particles_shape, to_particles_fourier_geom,
// to_atlas_shape) without duplicating any geometry builder or parser.
//
// Dispatch:
//   - Disk           -> specialized exact circular-arc DiskRfSolver
//   - PolarFourier   -> continuous interval-arithmetic AdaptiveEnvelopeSolver<PolarFourierAdapter>
//   - Ellipse / ArcSpline / DiskHull / small Polygon & Spheropolygon
//                    -> exact AdaptiveEnvelopeSolver<ShapeDefAdapter>
//   - PrimitiveUnion / high-vertex Polygon (> MAX_ARCS)
//                    -> exact AdaptiveEnvelopeSolver<UnionShapeAdapter>

#include "rsa_atlas.hpp"
#include "rsa_input.hpp"
#include "rsa_particles.hpp"

#include "../engines/disk_rf/disk_rf_solver.hpp"
#include "../engines/rf/envelope_engine.hpp"
#include "../engines/rf/geometry_adapters.hpp"

#include <optional>
#include <stdexcept>
#include <utility>

namespace rsa_input {

inline rf::SolverResult run_rf_disk(const std::string& id, double theta_period, const rf::SolverConfig& cfg) {
    disk_rf::DiskRfSolver ds;
    disk_rf::SolverConfig dcfg;
    dcfg.L = cfg.L;
    dcfg.seed = cfg.seed;
    dcfg.track_clock = cfg.track_clock;
    dcfg.verify_overlap = cfg.verify_overlap;
    dcfg.verify_saturation = cfg.verify_saturation;
    dcfg.dump_poses = cfg.dump_poses;
    dcfg.dump_events = cfg.dump_events;
    dcfg.tau_milestones = cfg.tau_milestones;

    const auto dr = ds.solve(dcfg);
    rf::SolverResult r;
    r.shape_id = id;
    r.engine_path = "disk_exact_arc";
    r.L = dr.L;
    r.seed = dr.seed;
    r.theta_period = theta_period;
    r.endpoint_status = dr.endpoint_status;
    r.needs_fallback = (dr.endpoint_status != "exact_arc_saturated");
    if (r.needs_fallback) r.fallback_reason = dr.endpoint_status;
    r.final_accepted = dr.final_accepted;
    r.final_coverage = dr.final_coverage;
    r.init_wall_s = dr.init_wall_s;
    r.solve_wall_s = dr.solve_wall_s;
    r.audit_wall_s = dr.audit_wall_s;
    r.total_wall_s = dr.total_wall_s;
    r.envelope_draws = dr.tree_draws;
    r.clean_accepts = dr.clean_full_accepts;
    r.dirty_accepts = static_cast<uint64_t>(dr.final_accepted) - dr.clean_full_accepts;
    r.point_rejects = dr.candidate_point_rejects;
    r.peak_live_cells = dr.peak_clipped_nodes;
    r.remaining_live_cells = (dr.endpoint_status == "exact_arc_saturated") ? 0 : 1;
    r.final_tau = dr.final_tau;
    r.total_wait_trials = dr.total_wait_trials;
    r.total_wait_u64 = dr.total_wait_u64;
    r.wait_u64_overflow = dr.wait_u64_overflow;
    r.clock_fp64_overflow = dr.clock_fp64_overflow;
    r.overlap_pairs = dr.overlap_pairs;
    r.undecided_pairs = dr.undecided_pairs;
    r.max_pair_pd = dr.max_pair_pd;
    r.saturation_audited = dr.saturation_audited;
    r.saturation_certified = dr.saturation_certified;
    r.uncovered_vertices = dr.uncovered_vertices;
    r.min_hole_clearance = dr.min_hole_clearance;
    r.tau_curve = dr.tau_curve;
    r.poses.reserve(dr.poses.size());
    for (const auto& p : dr.poses) r.poses.push_back(rf::Pose3{p.x, p.y, 0.0});
    r.events.reserve(dr.events.size());
    for (const auto& ev : dr.events) {
        r.events.push_back(rf::StepEvent{
            ev.x, ev.y, 0.0, ev.wait_trials, ev.delta_tau, ev.tau, ev.wait_u64, ev.wait_u64_overflow});
    }
    return r;
}

inline rf::SolverResult run_rf_task(
    const ParticleGeometry& g,
    const rf::SolverConfig& cfg,
    std::optional<double> requested_period = std::nullopt
) {
    if (g.kind == GeometryKind::Disk) {
        const double per = requested_period.has_value() ? *requested_period : sphero_rsa::TWO_PI;
        return run_rf_disk(g.id, per, cfg);
    }
    if (g.kind == GeometryKind::PolarFourier) {
        const auto fg = to_particles_fourier_geom(g, requested_period);
        rf::AdaptiveEnvelopeSolver<rf::PolarFourierAdapter> solver(rf::PolarFourierAdapter{fg});
        return solver.solve(cfg);
    }
    if (g.kind == GeometryKind::Ellipse) {
        const auto sh = sphero_rsa::build_ellipse_shape(g.id, g.ellipse_ar, requested_period);
        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> solver(rf::ShapeDefAdapter{sh});
        return solver.solve(cfg);
    }
    if (g.fits_particles_cpu()) {
        const double per = requested_period.has_value() ? *requested_period : sphero_rsa::TWO_PI;
        const auto sh = to_particles_shape(g, per);
        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> solver(rf::ShapeDefAdapter{sh});
        return solver.solve(cfg);
    }
    if (g.fits_atlas_cpu()) {
        const double per = requested_period.has_value() ? *requested_period : nonconvex_rsa::TWO_PI;
        const auto us = to_atlas_shape(g, /*normalize_area=*/true, per);
        rf::AdaptiveEnvelopeSolver<rf::UnionShapeAdapter> solver(rf::UnionShapeAdapter{us});
        return solver.solve(cfg);
    }
    throw std::invalid_argument("geometry '" + g.id + "' is unsupported by run_rf_task");
}

} // namespace rsa_input
