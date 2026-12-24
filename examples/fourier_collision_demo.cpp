// Native C++ example demonstrating:
//   1. True full-box continuous Polar Fourier RSA (zero polygon discretization end-to-end)
//      running directly through the existing reusable C++ Monte Carlo + voxel engine.
//   2. Certified 3-valued pairwise collision (Overlap / Disjoint / Undecided) and
//      conservative 3D voxel exclusion on the exact continuous curve.
//   3. Opt-in discrete polygon workflow for Atlas (optimal reflex-cut convex decomposition
//      + verified bit-exact C4/C2 symmetry folding without altering the contour).
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -fno-fast-math -ffp-contract=off -I. examples/fourier_collision_demo.cpp -o build/fourier_collision_demo
//   ./build/fourier_collision_demo

#include "include/rsa_atlas.hpp"
#include "include/rsa_fourier_collision.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

const char* verdict_str(rsa_fourier::Verdict v) noexcept {
    switch (v) {
        case rsa_fourier::Verdict::Disjoint: return "Disjoint";
        case rsa_fourier::Verdict::Overlap: return "Overlap";
        case rsa_fourier::Verdict::Undecided: return "Undecided";
    }
    return "?";
}

const char* cvx_str(rsa_fourier::ConvexityStatus c) noexcept {
    switch (c) {
        case rsa_fourier::ConvexityStatus::StrictlyConvex: return "strictly_convex";
        case rsa_fourier::ConvexityStatus::StrictlyNonconvex: return "strictly_nonconvex";
        case rsa_fourier::ConvexityStatus::BoundaryOrFlat: return "boundary_or_flat";
    }
    return "?";
}

} // namespace

int main() {
    using namespace rsa_fourier;

    // 1. Continuous polar Fourier shapes (no polygon discretization)
    const auto f8_cont = make_polar_fourier_shape("f8_cont", 1.0, {{8, 0.06, 0.0}});
    const auto f4_conc = make_polar_fourier_shape("f4_concave", 1.0, {{4, 0.09, 0.0}});
    const auto mixed = make_polar_fourier_shape(
        "mixed_asym", 1.0, {{2, 0.10, -0.03}, {3, 0.05, 0.04}, {5, -0.03, 0.02}});

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== 1. Continuous Polar Fourier Shapes (certified r_min > 0, unit area) ===\n";
    for (const auto* s : {&f8_cont, &f4_conc, &mixed}) {
        std::cout << "  " << s->id
                  << " | " << cvx_str(s->convexity)
                  << " | r in [" << s->r_min_lo() << ", " << s->r_max_hi() << "]"
                  << " | sym=" << s->symmetry_order
                  << " | theta_period=" << s->theta_period() << "\n";
    }

    // 2. Pairwise certified continuous collision & conservative 3D voxel exclusion
    std::cout << "\n=== 2. Continuous Pairwise Collision & 3D Voxel Exclusion (f4_concave) ===\n";
    const Pose2D q1{0.0, 0.0, 0.0};
    const double d_tip = 2.0 * f4_conc.eval_r(0.0);
    for (const double delta : {-1e-3, -1e-9, 0.0, +1e-9, +1e-3}) {
        const Pose2D q2{d_tip + delta, 0.0, 0.0};
        const auto c = collide_polar_fourier(f4_conc, q1, f4_conc, q2);
        std::cout << "  tip-to-tip delta=" << std::scientific << std::setprecision(1) << delta
                  << " -> " << verdict_str(c.verdict)
                  << " (evals=" << c.interval_evals << ", subdivs=" << c.subdivisions
                  << ", f_encl=[" << c.max_f_enclosure.lo << ", " << c.max_f_enclosure.hi << "])\n";
    }

    const Pose2D q_deep{0.92, 0.15, 0.40};
    const auto vx = pose_ball_blocked_polar_fourier(f4_conc, q1, f4_conc, q_deep, 0.03, 0.04);
    std::cout << std::fixed << std::setprecision(5)
              << "  voxel around (0.92, 0.15, 0.40) +- (0.03, 0.04 rad): blocked="
              << (vx.blocked ? "YES" : "NO")
              << " (min_margin_lo=" << vx.min_margin_lo << ")\n";

    // 3. Full-Box Continuous Polar Fourier RSA via the single reusable C++ RSA engine
    std::cout << "\n=== 3. Full-Box Continuous Polar Fourier RSA (L=8, seed=42, zero polygonization) ===\n";
    for (const auto& g : {
             rsa_input::from_polar_fourier_continuous("f8_cont", 1.0, {{8, 0.06, 0.0}}),
             rsa_input::from_polar_fourier_continuous("f4_concave", 1.0, {{4, 0.09, 0.0}})}) {
        sphero_rsa::SimTask task;
        task.label = g.id; task.shape_id = g.id; task.L = 8.0; task.seed = 42;
        task.tau_prefill = 32.0; task.voxel_finish = true; task.verify_overlap = true;
        const auto res = rsa_input::run_particles_task(g, task);
        std::cout << "  [continuous] " << g.id
                  << "  accepted=" << res.final_accepted
                  << "  coverage=" << res.final_coverage
                  << "  status=" << res.endpoint_status
                  << "  ov=" << res.overlap_pairs
                  << "  und=" << res.undecided_trials << "/" << res.undecided_pairs
                  << "  wall=" << res.total_wall_s << "s\n";
    }

    // 4. Optional discrete polygon preprocessing for Atlas (explicit user choice)
    std::cout << "\n=== 4. Optional Discrete Polygon Preprocessing for Atlas (f4_concave N=32, L=12, seed=42) ===\n";
    const auto g32 = rsa_input::from_polar_fourier("f4_32", 1.0, {{4, 0.09, 0.0}}, 32, rsa_input::CurveTarget::Polygon);
    const auto sh_full = rsa_input::to_atlas_shape(g32);
    const auto sh_fold = rsa_input::to_atlas_shape_folded(g32);
    std::cout << "  auto decomposition: pieces=" << g32.primitives.size()
              << ", verified_dyadic_sym=C" << g32.verified_dyadic_symmetry
              << ", full theta_period=" << sh_full.theta_period
              << ", folded theta_period=" << sh_fold.theta_period << "\n";

    nonconvex_rsa::SimTask atask;
    atask.L = 12.0; atask.seed = 42; atask.tau_prefill = 32.0;
    atask.voxel_finish = true; atask.verify_overlap = true;
    for (const auto& [name, sh] : std::vector<std::pair<std::string, const nonconvex_rsa::UnionShape*>>{
             {"auto4_full_2pi", &sh_full}, {"auto4_folded_pi2", &sh_fold}}) {
        atask.label = name; atask.shape_id = sh->id;
        const auto res = nonconvex_rsa::run_single_task(*sh, atask);
        std::cout << "  [atlas] " << name
                  << "  accepted=" << res.final_accepted
                  << "  coverage=" << res.final_coverage
                  << "  status=" << res.endpoint_status
                  << "  wall=" << res.total_wall_s << "s\n";
    }
    return 0;
}
