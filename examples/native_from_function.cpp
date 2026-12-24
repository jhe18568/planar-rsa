// Native C++ example defining particles from plain lambdas, Fourier coefficients,
// analytic arcs (VC8), and compound primitives using the standalone C++ input header.
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -fno-fast-math -ffp-contract=off -I. examples/native_from_function.cpp -o build/native_from_function
//   ./build/native_from_function

#include "include/rsa_atlas.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using namespace rsa_input;

    // 1. Plain C++ lambda: r(phi) = 1 + 0.2 cos(2 phi) at n=64 (fits particles, atlas, and CUDA)
    //    and at n=256 (exact 5-piece convex fan split 64+64+64+64+8 for CPU Atlas without downsampling).
    auto quadrupole = [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); };
    const ParticleGeometry quad64 = from_polar("quad_lambda64", quadrupole, 64);
    const ParticleGeometry quad256 = from_polar("quad_lambda256", quadrupole, 256);

    // 2. Explicit Fourier series with certified geometric upper bounds:
    //    - 64-vertex inscribed polygon
    //    - 64-arc C^1 convex biarc (fits both CPU particles and CUDA voxel_strict MAX_ARCS=64)
    const ParticleGeometry quad_f_poly =
        from_polar_fourier("quad_fourier_poly64", 1.0, {{2, 0.2, 0.0}}, 64, CurveTarget::Polygon);
    const ParticleGeometry quad_f_arc =
        from_polar_fourier("quad_fourier_biarc64", 1.0, {{2, 0.2, 0.0}}, 64, CurveTarget::ArcSpline);

    // 3. Nonconvex C++ lambda: r(phi) = 1 + 0.35 cos(2 phi) -> exact convex decomposition (never hulled).
    const ParticleGeometry peanut = from_polar(
        "peanut_c35", [](double phi) { return 1.0 + 0.35 * std::cos(2.0 * phi); }, 48);

    // 4. Native analytic geometries: parametric VC8 (8 raw arcs -> 10 compiled segments) and disk dimer.
    auto vc8_mod = vc8_params();
    vc8_mod.r_tip_cap = 0.32;
    const ParticleGeometry vc8 = from_var_curv_triangle("vc8_cap32", vc8_mod);
    const ParticleGeometry dimer = from_primitives(
        "dimer", {Primitive::disk(-0.6, 0.0, 1.0), Primitive::disk(0.6, 0.0, 1.0)});

    std::cout << "=== One-time geometry construction & capacity audit ===\n";
    for (const ParticleGeometry* g : {&quad64, &quad256, &quad_f_poly, &quad_f_arc, &peanut, &vc8, &dimer}) {
        std::cout << "  " << g->id
                  << " | convex=" << (g->is_convex ? "yes" : "no")
                  << " | fits(particles/atlas/voxel_cuda)="
                  << g->fits_particles_cpu() << "/" << g->fits_atlas_cpu() << "/" << g->fits_voxel_cuda()
                  << "\n    " << g->report.summary() << "\n";
    }

    std::cout << "\n=== Running unchanged solver cores (L=12, seed=42, tau_prefill=32) ===\n"
              << std::fixed << std::setprecision(6);

    // Run smooth convex / arc-spline shapes in CPU particles core
    sphero_rsa::SimTask ptask;
    ptask.L = 12.0;
    ptask.seed = 42;
    ptask.tau_prefill = 32.0;
    ptask.voxel_finish = true;
    ptask.verify_overlap = true;
    for (const ParticleGeometry* g : {&quad64, &quad_f_poly, &quad_f_arc, &vc8}) {
        const sphero_rsa::ShapeDef sh = to_particles_shape(*g);
        ptask.shape_id = sh.id;
        ptask.label = sh.id;
        const auto res = sphero_rsa::run_single_task(sh, ptask);
        std::cout << "  [particles] " << sh.id
                  << "  accepted=" << res.final_accepted
                  << "  coverage=" << res.final_coverage
                  << "  status=" << res.endpoint_status
                  << "  ov=" << res.overlap_pairs << "\n";
    }

    // Run high-vertex split polygon, nonconvex peanut, and dimer in CPU Atlas core
    nonconvex_rsa::SimTask atask;
    atask.L = 12.0;
    atask.seed = 42;
    atask.tau_prefill = 32.0;
    atask.voxel_finish = true;
    atask.verify_overlap = true;
    for (const ParticleGeometry* g : {&quad256, &peanut, &dimer}) {
        const nonconvex_rsa::UnionShape sh = to_atlas_shape(*g);
        atask.shape_id = sh.id;
        atask.label = sh.id;
        const auto res = nonconvex_rsa::run_single_task(sh, atask);
        std::cout << "  [atlas]     " << sh.id
                  << " (prims=" << sh.prims.size() << ")"
                  << "  accepted=" << res.final_accepted
                  << "  coverage=" << res.final_coverage
                  << "  status=" << res.endpoint_status
                  << "  ov=" << res.overlap_pairs << "\n";
    }
    return 0;
}
