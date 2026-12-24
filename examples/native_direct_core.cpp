// Construct a convex shape and run the C++ solver directly.
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -fno-fast-math -ffp-contract=off -I. examples/native_direct_core.cpp -o build/native_direct_core
//   ./build/native_direct_core

#include "engines/particles/spheropolygon_rsa.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    // 1. Directly sample r(phi) = 1 + 0.2 cos(2 phi) into 64 convex polygon vertices
    //    and pass them straight to the native Gauss-map core (zero-radius disk hull).
    constexpr int N = 64;
    std::vector<std::array<double, 3>> vertex_disks;
    vertex_disks.reserve(N);
    for (int j = 0; j < N; ++j) {
        const double phi = sphero_rsa::TWO_PI * j / N;
        const double r = 1.0 + 0.2 * std::cos(2.0 * phi);
        vertex_disks.push_back({r * std::cos(phi), r * std::sin(phi), 0.0});
    }
    const sphero_rsa::ShapeDef poly64 = sphero_rsa::build_disk_hull_shape("quad_poly64", vertex_disks);

    // 2. Native analytic Perram-Wertheim ellipse (zero discretization).
    const sphero_rsa::ShapeDef ellipse = sphero_rsa::build_ellipse_shape("ellipse_185", 1.85);

    sphero_rsa::SimTask task;
    task.L = 12.0;
    task.seed = 42;
    task.tau_prefill = 32.0;
    task.voxel_finish = true;
    task.verify_overlap = true;

    std::cout << std::fixed << std::setprecision(6);
    for (const auto& sh : {poly64, ellipse}) {
        task.shape_id = sh.id;
        task.label = sh.id;
        const sphero_rsa::SimResult res = sphero_rsa::run_single_task(sh, task);
        std::cout << sh.id
                  << "  area=" << sh.area
                  << "  perim=" << sh.perimeter
                  << "  accepted=" << res.final_accepted
                  << "  coverage=" << res.final_coverage
                  << "  status=" << res.endpoint_status
                  << "  surviving=" << res.surviving_voxels
                  << "  overlaps=" << res.overlap_pairs
                  << "  wall=" << res.total_wall_s << "s\n";
    }
    return 0;
}
