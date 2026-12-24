// Host-compiled CUDA/strict voxel core parity & capacity verification test.
// Verifies bit-for-bit parity between:
//   1. Direct rsa_voxel::Shape2D core call (bypassing rsa_input)
//   2. rsa_input::from_polar / from_polar_fourier / from_var_curv_triangle -> to_voxel_shape2d
//   3. rsa_input::to_shape_json(..., JsonTarget::VoxelStrict) -> rsa_voxel::parse_shape_json_string
// And checks the exact split248 (accepted, 254 verts) vs split256 (rejected, 264 verts) capacity gate.
//
// Compile & run from repository root:
//   g++ -std=c++20 -O3 -frounding-math -fno-fast-math -ffp-contract=off -pthread -Wall -Wextra -Werror -I. tests/test_native_voxel.cpp -lgmp -lmpfr -o build/test_native_voxel
//   ./build/test_native_voxel

#include "include/rsa_voxel.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::cerr << "FAIL (expected throw): " << msg << "\n";
    std::exit(1);
}

} // namespace

int main() {
    using namespace rsa_input;

    // 1. split248 (4 pieces, 254 total verts): direct core == lambda adapter == VoxelStrict JSON
    constexpr int N = 248;
    const double h = rsa_voxel::VX_TWO_PI / static_cast<double>(N);
    std::vector<rsa_voxel::Vec2> pts;
    pts.reserve(N);
    for (int j = 0; j < N; ++j) {
        const double phi = j * h;
        const double r = 1.0 + 0.2 * std::cos(2.0 * phi);
        pts.push_back({r * std::cos(phi), r * std::sin(phi)});
    }
    std::vector<rsa_voxel::detail_host::HostPrim> direct_prims;
    for (int j = 1; j + 1 < N; j += 62) {
        const int end = std::min(j + 63, N);
        rsa_voxel::detail_host::HostPrim pr;
        pr.kind = rsa_voxel::PrimKind::Poly;
        pr.r = 0.0;
        pr.nv = 1 + (end - j);
        pr.v[0] = pts[0];
        for (int k = j; k < end; ++k) pr.v[static_cast<size_t>(1 + (k - j))] = pts[static_cast<size_t>(k)];
        direct_prims.push_back(pr);
    }
    const rsa_voxel::Shape2D sh_direct =
        rsa_voxel::detail_host::compile_primitive_union("split248", std::move(direct_prims), true, rsa_voxel::VX_TWO_PI);

    const ParticleGeometry g248 =
        from_polar("split248", [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); }, N);
    const rsa_voxel::Shape2D sh_adapter = to_voxel_shape2d(g248);
    const rsa_voxel::Shape2D sh_json =
        rsa_voxel::parse_shape_json_string(to_shape_json(g248, JsonTarget::VoxelStrict, false));

    check(sh_direct.n_prims == 4 && sh_direct.n_poly_verts == 254, "direct split248 is 4 prims, 254 verts");
    check(sh_adapter.n_prims == 4 && sh_adapter.n_poly_verts == 254, "adapter split248 is 4 prims, 254 verts");
    check(sh_json.n_prims == 4 && sh_json.n_poly_verts == 254, "json split248 is 4 prims, 254 verts");
    check(sh_direct.area == sh_adapter.area && sh_direct.area == sh_json.area,
          "split248 compiled Shape2D area bit-identical across direct, adapter, JSON");
    check(sh_direct.perimeter == sh_adapter.perimeter && sh_direct.perimeter == sh_json.perimeter,
          "split248 compiled Shape2D perimeter bit-identical across direct, adapter, JSON");
    for (int i = 0; i < sh_direct.n_poly_verts; ++i) {
        check(sh_direct.poly_vx[i] == sh_adapter.poly_vx[i] && sh_direct.poly_vy[i] == sh_adapter.poly_vy[i] &&
              sh_direct.poly_vx[i] == sh_json.poly_vx[i] && sh_direct.poly_vy[i] == sh_json.poly_vy[i],
              "split248 Shape2D vertices bit-identical across direct, adapter, JSON");
    }

    rsa_voxel::VoxelRunConfig cfg;
    cfg.L = 6.0;
    cfg.seed = 42;
    cfg.tau_prefill = 32.0;
    cfg.voxel_finish = true;
    cfg.strict_cert = false;
    cfg.host_threads = 1;

    const auto r_direct = rsa_voxel::run_voxel_strict_rsa(sh_direct, cfg);
    const auto r_adapter = rsa_voxel::run_voxel_strict_rsa(sh_adapter, cfg);
    const auto r_json = rsa_voxel::run_voxel_strict_rsa(sh_json, cfg);

    check(r_direct.endpoint_status == "voxel_eliminated_fp64" && r_direct.overlap_pairs == 0,
          "voxel_strict split248 saturated");
    check(r_direct.final_accepted == r_adapter.final_accepted &&
          r_direct.final_accepted == r_json.final_accepted,
          "voxel_strict split248 3-way accepted count bit-identical");
    check(r_direct.final_coverage == r_adapter.final_coverage &&
          r_direct.final_coverage == r_json.final_coverage,
          "voxel_strict split248 3-way coverage bit-identical");
    std::cout << "[OK] voxel_strict split248 3-way parity (direct == adapter == JSON): "
              << "accepted=" << r_direct.final_accepted << " cov=" << r_direct.final_coverage << "\n";

    // 2. split256 (264 verts), continuous PolarFourier, and invalid manual theta_period MUST throw cleanly
    const ParticleGeometry g256 =
        from_polar("split256", [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); }, 256);
    check_throws([&] { (void)to_voxel_shape2d(g256); }, "split256 rejected by to_voxel_shape2d");
    const ParticleGeometry g_cont = from_polar_fourier_continuous("f8_cont", 1.0, {{8, 0.06, 0.0}}, true);
    check(!g_cont.fits_voxel_cuda(), "continuous PolarFourier honestly reports !fits_voxel_cuda");
    check_throws([&] { (void)to_voxel_shape2d(g_cont); }, "continuous PolarFourier rejected by to_voxel_shape2d");
    check_throws([&] {
        (void)rsa_voxel::parse_shape_json_string(
            "{\"id\":\"bad_tp\",\"kind\":\"polygon\",\"vertices\":[[-0.5,-0.5],[0.5,-0.5],[0.5,0.5],[-0.5,0.5]],\"theta_period\":0.78539816339749}");
    }, "voxel_strict rejects approximate manual theta_period");
    check_throws([&] {
        (void)rsa_voxel::parse_shape_json_string(
            "{\"id\":\"bad_tp0\",\"kind\":\"disk\",\"theta_period\":0}");
    }, "voxel_strict rejects zero manual theta_period");
    check_throws([&] {
        (void)rsa_voxel::parse_shape_json_string(
            "{\"id\":\"bad_tpadj\",\"kind\":\"disk\",\"theta_period\":6.283185307179585}");
    }, "voxel_strict rejects adjacent-float theta_period");

    // 3. 64-arc C^1 convex biarc AND VC8 AND nonconvex peanut run with --strict-cert (STRICT_SATURATED)!
    cfg.strict_cert = true;
    const ParticleGeometry g_biarc =
        from_polar_fourier("quad_biarc64", 1.0, {{2, 0.2, 0.0}}, 64, CurveTarget::ArcSpline);
    const rsa_voxel::Shape2D sh_biarc = to_voxel_shape2d(g_biarc);
    check(sh_biarc.n_arcs == 64 && sh_biarc.mode == rsa_voxel::ShapeMode::ArcSpline, "biarc64 compiles to 64 arcs");
    const auto r_biarc = rsa_voxel::run_voxel_strict_rsa(sh_biarc, cfg);
    check(r_biarc.endpoint_status == "STRICT_SATURATED" && r_biarc.overlap_pairs == 0 && r_biarc.zero_tolerance_verified,
          "biarc64 STRICT_SATURATED");

    const ParticleGeometry g_vc8 = from_var_curv_triangle("vc8_apex_ogive_c28_s58", vc8_params());
    const rsa_voxel::Shape2D sh_vc8_builtin = rsa_voxel::make_vc8_apex_ogive_c28_s58();
    const rsa_voxel::Shape2D sh_vc8_input = to_voxel_shape2d(g_vc8);
    const rsa_voxel::Shape2D sh_vc8_json =
        rsa_voxel::parse_shape_json_string(to_shape_json(g_vc8, JsonTarget::VoxelStrict, false));
    check(sh_vc8_builtin.n_arcs == 10 && sh_vc8_input.n_arcs == 10 && sh_vc8_json.n_arcs == 10,
          "VC8 compiled to 10 arcs in Shape2D");
    for (int i = 0; i < 10; ++i) {
        check(std::abs(sh_vc8_builtin.arc_cx[i] - sh_vc8_input.arc_cx[i]) < 1e-13 &&
              std::abs(sh_vc8_builtin.arc_cy[i] - sh_vc8_input.arc_cy[i]) < 1e-13 &&
              std::abs(sh_vc8_builtin.arc_rad[i] - sh_vc8_input.arc_rad[i]) < 1e-13,
              "VC8 builtin vs rsa_input arc geometry < 1e-13");
        check(sh_vc8_input.arc_cx[i] == sh_vc8_json.arc_cx[i] &&
              sh_vc8_input.arc_cy[i] == sh_vc8_json.arc_cy[i] &&
              sh_vc8_input.arc_rad[i] == sh_vc8_json.arc_rad[i],
              "VC8 adapter vs VoxelStrict JSON bit-identical");
    }
    const auto r_vc8_a = rsa_voxel::run_voxel_strict_rsa(sh_vc8_builtin, cfg);
    const auto r_vc8_b = rsa_voxel::run_voxel_strict_rsa(sh_vc8_input, cfg);
    const auto r_vc8_j = rsa_voxel::run_voxel_strict_rsa(sh_vc8_json, cfg);
    check(r_vc8_a.endpoint_status == "STRICT_SATURATED" && r_vc8_a.zero_tolerance_verified &&
          r_vc8_b.endpoint_status == "STRICT_SATURATED" && r_vc8_b.zero_tolerance_verified &&
          r_vc8_j.endpoint_status == "STRICT_SATURATED" && r_vc8_j.zero_tolerance_verified,
          "VC8 builtin, adapter, and JSON all STRICT_SATURATED");
    check(r_vc8_b.final_accepted == r_vc8_j.final_accepted &&
          r_vc8_b.final_coverage == r_vc8_j.final_coverage,
          "VC8 adapter == VoxelStrict JSON bit-identical");
    check(r_vc8_a.final_accepted == r_vc8_b.final_accepted &&
          std::abs(r_vc8_a.final_coverage - r_vc8_b.final_coverage) < 1e-13,
          "VC8 builtin == rsa_input accepted & coverage match");

    const ParticleGeometry g_peanut =
        from_polar("peanut", [](double phi) { return 1.0 + 0.35 * std::cos(2.0 * phi); }, 32);
    const auto r_peanut = rsa_voxel::run_voxel_strict_rsa(to_voxel_shape2d(g_peanut), cfg);
    check(r_peanut.endpoint_status == "STRICT_SATURATED" && r_peanut.overlap_pairs == 0,
          "nonconvex peanut STRICT_SATURATED");

    std::cout << "[OK] voxel_strict STRICT_SATURATED verified for biarc64, VC8 (builtin==input), and nonconvex peanut ("
              << g_pass << " assertions)\n";
    return 0;
}
