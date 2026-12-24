// Pure C++20 verification suite for the standalone input layer, core adapters,
// cross-entry bit-for-bit parity (direct core == lambda == Fourier == CLI batch JSON),
// nonconvex preservation, error-bound honesty, and VC8 canonical exactness.
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I. tests/test_native_cpp.cpp -o build/test_native_cpp && ./build/test_native_cpp

#include "include/rsa_atlas.hpp"
#include "include/rsa_fourier_collision.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

void test_particles_cross_entry_parity(const std::filesystem::path& tmp) {
    using namespace rsa_input;
    constexpr int N = 64;
    constexpr double L = 12.0;
    constexpr uint64_t seed = 42;

    // Entry 1: Direct core call bypassing rsa_input completely
    std::vector<std::array<double, 3>> raw_disks;
    for (int j = 0; j < N; ++j) {
        const double phi = sphero_rsa::TWO_PI * j / N;
        const double r = 1.0 + 0.2 * std::cos(2.0 * phi);
        raw_disks.push_back({r * std::cos(phi), r * std::sin(phi), 0.0});
    }
    const sphero_rsa::ShapeDef sh_direct = sphero_rsa::build_disk_hull_shape("quad64", raw_disks);

    // Entry 2: C++ lambda via rsa_input::from_polar -> adapter
    const ParticleGeometry g_lambda =
        from_polar("quad64", [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); }, N);
    const sphero_rsa::ShapeDef sh_lambda = to_particles_shape(g_lambda);

    // Entry 3: Explicit Fourier modes via rsa_input::from_polar_fourier -> adapter
    const ParticleGeometry g_fourier =
        from_polar_fourier("quad64", 1.0, {{2, 0.2, 0.0}}, N, CurveTarget::Polygon);
    const sphero_rsa::ShapeDef sh_fourier = to_particles_shape(g_fourier);

    sphero_rsa::SimTask task;
    task.label = "quad64";
    task.shape_id = "quad64";
    task.L = L;
    task.seed = seed;
    task.tau_prefill = 32.0;
    task.voxel_finish = true;
    task.verify_overlap = true;
    task.dump_poses = true;

    const auto r_direct = sphero_rsa::run_single_task(sh_direct, task);
    const auto r_lambda = sphero_rsa::run_single_task(sh_lambda, task);
    const auto r_fourier = sphero_rsa::run_single_task(sh_fourier, task);

    // Entry 4: Exported batch JSON -> exact particles batch CLI entry point
    const auto cfg_path = (tmp / "particles_parity_in.json").string();
    const auto out_path = (tmp / "particles_parity_out.json").string();
    write_text_file(cfg_path, to_batch_json(g_lambda, JsonTarget::Particles, L, {seed}, 32.0, true, false));
    check(sphero_rsa::cmd_run_batch(cfg_path, out_path, 1) == 0, "particles cmd_run_batch");
    const auto jout = sphero_rsa::parse_json_file(out_path);
    const auto& jrun = jout.at("runs").as_array().at(0);

    check(r_direct.endpoint_status == "voxel_eliminated_fp64", "particles direct saturated");
    check(r_direct.overlap_pairs == 0 && r_direct.surviving_voxels == 0, "particles direct zero overlap");
    check(r_direct.final_accepted == r_lambda.final_accepted &&
          r_direct.final_accepted == r_fourier.final_accepted &&
          r_direct.final_accepted == static_cast<int>(jrun.at("final_accepted").as_int64()),
          "particles cross-entry accepted count identical");
    check(r_direct.final_coverage == r_lambda.final_coverage &&
          r_direct.final_coverage == r_fourier.final_coverage &&
          std::abs(r_direct.final_coverage - jrun.at("final_coverage").as_double()) < 1e-15,
          "particles cross-entry coverage identical");
    check(r_direct.poses.size() == r_lambda.poses.size() && r_direct.poses.size() == r_fourier.poses.size(),
          "particles pose counts identical");
    for (size_t i = 0; i < r_direct.poses.size(); ++i) {
        check(r_direct.poses[i].x == r_lambda.poses[i].x &&
              r_direct.poses[i].y == r_lambda.poses[i].y &&
              r_direct.poses[i].theta == r_lambda.poses[i].theta,
              "particles direct vs lambda poses bit-identical");
        check(r_direct.poses[i].x == r_fourier.poses[i].x &&
              r_direct.poses[i].y == r_fourier.poses[i].y &&
              r_direct.poses[i].theta == r_fourier.poses[i].theta,
              "particles direct vs fourier poses bit-identical");
        const auto& jp = jrun.at("poses").as_array().at(i).as_array();
        check(std::abs(r_direct.poses[i].x - jp[0].as_double()) < 1e-15 &&
              std::abs(r_direct.poses[i].y - jp[1].as_double()) < 1e-15 &&
              std::abs(r_direct.poses[i].theta - jp[2].as_double()) < 1e-15,
              "particles direct vs batch-JSON poses identical");
    }
    std::cout << "[OK] particles 4-way entry parity (direct == lambda == fourier == batch-JSON): "
              << "accepted=" << r_direct.final_accepted << " cov=" << r_direct.final_coverage << "\n";
}

void test_atlas_split256_cross_entry_parity(const std::filesystem::path& tmp) {
    using namespace rsa_input;
    constexpr int N = 256;
    constexpr double L = 10.0;
    constexpr uint64_t seed = 42;

    // Entry 1: Direct Atlas core call with manual fan split (64+64+64+64+8), bypassing rsa_input
    std::vector<nonconvex_rsa::Vec2> pts;
    pts.reserve(N);
    for (int j = 0; j < N; ++j) {
        const double phi = nonconvex_rsa::TWO_PI * j / N;
        const double r = 1.0 + 0.2 * std::cos(2.0 * phi);
        pts.push_back({r * std::cos(phi), r * std::sin(phi)});
    }
    nonconvex_rsa::UnionShape sh_direct;
    sh_direct.id = "split256";
    for (int j = 1; j + 1 < N; j += 62) {
        const int end = std::min(j + 63, N);
        nonconvex_rsa::Primitive pr;
        pr.kind = nonconvex_rsa::PrimKind::Poly;
        pr.r = 0.0;
        pr.nv = 1 + (end - j);
        pr.v[0] = pts[0];
        for (int k = j; k < end; ++k) pr.v[static_cast<size_t>(1 + (k - j))] = pts[static_cast<size_t>(k)];
        sh_direct.prims.push_back(pr);
    }
    sh_direct.compile(true, 0.0, nonconvex_rsa::TWO_PI);

    // Entry 2: Lambda via rsa_input::from_polar(256) -> to_atlas_shape
    const ParticleGeometry g256 =
        from_polar("split256", [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); }, N);
    check(g256.fits_atlas_cpu(), "split256 fits Atlas CPU");
    check(!g256.fits_voxel_cuda(), "split256 (264 verts) honestly reports exceeds CUDA 256-vert cap");
    check(g256.split_polygon_pieces(64) == 5 && g256.split_polygon_total_verts(64) == 264,
          "split256 piece/vert count matches reference/input-check (5 pieces, 264 verts)");
    const nonconvex_rsa::UnionShape sh_lambda = to_atlas_shape(g256);

    nonconvex_rsa::SimTask task;
    task.label = "split256";
    task.shape_id = "split256";
    task.L = L;
    task.seed = seed;
    task.tau_prefill = 32.0;
    task.voxel_finish = true;
    task.verify_overlap = true;
    task.dump_poses = true;

    const auto r_direct = nonconvex_rsa::run_single_task(sh_direct, task);
    const auto r_lambda = nonconvex_rsa::run_single_task(sh_lambda, task);

    // Entry 3: Batch JSON -> Atlas cmd_run_batch
    const auto cfg_path = (tmp / "atlas_parity_in.json").string();
    const auto out_path = (tmp / "atlas_parity_out.json").string();
    write_text_file(cfg_path, to_batch_json(g256, JsonTarget::Atlas, L, {seed}, 32.0, true, false));
    check(nonconvex_rsa::cmd_run_batch(cfg_path, out_path, 1) == 0, "atlas cmd_run_batch");
    const auto jout = nonconvex_rsa::parse_json_file(out_path);
    const auto& jrun = jout.at("runs").as_array().at(0);

    check(r_direct.endpoint_status == "voxel_eliminated_fp64" && r_direct.overlap_pairs == 0,
          "atlas direct split256 saturated");
    check(r_direct.final_accepted == r_lambda.final_accepted &&
          r_direct.final_accepted == static_cast<int>(jrun.at("final_accepted").as_int64()),
          "atlas split256 cross-entry accepted identical");
    check(r_direct.final_coverage == r_lambda.final_coverage &&
          std::abs(r_direct.final_coverage - jrun.at("final_coverage").as_double()) < 1e-15,
          "atlas split256 cross-entry coverage identical");
    for (size_t i = 0; i < r_direct.poses.size(); ++i) {
        check(r_direct.poses[i][0] == r_lambda.poses[i][0] &&
              r_direct.poses[i][1] == r_lambda.poses[i][1] &&
              r_direct.poses[i][2] == r_lambda.poses[i][2],
              "atlas split256 direct vs lambda poses bit-identical");
    }
    // Check run_atlas_task convenience wrapper: standard default parity, explicit global, and JSON strategy logging
    const auto r_wrap = run_atlas_task(g256, task);
    check(r_wrap.actual_voxel_strategy == "standard" && !r_wrap.voxel_strategy_fallback &&
          r_wrap.poses == r_direct.poses, "run_atlas_task default standard parity");
    check(jrun.at("requested_voxel_strategy").as_string() == "standard" &&
          jrun.at("actual_voxel_strategy").as_string() == "standard" &&
          !jrun.at("voxel_strategy_fallback").as_bool(),
          "atlas JSON records standard strategy metadata");
    auto task_g0 = task;
    task_g0.voxel_strategy = AtlasVoxelStrategy::GlobalClock;
    const auto r_g0 = run_atlas_task(g256, task_g0);
    const auto out_g0 = (tmp / "atlas_parity_g0_out.json").string();
    check(nonconvex_rsa::cmd_run_batch(cfg_path, out_g0, 1, "global") == 0, "atlas cmd_run_batch global");
    const auto jg0 = nonconvex_rsa::parse_json_file(out_g0).at("runs").as_array().at(0);
    check(r_g0.endpoint_status == "voxel_eliminated_fp64" && r_g0.overlap_pairs == 0 &&
          r_g0.requested_voxel_strategy == "global" && r_g0.actual_voxel_strategy == "global" &&
          !r_g0.voxel_strategy_fallback &&
          jg0.at("actual_voxel_strategy").as_string() == "global" &&
          static_cast<int>(jg0.at("final_accepted").as_int64()) == r_g0.final_accepted,
          "atlas run_atlas_task and CLI --strategy global parity");
    std::cout << "[OK] atlas split256 3-way entry parity (direct == lambda == batch-JSON) + strategy logging: "
              << "accepted=" << r_direct.final_accepted << " cov=" << r_direct.final_coverage << "\n";
}

void test_bounds_honesty_and_reference_numbers() {
    using namespace rsa_input;

    // Arbitrary lambda MUST NOT fabricate certified bounds
    const auto g_lam = from_polar("lam", [](double phi) { return 1.0 + 0.2 * std::cos(2.0 * phi); }, 64);
    check(!g_lam.report.exact_input, "lambda is not exact_input");
    check(!g_lam.report.has_certified_bound, "lambda must not claim certified bound");
    check(std::isnan(g_lam.report.hausdorff_norm_bound), "lambda bound must be NaN");

    const auto g_par = from_parametric(
        "par", [](double t) { return Vec2{1.2 * std::cos(t), 0.8 * std::sin(t)}; }, 64);
    check(!g_par.report.has_certified_bound && std::isnan(g_par.report.hausdorff_norm_bound),
          "parametric lambda must not claim certified bound");

    // Explicit polar Fourier r(phi)=1+0.2 cos(2 phi): check the normalized error bound.
    // Reference: n=256 -> ~1.257e-4, n=512 -> ~3.143e-5, n=1024 -> ~7.857e-6
    const std::array<std::pair<int, double>, 4> ref_bounds = {
        std::pair<int, double>{64, 2.02e-3},
        std::pair<int, double>{256, 1.26e-4},
        std::pair<int, double>{512, 3.16e-5},
        std::pair<int, double>{1024, 7.90e-6},
    };
    for (const auto& [n, expected_upper] : ref_bounds) {
        const auto gf = from_polar_fourier("f" + std::to_string(n), 1.0, {{2, 0.2, 0.0}}, n, CurveTarget::Polygon);
        check(gf.report.has_certified_bound, "Fourier polygon has certified bound");
        check(gf.report.hausdorff_norm <= gf.report.hausdorff_norm_bound, "measured <= certified bound");
        check(gf.report.hausdorff_norm_bound <= expected_upper * 1.02 &&
              gf.report.hausdorff_norm_bound >= expected_upper * 0.95,
              "Fourier bound matches theoretical reference at n=" + std::to_string(n));
    }

    // Support & curvature Fourier certified bounds
    const auto gs_poly = from_support_fourier("sp", 1.0, {{2, 0.15, -0.05}, {3, 0.03, 0.02}}, 64, CurveTarget::Polygon);
    const auto gs_arc = from_support_fourier("sa", 1.0, {{2, 0.15, -0.05}, {3, 0.03, 0.02}}, 64, CurveTarget::ArcSpline);
    const auto gc_poly = from_curvature_fourier("cp", 1.0, {{2, 0.4, -0.2}, {3, 0.15, 0.1}}, 64, CurveTarget::Polygon);
    const auto gc_arc = from_curvature_fourier("ca", 1.0, {{2, 0.4, -0.2}, {3, 0.15, 0.1}}, 64, CurveTarget::ArcSpline);
    for (const auto* g : {&gs_poly, &gs_arc, &gc_poly, &gc_arc}) {
        check(g->report.has_certified_bound, g->id + " has certified bound");
        check(g->report.hausdorff_norm <= g->report.hausdorff_norm_bound, g->id + " measured <= bound");
        check(g->fits_particles_cpu() && g->fits_voxel_cuda(), g->id + " fits CPU particles and CUDA");
    }

    // 248-gon fits CUDA via split (254 total verts), 256-gon does not (264 total verts)
    const auto g248 = from_polar_fourier("f248", 1.0, {{2, 0.2, 0.0}}, 248, CurveTarget::Polygon);
    check(g248.split_polygon_total_verts(64) == 254 && g248.fits_voxel_cuda(), "n=248 fits CUDA (254 verts)");
    const auto g256 = from_polar_fourier("f256", 1.0, {{2, 0.2, 0.0}}, 256, CurveTarget::Polygon);
    check(g256.split_polygon_total_verts(64) == 264 && !g256.fits_voxel_cuda(), "n=256 exceeds CUDA (264 verts)");
    check_throws([&] { (void)to_shape_json(g256, JsonTarget::VoxelStrict); }, "n=256 VoxelStrict JSON rejects");
    std::cout << "[OK] curve error honesty, certified Fourier bounds (polar/support/curvature), and 248 vs 256 CUDA gate\n";
}

void test_nonconvex_never_hulled_and_rejections() {
    using namespace rsa_input;

    // Nonconvex polar lambda r(phi) = 1 + 0.35 cos(2 phi)
    const auto peanut = from_polar("peanut", [](double phi) { return 1.0 + 0.35 * std::cos(2.0 * phi); }, 32);
    check(!peanut.is_convex && peanut.kind == GeometryKind::PrimitiveUnion && peanut.primitives.size() > 1,
          "nonconvex peanut decomposed into union");
    check(peanut.fits_atlas_cpu() && peanut.fits_voxel_cuda(), "peanut fits Atlas and CUDA");
    double sum_piece_area = 0.0;
    for (const auto& pr : peanut.primitives) {
        sum_piece_area += detail::compute_poly_moments(pr.vertices).signed_area;
    }
    check(std::abs(sum_piece_area - peanut.raw_area) < 1e-11, "nonconvex decomposition preserves exact area");

    // Nonconvex dart via from_polygon (clockwise + repeated endpoint):
    // CCW vertices (0,0)-(3,0)-(1,0.8)-(0,2) have exact area 2.2 (convex hull triangle has area 3.0).
    const auto dart = from_polygon("dart", {{0, 0}, {0, 2}, {1, 0.8}, {3, 0}, {0, 0}});
    check(!dart.is_convex && dart.kind == GeometryKind::PrimitiveUnion, "dart decomposed (never hulled)");
    check(std::abs(dart.raw_area - 2.2) < 1e-12, "dart exact area = 2.2 (convex hull would be 3.0!)");

    // Run nonconvex peanut in Atlas
    nonconvex_rsa::SimTask t;
    t.label = "peanut"; t.shape_id = "peanut"; t.L = 10.0; t.seed = 7; t.tau_prefill = 32.0;
    t.voxel_finish = true; t.verify_overlap = true;
    const auto r_p = nonconvex_rsa::run_single_task(to_atlas_shape(peanut), t);
    check(r_p.endpoint_status == "voxel_eliminated_fp64" && r_p.overlap_pairs == 0, "peanut atlas saturated");

    // Invalid inputs MUST throw cleanly
    check_throws([&] { (void)from_polar("bad_r", [](double phi) { return 1.0 + 1.2 * std::cos(2 * phi); }, 32); },
                 "polar r <= 0");
    check_throws([&] { (void)from_polygon("bowtie", {{0, 0}, {2, 2}, {2, 0}, {0, 2}}); },
                 "self-intersecting polygon");
    check_throws([&] { (void)from_polar_fourier("nc_arc", 1.0, {{2, 0.35, 0.0}}, 32, CurveTarget::ArcSpline); },
                 "nonconvex polar as ArcSpline");
    check_throws([&] { (void)from_support_fourier("bad_sup", 1.0, {{2, 0.4, 0.0}}, 32); },
                 "invalid support h+h'' < 0");
    check_throws([&] { (void)from_support_fourier("sup_k1", 1.0, {{1, 0.1, 0.0}}, 32); },
                 "support k=1");
    check_throws([&] { (void)from_curvature_fourier("bad_curv", 1.0, {{2, 1.2, 0.0}}, 32); },
                 "curvature rho < 0");
    check_throws([&] { (void)from_curvature_fourier("curv_k1", 1.0, {{1, 0.1, 0.0}}, 32); },
                 "curvature k=1 closure violation");
    std::cout << "[OK] nonconvex preservation (zero convex hull) and invalid-input rejections\n";
}

void test_vc8_canonical_and_native_primitives() {
    using namespace rsa_input;

    const auto vc8 = from_var_curv_triangle("vc8_apex_ogive_c28_s58", vc8_params());
    check(vc8.report.exact_input && vc8.report.n_raw_arcs == 8 && vc8.report.n_compiled_arcs == 10,
          "VC8 has 8 raw arcs -> 10 compiled segments");
    const auto jvc8 = sphero_rsa::parse_json_file("geometry/vc8.json");
    const auto& jarcs = jvc8.at("shapes").as_array().at(0).at("arcs").as_array();
    check(jarcs.size() == vc8.arcs.size(), "VC8 arc count matches geometry/vc8.json");
    double max_diff = 0.0;
    for (size_t i = 0; i < jarcs.size(); ++i) {
        const auto& row = jarcs[i].as_array();
        max_diff = std::max(max_diff, std::abs(vc8.arcs[i].cx - row[0].as_double()));
        max_diff = std::max(max_diff, std::abs(vc8.arcs[i].cy - row[1].as_double()));
        max_diff = std::max(max_diff, std::abs(vc8.arcs[i].r - row[2].as_double()));
        max_diff = std::max(max_diff, std::abs(vc8.arcs[i].a0 - row[3].as_double()));
        max_diff = std::max(max_diff, std::abs(vc8.arcs[i].a1 - row[4].as_double()));
    }
    check(max_diff < 1e-13, "VC8 matches geometry/vc8.json to < 1e-13");

    // Verify native analytic builders work through particles & atlas cores
    const auto disk = make_disk("disk");
    const auto ell = make_ellipse("ell", 1.85);
    const auto spoly = from_polygon("rtri", {{0, 0}, {2, 0}, {0.6, 1}}, 0.2);
    const auto dhull = from_disk_hull("dh", {{-0.5, 0, 0.5}, {0.5, 0, 0.5}, {0, 1.8, 0.5}});
    const auto caps = from_primitives("c_hook", {
        Primitive::capsule({0, 0}, {1, 0}, 0.25),
        Primitive::capsule({1, 0}, {1, 1}, 0.25),
    });

    sphero_rsa::SimTask pt;
    pt.L = 12.0; pt.seed = 3; pt.tau_prefill = 32.0; pt.voxel_finish = true; pt.verify_overlap = true;
    for (const auto* g : {&disk, &ell, &spoly, &dhull, &vc8}) {
        const auto sh = to_particles_shape(*g);
        pt.shape_id = sh.id; pt.label = sh.id;
        const auto r = sphero_rsa::run_single_task(sh, pt);
        check(r.endpoint_status == "voxel_eliminated_fp64" && r.overlap_pairs == 0, "particles native " + g->id);
    }
    nonconvex_rsa::SimTask at;
    at.L = 12.0; at.seed = 3; at.tau_prefill = 32.0; at.voxel_finish = true; at.verify_overlap = true;
    at.shape_id = caps.id; at.label = caps.id;
    const auto rc = nonconvex_rsa::run_single_task(to_atlas_shape(caps), at);
    check(rc.endpoint_status == "voxel_eliminated_fp64" && rc.overlap_pairs == 0, "atlas capsule union");
    std::cout << "[OK] VC8 canonical match (max_diff=" << max_diff << ") and all native analytic builders\n";
}

void test_fourier_collision_and_symmetry_folding(const std::filesystem::path& tmp) {
    using namespace rsa_input;

    // 1. Optimal star-center decomposition + verified dyadic C4 symmetry (never alters contour)
    const auto f4_32 = from_polar_fourier("f4_32", 1.0, {{4, 0.09, 0.0}}, 32, CurveTarget::Polygon);
    const auto f4_64 = from_polar_fourier("f4_64", 1.0, {{4, 0.09, 0.0}}, 64, CurveTarget::Polygon);
    const auto f4_128 = from_polar_fourier("f4_128", 1.0, {{4, 0.09, 0.0}}, 128, CurveTarget::Polygon);
    check(f4_32.primitives.size() == 4 && f4_32.verified_dyadic_symmetry == 4, "f4 N=32 -> 4 pieces, exact C4");
    check(f4_64.primitives.size() == 12 && f4_64.verified_dyadic_symmetry == 4, "f4 N=64 -> 12 pieces, exact C4");
    check(f4_128.primitives.size() == 28 && f4_128.verified_dyadic_symmetry == 4, "f4 N=128 -> 28 pieces, exact C4");

    const auto sh_full = to_atlas_shape(f4_32);
    const auto sh_fold = to_atlas_shape_folded(f4_32);
    check(std::abs(sh_full.theta_period - nonconvex_rsa::TWO_PI) < 1e-12, "unfolded Atlas uses 2*pi");
    check(std::abs(sh_fold.theta_period - nonconvex_rsa::HALF_PI) < 1e-12, "folded Atlas uses exact pi/2");

    // Verify JSON symmetry export parity with Atlas C++ adapter
    const auto cfg_path = (tmp / "f4_fold_in.json").string();
    const auto out_path = (tmp / "f4_fold_out.json").string();
    write_text_file(cfg_path, to_batch_json(f4_32, JsonTarget::Atlas, 10.0, {11}, 32.0, false, false, true));
    check(nonconvex_rsa::cmd_run_batch(cfg_path, out_path, 1) == 0, "atlas folded batch JSON runs");
    const auto jout = nonconvex_rsa::parse_json_file(out_path);
    const auto& jrun = jout.at("runs").as_array().at(0);
    nonconvex_rsa::SimTask at;
    at.label = "f4_fold"; at.shape_id = f4_32.id; at.L = 10.0; at.seed = 11;
    at.tau_prefill = 32.0; at.voxel_finish = true; at.verify_overlap = true;
    const auto r_cpp = nonconvex_rsa::run_single_task(sh_fold, at);
    check(r_cpp.final_accepted == static_cast<int>(jrun.at("final_accepted").as_int64()),
          "folded Atlas C++ vs JSON accepted identical");

    // Asymmetric & C3 shapes MUST NOT fold dyadic symmetry (across Atlas AND Particles!)
    const auto asym = from_polar_fourier("asym", 1.0, {{4, 0.09, 0.0}, {3, 0.02, 0.0}}, 32, CurveTarget::Polygon);
    check(asym.verified_dyadic_symmetry == 1 &&
          std::abs(to_atlas_shape_folded(asym).theta_period - nonconvex_rsa::TWO_PI) < 1e-12,
          "asymmetric shape never folded");
    const auto c3 = from_polar_fourier("c3", 1.0, {{3, 0.14, 0.0}}, 36, CurveTarget::Polygon);
    check(c3.verified_continuous_symmetry == 3 && c3.verified_dyadic_symmetry == 1 &&
          std::abs(to_atlas_shape_folded(c3).theta_period - nonconvex_rsa::TWO_PI) < 1e-12,
          "irrational C3 polygon not folded in Atlas");

    // Exact zero-tolerance symmetry verification in CPU particles core (ArcBody + Ellipse)
    const auto f8_exact = from_polar_fourier("f8_e0", 1.0, {{8, 0.01, 0.0}}, 32, CurveTarget::Polygon);
    const auto f8_5e10  = from_polar_fourier("f8_e5e10", 1.0, {{8, 0.01, 0.0}, {3, 5e-10, 0.0}}, 32, CurveTarget::Polygon);
    const auto f8_1e8   = from_polar_fourier("f8_e1e8", 1.0, {{8, 0.01, 0.0}, {3, 1e-8, 0.0}}, 32, CurveTarget::Polygon);
    check(f8_exact.verified_dyadic_symmetry == 4 && f8_exact.is_convex, "f8 e=0 is exact C4 convex");
    check(f8_5e10.verified_dyadic_symmetry == 1 && f8_5e10.is_convex, "f8 e=5e-10 breaks exact symmetry");
    check(f8_1e8.verified_dyadic_symmetry == 1 && f8_1e8.is_convex, "f8 e=1e-8 breaks exact symmetry");
    const auto sp_e0_default = to_particles_shape(f8_exact);
    const auto sp_e0_folded  = to_particles_shape_folded(f8_exact);
    const auto sp_5e10_def   = to_particles_shape(f8_5e10);
    const auto sp_5e10_fold  = to_particles_shape_folded(f8_5e10);
    const auto sp_1e8_def    = to_particles_shape(f8_1e8);
    check(sp_e0_default.theta_period == sphero_rsa::TWO_PI, "particles default keeps full 2*pi");
    check(sp_e0_folded.theta_period == sphero_rsa::HALF_PI &&
          sphero_rsa::arc_body_exact_symmetry(sp_e0_folded, 4),
          "particles opt-in fold verifies bit-exact C4 on compiled ShapeDef");
    check(sp_5e10_def.theta_period == sphero_rsa::TWO_PI &&
          sp_5e10_fold.theta_period == sphero_rsa::TWO_PI,
          "particles core NEVER folds 5e-10 perturbation");
    check(sp_1e8_def.theta_period == sphero_rsa::TWO_PI, "particles core keeps 2*pi on 1e-8 pert");
    check_throws([&] { (void)to_particles_shape(f8_5e10, sphero_rsa::HALF_PI); },
                 "particles core rejects explicit C4 fold on 5e-10 perturbation");
    check_throws([&] { (void)to_particles_shape(f8_5e10, sphero_rsa::PI); },
                 "particles core rejects explicit C2 fold on 5e-10 perturbation");
    const auto c3_cvx = from_polar_fourier("c3_cvx", 1.0, {{3, 0.04, 0.0}}, 36, CurveTarget::Polygon);
    check_throws([&] { (void)to_particles_shape(c3_cvx, sphero_rsa::TWO_PI / 3.0); },
                 "particles core rejects non-dyadic C3 fold on binary64 polygon");

    // Exact ellipse ar == 1.0 vs near-disk ar = 1 + 1e-13 (never falsely folded as disk!)
    const auto ell_disk = sphero_rsa::build_ellipse_shape("ell_1", 1.0);
    const auto ell_near = sphero_rsa::build_ellipse_shape("ell_near", 1.0 + 1e-13);
    check(ell_disk.is_centered_disk && ell_disk.theta_period == sphero_rsa::TWO_PI,
          "ellipse ar==1.0 is exact centered disk");
    check(!ell_near.is_centered_disk && ell_near.theta_period == sphero_rsa::PI,
          "ellipse ar=1+1e-13 is NOT falsely folded as disk");
    check_throws([&] { (void)sphero_rsa::build_ellipse_shape("ell_bad", 1.0 + 1e-13, sphero_rsa::HALF_PI); },
                 "non-circular ellipse rejects HALF_PI");

    // Check unions binary rejects 5e-10-perturbed explicit C2 fold
    {
        const auto bad_u_in = (tmp / "bad_union_sym.json").string();
        const auto bad_u_out = (tmp / "bad_union_sym_out.json").string();
        write_text_file(
            bad_u_in,
            "{\"shapes\":[{\"id\":\"pert_dimer\",\"theta_period\":3.141592653589793,"
            "\"primitives\":[{\"kind\":\"disk\",\"x\":-0.5,\"y\":0,\"r\":0.5},"
            "{\"kind\":\"disk\",\"x\":0.5,\"y\":0,\"r\":0.5000000005}]}]}");
        const int rc = std::system(("./build/unions inspect-shapes " + bad_u_in + " " + bad_u_out + " >/dev/null 2>&1").c_str());
        check(rc != 0, "unions core rejects 5e-10 perturbed explicit C2 fold");
    }

    // 2. Continuous polar Fourier collision & voxel exclusion sanity check (zero MPFR needed)
    const auto f4c = rsa_fourier::make_polar_fourier_shape("f4c", 1.0, {{4, 0.09, 0.0}});
    const double d_tip = 2.0 * f4c.eval_r(0.0);
    check(rsa_fourier::collide_polar_fourier(f4c, {0, 0, 0}, f4c, {d_tip - 1e-9, 0, 0}).verdict ==
          rsa_fourier::Verdict::Overlap, "continuous Fourier catches 1e-9 overlap");
    check(rsa_fourier::collide_polar_fourier(f4c, {0, 0, 0}, f4c, {d_tip + 1e-9, 0, 0}).verdict ==
          rsa_fourier::Verdict::Disjoint, "continuous Fourier certifies 1e-9 disjoint");
    check(rsa_fourier::collide_polar_fourier(f4c, {0, 0, 0}, f4c, {d_tip, 0, 0}).verdict ==
          rsa_fourier::Verdict::Undecided, "continuous Fourier honestly reports exact tangency Undecided");
    const auto vx = rsa_fourier::pose_ball_blocked_polar_fourier(f4c, {0, 0, 0}, f4c, {0.9, 0.1, 0.3}, 0.03, 0.04);
    check(vx.blocked && vx.min_margin_lo > 0.0, "continuous Fourier conservative voxel exclusion");

    // 3. Replay FLINT/Arb 256-bit proven golden collision & voxel fixture (tests/geometry_collision_fixture.json)
    const auto fix = nonconvex_rsa::parse_json_file("tests/geometry_collision_fixture.json");
    std::map<std::string, rsa_fourier::PolarFourierShape> cont_shapes;
    std::map<std::string, nonconvex_rsa::UnionShape> atlas_shapes;
    for (const auto& [sid, sj] : fix.at("shapes").obj_val) {
        const std::string kind = sj.at("kind").as_string();
        if (kind == "polar_fourier") {
            std::vector<rsa_fourier::PolarMode> ms;
            for (const auto& mj : sj.at("modes").as_array()) {
                const auto& a = mj.as_array();
                ms.push_back(rsa_fourier::PolarMode{
                    static_cast<int>(a[0].as_int64()), a[1].as_double(), a[2].as_double()});
            }
            cont_shapes.emplace(sid, rsa_fourier::make_polar_fourier_shape(
                sid, sj.at("a0").as_double(), ms, sj.at("normalize_area").as_bool()));
        } else if (kind == "union") {
            atlas_shapes.emplace(sid, nonconvex_rsa::parse_union_shape(sj));
        }
    }
    auto vstr = [](rsa_fourier::Verdict v) -> std::string {
        if (v == rsa_fourier::Verdict::Overlap) return "Overlap";
        if (v == rsa_fourier::Verdict::Disjoint) return "Disjoint";
        return "Undecided";
    };
    int fix_pairs = 0, fix_voxels = 0;
    for (const auto& cj : fix.at("pair_cases").as_array()) {
        const std::string cid = cj.at("id").as_string();
        const std::string dom = cj.at("domain").as_string();
        const std::string exp = cj.at("expected_verdict").as_string();
        const auto& q1a = cj.at("q1").as_array();
        const auto& q2a = cj.at("q2").as_array();
        const rsa_fourier::Pose2D q1{q1a[0].as_double(), q1a[1].as_double(), q1a[2].as_double()};
        const rsa_fourier::Pose2D q2{q2a[0].as_double(), q2a[1].as_double(), q2a[2].as_double()};
        if (dom == "continuous_polar_fourier") {
            const auto& sh1 = cont_shapes.at(cj.at("shape1").as_string());
            const auto& sh2 = cont_shapes.at(cj.at("shape2").as_string());
            const auto rf = rsa_fourier::collide_polar_fourier(sh1, q1, sh2, q2);
            const auto rb = rsa_fourier::collide_polar_fourier(sh1, q1, sh2, q2, {.enable_fast_witness = false});
            const bool may_und = cj.find("fp64_may_be_undecided") && cj.at("fp64_may_be_undecided").as_bool();
            const auto ok = [&](rsa_fourier::Verdict v) {
                const std::string s = vstr(v);
                return s == exp || (may_und && s == "Undecided");
            };
            check(ok(rf.verdict) && ok(rb.verdict), "fixture continuous case " + cid);
        } else if (dom == "polygon_union") {
            const auto& sh = atlas_shapes.at(cj.at("shape1").as_string());
            nonconvex_rsa::RotatedTemplate tpl1;
            nonconvex_rsa::build_rotated_template(sh, std::cos(q1.theta), std::sin(q1.theta), tpl1);
            nonconvex_rsa::PlacedParticle p2;
            p2.x = q2.x; p2.y = q2.y; p2.theta = q2.theta; p2.ct = std::cos(q2.theta); p2.st = std::sin(q2.theta);
            nonconvex_rsa::build_rotated_template(sh, p2.ct, p2.st, p2.rot_tpl);
            const nonconvex_rsa::PoseShift sf{{q2.x - q1.x, q2.y - q1.y}, {q1.x, q1.y}, &p2};
            const std::string got = nonconvex_rsa::shapes_overlap(sh, tpl1, p2, sf) ? "Overlap" : "Disjoint";
            check(got == exp, "fixture polygon case " + cid);
        }
        ++fix_pairs;
    }
    for (const auto& vj : fix.at("voxel_cases").as_array()) {
        const auto& sh1 = cont_shapes.at(vj.at("shape1").as_string());
        const auto& sh2 = cont_shapes.at(vj.at("shape2").as_string());
        const auto& q1a = vj.at("q1").as_array();
        const auto& ixa = vj.at("x2_iv").as_array();
        const auto& iya = vj.at("y2_iv").as_array();
        const auto& ita = vj.at("t2_iv").as_array();
        const auto vr = rsa_fourier::voxel_blocked_polar_fourier(
            sh1, {q1a[0].as_double(), q1a[1].as_double(), q1a[2].as_double()}, sh2,
            {ixa[0].as_double(), ixa[1].as_double()},
            {iya[0].as_double(), iya[1].as_double()},
            {ita[0].as_double(), ita[1].as_double()});
        check(vr.blocked == vj.at("expected_blocked").as_bool(), "fixture voxel case " + vj.at("id").as_string());
        ++fix_voxels;
    }
    // Duplicate-mode cancellation & disk zero-mode regression checks
    const auto g_dup = from_polar_fourier("dup_cancel", 1.0, {{4, 0.09, 0.0}, {1, 0.25, 0.0}, {1, -0.25, 0.0}}, 32);
    check(g_dup.primitives.size() == 4 && g_dup.verified_dyadic_symmetry == 4, "duplicate canceling mode preserves C4");
    const auto g_d64 = from_polar_fourier("disk64", 1.0, {}, 64);
    check(g_d64.verified_dyadic_symmetry == 4, "zero-mode 64-gon preserves exact C4");
    std::cout << "[OK] continuous Fourier collision + symmetry folding + golden fixture ("
              << fix_pairs << " pair, " << fix_voxels << " voxel cases)\n";
}

} // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "planar_rsa_native_cpp_test";
    std::filesystem::create_directories(tmp);
    try {
        test_particles_cross_entry_parity(tmp);
        test_atlas_split256_cross_entry_parity(tmp);
        test_bounds_honesty_and_reference_numbers();
        test_nonconvex_never_hulled_and_rejections();
        test_vc8_canonical_and_native_primitives();
        test_fourier_collision_and_symmetry_folding(tmp);
    } catch (...) {
        std::filesystem::remove_all(tmp);
        throw;
    }
    std::filesystem::remove_all(tmp);
    std::cout << "ALL NATIVE C++ TESTS PASSED (" << g_pass << " assertions)\n";
    return 0;
}
