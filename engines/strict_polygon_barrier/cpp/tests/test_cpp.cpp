#include "strict_barrier/finishing.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strict_barrier;

namespace {

std::filesystem::path find_fixtures_dir() {
    for (const auto& rel : {"fixtures", "../fixtures", "../../fixtures"}) {
        std::filesystem::path p(rel);
        if (std::filesystem::exists(p / "saturated.scene.json")) return p;
    }
    throw std::runtime_error("cannot locate fixtures directory");
}

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            throw std::runtime_error(std::string("Assertion failed at line ") +                 \
                                     std::to_string(__LINE__) + ": " + #cond);                  \
        }                                                                                       \
    } while (0)

template <typename Fn>
void expect_throws(Fn&& fn) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    CHECK(caught);
}

void test_json_sha256_and_huge_int() {
    // Verify canonical key sorting & arbitrary-precision JSON integer > 2^64 (10^40)
    JsonValue obj = parse_json(
        R"({"owners":[],"candidate_polygon":[[0,0],[1,0],[1,1],[0,1]],"spatial_period":10000000000000000000000000000000000000000})");
    std::string h1 = canonical_json_sha256(obj);
    std::string s = dumps_json_compact(obj);
    CHECK(s.find(R"("candidate_polygon")") < s.find(R"("owners")"));
    CHECK(s.find(R"("owners")") < s.find(R"("spatial_period")"));
    CHECK(s.find("10000000000000000000000000000000000000000") != std::string::npos);
    CHECK(h1.size() == 64);
    std::cout << "[PASS] test_json_sha256_and_huge_int\n";
}

void test_open_solve_verify_and_tamper(const std::filesystem::path& ev) {
    JsonValue n38 = read_json_file((ev / "saturated.scene.json").string());
    JsonValue c1 = solve_open(n38, 42, 0, Rule::Vertex, 1);
    JsonValue c32 = solve_open(n38, 42, 0, Rule::Vertex, 0);
    CHECK(c1.at("verdict").as_string() == "SATURATED");
    CHECK(c1 == c32);
    CHECK(dumps_json_compact_parallel(c1, 0) == dumps_json_compact(c1));
    CHECK(verify_open(n38, c1, 0) == "SATURATED");
    CHECK(verify_open(n38, c1, 1) == "SATURATED");

    // Verify aabb_overlaps_box fast-accept, fast-reject, and exact grazing boundary agreement
    {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        Box b;
        b.q[0] = mpq_class(1, 3); b.q[1] = mpq_class(2, 3);
        b.q[2] = mpq_class(1, 5); b.q[3] = mpq_class(4, 5);
        b.q[4] = mpq_class(-1);   b.q[5] = mpq_class(1);
        b.sync_intervals(tmp);

        ImageObstacle inside_ov;
        inside_ov.bbox[0] = mpq_class(0); inside_ov.bbox[1] = mpq_class(1);
        inside_ov.bbox[2] = mpq_class(0); inside_ov.bbox[3] = mpq_class(1);
        for (int k = 0; k < 4; ++k) inside_ov.dbbox[k] = DInterval::from_mpq(inside_ov.bbox[k], tmp);
        CHECK(aabb_overlaps_box(inside_ov, b));

        ImageObstacle grazing;
        grazing.bbox[0] = mpq_class(2, 3); grazing.bbox[1] = mpq_class(1);
        grazing.bbox[2] = mpq_class(4, 5); grazing.bbox[3] = mpq_class(2);
        for (int k = 0; k < 4; ++k) grazing.dbbox[k] = DInterval::from_mpq(grazing.bbox[k], tmp);
        CHECK(aabb_overlaps_box(grazing, b));

        ImageObstacle disjoint;
        disjoint.bbox[0] = mpq_class(2, 3) + mpq_class(1, 1000000); disjoint.bbox[1] = mpq_class(1);
        disjoint.bbox[2] = mpq_class(0); disjoint.bbox[3] = mpq_class(1);
        for (int k = 0; k < 4; ++k) disjoint.dbbox[k] = DInterval::from_mpq(disjoint.bbox[k], tmp);
        CHECK(!aabb_overlaps_box(disjoint, b));
        mpfr_clear(tmp);
    }

    // Tamper input hash
    JsonValue bad_hash = c1;
    bad_hash.obj_val["input"] = JsonValue::make_string(std::string(64, '0'));
    expect_throws([&]() { verify_open(n38, bad_hash, 0); });

    // Trace leaf test (balanced & vertex) + tamper rejection
    JsonValue tri = parse_json(R"({
        "spatial_period": 8,
        "candidate_polygon": [[0,0],[1,0],[0,1]],
        "owners": [{"center":[0,0],"vertices":[[0,0],[8,0],[8,8],[0,8]]}]
    })");
    for (Rule rule : {Rule::Vertex, Rule::Balanced}) {
        JsonValue tc = solve_open(tri, 6, 8, rule, 0);
        CHECK(tc.at("verdict").as_string() == "SATURATED");
        CHECK(verify_open(tri, tc, 0) == "SATURATED");
        JsonValue broken = tc;
        bool popped = false;
        for (auto& tile : broken.obj_val["charts"].arr_val[0].arr_val) {
            for (auto& rec : tile.arr_val) {
                if (rec.arr_val[0].as_string() == "traces" && !rec.arr_val[1].arr_val.empty()) {
                    rec.arr_val[1].arr_val.pop_back();
                    popped = true;
                    break;
                }
            }
            if (popped) break;
        }
        CHECK(popped);
        expect_throws([&]() { verify_open(tri, broken, 0); });
    }

    // Witness verification parity on triangular-hole & strip-contact
    for (const auto& [name, grid, depth] :
         std::vector<std::tuple<std::string, int64_t, int>>{
             {"triangular-hole.scene.json", 8, 15}, {"strip-contact.scene.json", 1, 0}}) {
        JsonValue sc = read_json_file((ev / name).string());
        for (Rule rule : {Rule::Vertex, Rule::Balanced}) {
            JsonValue wc = solve_open(sc, depth, grid, rule, 0);
            CHECK(wc.at("verdict").as_string() == "INSERTABLE");
            CHECK(verify_open(sc, wc, 0) == "INSERTABLE");
            JsonValue bad_wit = wc;
            bad_wit.obj_val["witness"].arr_val.back() = JsonValue::make_string("absent");
            expect_throws([&]() { verify_open(sc, bad_wit, 0); });
        }
    }
    std::cout << "[PASS] test_open_solve_verify_and_tamper\n";
}

void test_handoff_gate_and_fp64_conversion() {
    JsonValue centered_sq = parse_json(R"([["-1/2","-1/2"],["1/2","-1/2"],["1/2","1/2"],["-1/2","1/2"]])");
    std::vector<Fp64Pose> valid = {{1.25, 1.25, 0.37}, {3.5, 1.25, 1.11}, {1.25, 3.5, 2.45}};
    JsonValue sc_ok = convert_fp64_poses_to_rational_scene(centered_sq, valid, mpq_class(6));
    validate_scene_zero_overlap_linear(sc_ok);

    std::vector<Fp64Pose> tangent = {{0.5, 0.5, 0.0}, {1.5, 0.5, 0.0}};
    JsonValue sc_tan = convert_fp64_poses_to_rational_scene(centered_sq, tangent, mpq_class(6));
    validate_scene_zero_overlap_linear(sc_tan);

    std::vector<Fp64Pose> overlap = {{0.5, 0.5, 0.0}, {1.5 - 1e-10, 0.5, 0.0}};
    JsonValue sc_bad = convert_fp64_poses_to_rational_scene(centered_sq, overlap, mpq_class(6));
    expect_throws([&]() { validate_scene_zero_overlap_linear(sc_bad); });
    std::cout << "[PASS] test_handoff_gate_and_fp64_conversion\n";
}

void test_haar_physical_angle_uniformity() {
    JsonValue sc = parse_json(R"({
        "spatial_period": 10,
        "candidate_polygon": [[0,0],[1,0],[1,1],[0,1]],
        "owners": []
    })");
    MeasurePreservingStepper st(sc, 2026, 4, 2, Rule::Vertex, 0);
    CHECK(std::abs(st.mu_U() - 1.0) < 1e-12);

    const int N = 10000;
    int c_low = 0, c_high = 0;
    for (int i = 0; i < N; ++i) {
        auto samp = st.sample_haar_uniform_pose();
        CHECK(samp.theta_rad >= 0.0 && samp.theta_rad < 2.0 * std::numbers::pi);
        double at = std::abs(samp.t.get_d());
        if (at <= 0.25) ++c_low;
        else if (at >= 0.75) ++c_high;
    }
    double p_low = std::atan(0.25) / (std::numbers::pi / 4.0);
    double p_high = (std::numbers::pi / 4.0 - std::atan(0.75)) / (std::numbers::pi / 4.0);
    double h_low = static_cast<double>(c_low) / N;
    double h_high = static_cast<double>(c_high) / N;
    double se_low = std::sqrt(p_low * (1.0 - p_low) / N);
    double se_high = std::sqrt(p_high * (1.0 - p_high) / N);
    CHECK(std::abs(h_low - p_low) / se_low < 4.0);
    CHECK(std::abs(h_high - p_high) / se_high < 4.0);
    // Reject wrong uniform-in-t hypothesis (~0.25 in both) at >12 sigma!
    double z_bias = (h_low - h_high) / std::sqrt(0.25 * 0.75 * 2.0 / N);
    CHECK(z_bias > 12.0);
    std::cout << "[PASS] test_haar_physical_angle_uniformity (hat_low=" << h_low
              << " exact=" << p_low << ", hat_high=" << h_high << " exact=" << p_high
              << ", z_bias=" << z_bias << ")\n";
}

void test_theorem2_pgf_and_k_prev() {
    JsonValue sc = parse_json(R"({
        "spatial_period": 8,
        "candidate_polygon": [["-1/2","-1/2"],["1/2","-1/2"],["1/2","1/2"],["-1/2","1/2"]],
        "owners": [{"center":[0,0],"vertices":[[0,0],[8,0],[8,2],[0,2]]}]
    })");
    const double r_exact = 0.75 - 1.0 / (2.0 * std::numbers::pi);
    const double lam = 2.5;
    MeasurePreservingStepper st(sc, 911, 12, 2, Rule::Vertex, 0, lam);

    const int n_trials = 4000;
    std::vector<uint64_t> ks;
    std::vector<double> dts;
    ks.reserve(n_trials);
    dts.reserve(n_trials);
    std::vector<double> distinct_mu;

    for (int idx = 0; idx < n_trials; ++idx) {
        if (idx >= 200 && idx <= 2400 && (idx - 200) % 220 == 0) {
            st.refine_once(false);
        }
        double mu = st.mu_U();
        if (distinct_mu.empty() || std::abs(mu - distinct_mu.back()) > 1e-6) {
            distinct_mu.push_back(mu);
        }
        CHECK(mu >= r_exact - 1e-9);
        uint64_t k_acc = 0;
        double t_acc = 0.0;
        while (true) {
            double p_m = st.mu_U();
            uint64_t k_m = st.draw_geom_ge1(p_m);
            double dt_m = st.draw_gamma_wait(k_m);
            k_acc += k_m;
            t_acc += dt_m;
            auto cand = st.sample_haar_uniform_pose();
            if (st.test_single_candidate_free(cand)) break;
        }
        ks.push_back(k_acc);
        dts.push_back(t_acc);
    }

    CHECK(distinct_mu.size() >= 4);
    for (double s : {0.3, 0.6, 0.85}) {
        double lhs = 0.0;
        for (uint64_t k : ks) lhs += std::pow(s, static_cast<double>(k));
        lhs /= n_trials;
        double rhs = (r_exact * s) / (1.0 - (1.0 - r_exact) * s);
        CHECK(std::abs(lhs - rhs) < 0.025);
    }
    double mean_dt = 0.0;
    for (double dt : dts) mean_dt += dt;
    mean_dt /= n_trials;
    double exp_mean = 1.0 / (lam * r_exact);
    CHECK(std::abs(mean_dt - exp_mean) < 0.06 * exp_mean);

    // k_prev handoff shift on 5/2 x 5/2 empty torus finishing to STRICT_SATURATED
    JsonValue small_torus = parse_json(R"({
        "spatial_period": "5/2",
        "candidate_polygon": [[0,0],[1,0],[1,1],[0,1]],
        "owners": []
    })");
    RsaFinishConfig cfg;
    cfg.seed = 5; cfg.depth = 20; cfg.grid = 2; cfg.arrival_rate = 2.0;
    cfg.k_prev = 17; cfg.t_prev = 8.5; cfg.refine_trigger = 16;
    JsonValue fin = rsa_uniform_finish(small_torus, cfg);
    CHECK(fin.at("status").as_string() == "STRICT_SATURATED");
    CHECK(fin.at("verified_verdict").as_string() == "STRICT_SATURATED");
    CHECK(verify_open(fin.at("scene"), fin.at("certificate"), 0) == "SATURATED");
    CHECK(fin.at("acceptance_events").as_array()[0].at("wait_proposals").as_int64() >= 18);
    CHECK(fin.at("stats").at("total_time").as_double() > 8.5);
    std::cout << "[PASS] test_theorem2_pgf_and_k_prev (U_m levels=" << distinct_mu.size()
              << ", mean_dt=" << mean_dt << " exact=" << exp_mean << ")\n";
}

void test_dual_terminal_and_isolation(const std::filesystem::path& ev) {
    JsonValue n38 = read_json_file((ev / "saturated.scene.json").string());
    JsonValue t_n38 = certify_terminal(n38, 42, 0, Rule::Vertex, 0);
    CHECK(t_n38.at("terminal_status").as_string() == "STRICT_SATURATED");
    CHECK(t_n38.at("F_empty").bool_val);
    CHECK(t_n38.at("mu_F_zero").bool_val);
    CHECK(verify_terminal(n38, t_n38, 0) == "STRICT_SATURATED");

    JsonValue tri = read_json_file((ev / "triangular-hole.scene.json").string());
    JsonValue t_tri = certify_terminal(tri, 42, 4, Rule::Vertex, 0);
    CHECK(t_tri.at("terminal_status").as_string() == "RSA_TERMINAL");
    CHECK(!t_tri.at("F_empty").bool_val);
    CHECK(t_tri.at("mu_F_zero").bool_val);
    CHECK(verify_terminal(tri, t_tri, 0) == "RSA_TERMINAL");

    // Tamper checks on RSA_TERMINAL
    JsonValue bad_f = t_tri;
    bad_f.obj_val["F_empty"] = JsonValue::make_bool(true);
    expect_throws([&]() { verify_terminal(tri, bad_f, 0); });

    JsonValue bad_pos = t_tri;
    bad_pos.obj_val["terminal_status"] = JsonValue::make_string("POSITIVE_MEASURE_FEASIBLE");
    bad_pos.obj_val["mu_F_zero"] = JsonValue::make_bool(false);
    auto tw = t_tri.at("tangent_witness").as_array();
    // Construct bogus interior witness using tangent_witness=[tile,b,path,"center"] -> won't be free!
    bad_pos.obj_val["interior_witness"] = JsonValue::make_array({
        JsonValue::make_int(0), JsonValue::make_int(0), JsonValue::make_int(1), JsonValue::make_int(0)
    });
    expect_throws([&]() { verify_terminal(tri, bad_pos, 0); });

    // Strip-contact in pure C++!
    JsonValue strip = read_json_file((ev / "strip-contact.scene.json").string());
    JsonValue t_strip = certify_terminal(strip, 42, 4, Rule::Vertex, 0, 6);
    CHECK(t_strip.at("terminal_status").as_string() == "RSA_TERMINAL");
    CHECK(verify_terminal(strip, t_strip, 0) == "RSA_TERMINAL");

    // Shrunk hole -> POSITIVE_MEASURE_FEASIBLE
    JsonValue shrunk = tri;
    shrunk.obj_val["candidate_polygon"] = parse_json(R"([[0,0],["9/5",0],[0,"9/10"]])");
    JsonValue t_pos = certify_terminal(shrunk, 42, 4, Rule::Vertex, 0);
    CHECK(t_pos.at("terminal_status").as_string() == "POSITIVE_MEASURE_FEASIBLE");
    CHECK(!t_pos.at("F_empty").bool_val && !t_pos.at("mu_F_zero").bool_val);
    CHECK(verify_terminal(shrunk, t_pos, 0) == "POSITIVE_MEASURE_FEASIBLE");

    // Strict isolation: rsa_uniform_finish vs deterministic_finish
    RsaFinishConfig rcfg;
    rcfg.seed = 1; rcfg.depth = 14; rcfg.grid = 4; rcfg.refine_trigger = 16; rcfg.max_stalled_at_limit = 128;
    JsonValue res_rsa = rsa_uniform_finish(tri, rcfg);
    CHECK(res_rsa.at("distribution_preserving").bool_val);
    CHECK(res_rsa.at("status").as_string() == "RSA_TERMINAL");
    CHECK(res_rsa.at("stats").at("inserted_count").as_int64() == 0);

    DetFinishConfig dcfg;
    dcfg.depth = 15; dcfg.grid = 8;
    JsonValue res_det = deterministic_finish(tri, dcfg);
    CHECK(!res_det.at("distribution_preserving").bool_val);
    CHECK(res_det.at("status").as_string() == "STRICT_SATURATED");
    CHECK(res_det.at("stats").at("inserted_count").as_int64() == 1);
    CHECK(verify_open(res_det.at("scene"), res_det.at("certificate"), 0) == "SATURATED");

    std::cout << "[PASS] test_dual_terminal_and_isolation\n";
}

}  // namespace

int main() {
    try {
        auto ev = find_fixtures_dir();
        auto run_timed = [](const char* name, auto&& fn) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  -> " << name << " time=" << dt << "s\n";
        };
        run_timed("json_sha256", [&]() { test_json_sha256_and_huge_int(); });
        run_timed("open_solve_verify", [&]() { test_open_solve_verify_and_tamper(ev); });
        run_timed("handoff_gate", [&]() { test_handoff_gate_and_fp64_conversion(); });
        run_timed("haar_uniformity", [&]() { test_haar_physical_angle_uniformity(); });
        run_timed("theorem2_pgf", [&]() { test_theorem2_pgf_and_k_prev(); });
        run_timed("dual_terminal", [&]() { test_dual_terminal_and_isolation(ev); });
        std::cout << "ALL C++ TESTS PASSED (6/6 groups).\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "TEST FAILURE: " << ex.what() << "\n";
        return 1;
    }
}
