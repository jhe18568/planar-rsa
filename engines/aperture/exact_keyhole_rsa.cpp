// Zero-Discretization C++20/OpenMP 3D Voxel-Elimination Continuous-Time 2D RSA Engine
// for the Keyhole Critical Law Universality Program:
//   1. `continuous_c_arc`: Exact circular-arc swept body Gamma_{rho,alpha} (+) B(0, r)
//      (zero polygonal discretization; exact O(1) trig-free arc-arc Euclidean distance,
//      exact coaxial-lens analytical keyhole pruner, multi-owner Farkas ball cover).
//   2. `square_c_frame`: Exact 5-rectangle flat-throat square C-frame C_w (H=3, t=1,
//      0 < w <= 4; exact 4-axis OBB SAT penetration depth, exact w <= 1 Trapezoid Slice
//      Lemma throat pruner, multi-owner affine OBB cover & 4-corner convexity cover).
//
// Both geometries are normalized strictly to unit area |S| = 1.
// Hard invariants:
//   - Hard OpenMP worker cap <= 6.
//   - Independent per-task SplitMix64 + xoshiro256** PRNG streams (CRN-exact across q / w).
//   - 100% conservative 3D voxel elimination (never eliminates a valid non-overlapping pose).
//   - Exact continuous-time Poisson clock (unit intensity dx dy dtheta/(2pi) dtau).
//   - Exhaustive post-run exact periodic pairwise overlap audit (overlap_pairs == 0).
//   - Strict endpoint labeling: "voxel_eliminated_fp64" iff voxel_finish && surviving_voxels == 0.

#include "detail/limits.hpp"
#include "detail/json.hpp"
#include "detail/sampling.hpp"
#include "detail/shape_input.hpp"
#include "detail/simulation.hpp"
#include "detail/inspection.hpp"
#include "detail/pocket_measure.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

namespace keyhole_rsa {

static int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        shape_meta.push_back(shape_meta_json(sh));
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 128.0;
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        }
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* dlj = tj.find("dump_late_taus")) t.dump_late_taus = dlj->as_bool();
        if (const auto* lfj = tj.find("late_tau_frac")) t.late_tau_frac = lfj->as_double();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        tasks.push_back(std::move(t));
    }

    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(static_cast<size_t>(n_tasks));

    const auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        const auto& sh = smap.at(tasks[i].shape_id);
        results[i] = run_single_task(sh, tasks[i]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    uint64_t tot_pre_props = 0, tot_vox_props = 0, tot_crit_pruned = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0, n_overlap_fail = 0;

    std::vector<JsonValue> out_results;
    out_results.reserve(static_cast<size_t>(n_tasks));
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_crit_pruned += r.zero_measure_critical_pruned_leaves;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete") ++n_vox_inc;
        else if (r.endpoint_status == "rejection_stall") ++n_stall;
        if (r.overlap_pairs > 0 || r.endpoint_status == "overlap_audit_failed") ++n_overlap_fail;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
        obj["prefill_cached_rejections"] = JsonValue::make_int(static_cast<long long>(r.prefill_cached_rejections));
        obj["prefill_wall_s"] = JsonValue::make_double(r.prefill_wall_s);
        obj["voxel_inserted"] = JsonValue::make_int(r.voxel_inserted);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["voxel_proposals"] = JsonValue::make_int(static_cast<long long>(r.voxel_proposals));
        obj["voxel_wall_s"] = JsonValue::make_double(r.voxel_wall_s);
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["cover_checks"] = JsonValue::make_int(static_cast<long long>(r.cover_checks));
        obj["covered_voxels"] = JsonValue::make_int(static_cast<long long>(r.covered_voxels));
        obj["zero_measure_critical_pruned_leaves"] = JsonValue::make_int(static_cast<long long>(r.zero_measure_critical_pruned_leaves));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["tau_90"] = JsonValue::make_double(r.tau_90);
        obj["tau_95"] = JsonValue::make_double(r.tau_95);
        obj["tau_98"] = JsonValue::make_double(r.tau_98);
        obj["tau_99"] = JsonValue::make_double(r.tau_99);
        obj["tau_995"] = JsonValue::make_double(r.tau_995);
        obj["tau_last"] = JsonValue::make_double(r.tau_last);

        std::vector<JsonValue> tc;
        tc.reserve(r.tau_curve.size());
        for (const auto& [tm, cov] : r.tau_curve) {
            tc.push_back(JsonValue::make_array({JsonValue::make_double(tm), JsonValue::make_double(cov)}));
        }
        obj["tau_curve"] = JsonValue::make_array(std::move(tc));

        if (!r.late_insert_taus.empty()) {
            obj["late_tau_start_idx"] = JsonValue::make_int(r.late_tau_start_idx);
            std::vector<JsonValue> lt;
            lt.reserve(r.late_insert_taus.size());
            for (double tv : r.late_insert_taus) lt.push_back(JsonValue::make_double(tv));
            obj["late_insert_taus"] = JsonValue::make_array(std::move(lt));
        }
        if (!r.poses.empty()) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses) {
                ps.push_back(JsonValue::make_array({
                    JsonValue::make_double(p[0]),
                    JsonValue::make_double(p[1]),
                    JsonValue::make_double(p[2]),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        out_results.push_back(JsonValue::make_object(std::move(obj)));
    }

    std::map<std::string, JsonValue> summary;
    summary["workers"] = JsonValue::make_int(workers);
    summary["n_tasks"] = JsonValue::make_int(n_tasks);
    summary["batch_wall_s"] = JsonValue::make_double(batch_wall);
    summary["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    summary["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    summary["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    summary["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    summary["n_rejection_stall"] = JsonValue::make_int(n_stall);
    summary["n_overlap_fail"] = JsonValue::make_int(n_overlap_fail);
    summary["total_zero_measure_critical_pruned_leaves"] = JsonValue::make_int(static_cast<long long>(tot_crit_pruned));

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("exact_keyhole_rsa_cpp20");
    root["summary"] = JsonValue::make_object(std::move(summary));
    root["shapes"] = JsonValue::make_array(std::move(shape_meta));
    root["results"] = JsonValue::make_array(std::move(out_results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

} // namespace keyhole_rsa

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage:\n"
                      << "  exact_keyhole_rsa inspect-shapes <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa test-pairs <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa test-voxels <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa measure-pocket <cfg.json> <out.json>\n"
                      << "  exact_keyhole_rsa run-batch <cfg.json> <out.json> [--workers N]\n";
            return 2;
        }
        const std::string cmd = argv[1];
        const std::string cfg = argv[2];
        const std::string out = argv[3];
        if (cmd == "inspect-shapes") return keyhole_rsa::cmd_inspect_shapes(cfg, out);
        if (cmd == "test-pairs") return keyhole_rsa::cmd_test_pairs(cfg, out);
        if (cmd == "test-voxels") return keyhole_rsa::cmd_test_voxels(cfg, out);
        if (cmd == "measure-pocket") return keyhole_rsa::cmd_measure_pocket(cfg, out);
        if (cmd == "run-batch") {
            int workers = keyhole_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i + 1 < argc; ++i) {
                if (std::string(argv[i]) == "--workers") {
                    workers = std::stoi(argv[i + 1]);
                }
            }
            return keyhole_rsa::cmd_run_batch(cfg, out, workers);
        }
        std::cerr << "Unknown command: " << cmd << "\n";
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
