#include "disk_rf_solver.hpp"
#include "../particles/detail/json.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <string>
#include <vector>

using namespace disk_rf;

namespace {

int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers,
                  bool force_clock, bool force_audit_sat) {
    int workers = std::max(1, std::min(6, req_workers));
    omp_set_num_threads(workers);

    sphero_rsa::JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    // This executable has a fixed unit-area disk. Reject other geometries
    // explicitly instead of running a disk in their place.
    if (const auto* shapes = cfg.find("shapes")) {
        const auto& list = shapes->as_array();
        if (list.size() != 1 || list.front().at("id").as_string() != "disk")
            throw std::invalid_argument("expected one shape named disk");
        const auto& shape = list.front();
        const auto& kind = shape.at("kind").as_string();
        if (kind == "disk_hull") {
            const auto& disks = shape.at("disks").as_array();
            if (disks.size() != 1 || disks[0].as_array().size() != 3 ||
                disks[0].as_array()[0].as_double() != 0 || disks[0].as_array()[1].as_double() != 0 ||
                !(disks[0].as_array()[2].as_double() > 0))
                throw std::invalid_argument("expected one centered disk");
        } else if (kind != "disk") {
            throw std::invalid_argument("use general_rf for other shapes");
        }
    }
    const auto& tasks_arr = cfg.at("tasks").as_array();
    if (tasks_arr.empty()) throw std::invalid_argument("provide at least one task");
    const int n_tasks = static_cast<int>(tasks_arr.size());

    std::vector<SolverConfig> configs(static_cast<size_t>(n_tasks));
    std::vector<std::string> labels(static_cast<size_t>(n_tasks));
    for (int i = 0; i < n_tasks; ++i) {
        const auto& tj = tasks_arr[static_cast<size_t>(i)];
        labels[i] = tj.find("label") ? tj.at("label").as_string() : std::to_string(i);
        configs[i].L = tj.at("L").as_double();
        if (!(configs[i].L > 0 && configs[i].L * configs[i].L <= std::numeric_limits<int>::max()))
            throw std::invalid_argument("box area is outside the solver's index range");
        if (tj.find("shape_id") && tj.at("shape_id").as_string() != "disk")
            throw std::invalid_argument("expected shape_id=disk");
        if (tj.at("seed").as_int64() < 0) throw std::invalid_argument("negative seed");
        configs[i].seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        configs[i].verify_overlap = tj.find("verify_overlap") ? tj.at("verify_overlap").as_bool() : true;
        configs[i].verify_saturation = force_audit_sat || (tj.find("verify_saturation") && tj.at("verify_saturation").as_bool());
        configs[i].dump_poses = tj.find("dump_poses") && tj.at("dump_poses").as_bool();
        configs[i].dump_events = tj.find("dump_events") && tj.at("dump_events").as_bool();
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) configs[i].tau_milestones.push_back(mv.as_double());
        }
        configs[i].track_clock = force_clock || !configs[i].tau_milestones.empty() ||
                                 (tj.find("track_clock") && tj.at("track_clock").as_bool()) ||
                                 configs[i].dump_events;
    }

    std::vector<SolverResult> results(static_cast<size_t>(n_tasks));
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(workers)
    {
        DiskRfSolver solver;
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n_tasks; ++i) {
            results[i] = solver.solve(configs[i]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    using sphero_rsa::JsonValue;
    std::vector<JsonValue> runs_json;
    runs_json.reserve(static_cast<size_t>(n_tasks));
    long long tot_acc = 0;
    double sum_cov_complete = 0.0;
    int n_sat = 0, total_ov = 0, n_sat_audit_fail = 0;
    uint64_t tot_mpfr = 0, tot_draws = 0, tot_bthins = 0, tot_thins = 0;

    for (int i = 0; i < n_tasks; ++i) {
        const auto& r = results[i];
        tot_acc += r.final_accepted;
        const bool sat_ok = (r.endpoint_status == "exact_arc_saturated") &&
                            (r.overlap_pairs <= 0) &&
                            (r.undecided_pairs == 0) &&
                            (!r.saturation_audited || (r.saturation_certified && r.uncovered_vertices == 0));
        if (sat_ok) {
            ++n_sat;
            sum_cov_complete += r.final_coverage;
        }
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;
        if (r.saturation_audited && (!r.saturation_certified || r.uncovered_vertices > 0)) ++n_sat_audit_fail;
        tot_mpfr += r.mpfr_escalations;
        tot_draws += r.tree_draws;
        tot_bthins += r.bucket_thins;
        tot_thins += r.area_thins;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(labels[i]);
        obj["shape_id"] = JsonValue::make_string("disk");
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["init_wall_s"] = JsonValue::make_double(r.init_wall_s);
        obj["solve_wall_s"] = JsonValue::make_double(r.solve_wall_s);
        obj["audit_wall_s"] = JsonValue::make_double(r.audit_wall_s);
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        obj["tree_draws"] = JsonValue::make_int(static_cast<long long>(r.tree_draws));
        obj["bucket_thins"] = JsonValue::make_int(static_cast<long long>(r.bucket_thins));
        obj["clean_full_accepts"] = JsonValue::make_int(static_cast<long long>(r.clean_full_accepts));
        obj["clean_partial_accepts"] = JsonValue::make_int(static_cast<long long>(r.clean_partial_accepts));
        obj["dirty_full_clips"] = JsonValue::make_int(static_cast<long long>(r.dirty_full_clips));
        obj["dirty_partial_clips"] = JsonValue::make_int(static_cast<long long>(r.dirty_partial_clips));
        obj["area_thins"] = JsonValue::make_int(static_cast<long long>(r.area_thins));
        obj["mpfr_escalations"] = JsonValue::make_int(static_cast<long long>(r.mpfr_escalations));
        obj["candidate_point_rejects"] = JsonValue::make_int(static_cast<long long>(r.candidate_point_rejects));
        obj["peak_clipped_nodes"] = JsonValue::make_int(static_cast<long long>(r.peak_clipped_nodes));
        obj["final_tau"] = JsonValue::make_double(r.final_tau);
        obj["total_wait_trials"] = JsonValue::make_double(r.total_wait_trials);
        obj["wait_u64_overflow"] = JsonValue::make_bool(r.wait_u64_overflow);
        obj["clock_fp64_overflow"] = JsonValue::make_bool(r.clock_fp64_overflow);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["undecided_pairs"] = JsonValue::make_int(r.undecided_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["min_pair_clearance"] = JsonValue::make_double(r.min_pair_clearance);
        if (r.saturation_audited) {
            obj["saturation_certified"] = JsonValue::make_bool(r.saturation_certified);
            obj["uncovered_vertices"] = JsonValue::make_int(r.uncovered_vertices);
            obj["min_hole_clearance"] = JsonValue::make_double(r.min_hole_clearance);
        }
        if (!r.tau_curve.empty()) {
            std::vector<JsonValue> tc;
            for (const auto& kv : r.tau_curve) {
                tc.push_back(JsonValue::make_array({
                    JsonValue::make_double(kv.first),
                    JsonValue::make_double(kv.second),
                }));
            }
            obj["tau_curve"] = JsonValue::make_array(std::move(tc));
        }
        if (configs[i].dump_events) {
            std::vector<JsonValue> events;
            events.reserve(r.events.size());
            for (const auto& e : r.events) {
                events.push_back(JsonValue::make_array({
                    JsonValue::make_double(e.x), JsonValue::make_double(e.y),
                    JsonValue::make_double(0.0), JsonValue::make_double(e.wait_trials),
                    JsonValue::make_double(e.delta_tau), JsonValue::make_double(e.tau)}));
            }
            obj["events"] = JsonValue::make_array(std::move(events));
        }
        if (configs[i].dump_poses) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses) {
                ps.push_back(JsonValue::make_array({
                    JsonValue::make_double(p.x),
                    JsonValue::make_double(p.y),
                    JsonValue::make_double(0.0),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }

    const bool all_complete = (n_sat == n_tasks && total_ov == 0 && n_sat_audit_fail == 0);
    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("disk_rf_lazy_exact_arc");
    root["complete"] = JsonValue::make_bool(all_complete);
    root["mean_coverage"] = (all_complete && n_tasks > 0)
        ? JsonValue::make_double(sum_cov_complete / static_cast<double>(n_tasks))
        : JsonValue{};
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_accepted"] = JsonValue::make_int(tot_acc);
    root["n_complete"] = JsonValue::make_int(n_sat);
    root["n_exact_arc_saturated"] = JsonValue::make_int(n_sat);
    root["n_incomplete"] = JsonValue::make_int(n_tasks - n_sat);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["total_sat_audit_failures"] = JsonValue::make_int(n_sat_audit_fail);
    root["total_mpfr_escalations"] = JsonValue::make_int(static_cast<long long>(tot_mpfr));
    root["total_tree_draws"] = JsonValue::make_int(static_cast<long long>(tot_draws));
    root["total_bucket_thins"] = JsonValue::make_int(static_cast<long long>(tot_bthins));
    root["total_area_thins"] = JsonValue::make_int(static_cast<long long>(tot_thins));
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    sphero_rsa::write_json_file(out_path, JsonValue::make_object(std::move(root)));

    std::cout << "tasks=" << n_tasks
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " ms_per_box=" << (1000.0 * batch_wall / std::max(1, n_tasks))
              << " sat=" << n_sat << "/" << n_tasks
              << " ov=" << total_ov
              << " mpfr=" << tot_mpfr
              << " acc=" << (static_cast<double>(tot_acc) / batch_wall) << "/s\n";
    if (total_ov > 0 || n_sat_audit_fail > 0) return 1;
    return (n_sat == n_tasks) ? 0 : 2;
}

int cmd_bench(int argc, char** argv) {
    double L = 256.00110827580755;
    int n = 4;
    uint64_t seed_base = 1200;
    bool track_clock = false;
    bool verify_overlap = true;
    bool verify_sat = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--L") {
            if (i + 1 >= argc) { std::cerr << "ERROR: --L requires a value\n"; return 2; }
            L = std::stod(argv[++i]);
        } else if (a == "--n") {
            if (i + 1 >= argc) { std::cerr << "ERROR: --n requires a value\n"; return 2; }
            n = std::stoi(argv[++i]);
            if (n < 1) { std::cerr << "ERROR: --n must be >= 1\n"; return 2; }
        } else if (a == "--seed") {
            if (i + 1 >= argc) { std::cerr << "ERROR: --seed requires a value\n"; return 2; }
            seed_base = std::stoull(argv[++i]);
        } else if (a == "--clock") {
            track_clock = true;
        } else if (a == "--no-clock") {
            track_clock = false;
        } else if (a == "--no-verify") {
            verify_overlap = false;
        } else if (a == "--audit-sat") {
            verify_sat = true;
        } else {
            std::cerr << "ERROR: Unsupported option: " << a << "\n";
            return 2;
        }
    }

    DiskRfSolver solver;
    double sum_init = 0, sum_solve = 0, sum_audit = 0, sum_tot = 0;
    long long sum_acc = 0;
    uint64_t sum_draws = 0, sum_bthins = 0, sum_cleanF = 0, sum_cleanP = 0, sum_dirtyF = 0, sum_dirtyP = 0, sum_thins = 0, sum_mpfr = 0;
    bool all_ok = true;

    for (int k = 0; k < n; ++k) {
        SolverConfig cfg;
        cfg.L = L;
        cfg.seed = seed_base + static_cast<uint64_t>(k);
        cfg.track_clock = track_clock;
        cfg.verify_overlap = verify_overlap;
        cfg.verify_saturation = verify_sat;
        SolverResult r = solver.solve(cfg);
        sum_init += r.init_wall_s;
        sum_solve += r.solve_wall_s;
        sum_audit += r.audit_wall_s;
        sum_tot += r.total_wall_s;
        sum_acc += r.final_accepted;
        sum_draws += r.tree_draws;
        sum_bthins += r.bucket_thins;
        sum_cleanF += r.clean_full_accepts;
        sum_cleanP += r.clean_partial_accepts;
        sum_dirtyF += r.dirty_full_clips;
        sum_dirtyP += r.dirty_partial_clips;
        sum_thins += r.area_thins;
        sum_mpfr += r.mpfr_escalations;
        if (r.endpoint_status != "exact_arc_saturated" || r.overlap_pairs > 0 ||
            (verify_sat && (!r.saturation_certified || r.uncovered_vertices > 0))) all_ok = false;

        std::cout << std::fixed << std::setprecision(3)
                  << "seed=" << r.seed
                  << " status=" << r.endpoint_status
                  << " N=" << r.final_accepted
                  << " cov=" << std::setprecision(6) << r.final_coverage
                  << std::setprecision(3)
                  << " init=" << r.init_wall_s * 1e3 << "ms"
                  << " solve=" << r.solve_wall_s * 1e3 << "ms"
                  << " audit=" << r.audit_wall_s * 1e3 << "ms"
                  << " tot=" << r.total_wall_s * 1e3 << "ms"
                  << " draws=" << r.tree_draws
                  << " thins=" << r.area_thins
                  << " mpfr=" << r.mpfr_escalations
                  << " ov=" << r.overlap_pairs
                  << " min_cl=" << std::scientific << std::setprecision(2) << r.min_pair_clearance;
        if (verify_sat) {
            std::cout << " sat=" << (r.saturation_certified ? 1 : 0)
                      << " uncov=" << r.uncovered_vertices
                      << " hole_cl=" << r.min_hole_clearance;
        }
        std::cout << "\n";
    }

    std::cout << std::fixed << std::setprecision(3)
              << "SUMMARY L=" << L << " n=" << n << " clock=" << (track_clock ? 1 : 0)
              << " mean_init=" << sum_init * 1e3 / n << "ms"
              << " mean_solve=" << sum_solve * 1e3 / n << "ms"
              << " mean_audit=" << sum_audit * 1e3 / n << "ms"
              << " mean_tot=" << sum_tot * 1e3 / n << "ms"
              << " mean_N=" << static_cast<double>(sum_acc) / n
              << " draws/N=" << static_cast<double>(sum_draws) / std::max(1LL, sum_acc)
              << " bthins/N=" << static_cast<double>(sum_bthins) / std::max(1LL, sum_acc)
              << " cleanF=" << 100.0 * static_cast<double>(sum_cleanF) / std::max(1LL, sum_acc) << "%"
              << " dirtyF/N=" << static_cast<double>(sum_dirtyF) / std::max(1LL, sum_acc)
              << " dirtyP/N=" << static_cast<double>(sum_dirtyP) / std::max(1LL, sum_acc)
              << " athins/N=" << static_cast<double>(sum_thins) / std::max(1LL, sum_acc)
              << " mpfr=" << sum_mpfr
              << "\n";
    return all_ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  disk_rf run-batch <cfg.json> <out.json> [--workers W] [--clock] [--audit-sat]\n"
                  << "  disk_rf bench [--L L] [--n N] [--seed S] [--clock|--no-clock] [--audit-sat]\n";
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "run-batch") {
        if (argc < 4) return 2;
        int workers = 1;
        bool force_clock = false;
        bool force_sat = false;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--workers") {
                if (i + 1 >= argc) { std::cerr << "ERROR: --workers requires a value\n"; return 2; }
                workers = std::stoi(argv[++i]);
                if (workers < 1) { std::cerr << "ERROR: --workers must be >= 1\n"; return 2; }
            } else if (a == "--clock") {
                force_clock = true;
            } else if (a == "--audit-sat") {
                force_sat = true;
            } else {
                std::cerr << "ERROR: Unsupported option: " << a << "\n";
                return 2;
            }
        }
        return cmd_run_batch(argv[2], argv[3], workers, force_clock, force_sat);
    }
    if (cmd == "bench") {
        return cmd_bench(argc, argv);
    }
    std::cerr << "Unknown subcommand: " << cmd << "\n";
    return 2;
} catch (const std::exception& exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
