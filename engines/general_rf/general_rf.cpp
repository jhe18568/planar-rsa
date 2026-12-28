// Unified Rejection-Free / Adaptive-Envelope RSA CLI
// Uses ONLY the repository's existing JSON & shape parsers:
//   - rsa_input::parse_particles_any_shape  (include/rsa_particles.hpp)
//   - nonconvex_rsa::parse_union_shape      (engines/atlas/detail/shape_input.hpp)
//   - rsa_input::run_rf_disk                (include/rsa_rf.hpp)
// Exit codes (matching rsa.py API_VERSION=1):
//   0 = all boxes strictly complete and verified (0 overlaps, 0 undecided, 0 remaining cells)
//   2 = one or more boxes incomplete / fallback (never reported as saturated!)
//   1 = overlap failure, undecided geometry, or runtime/parse error

#include "../../include/rsa_rf.hpp"
#include "../atlas/detail/shape_input.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

using AnyShape = std::variant<
    sphero_rsa::ShapeDef,
    rsa_input::PolarFourierRsaGeom,
    nonconvex_rsa::UnionShape
>;

// Load all shapes from a batch JSON reusing the existing particles and atlas parsers directly.
std::map<std::string, AnyShape> load_batch_shapes(
    const std::string& cfg_path,
    const sphero_rsa::JsonValue& cfg
) {
    std::map<std::string, AnyShape> smap;
    bool has_union = false;
    std::set<std::string> ids;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        const std::string kind = sj.find("kind")
            ? sj.at("kind").as_string()
            : (sj.find("primitives") ? "union" : "");
        const auto& name = sj.at("id").as_string();
        if (name.empty() || !ids.insert(name).second)
            throw std::invalid_argument("shape IDs must be nonempty and distinct");
        if (kind == "union") {
            has_union = true;
            continue;
        }
        const std::string id = sj.at("id").as_string();
        if (kind == "disk") {
            const double per = sj.find("theta_period") ? sj.at("theta_period").as_double() : sphero_rsa::TWO_PI;
            smap.emplace(id, sphero_rsa::build_disk_hull_shape(id, {{0.0, 0.0, 1.0}}, per));
        } else {
            auto parsed = rsa_input::parse_particles_any_shape(sj);
            if (auto* sd = std::get_if<sphero_rsa::ShapeDef>(&parsed)) {
                smap.emplace(id, std::move(*sd));
            } else {
                smap.emplace(id, std::move(std::get<rsa_input::PolarFourierRsaGeom>(parsed)));
            }
        }
    }
    if (has_union) {
        const nonconvex_rsa::JsonValue acfg = nonconvex_rsa::parse_json_file(cfg_path);
        for (const auto& sj : acfg.at("shapes").as_array()) {
            const std::string kind = sj.find("kind")
                ? sj.at("kind").as_string()
                : (sj.find("primitives") ? "union" : "");
            if (kind == "union") {
                nonconvex_rsa::UnionShape us = nonconvex_rsa::parse_union_shape(sj);
                const std::string id = us.id;
                smap.emplace(id, std::move(us));
            }
        }
    }
    return smap;
}

rf::SolverResult solve_any(const AnyShape& shape, const rf::SolverConfig& cfg) {
    if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&shape)) {
        if (sd->is_centered_disk) {
            return rsa_input::run_rf_disk(sd->id, sd->theta_period, cfg);
        }
        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> solver(rf::ShapeDefAdapter{*sd});
        return solver.solve(cfg);
    }
    if (const auto* pf = std::get_if<rsa_input::PolarFourierRsaGeom>(&shape)) {
        rf::AdaptiveEnvelopeSolver<rf::PolarFourierAdapter> solver(rf::PolarFourierAdapter{*pf});
        return solver.solve(cfg);
    }
    const auto& us = std::get<nonconvex_rsa::UnionShape>(shape);
    rf::AdaptiveEnvelopeSolver<rf::UnionShapeAdapter> solver(rf::UnionShapeAdapter{us});
    return solver.solve(cfg);
}

int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    const sphero_rsa::JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    const std::map<std::string, AnyShape> smap = load_batch_shapes(cfg_path, cfg);

    using sphero_rsa::JsonValue;
    std::vector<JsonValue> out_shapes;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        const std::string id = sj.at("id").as_string();
        const AnyShape& sh = smap.at(id);
        if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&sh)) {
            auto obj = rsa_input::particles_shape_meta_json(rsa_input::ParticlesAnyShape{*sd});
            obj.obj_val["is_centered_disk"] = JsonValue::make_bool(sd->is_centered_disk);
            out_shapes.push_back(std::move(obj));
        } else if (const auto* pf = std::get_if<rsa_input::PolarFourierRsaGeom>(&sh)) {
            auto obj = rsa_input::particles_shape_meta_json(rsa_input::ParticlesAnyShape{*pf});
            obj.obj_val["is_centered_disk"] = JsonValue::make_bool(pf->is_centered_disk());
            out_shapes.push_back(std::move(obj));
        } else {
            const auto& us = std::get<nonconvex_rsa::UnionShape>(sh);
            std::map<std::string, JsonValue> m;
            m["id"] = JsonValue::make_string(us.id);
            m["area"] = JsonValue::make_double(us.area);
            m["perimeter"] = JsonValue::make_double(us.perimeter);
            m["r_max"] = JsonValue::make_double(us.r_max);
            m["r_core_max"] = JsonValue::make_double(us.r_core_max);
            m["r_in"] = JsonValue::make_double(us.r_in);
            m["theta_period"] = JsonValue::make_double(us.theta_period);
            m["n_primitives"] = JsonValue::make_int(static_cast<long long>(us.prims.size()));
            m["is_centered_disk"] = JsonValue::make_bool(us.is_centered_disk);
            out_shapes.push_back(JsonValue::make_object(std::move(m)));
        }
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(out_shapes));
    sphero_rsa::write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers,
                  bool force_clock, int64_t cli_max_active_cells) {
    if (req_workers < 1) {
        throw std::invalid_argument("--workers must be >= 1");
    }
    const int workers = std::min(6, req_workers);
    omp_set_num_threads(workers);

    const sphero_rsa::JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    const std::map<std::string, AnyShape> smap = load_batch_shapes(cfg_path, cfg);

    const auto& tasks_arr = cfg.at("tasks").as_array();
    if (tasks_arr.empty()) throw std::invalid_argument("provide at least one task");
    const int n_tasks = static_cast<int>(tasks_arr.size());
    std::vector<rf::SolverConfig> configs(static_cast<size_t>(n_tasks));
    std::vector<std::string> shape_ids(static_cast<size_t>(n_tasks));
    std::vector<std::string> labels(static_cast<size_t>(n_tasks));

    for (int i = 0; i < n_tasks; ++i) {
        const auto& tj = tasks_arr[static_cast<size_t>(i)];
        shape_ids[static_cast<size_t>(i)] = tj.at("shape_id").as_string();
        if (smap.find(shape_ids[static_cast<size_t>(i)]) == smap.end()) {
            throw std::invalid_argument("unknown shape_id: " + shape_ids[static_cast<size_t>(i)]);
        }
        const AnyShape& sh = smap.at(shape_ids[static_cast<size_t>(i)]);
        const bool is_disk_shape = std::holds_alternative<sphero_rsa::ShapeDef>(sh) &&
                                   std::get<sphero_rsa::ShapeDef>(sh).is_centered_disk;

        if (const auto* vf = tj.find("voxel_finish"); vf && !vf->as_bool()) {
            throw std::invalid_argument("general_rf does not support voxel_finish=false");
        }
        if (const auto* vs = tj.find("voxel_strategy"); vs && vs->as_string() != "standard") {
            throw std::invalid_argument("general_rf does not support voxel_strategy='" + vs->as_string() + "'");
        }

        labels[static_cast<size_t>(i)] = tj.find("label") ? tj.at("label").as_string() : std::to_string(i);
        auto& c = configs[static_cast<size_t>(i)];
        c.L = tj.at("L").as_double();
        if (!(c.L > 0 && c.L * c.L <= std::numeric_limits<int>::max()))
            throw std::invalid_argument("box area is outside the solver's index range");
        if (tj.at("seed").as_int64() < 0)
            throw std::invalid_argument("expected a nonnegative seed");
        c.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        c.verify_overlap = tj.find("verify_overlap") ? tj.at("verify_overlap").as_bool() : true;
        c.verify_saturation = tj.find("verify_saturation") && tj.at("verify_saturation").as_bool();
        if (c.verify_saturation && !is_disk_shape)
            throw std::invalid_argument("verify_saturation requires a centered disk");
        c.dump_poses = tj.find("dump_poses") && tj.at("dump_poses").as_bool();
        c.dump_events = tj.find("dump_events") && tj.at("dump_events").as_bool();
        if (const auto* ml = tj.find("max_subdiv_levels")) {
            const int64_t v = ml->as_int64();
            if (v < 1 || v > rf::EnvelopePolicy::max_depth) throw std::invalid_argument("max_subdiv_levels must be in [1,126]");
            c.max_subdiv_levels = static_cast<int>(v);
        }
        if (const auto* mc = tj.find("max_active_cells")) {
            const int64_t v = mc->as_int64();
            if (v < 1) throw std::invalid_argument("max_active_cells must be >= 1");
            if (is_disk_shape) {
                throw std::invalid_argument("max_active_cells does not apply to centered disks (exact circular-arc path)");
            }
            c.max_active_cells = static_cast<size_t>(v);
        }
        if (cli_max_active_cells > 0) {
            if (is_disk_shape) {
                throw std::invalid_argument("--max-active-cells does not apply to centered disks (exact circular-arc path)");
            }
            c.max_active_cells = static_cast<size_t>(cli_max_active_cells);
        }
        if (const auto* sm = tj.find("split_misses_fine")) {
            const int64_t v = sm->as_int64();
            if (v < 1 || v > rf::EnvelopePolicy::max_misses) throw std::invalid_argument("split_misses_fine must be in [1,255]");
            c.split_misses_fine = static_cast<int>(v);
        }
        if (const auto* pt = tj.find("prune_trigger_cells")) {
            const int64_t v = pt->as_int64();
            if (v < 1) throw std::invalid_argument("prune_trigger_cells must be >= 1");
            c.prune_trigger_cells = static_cast<size_t>(v);
        }
        if (const auto* rtp = tj.find("rf_tau_prefill")) {
            if (is_disk_shape)
                throw std::invalid_argument("rf_tau_prefill does not apply to the disk solver");
            c.tau_prefill = rtp->as_double();
            if (!(c.tau_prefill >= 0 && c.tau_prefill * (c.L * c.L) < 0x1p63))
                throw std::invalid_argument("invalid uniform proposal count");
        }
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) {
                const double t = mv.as_double();
                if (!std::isfinite(t) || t < 0)
                    throw std::invalid_argument("expected nonnegative finite milestones");
                c.tau_milestones.push_back(t);
            }
        }
        c.track_clock = force_clock || !c.tau_milestones.empty() ||
                        (tj.find("track_clock") && tj.at("track_clock").as_bool()) ||
                        c.dump_events;
    }

    std::vector<rf::SolverResult> results(static_cast<size_t>(n_tasks));
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        results[static_cast<size_t>(i)] = solve_any(
            smap.at(shape_ids[static_cast<size_t>(i)]),
            configs[static_cast<size_t>(i)]);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    using sphero_rsa::JsonValue;
    std::vector<JsonValue> runs_json;
    runs_json.reserve(static_cast<size_t>(n_tasks));
    long long tot_acc = 0;
    double sum_cov_complete = 0.0;
    int n_complete = 0, n_fb = 0, total_ov = 0, total_und = 0;

    for (int i = 0; i < n_tasks; ++i) {
        const auto& r = results[static_cast<size_t>(i)];
        const bool ok = r.is_complete();
        tot_acc += r.final_accepted;
        if (ok) {
            ++n_complete;
            sum_cov_complete += r.final_coverage;
        }
        if (r.needs_fallback) ++n_fb;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;
        if (r.undecided_pairs > 0) total_und += r.undecided_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(labels[static_cast<size_t>(i)]);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["engine_path"] = JsonValue::make_string(r.engine_path);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["theta_period"] = JsonValue::make_double(r.theta_period);
        obj["complete"] = JsonValue::make_bool(ok);
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["needs_fallback"] = JsonValue::make_bool(r.needs_fallback);
        obj["fallback_reason"] = JsonValue::make_string(r.fallback_reason);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.remaining_live_cells));
        obj["remaining_live_cells"] = JsonValue::make_int(static_cast<long long>(r.remaining_live_cells));
        obj["init_wall_s"] = JsonValue::make_double(r.init_wall_s);
        obj["solve_wall_s"] = JsonValue::make_double(r.solve_wall_s);
        obj["audit_wall_s"] = JsonValue::make_double(r.audit_wall_s);
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        obj["envelope_draws"] = JsonValue::make_int(static_cast<long long>(r.envelope_draws));
        obj["clean_accepts"] = JsonValue::make_int(static_cast<long long>(r.clean_accepts));
        obj["dirty_accepts"] = JsonValue::make_int(static_cast<long long>(r.dirty_accepts));
        obj["lazy_cell_kills"] = JsonValue::make_int(static_cast<long long>(r.lazy_cell_kills));
        obj["column_inscribed_kills"] = JsonValue::make_int(static_cast<long long>(r.column_inscribed_kills));
        obj["corner_cell_kills"] = JsonValue::make_int(static_cast<long long>(r.corner_cell_kills));
        obj["multi_owner_kills"] = JsonValue::make_int(static_cast<long long>(r.multi_owner_kills));
        obj["local_prove_kills"] = JsonValue::make_int(static_cast<long long>(r.local_prove_kills));
        obj["prune_passes"] = JsonValue::make_int(static_cast<long long>(r.prune_passes));
        obj["point_rejects"] = JsonValue::make_int(static_cast<long long>(r.point_rejects));
        obj["cell_splits"] = JsonValue::make_int(static_cast<long long>(r.cell_splits));
        obj["child_pruned"] = JsonValue::make_int(static_cast<long long>(r.child_pruned));
        obj["peak_live_cells"] = JsonValue::make_int(static_cast<long long>(r.peak_live_cells));
        obj["final_tau"] = JsonValue::make_double(r.final_tau);
        obj["total_wait_trials"] = JsonValue::make_double(r.total_wait_trials);
        obj["wait_u64_overflow"] = JsonValue::make_bool(r.wait_u64_overflow);
        obj["clock_fp64_overflow"] = JsonValue::make_bool(r.clock_fp64_overflow);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["undecided_pairs"] = JsonValue::make_int(r.undecided_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        if (r.saturation_audited) {
            obj["saturation_certified"] = JsonValue::make_bool(r.saturation_certified);
            obj["uncovered_vertices"] = JsonValue::make_int(r.uncovered_vertices);
        }
        if (configs[i].dump_events) {
            std::vector<JsonValue> events;
            events.reserve(r.events.size());
            for (const auto& e : r.events) {
                events.push_back(JsonValue::make_array({
                    JsonValue::make_double(e.x), JsonValue::make_double(e.y),
                    JsonValue::make_double(e.theta), JsonValue::make_double(e.wait_trials),
                    JsonValue::make_double(e.delta_tau), JsonValue::make_double(e.tau)}));
            }
            obj["events"] = JsonValue::make_array(std::move(events));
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
        if (configs[i].dump_poses) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses) {
                ps.push_back(JsonValue::make_array({
                    JsonValue::make_double(p.x),
                    JsonValue::make_double(p.y),
                    JsonValue::make_double(p.theta),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }

    const bool all_complete = (n_complete == n_tasks && total_ov == 0 && total_und == 0);
    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("general_rf_3layer");
    root["complete"] = JsonValue::make_bool(all_complete);
    root["mean_coverage"] = (all_complete && n_tasks > 0)
        ? JsonValue::make_double(sum_cov_complete / static_cast<double>(n_tasks))
        : JsonValue{}; // JSON null if ANY box is incomplete!
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_accepted"] = JsonValue::make_int(tot_acc);
    root["n_saturated"] = JsonValue::make_int(n_complete);
    root["n_complete"] = JsonValue::make_int(n_complete);
    root["n_incomplete"] = JsonValue::make_int(n_tasks - n_complete);
    root["n_fallback"] = JsonValue::make_int(n_fb);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["total_undecided_pairs"] = JsonValue::make_int(total_und);
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    sphero_rsa::write_json_file(out_path, JsonValue::make_object(std::move(root)));

    std::cout << "tasks=" << n_tasks
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " ms_per_box=" << (1000.0 * batch_wall / std::max(1, n_tasks))
              << " complete=" << n_complete << "/" << n_tasks
              << " fb=" << n_fb
              << " ov=" << total_ov
              << " und=" << total_und << "\n";

    if (total_ov > 0 || total_und > 0) return 1;
    return all_complete ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage:\n"
                      << "  general_rf inspect-shapes <cfg.json> <out.json>\n"
                      << "  general_rf run-batch <cfg.json> <out.json> [--workers W] [--clock] [--max-active-cells N]\n";
            return 2;
        }
        const std::string cmd = argv[1];
        if (cmd == "inspect-shapes") {
            if (argc != 4) {
                std::cerr << "ERROR: inspect-shapes takes exactly <cfg.json> <out.json>\n";
                return 2;
            }
            return cmd_inspect_shapes(argv[2], argv[3]);
        }
        if (cmd != "run-batch") {
            std::cerr << "ERROR: Unknown command: " << cmd << "\n";
            return 2;
        }
        int workers = 1;
        bool force_clock = false;
        int64_t cli_max_active_cells = -1;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--workers") {
                if (i + 1 >= argc) throw std::invalid_argument("--workers requires an integer argument");
                workers = std::stoi(argv[++i]);
                if (workers < 1) throw std::invalid_argument("--workers must be >= 1");
            } else if (a == "--clock") {
                force_clock = true;
            } else if (a == "--max-active-cells") {
                if (i + 1 >= argc) throw std::invalid_argument("--max-active-cells requires a positive integer argument");
                cli_max_active_cells = std::stoll(argv[++i]);
                if (cli_max_active_cells < 1) throw std::invalid_argument("--max-active-cells must be >= 1");
            } else {
                std::cerr << "ERROR: Unsupported option: " << a << "\n";
                return 2;
            }
        }
        return cmd_run_batch(argv[2], argv[3], workers, force_clock, cli_max_active_cells);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
