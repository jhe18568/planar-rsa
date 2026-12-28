#pragma once

// Inspect boundaries, check pairs and run batches of tasks.

#include "shape_input.hpp"
#include "simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

namespace sphero_rsa {

inline JsonValue sample_shape_boundary_json(const ShapeDef& sh, int n_pts) {
    std::vector<JsonValue> pts;
    if (sh.kind == BodyKind::Ellipse) {
        for (int k = 0; k < n_pts; ++k) {
            double phi = TWO_PI * k / n_pts;
            pts.push_back(JsonValue::make_array({
                JsonValue::make_double(sh.ell_a * std::cos(phi)),
                JsonValue::make_double(sh.ell_b * std::sin(phi)),
            }));
        }
        return JsonValue::make_array(std::move(pts));
    }
    // Sample uniformly in normal angle + exact arc endpoints
    for (int i = 0; i < sh.M; ++i) {
        const auto& a = sh.arcs[i];
        int n_arc = std::max(2, static_cast<int>(std::round(n_pts * (a.a1 - a.a0) / TWO_PI)));
        for (int k = 0; k < n_arc; ++k) {
            double phi = a.a0 + (a.a1 - a.a0) * k / n_arc;
            double x = a.cx + a.R * std::cos(phi);
            double y = a.cy + a.R * std::sin(phi);
            pts.push_back(JsonValue::make_array({JsonValue::make_double(x), JsonValue::make_double(y)}));
        }
        // Include exact arc end point before any straight bitangent segment
        double ex = a.cx + a.R * a.u1x;
        double ey = a.cy + a.R * a.u1y;
        pts.push_back(JsonValue::make_array({JsonValue::make_double(ex), JsonValue::make_double(ey)}));
    }
    return JsonValue::make_array(std::move(pts));
}

inline int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    int n_pts = cfg.find("n_boundary_pts") ? static_cast<int>(cfg.at("n_boundary_pts").as_int64()) : 360;
    std::vector<JsonValue> results;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
        std::map<std::string, JsonValue> obj;
        obj["id"] = JsonValue::make_string(sh.id);
        obj["area"] = JsonValue::make_double(sh.area);
        obj["perimeter"] = JsonValue::make_double(sh.perimeter);
        obj["vex_exact"] = JsonValue::make_double(sh.vex_exact);
        obj["r_max"] = JsonValue::make_double(sh.r_max);
        obj["r_in"] = JsonValue::make_double(sh.r_in);
        obj["theta_period"] = JsonValue::make_double(sh.theta_period);
        obj["n_arcs"] = JsonValue::make_int(sh.M);
        obj["boundary"] = sample_shape_boundary_json(sh, n_pts);
        results.push_back(JsonValue::make_object(std::move(obj)));
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, ShapeDef> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> out_pairs;
    for (const auto& pj : cfg.at("pairs").as_array()) {
        const auto& sh = smap.at(pj.at("shape_id").as_string());
        double x1 = pj.at("x1").as_double();
        double y1 = pj.at("y1").as_double();
        double t1 = pj.at("t1").as_double();
        double x2 = pj.at("x2").as_double();
        double y2 = pj.at("y2").as_double();
        double t2 = pj.at("t2").as_double();
        double dx = x2 - x1;
        double dy = y2 - y1;
        double c1 = std::cos(t1), s1 = std::sin(t1);
        double c2 = std::cos(t2), s2 = std::sin(t2);
        bool ov = shapes_overlap(sh, dx, dy, t1, c1, s1, t2, c2, s2);
        double pd = (sh.kind == BodyKind::Ellipse)
            ? (1.0 - ellipse_pw_contact(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2))
            : arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, -1e9);
        std::map<std::string, JsonValue> row;
        row["overlap"] = JsonValue::make_bool(ov);
        row["pd"] = JsonValue::make_double(pd);
        out_pairs.push_back(JsonValue::make_object(std::move(row)));
    }
    std::map<std::string, JsonValue> root;
    root["results"] = JsonValue::make_array(std::move(out_pairs));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline std::vector<SimTask> parse_tasks_json(const JsonValue& cfg) {
    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 4096.0;
        if (const auto* mj = tj.find("tau_milestones")) {
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        }
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        tasks.push_back(std::move(t));
    }
    return tasks;
}

inline JsonValue write_batch_report_json(
    const std::string& out_path,
    int workers,
    double batch_wall,
    std::vector<JsonValue> shape_meta,
    const std::vector<SimResult>& results
) {
    uint64_t tot_pre_props = 0, tot_vox_props = 0, tot_und_trials = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0, n_und_geom = 0;
    int total_ov = 0, total_und_pairs = 0;

    std::vector<JsonValue> runs_json;
    runs_json.reserve(results.size());
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_und_trials += r.undecided_trials;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete") ++n_vox_inc;
        else if (r.endpoint_status == "undecided_geometry") ++n_und_geom;
        else ++n_stall;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;
        if (r.undecided_pairs > 0) total_und_pairs += r.undecided_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
        obj["prefill_wall_s"] = JsonValue::make_double(r.prefill_wall_s);
        obj["voxel_inserted"] = JsonValue::make_int(r.voxel_inserted);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["voxel_proposals"] = JsonValue::make_int(static_cast<long long>(r.voxel_proposals));
        obj["voxel_wall_s"] = JsonValue::make_double(r.voxel_wall_s);
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        double denom_t = std::max(1e-9, r.total_wall_s);
        obj["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(r.prefill_proposals + r.voxel_proposals) / denom_t);
        obj["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(r.final_accepted) / denom_t);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["undecided_pairs"] = JsonValue::make_int(r.undecided_pairs);
        obj["undecided_trials"] = JsonValue::make_int(static_cast<long long>(r.undecided_trials));
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);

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
        if (!r.poses.empty()) {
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

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("spheropolygon_rsa_exact_voxel");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(static_cast<long long>(results.size()));
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre_props));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox_props));
    root["total_accepted"] = JsonValue::make_int(tot_accepted);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    root["n_undecided_geometry"] = JsonValue::make_int(n_und_geom);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["total_undecided_pairs"] = JsonValue::make_int(total_und_pairs);
    root["total_undecided_trials"] = JsonValue::make_int(static_cast<long long>(tot_und_trials));
    root["shapes_meta"] = JsonValue::make_array(std::move(shape_meta));
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    JsonValue doc = JsonValue::make_object(std::move(root));
    write_json_file(out_path, doc);

    std::cout << "tasks=" << results.size()
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " vox_zero=" << n_vox_zero
              << " vox_inc=" << n_vox_inc
              << " und_geom=" << n_und_geom
              << " stall=" << n_stall
              << " ov=" << total_ov
              << " gross=" << (static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall / 1e6) << "M/s"
              << " acc=" << (static_cast<double>(tot_accepted) / batch_wall) << "/s\n";
    return doc;
}

inline int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, ShapeDef> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ShapeDef sh = parse_shape(sj);
        std::map<std::string, JsonValue> m;
        m["id"] = JsonValue::make_string(sh.id);
        m["area"] = JsonValue::make_double(sh.area);
        m["perimeter"] = JsonValue::make_double(sh.perimeter);
        m["vex_exact"] = JsonValue::make_double(sh.vex_exact);
        m["r_max"] = JsonValue::make_double(sh.r_max);
        m["r_in"] = JsonValue::make_double(sh.r_in);
        m["theta_period"] = JsonValue::make_double(sh.theta_period);
        m["n_arcs"] = JsonValue::make_int(sh.M);
        shape_meta.push_back(JsonValue::make_object(std::move(m)));
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<SimTask> tasks = parse_tasks_json(cfg);
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(n_tasks);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        const auto& sh = smap.at(tasks[i].shape_id);
        results[i] = run_single_task(sh, tasks[i]);
    }
    auto t1 = std::chrono::steady_clock::now();
    double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    (void)write_batch_report_json(out_path, workers, batch_wall, std::move(shape_meta), results);
    return 0;
}

} // namespace sphero_rsa
