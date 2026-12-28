#pragma once

// Shape inspection, predicate checks, single-species batches and virial estimates.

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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

inline JsonValue serialize_primitives_json(const UnionShape& sh) {
    std::vector<JsonValue> arr;
    for (const auto& p : sh.prims) {
        std::map<std::string, JsonValue> obj;
        if (p.kind == PrimKind::Disk) {
            obj["kind"] = JsonValue::make_string("disk");
            obj["x"] = JsonValue::make_double(p.v[0].x);
            obj["y"] = JsonValue::make_double(p.v[0].y);
            obj["r"] = JsonValue::make_double(p.r);
        } else if (p.kind == PrimKind::Capsule) {
            obj["kind"] = JsonValue::make_string("capsule");
            obj["x0"] = JsonValue::make_double(p.v[0].x);
            obj["y0"] = JsonValue::make_double(p.v[0].y);
            obj["x1"] = JsonValue::make_double(p.v[1].x);
            obj["y1"] = JsonValue::make_double(p.v[1].y);
            obj["r"] = JsonValue::make_double(p.r);
        } else {
            obj["kind"] = JsonValue::make_string("poly");
            std::vector<JsonValue> vs;
            for (int i = 0; i < p.nv; ++i) {
                vs.push_back(JsonValue::make_array({
                    JsonValue::make_double(p.v[i].x),
                    JsonValue::make_double(p.v[i].y),
                }));
            }
            obj["vertices"] = JsonValue::make_array(std::move(vs));
            obj["r"] = JsonValue::make_double(p.r);
        }
        obj["r_core"] = JsonValue::make_double(p.r_core);
        arr.push_back(JsonValue::make_object(std::move(obj)));
    }
    return JsonValue::make_array(std::move(arr));
}

inline JsonValue shape_meta_json(const UnionShape& sh, bool include_prims = false) {
    std::map<std::string, JsonValue> m;
    m["id"] = JsonValue::make_string(sh.id);
    m["n_primitives"] = JsonValue::make_int(static_cast<long long>(sh.prims.size()));
    m["all_disks"] = JsonValue::make_bool(sh.all_disks);
    m["area"] = JsonValue::make_double(sh.area);
    m["perimeter"] = JsonValue::make_double(sh.perimeter);
    m["r_max"] = JsonValue::make_double(sh.r_max);
    m["r_core_max"] = JsonValue::make_double(sh.r_core_max);
    m["r_in"] = JsonValue::make_double(sh.r_in);
    m["theta_period"] = JsonValue::make_double(sh.theta_period);
    m["requested_theta_period"] = JsonValue::make_double(sh.requested_theta_period);
    m["exposed_pieces"] = JsonValue::make_int(sh.exposed_pieces);
    if (include_prims) {
        m["normalized_primitives"] = serialize_primitives_json(sh);
    }
    return JsonValue::make_object(std::move(m));
}

inline int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::vector<JsonValue> results;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        results.push_back(shape_meta_json(sh, true));
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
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
        RotatedTemplate tpl1;
        build_rotated_template(sh, std::cos(t1), std::sin(t1), tpl1);
        PlacedParticle p2;
        p2.x = x2; p2.y = y2; p2.theta = t2; p2.ct = std::cos(t2); p2.st = std::sin(t2);
        build_rotated_template(sh, p2.ct, p2.st, p2.rot_tpl);
        const PoseShift shift{{dx,dy}, {x1,y1}, &p2};
        bool ov = shapes_overlap(sh, tpl1, p2, shift);
        double pd = shapes_max_pd(sh,tpl1,p2,shift);
        std::map<std::string, JsonValue> row;
        row["overlap"] = JsonValue::make_bool(ov);
        row["audit_overlap"] = JsonValue::make_bool(audit_overlap(sh,tpl1,p2,shift,pd));
        if (const auto* flag = pj.find("probe_grid"); flag && flag->as_bool()) {
            TorusCellList grid;
            const double box = pj.find("box") ? pj.at("box").as_double() : 8*(sh.r_max+1);
            grid.init(box, sh.r_max, 1);
            std::vector<PlacedParticle> placed{p2};
            grid.insert(0, x2, y2);
            row["grid_overlap"] = JsonValue::make_bool(grid.find_overlap(sh,placed,tpl1,x1,y1) == 0);
            double ct = 1.0, st = 0.0;
            bool built = sh.is_centered_disk;
            row["lazy_overlap"] = JsonValue::make_bool(
                grid.find_overlap_lazy(sh,placed,tpl1,x1,y1,t1,ct,st,built) == 0);
        }
        if (const auto* hx=pj.find("hx")) {
            std::vector<double> ds,mins;
            const double ht=pj.find("ht") ? pj.at("ht").as_double() : 0.0;
            const double col=fill_delta_safe_array(sh,hx->as_double(),pj.at("hy").as_double(),ht,ds,mins);
            row["column_eliminates"]=JsonValue::make_bool(col>0.0 && dx*dx+dy*dy<col);
        }
        row["pd"] = JsonValue::make_double(pd);
        if (const auto* dsj = pj.find("delta_safe")) {
            double ds = dsj->as_double();
            std::vector<double> d_arr(sh.prims.size(), ds);
            std::vector<double> cl_min(sh.clusters.size(), ds);
            double col2 = -1.0;
            bool elim = particle_eliminates_voxel(
                sh, tpl1, p2, shift, d_arr.data(), sh.use_clusters ? cl_min.data() : nullptr, col2);
            row["eliminates"] = JsonValue::make_bool(elim);
        }
        out_pairs.push_back(JsonValue::make_object(std::move(row)));
    }
    std::map<std::string, JsonValue> root;
    root["results"] = JsonValue::make_array(std::move(out_pairs));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_test_voxels(const std::string& cfg_path, const std::string& out_path) {
    const auto cfg = parse_json_file(cfg_path);
    std::map<std::string,UnionShape> shapes;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        auto sh = parse_union_shape(sj);
        shapes.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& j : cfg.at("voxels").as_array()) {
        const auto& sh = shapes.at(j.at("shape_id").as_string());
        auto number = [&](const char* key) { return j.at(key).as_double(); };
        const double L = number("L");
        ProofBox box{{number("xc"),number("yc"),number("tc")},
                     {number("hx"),number("hy"),number("ht")}};
        auto in_box = [&](double x) { return x >= 0 && x <= L; };
        if (!(L > 0 && std::isfinite(L)) || !in_box(box.center.xc) || !in_box(box.center.yc) ||
            box.half[0] > L/2 || box.half[1] > L/2 ||
            std::any_of(box.half.begin(),box.half.end(),[](double h){return !(h>=0 && std::isfinite(h));}))
            throw std::runtime_error("Invalid periodic test voxel");
        TorusCellList grid;
        std::vector<PlacedParticle> placed;
        grid.init(L,sh.r_max,j.at("placed").as_array().size());
        for (const auto& pose : j.at("placed").as_array()) {
            const auto& xyz = pose.as_array();
            PlacedParticle b;
            b.x=xyz.at(0).as_double(); b.y=xyz.at(1).as_double(); b.theta=xyz.at(2).as_double();
            if (!in_box(b.x) || !in_box(b.y)) throw std::runtime_error("Placed center outside test box");
            b.ct=std::cos(b.theta); b.st=std::sin(b.theta);
            build_rotated_template(sh,b.ct,b.st,b.rot_tpl);
            grid.insert(static_cast<int>(placed.size()),b.x,b.y);
            placed.push_back(std::move(b));
        }
        LocalCover prover(sh,grid,placed,roundoff(L+TWO_PI*sh.r_core_max));
        int budget = 31;
        if (const auto* b = j.find("node_budget")) {
            const auto n = b->as_int64();
            if (n < 0 || n > budget) throw std::runtime_error("Diagnostic node budget out of range");
            budget = static_cast<int>(n);
        }
        std::map<std::string,JsonValue> row;
        row["covered"] = JsonValue::make_bool(prover.prove(box,budget));
        if (const auto* w = j.find("witness")) {
            const auto& xyz=w->as_array();
            const double x=xyz.at(0).as_double(), y=xyz.at(1).as_double(), t=xyz.at(2).as_double();
            if (std::abs(x-box.center.xc)>box.half[0] || std::abs(y-box.center.yc)>box.half[1]
                || std::abs(t-box.center.tc)>box.half[2]) throw std::runtime_error("Witness outside test voxel");
            RotatedTemplate tpl;
            build_rotated_template(sh,std::cos(t),std::sin(t),tpl);
            row["witness_feasible"] = JsonValue::make_bool(grid.find_overlap(sh,placed,tpl,x,y)==-1);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path,JsonValue::make_object({{"results",JsonValue::make_array(std::move(rows))}}));
    return 0;
}

inline int cmd_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers,
                         const std::string& strategy_override = "") {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);

    JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    std::vector<JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        shape_meta.push_back(shape_meta_json(sh, false));
        smap.emplace(sh.id, std::move(sh));
    }

    const VoxelStrategy default_strategy = cfg.find("voxel_strategy")
        ? parse_voxel_strategy(cfg.at("voxel_strategy").as_string())
        : VoxelStrategy::Standard;

    std::vector<SimTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        SimTask t;
        t.label = tj.find("label") ? tj.at("label").as_string() : tj.at("shape_id").as_string();
        t.shape_id = tj.at("shape_id").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 1024.0;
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
        t.voxel_strategy = default_strategy;
        if (const auto* vsj = tj.find("voxel_strategy")) t.voxel_strategy = parse_voxel_strategy(vsj->as_string());
        if (!strategy_override.empty()) t.voxel_strategy = parse_voxel_strategy(strategy_override);
        tasks.push_back(std::move(t));
    }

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

    uint64_t tot_pre_props = 0, tot_vox_props = 0;
    long long tot_accepted = 0;
    int n_vox_zero = 0, n_vox_inc = 0, n_stall = 0;
    int n_strategy_fallback = 0;
    int total_ov = 0;

    std::vector<JsonValue> runs_json;
    runs_json.reserve(n_tasks);
    for (const auto& r : results) {
        tot_pre_props += r.prefill_proposals;
        tot_vox_props += r.voxel_proposals;
        tot_accepted += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_vox_zero;
        else if (r.endpoint_status == "voxel_incomplete" || r.endpoint_status == "unresolved_event_time") ++n_vox_inc;
        else ++n_stall;
        if (r.voxel_strategy_fallback) ++n_strategy_fallback;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["requested_voxel_strategy"] = JsonValue::make_string(r.requested_voxel_strategy);
        obj["actual_voxel_strategy"] = JsonValue::make_string(r.actual_voxel_strategy);
        obj["voxel_strategy_fallback"] = JsonValue::make_bool(r.voxel_strategy_fallback);
        obj["voxel_strategy_fallback_reason"] = JsonValue::make_string(r.voxel_strategy_fallback_reason);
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
        double denom_t = std::max(1e-9, r.total_wall_s);
        obj["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(r.prefill_proposals + r.voxel_proposals) / denom_t);
        obj["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(r.final_accepted) / denom_t);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
        obj["cover_checks"] = JsonValue::make_int(static_cast<long long>(r.cover_checks));
        obj["covered_voxels"] = JsonValue::make_int(static_cast<long long>(r.covered_voxels));
        obj["peak_voxels"] = JsonValue::make_int(static_cast<long long>(r.peak_voxels));
        obj["final_voxel_level"] = JsonValue::make_int(r.final_voxel_level);
        obj["overlap_pairs"] = JsonValue::make_int(r.overlap_pairs);
        obj["max_pair_pd"] = JsonValue::make_double(r.max_pair_pd);
        obj["tau_90"] = JsonValue::make_double(r.tau_90);
        obj["tau_95"] = JsonValue::make_double(r.tau_95);
        obj["tau_98"] = JsonValue::make_double(r.tau_98);
        obj["tau_99"] = JsonValue::make_double(r.tau_99);
        obj["tau_995"] = JsonValue::make_double(r.tau_995);
        obj["tau_last"] = JsonValue::make_double(r.tau_last);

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
                    JsonValue::make_double(p[0]),
                    JsonValue::make_double(p[1]),
                    JsonValue::make_double(p[2]),
                }));
            }
            obj["poses"] = JsonValue::make_array(std::move(ps));
        }
        if (!r.arrival_taus.empty()) {
            std::vector<JsonValue> ats;
            ats.reserve(r.arrival_taus.size());
            for (double t : r.arrival_taus) ats.push_back(JsonValue::make_double(t));
            obj["arrival_taus"] = JsonValue::make_array(std::move(ats));
        }
        if (!r.pose_species.empty()) {
            std::vector<JsonValue> sps;
            sps.reserve(r.pose_species.size());
            for (int sp : r.pose_species) sps.push_back(JsonValue::make_int(sp));
            obj["pose_species"] = JsonValue::make_array(std::move(sps));
        }
        runs_json.push_back(JsonValue::make_object(std::move(obj)));
    }

    std::map<std::string, JsonValue> root;
    root["engine"] = JsonValue::make_string("nonconvex_union_rsa_exact_voxel");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre_props));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox_props));
    root["total_accepted"] = JsonValue::make_int(tot_accepted);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_accepted) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_vox_zero);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_vox_inc);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["n_strategy_fallback"] = JsonValue::make_int(n_strategy_fallback);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["shapes_meta"] = JsonValue::make_array(std::move(shape_meta));
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));

    std::cout << "tasks=" << n_tasks
              << " workers=" << workers
              << " wall=" << batch_wall << "s"
              << " vox_zero=" << n_vox_zero
              << " vox_inc=" << n_vox_inc
              << " stall=" << n_stall
              << " ov=" << total_ov
              << " gross=" << (static_cast<double>(tot_pre_props + tot_vox_props) / batch_wall / 1e6) << "M/s"
              << " acc=" << (static_cast<double>(tot_accepted) / batch_wall) << "/s\n";
    return 0;
}

inline int cmd_compute_virial(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    JsonValue cfg = parse_json_file(cfg_path);
    int64_t n_pairs = cfg.find("n_pairs") ? cfg.at("n_pairs").as_int64() : 500000;
    int64_t n_asym = cfg.find("n_asym") ? cfg.at("n_asym").as_int64() : 300000;
    if (n_pairs < 2 || n_pairs > INT64_MAX / 2 || n_asym < 2)
        throw std::runtime_error("compute-virial requires at least two pairs and two asymmetry draws");
    uint64_t seed_base = cfg.find("seed") ? static_cast<uint64_t>(cfg.at("seed").as_int64()) : 20261129ULL;

    std::vector<UnionShape> shapes;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        shapes.push_back(parse_union_shape(sj));
    }

    auto t0 = std::chrono::steady_clock::now();
    const size_t n_shapes = shapes.size();
    const int n_chunks = 32;
    const int64_t base_per = n_pairs / n_chunks;
    const int64_t rem = n_pairs % n_chunks;
    const int64_t base_a = n_asym / n_chunks;
    const int64_t rem_a = n_asym % n_chunks;

    std::vector<RotatedTemplate> tpl0_all(n_shapes);
    std::vector<PlacedParticle> p_ang0_all(n_shapes), p_angpi_all(n_shapes);
    for (size_t si = 0; si < n_shapes; ++si) {
        build_rotated_template(shapes[si], 1.0, 0.0, tpl0_all[si]);
        p_ang0_all[si].ct = 1.0; p_ang0_all[si].st = 0.0;
        build_rotated_template(shapes[si], 1.0, 0.0, p_ang0_all[si].rot_tpl);
        p_angpi_all[si].ct = -1.0; p_angpi_all[si].st = 0.0;
        build_rotated_template(shapes[si], -1.0, 0.0, p_angpi_all[si].rot_tpl);
    }

    const size_t total_jobs = n_shapes * static_cast<size_t>(n_chunks);
    std::vector<int64_t> ch_nonov(total_jobs, 0), ch_trials(total_jobs, 0), ch_pairs(total_jobs, 0);
    std::vector<int64_t> ch_both(total_jobs), ch_plus(total_jobs), ch_minus(total_jobs);

    // Parallel across ALL (shape, chunk) pairs (full 30-thread utilization, identical per-(si,ch) RNG!)
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (size_t job = 0; job < total_jobs; ++job) {
        const size_t si = job / static_cast<size_t>(n_chunks);
        const int ch = static_cast<int>(job % static_cast<size_t>(n_chunks));
        const auto& sh = shapes[si];
        const auto& tpl0 = tpl0_all[si];
        const double R_samp = 2.0 * sh.r_max + 1e-9;
        const double theta_per = sh.theta_period;

        // 1. 3-body exact overlap sampling
        {
            int64_t todo = base_per + (ch < rem ? 1 : 0);
            Rng64 rng((seed_base + si * 1000003ULL) ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(ch + 1)));
            int64_t nonov = 0, trials = 0;

            auto draw_in_N0 = [&](PlacedParticle& p) {
                while (true) {
                    ++trials;
                    double r = R_samp * std::sqrt(rng.uniform01());
                    double phi = TWO_PI * rng.uniform01();
                    double x = r * std::cos(phi);
                    double y = r * std::sin(phi);
                    double t = sh.is_centered_disk ? 0.0 : (theta_per * rng.uniform01());
                    double ct = sh.is_centered_disk ? 1.0 : std::cos(t);
                    double st = sh.is_centered_disk ? 0.0 : std::sin(t);
                    p.x = x; p.y = y; p.theta = t; p.ct = ct; p.st = st;
                    build_rotated_template(sh, ct, st, p.rot_tpl);
                    if (shapes_overlap(sh, tpl0, p, {{x,y}})) {
                        return;
                    }
                }
            };

            PlacedParticle p1, p2;
            for (int64_t k = 0; k < todo; ++k) {
                draw_in_N0(p1);
                draw_in_N0(p2);
                if (!shapes_overlap(sh, p1.rot_tpl, p2, {{p2.x-p1.x,p2.y-p1.y}, {p1.x,p1.y}, &p2})) {
                    ++nonov;
                }
            }
            ch_nonov[job] = nonov;
            ch_trials[job] = trials;
            ch_pairs[job] = todo;
        }

        // 2. V_ex(0) and V_ex(pi) -> generalized antiparallel asymmetry
        {
            int64_t todo = base_a + (ch < rem_a ? 1 : 0);
            Rng64 rng((seed_base + 777777ULL + si * 999983ULL) ^ (0x517CC1B727220A95ULL * static_cast<uint64_t>(ch + 1)));
            int64_t both = 0, plus = 0, minus = 0;
            const auto& p_ang0 = p_ang0_all[si];
            const auto& p_angpi = p_angpi_all[si];
            for (int64_t k = 0; k < todo; ++k) {
                double r = R_samp * std::sqrt(rng.uniform01());
                double phi = TWO_PI * rng.uniform01();
                double x = r * std::cos(phi);
                double y = r * std::sin(phi);
                bool h0 = shapes_overlap(sh, tpl0, p_ang0, {{x,y}});
                bool hpi = shapes_overlap(sh, tpl0, p_angpi, {{x,y}});
                both += h0 && hpi;
                plus += h0 && !hpi;
                minus += !h0 && hpi;
            }
            ch_both[job] = both;
            ch_plus[job] = plus;
            ch_minus[job] = minus;
        }
    }

    std::vector<JsonValue> out_rows(n_shapes);
    for (size_t si = 0; si < n_shapes; ++si) {
        const auto& sh = shapes[si];
        const double R_samp = 2.0 * sh.r_max + 1e-9;
        const double A_disk = PI * R_samp * R_samp;
        int64_t tot_nonov = 0, tot_trials = 0, tot_pairs = 0, both = 0, plus = 0, minus = 0;
        const size_t base_j = si * static_cast<size_t>(n_chunks);
        for (int ch = 0; ch < n_chunks; ++ch) {
            tot_nonov += ch_nonov[base_j + ch];
            tot_trials += ch_trials[base_j + ch];
            tot_pairs += ch_pairs[base_j + ch];
            both += ch_both[base_j + ch];
            plus += ch_plus[base_j + ch];
            minus += ch_minus[base_j + ch];
        }
        // Waiting times for the K hits are independent of the accepted configurations.
        // Negative-binomial factorial ratios estimate p^j without inverse-stopping bias.
        const long double K = 2 * tot_pairs, T = tot_trials, M = tot_pairs, H = tot_nonov;
        const long double p = (K - 1) / (T - 1);
        const long double p2 = p * ((K - 2) / (T - 2));
        const long double var_p = p * (T - K) / ((T - 1) * (T - 2)); // p_hat² - p2_hat
        const long double eta3 = H / M;
        const long double var_eta = eta3 * (1 - eta3) / (M - 1);
        const long double eta_sq = eta3 * ((H - 1) / (M - 1));
        // p2_hat² - p4_hat, factored to avoid cancellation. At T=K all trials hit.
        const long double var_p2 = T == K ? 0 : p2 * 2 * (T - K) *
            ((K - 2) / ((T - 2) * (T - 1) * (T - 3)) +
             (K - 3) / ((T - 3) * (T - 2) * (T - 4)));
        const double vex = A_disk * p;
        const double vex_se = A_disk * std::sqrt(var_p);
        const double eta3_se = std::sqrt(var_eta);
        const long double A2 = static_cast<long double>(A_disk) * A_disk;
        const double I3 = A2 * eta3 * p2;
        const double I3_se = A2 * std::sqrt(var_eta * p2 * p2 + eta_sq * var_p2);
        const double b3 = 0.5 * I3;
        const double C3 = A2 * p2 * (1 + eta3);

        const long double N = n_asym;
        const long double mean_diff = (plus - minus) / N;
        const double vex_0 = A_disk * ((both + plus) / N);
        const double vex_pi = A_disk * ((both + minus) / N);
        const double a_asym = A_disk * mean_diff;
        // Sum of squared deviations of the three possible values of h0-hpi.
        const long double ss = plus * (1 - mean_diff) * (1 - mean_diff) +
            minus * (1 + mean_diff) * (1 + mean_diff) +
            (n_asym - plus - minus) * mean_diff * mean_diff;
        const double a_asym_se = A_disk * std::sqrt(ss / (N * (N - 1)));

        std::map<std::string, JsonValue> row;
        row["trials"] = JsonValue::make_int(tot_trials);
        row["hits"] = JsonValue::make_int(2 * tot_pairs);
        row["nonoverlap_pairs"] = JsonValue::make_int(tot_nonov);
        row["asym_plus"] = JsonValue::make_int(plus);
        row["asym_minus"] = JsonValue::make_int(minus);
        row["sampling_area"] = JsonValue::make_double(A_disk);
        row["id"] = JsonValue::make_string(sh.id);
        row["area"] = JsonValue::make_double(sh.area);
        row["perimeter"] = JsonValue::make_double(sh.perimeter);
        row["r_max"] = JsonValue::make_double(sh.r_max);
        row["r_in"] = JsonValue::make_double(sh.r_in);
        row["vex"] = JsonValue::make_double(vex);
        row["vex_se"] = JsonValue::make_double(vex_se);
        row["vex_0"] = JsonValue::make_double(vex_0);
        row["vex_pi"] = JsonValue::make_double(vex_pi);
        row["A_asym"] = JsonValue::make_double(a_asym);
        row["A_asym_se"] = JsonValue::make_double(a_asym_se);
        row["eta3"] = JsonValue::make_double(eta3);
        row["eta3_se"] = JsonValue::make_double(eta3_se);
        row["I3"] = JsonValue::make_double(I3);
        row["I3_se"] = JsonValue::make_double(I3_se);
        row["b3"] = JsonValue::make_double(b3);
        row["C3"] = JsonValue::make_double(C3);
        out_rows[si] = JsonValue::make_object(std::move(row));
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::map<std::string, JsonValue> root;
    root["workers"] = JsonValue::make_int(workers);
    root["n_pairs"] = JsonValue::make_int(static_cast<long long>(n_pairs));
    root["n_asym"] = JsonValue::make_int(static_cast<long long>(n_asym));
    root["wall_seconds"] = JsonValue::make_double(wall);
    root["results"] = JsonValue::make_array(std::move(out_rows));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    std::cout << "virial shapes=" << shapes.size() << " n_pairs=" << n_pairs << " workers=" << workers << " wall=" << wall << "s\n";
    return 0;
}

} // namespace nonconvex_rsa
