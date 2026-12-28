#pragma once

// Racemic batch reporting and independent checks of saved poses.

#include "shape_input.hpp"
#include "mixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

inline int cmd_run_racemic_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<RacemicTask> tasks;
    for (const auto& tj : cfg.at("tasks").as_array()) {
        RacemicTask t;
        t.label = tj.at("label").as_string();
        t.shape_L_id = tj.at("shape_L_id").as_string();
        t.shape_R_id = tj.at("shape_R_id").as_string();
        t.mode = tj.at("mode").as_string();
        t.L = tj.at("L").as_double();
        t.seed = static_cast<uint64_t>(tj.at("seed").as_int64());
        t.tau_prefill = tj.find("tau_prefill") ? tj.at("tau_prefill").as_double() : 1024.0;
        if (const auto* mj = tj.find("tau_milestones"))
            for (const auto& mv : mj->as_array()) t.tau_milestones.push_back(mv.as_double());
        t.voxel_finish = tj.find("voxel_finish") ? tj.at("voxel_finish").as_bool() : true;
        if (const auto* dxj = tj.find("init_voxel_dx")) t.init_voxel_dx = dxj->as_double();
        if (const auto* ntj = tj.find("init_voxel_nt")) t.init_voxel_nt = static_cast<int>(ntj->as_int64());
        if (const auto* mlj = tj.find("max_voxel_levels")) t.max_voxel_levels = static_cast<int>(mlj->as_int64());
        if (const auto* mvj = tj.find("max_active_voxels")) t.max_active_voxels = static_cast<size_t>(mvj->as_int64());
        if (const auto* dpj = tj.find("dump_poses")) t.dump_poses = dpj->as_bool();
        if (const auto* voj = tj.find("verify_overlap")) t.verify_overlap = voj->as_bool();
        tasks.push_back(std::move(t));
    }
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<SimResult> results(n_tasks);
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        results[i] = run_racemic_task(smap.at(tasks[i].shape_L_id), smap.at(tasks[i].shape_R_id), tasks[i]);
    }
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    uint64_t tot_pre = 0, tot_vox = 0;
    long long tot_acc = 0;
    int n_elim = 0, n_inc = 0, n_stall = 0, total_ov = 0;
    std::vector<JsonValue> runs_json;
    runs_json.reserve(n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
        const auto& r = results[i];
        tot_pre += r.prefill_proposals; tot_vox += r.voxel_proposals; tot_acc += r.final_accepted;
        if (r.endpoint_status == "voxel_eliminated_fp64") ++n_elim;
        else if (r.endpoint_status == "voxel_incomplete" || r.endpoint_status == "unresolved_event_time") ++n_inc;
        else ++n_stall;
        if (r.overlap_pairs > 0) total_ov += r.overlap_pairs;

        std::map<std::string, JsonValue> obj;
        obj["label"] = JsonValue::make_string(r.label);
        obj["shape_id"] = JsonValue::make_string(r.shape_id);
        obj["shape_L_id"] = JsonValue::make_string(tasks[i].shape_L_id);
        obj["shape_R_id"] = JsonValue::make_string(tasks[i].shape_R_id);
        obj["mode"] = JsonValue::make_string(tasks[i].mode);
        obj["L"] = JsonValue::make_double(r.L);
        obj["seed"] = JsonValue::make_int(static_cast<long long>(r.seed));
        obj["endpoint_status"] = JsonValue::make_string(r.endpoint_status);
        obj["prefill_accepted"] = JsonValue::make_int(r.prefill_accepted);
        obj["prefill_coverage"] = JsonValue::make_double(r.prefill_coverage);
        obj["prefill_proposals"] = JsonValue::make_int(static_cast<long long>(r.prefill_proposals));
        obj["voxel_inserted"] = JsonValue::make_int(r.voxel_inserted);
        obj["final_accepted"] = JsonValue::make_int(r.final_accepted);
        obj["final_coverage"] = JsonValue::make_double(r.final_coverage);
        obj["voxel_proposals"] = JsonValue::make_int(static_cast<long long>(r.voxel_proposals));
        obj["total_wall_s"] = JsonValue::make_double(r.total_wall_s);
        const double denom = std::max(1e-9, r.total_wall_s);
        obj["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(r.prefill_proposals + r.voxel_proposals) / denom);
        obj["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(r.final_accepted) / denom);
        obj["surviving_voxels"] = JsonValue::make_int(static_cast<long long>(r.surviving_voxels));
        obj["residual_voxel_fraction"] = JsonValue::make_double(r.residual_voxel_fraction);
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
        obj["n_L"] = JsonValue::make_int(r.n_L);
        obj["n_R"] = JsonValue::make_int(r.n_R);
        if (!r.tau_curve.empty()) {
            std::vector<JsonValue> tc;
            for (const auto& kv : r.tau_curve)
                tc.push_back(JsonValue::make_array({JsonValue::make_double(kv.first), JsonValue::make_double(kv.second)}));
            obj["tau_curve"] = JsonValue::make_array(std::move(tc));
        }
        if (!r.poses.empty()) {
            std::vector<JsonValue> ps;
            ps.reserve(r.poses.size());
            for (const auto& p : r.poses)
                ps.push_back(JsonValue::make_array({JsonValue::make_double(p[0]), JsonValue::make_double(p[1]), JsonValue::make_double(p[2])}));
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
    root["engine"] = JsonValue::make_string("atlas_racemic");
    root["workers"] = JsonValue::make_int(workers);
    root["n_tasks"] = JsonValue::make_int(n_tasks);
    root["wall_seconds"] = JsonValue::make_double(batch_wall);
    root["total_prefill_proposals"] = JsonValue::make_int(static_cast<long long>(tot_pre));
    root["total_voxel_proposals"] = JsonValue::make_int(static_cast<long long>(tot_vox));
    root["total_accepted"] = JsonValue::make_int(tot_acc);
    root["gross_proposals_per_sec"] = JsonValue::make_double(static_cast<double>(tot_pre + tot_vox) / batch_wall);
    root["accepted_moves_per_sec"] = JsonValue::make_double(static_cast<double>(tot_acc) / batch_wall);
    root["n_voxel_eliminated_fp64"] = JsonValue::make_int(n_elim);
    root["n_voxel_incomplete"] = JsonValue::make_int(n_inc);
    root["n_rejection_stall"] = JsonValue::make_int(n_stall);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["runs"] = JsonValue::make_array(std::move(runs_json));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_verify_poses(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    const int workers = clamp_workers(req_workers);
    omp_set_num_threads(workers);
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, UnionShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        UnionShape sh = parse_union_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    const auto& cfgs = cfg.at("configs").as_array();
    const int n_cfgs = static_cast<int>(cfgs.size());
    std::vector<JsonValue> results(n_cfgs);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int ci = 0; ci < n_cfgs; ++ci) {
        const auto& cj = cfgs[ci];
        const std::string label = cj.find("label") ? cj.at("label").as_string() : std::to_string(ci);
        const std::string sidL = cj.at("shape_id").as_string();
        const std::string sidR = cj.find("shape_R_id") ? cj.at("shape_R_id").as_string() : sidL;
        const UnionShape& shL = smap.at(sidL);
        const UnionShape& shR = smap.at(sidR);
        const UnionShape* shapes[2] = {&shL, &shR};
        const double L = cj.at("L").as_double();
        if (!std::isfinite(L) || L <= 0.0) {
            throw std::runtime_error("verify-poses: invalid box size L on " + label);
        }
        const double rmax_eff = std::max(shL.r_max, shR.r_max);
        const auto& poses_arr = cj.at("poses").as_array();
        const int n = static_cast<int>(poses_arr.size());
        std::vector<PlacedParticle> placed(n);
        for (int i = 0; i < n; ++i) {
            const auto& row = poses_arr[i].as_array();
            PlacedParticle& p = placed[i];
            p.x = row.at(0).as_double();
            p.y = row.at(1).as_double();
            p.theta = row.at(2).as_double();
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.theta)) {
                throw std::runtime_error("verify-poses: non-finite pose on " + label);
            }
            if (p.x < 0.0 || p.x >= L || p.y < 0.0 || p.y >= L) {
                throw std::runtime_error("verify-poses: out-of-box coordinate on " + label);
            }
            if (row.size() >= 4) {
                const double sp_d = row.at(3).as_double();
                if (sp_d != 0.0 && sp_d != 1.0) {
                    throw std::runtime_error("verify-poses: invalid species index (must be exact 0 or 1) on " + label);
                }
                p.species = static_cast<uint8_t>(sp_d == 1.0 ? 1 : 0);
            } else {
                p.species = 0;
            }
            p.ct = std::cos(p.theta);
            p.st = std::sin(p.theta);
            build_rotated_template(*shapes[p.species], p.ct, p.st, p.rot_tpl);
        }
        TorusCellList grid;
        grid.init(L, rmax_eff, std::max<size_t>(1, placed.size()));
        int ov = 0;
        double max_pd = -1e9;
        const double rmax2_sq = 4.0 * rmax_eff * rmax_eff;
        const bool extreme = shL.extreme_scale || shR.extreme_scale;
        if (grid.use_grid) {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i + 1; j < n; ++j) {
                    const auto& b = placed[j];
                    const double dx = grid.min_img(b.x, a.x), dy = grid.min_img(b.y, a.y);
                    if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                    const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                           {{dx, dy}, {a.x, a.y}, &b, L});
                    if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                             {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                    if (pd > max_pd) max_pd = pd;
                }
            }
        } else {
            const int plim = grid.periodic_lim;
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            const double dx = grid.image_delta(b.x, a.x, sx);
                            const double dy = grid.image_delta(b.y, a.y, sy);
                            if (!extreme && dx * dx + dy * dy >= rmax2_sq) continue;
                            const double pd = shapes_max_pd_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                                   {{dx, dy}, {a.x, a.y}, &b, L});
                            if (audit_overlap_hetero(*shapes[a.species], a.rot_tpl, *shapes[b.species], b,
                                                     {{dx, dy}, {a.x, a.y}, &b, L}, pd)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        double area_sum = 0.0;
        for (const auto& p : placed) area_sum += shapes[p.species]->area;
        std::map<std::string, JsonValue> row;
        row["label"] = JsonValue::make_string(label);
        row["shape_id"] = JsonValue::make_string(sidL);
        row["n_particles"] = JsonValue::make_int(n);
        row["L"] = JsonValue::make_double(L);
        row["area_L"] = JsonValue::make_double(shL.area);
        row["computed_coverage"] = JsonValue::make_double(area_sum / (L * L));
        row["overlap_pairs"] = JsonValue::make_int(ov);
        row["max_pair_pd"] = JsonValue::make_double((max_pd < -1e8) ? 0.0 : max_pd);
        results[ci] = JsonValue::make_object(std::move(row));
    }

    int total_ov = 0;
    for (const auto& r : results) total_ov += static_cast<int>(r.at("overlap_pairs").as_int64());
    std::map<std::string, JsonValue> root;
    root["n_configs"] = JsonValue::make_int(n_cfgs);
    root["total_overlap_pairs"] = JsonValue::make_int(total_ov);
    root["results"] = JsonValue::make_array(std::move(results));
    write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

} // namespace nonconvex_rsa
