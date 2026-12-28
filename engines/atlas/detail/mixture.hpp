#pragma once

// Run pure and mixed tasks with coupled random streams.

#include "mixture_cover.hpp"
#include "sampling.hpp"
#include "event_time.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

struct RacemicVoxel {
    double xc;
    double yc;
    double tc;
    uint8_t sp;
};

struct RacemicTask {
    std::string label;
    std::string shape_L_id;
    std::string shape_R_id;
    std::string mode = "racemic_50_50"; // pure_L | pure_R | racemic_50_50
    double L = 48.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    std::vector<double> tau_milestones;
    bool voxel_finish = true;
    double init_voxel_dx = 0.25;
    int init_voxel_nt = 32;
    int max_voxel_levels = 120;
    size_t max_active_voxels = 96000000;
    bool dump_poses = false;
    bool verify_overlap = true;
};

inline SimResult run_racemic_task(const UnionShape& shL, const UnionShape& shR, const RacemicTask& task) {
    auto t_start = std::chrono::steady_clock::now();
    const UnionShape* shapes[2] = {&shL, &shR};
    const int mode_code = (task.mode == "pure_L") ? 0 : (task.mode == "pure_R" ? 1 : 2);
    if (task.mode != "pure_L" && task.mode != "pure_R" && task.mode != "racemic_50_50")
        throw std::runtime_error("Unknown racemic mode: " + task.mode);
    if (std::abs(shL.area - shR.area) > 1e-6)
        throw std::runtime_error("Enantiomer area mismatch between L and R");

    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_L_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = std::max(shL.theta_period, shR.theta_period);
    const double rmax_eff = std::max(shL.r_max, shR.r_max);
    const double rcore_eff = std::max(shL.r_core_max, shR.r_core_max);
    const double area_mean = 0.5 * (shL.area + shR.area);

    // Coupled RNG streams: pure_L, pure_R, and racemic_50_50 share identical Stage-1 (x, y, th, dt)
    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
    Rng64 tau_rng(task.seed ^ 0x517CC1B727220A95ULL);
    Rng64 sp_rng(task.seed ^ 0x55AA55AA12345678ULL);
    Rng64 vox_rng(task.seed ^ 0x9988776655443322ULL);
    Rng64 vox_tau_rng(task.seed ^ 0x243F6A8885A308D3ULL);

    std::vector<PlacedParticle> placed;
    const size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, rmax_eff, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    auto center_guard = [&](int level) {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() * (4.0 * L + 4.0 * TWO_PI * rcore_eff);
    };

    // Stage 1: Coupled Continuous-Time Poisson Prefill
    uint64_t props = 0;
    double tau_phys = 0.0;
    bool unresolved_time = false;
    RotatedTemplate probe_tpl;
    while (true) {
        if (!advance_event_time(tau_phys, tau_rng.uniform01(), area_box)) {
            unresolved_time = true;
            break;
        }
        if (tau_phys > task.tau_prefill) {
            tau_phys = task.tau_prefill;
            break;
        }
        ++props;

        const double x = rng.uniform01() * L;
        const double y = rng.uniform01() * L;
        const double th = rng.uniform01() * theta_per;
        const uint64_t sp_bit = sp_rng.next_u64() & 1ULL;
        const int sp = (mode_code < 2) ? mode_code : static_cast<int>(sp_bit);

        double ct = 1.0, st = 0.0;
        bool tpl_built = false;
        if (find_overlap_hetero(shapes, sp, grid, placed, probe_tpl, x, y, th, ct, st, tpl_built) == -1) {
            if (!tpl_built) {
                ct = std::cos(th); st = std::sin(th);
                build_rotated_template(*shapes[sp], ct, st, probe_tpl);
            }
            const int pid = static_cast<int>(placed.size());
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
            pp.species = static_cast<uint8_t>(sp);
            pp.rot_tpl = probe_tpl;
            placed.push_back(std::move(pp));
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = (static_cast<double>(placed.size()) * area_mean) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // Stage 2: Exact Measure-Preserving Multi-Species 3D Voxel Finisher
    if (unresolved_time || !task.voxel_finish) {
        res.endpoint_status = unresolved_time ? "unresolved_event_time" : "rejection_stall";
        if (unresolved_time) res.residual_voxel_fraction = 1.0;
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();
        const int nx = std::max(4, static_cast<int>(std::ceil(L / std::max(0.05, task.init_voxel_dx))));
        const int nt = (shL.is_centered_disk && shR.is_centered_disk)
            ? 1 : std::max(8, static_cast<int>(std::round(task.init_voxel_nt * (theta_per / TWO_PI))));
        const double dx0 = L / nx, dt0 = theta_per / nt;
        double hx = 0.5 * dx0, hy = 0.5 * dx0, ht = 0.5 * dt0;
        const double n_sheets = (mode_code == 2) ? 2.0 : 1.0;

        std::vector<double> delta_arr[2], cl_min_arr[2];
        for (int sp = 0; sp < 2; ++sp)
            fill_delta_safe_array(*shapes[sp], hx, hy, ht, delta_arr[sp], cl_min_arr[sp], center_guard(0));

        std::vector<RacemicVoxel> active;
        active.reserve(65536);
        std::vector<int> nbs;
        nbs.reserve(64);
        const double init_reach = 2.0 * rmax_eff + std::hypot(hx, hy);
        const double init_hxy = std::hypot(hx, hy);

        for (int sp = 0; sp < 2; ++sp) {
            if (mode_code != 2 && sp != mode_code) continue;
            std::vector<RotatedTemplate> init_tpls(nt);
            for (int it = 0; it < nt; ++it) {
                const double tc = (it + 0.5) * dt0;
                build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), init_tpls[it]);
            }
            const double* cl_ptr = shapes[sp]->use_clusters ? cl_min_arr[sp].data() : nullptr;
            for (int iy = 0; iy < nx; ++iy) for (int ix = 0; ix < nx; ++ix) {
                const double xc = (ix + 0.5) * dx0, yc = (iy + 0.5) * dx0;
                grid.gather_neighbors(placed, xc, yc, init_reach + roundoff(init_reach), nbs);
                int hint = nbs.empty() ? -1 : nbs.front();
                for (int it = 0; it < nt; ++it) {
                    if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, init_tpls[it], xc, yc,
                            delta_arr[sp].data(), cl_ptr, init_hxy, center_guard(0), hint)) {
                        active.push_back({xc, yc, (it + 0.5) * dt0, static_cast<uint8_t>(sp)});
                    }
                }
            }
        }

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        double max_delta_sweep = std::hypot(hx, hy) + 2.0 * rcore_eff * std::sin(0.5 * ht);
        std::vector<RacemicVoxel> next_active;
        std::vector<double> new_delta[2], new_cl_min[2];
        RotatedTemplate vox_tpl, ch_tpl0, ch_tpl1;
        std::unordered_map<uint64_t, RotatedTemplate> parent_cache[2], child_cache[2];
        bool aborted = false;

        auto get_tpl = [&](int sp, double tc, std::unordered_map<uint64_t, RotatedTemplate>& cache,
                           RotatedTemplate& scratch) -> const RotatedTemplate* {
            const uint64_t key = std::bit_cast<uint64_t>(tc);
            auto it = cache.find(key);
            if (it != cache.end()) return &it->second;
            if (cache.size() < 4096) {
                auto& slot = cache[key];
                build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), slot);
                return &slot;
            }
            build_rotated_template(*shapes[sp], std::cos(tc), std::sin(tc), scratch);
            return &scratch;
        };

        while (!active.empty()) {
            // Optional local multi-owner cover pruning per species sheet on persistent late sheets
            if ((level >= 18 && active.size() >= 8192) || active.size() >= 131072) {
                std::vector<RacemicVoxel> kept;
                kept.reserve(active.size());
                for (int sp = 0; sp < 2; ++sp) {
                    if (mode_code != 2 && sp != mode_code) continue;
                    std::vector<Voxel> sheet;
                    for (const auto& rv : active) if (rv.sp == sp) sheet.push_back({rv.xc, rv.yc, rv.tc});
                    if (sheet.empty()) continue;
                    LocalCoverHetero prover(shapes, sp, grid, placed, center_guard(level));
                    res.cover_checks += sheet.size();
                    for (const auto& sv : sheet) {
                        int b = 31;
                        if (prover.prove({sv, {hx, hy, ht}}, b)) {
                            ++res.covered_voxels;
                        } else {
                            kept.push_back({sv.xc, sv.yc, sv.tc, static_cast<uint8_t>(sp)});
                        }
                    }
                }
                active.swap(kept);
                if (active.empty()) break;
            }

            parent_cache[0].clear(); parent_cache[1].clear();
            child_cache[0].clear(); child_cache[1].clear();
            const int n_at_level_start = static_cast<int>(placed.size());
            const double cur_hxy = std::hypot(hx, hy);
            const double cur_guard = center_guard(level);

            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                const double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                double f_avail = (static_cast<double>(active.size()) * vox_vol_cur) / (n_sheets * area_box * theta_per);
                if (f_avail > 1.0) f_avail = 1.0;
                if (!advance_event_time(tau_phys, vox_tau_rng.uniform01(), area_box * f_avail)) {
                    unresolved_time = true;
                    break;
                }

                const uint64_t idx = vox_rng.uniform_u64(active.size());
                const RacemicVoxel v = active[idx];
                double x = v.xc + (2.0 * vox_rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * vox_rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * vox_rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                bool tpl_built = false;
                ++vox_props;

                const int killer = find_overlap_hetero(shapes, v.sp, grid, placed, probe_tpl, x, y, th, ct, st, tpl_built);
                if (killer == -1) {
                    if (!tpl_built) {
                        ct = std::cos(th); st = std::sin(th);
                        build_rotated_template(*shapes[v.sp], ct, st, probe_tpl);
                    }
                    const int pid = static_cast<int>(placed.size());
                    PlacedParticle pp;
                    pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
                    pp.species = v.sp;
                    pp.rot_tpl = probe_tpl;
                    placed.push_back(std::move(pp));
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* c_tpl = get_tpl(v.sp, v.tc, parent_cache[v.sp], vox_tpl);
                        const double dxp = grid.min_img(pnew.x, v.xc), dyp = grid.min_img(pnew.y, v.yc);
                        const double* cl_ptr = shapes[v.sp]->use_clusters ? cl_min_arr[v.sp].data() : nullptr;
                        if (particle_eliminates_voxel_hetero(*shapes[v.sp], *c_tpl, *shapes[pnew.species], pnew,
                                {{dxp, dyp}, {v.xc, v.yc}, &pnew, L}, delta_arr[v.sp].data(), cl_ptr, cur_hxy, cur_guard)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    ++streak;
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* c_tpl = get_tpl(v.sp, v.tc, parent_cache[v.sp], vox_tpl);
                        const double dxp = grid.min_img(pk.x, v.xc), dyp = grid.min_img(pk.y, v.yc);
                        const double* cl_ptr = shapes[v.sp]->use_clusters ? cl_min_arr[v.sp].data() : nullptr;
                        if (particle_eliminates_voxel_hetero(*shapes[v.sp], *c_tpl, *shapes[pk.species], pk,
                                {{dxp, dyp}, {v.xc, v.yc}, &pk, L}, delta_arr[v.sp].data(), cl_ptr, cur_hxy, cur_guard)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (unresolved_time || active.empty()) break;
            if (level >= task.max_voxel_levels || max_delta_sweep <= cur_guard) {
                aborted = true;
                break;
            }

            const double red_x = cur_hxy - std::hypot(0.5 * hx, hy);
            const double red_y = cur_hxy - std::hypot(hx, 0.5 * hy);
            const double red_t = (shL.is_centered_disk && shR.is_centered_disk)
                ? -1.0 : (2.0 * rcore_eff * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));
            int axis = 0;
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * hx) : hx;
            const double nhy = (axis == 1) ? (0.5 * hy) : hy;
            const double nht = (axis == 2) ? (0.5 * ht) : ht;
            const double new_hxy = std::hypot(nhx, nhy);
            const double new_guard = center_guard(level + 1);
            for (int sp = 0; sp < 2; ++sp)
                fill_delta_safe_array(*shapes[sp], nhx, nhy, nht, new_delta[sp], new_cl_min[sp], new_guard);
            const double new_max_delta = new_hxy + 2.0 * rcore_eff * std::sin(0.5 * nht);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));
            const double parent_search_r = 2.0 * rmax_eff + cur_hxy + roundoff(2.0 * rmax_eff + cur_hxy);
            const bool any_new = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;

            for (const auto& pv : active) {
                grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                const int sp = pv.sp;
                const double* cur_cl = shapes[sp]->use_clusters ? cl_min_arr[sp].data() : nullptr;
                const double* nxt_cl = shapes[sp]->use_clusters ? new_cl_min[sp].data() : nullptr;
                int hint = nbs.empty() ? -1 : nbs[0];
                const RotatedTemplate* p_tpl = (axis != 2 || any_new || !grid.use_grid)
                    ? get_tpl(sp, pv.tc, parent_cache[sp], vox_tpl) : nullptr;

                if (any_new || !grid.use_grid) {
                    const int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                            pv.xc, pv.yc, delta_arr[sp].data(), cur_cl, cur_hxy, cur_guard, hint, min_p)) {
                        continue;
                    }
                }
                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                                cx_arr[k], pv.yc, new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc, pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *p_tpl,
                                pv.xc, cy_arr[k], new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc, pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedTemplate* tpls[2] = {
                        get_tpl(sp, tc_arr[0], child_cache[sp], ch_tpl0),
                        get_tpl(sp, tc_arr[1], child_cache[sp], ch_tpl1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_hetero(shapes, sp, grid, placed, nbs, *tpls[k],
                                pv.xc, pv.yc, new_delta[sp].data(), nxt_cl, new_hxy, new_guard, hint)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[k], pv.sp});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                }
                if (cap_hit) break;
            }
            if (cap_hit) { aborted = true; break; }

            active.swap(next_active);
            for (int sp = 0; sp < 2; ++sp) {
                delta_arr[sp].swap(new_delta[sp]);
                cl_min_arr[sp].swap(new_cl_min[sp]);
            }
            hx = nhx; hy = nhy; ht = nht;
            max_delta_sweep = new_max_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = (static_cast<double>(placed.size()) * area_mean) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        const double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / (n_sheets * area_box * theta_per));
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = unresolved_time ? "unresolved_event_time" :
            (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
    }

    // Kinetics
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = insert_taus[nf - nf / 10 - 1];
        res.tau_95 = qtau(0.95);
        res.tau_98 = qtau(0.98);
        res.tau_99 = qtau(0.99);
        res.tau_995 = qtau(0.995);
        res.tau_last = insert_taus.back();
        for (double tm : miles) {
            if (res.endpoint_status == "unresolved_event_time" && tm > insert_taus.back()) continue;
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            const size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_curve.push_back({tm, (static_cast<double>(cnt) * area_mean) / area_box});
        }
    }

    // Exhaustive periodic zero-overlap verification (homo + heterochiral)
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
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
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    }

    res.n_L = 0;
    res.n_R = 0;
    for (const auto& p : placed) {
        if (p.species == 0) ++res.n_L; else ++res.n_R;
    }
    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        res.pose_species.reserve(placed.size());
        for (const auto& p : placed) {
            res.poses.push_back({p.x, p.y, p.theta});
            res.pose_species.push_back(static_cast<int>(p.species));
        }
        res.arrival_taus = insert_taus;
    }

    res.total_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

} // namespace nonconvex_rsa
