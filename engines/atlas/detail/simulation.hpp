#pragma once

// Run prefill, the selected voxel strategy and the final overlap audit.

#include "../../common/periodic_pairs.hpp"
#include "sampling.hpp"
#include "voxel_grid.hpp"
#include "event_time.hpp"
#include "../atlas_global_clock.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

inline SimResult run_single_task(const UnionShape& sh, const SimTask& task) {
    auto t_start = std::chrono::steady_clock::now();
    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = sh.theta_period;

    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
    Rng64 tau_rng(task.seed ^ 0x517CC1B727220A95ULL);

    std::vector<PlacedParticle> placed;
    size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, sh.r_max, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    InitialVoxelGrid initial(sh, task);
    // Covers rounded bin lookup, the initial center and subsequent splits
    // in physical length units, including angular drift at the core radius.
    auto center_guard = [&](int level) {
        return (4.0+level)*std::numeric_limits<double>::epsilon()*
               (4.0*L+4.0*TWO_PI*sh.r_core_max);
    };
    double mask_at = task.voxel_finish && initial.can_cache() && task.tau_prefill*sh.area>=128
                   ? 32/sh.area : std::numeric_limits<double>::infinity();
    RotatedTemplate probe_tpl;

    // ------------------------------------------------------------------------
    // Stage 1: Exact Continuous-Time Poisson RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t props = 0;
    double tau_phys = 0.0;
    bool unresolved_time = false;

    if (sh.is_centered_disk) {
        build_rotated_template(sh, 1.0, 0.0, probe_tpl);
    }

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

        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * theta_per;
        double ct = 1.0, st = 0.0;
        if (tau_phys >= mask_at) {
            initial.scan(sh, grid, placed, center_guard(0), nullptr);
            mask_at = std::numeric_limits<double>::infinity();
        }
        if (initial.excludes(x,y,th)) {
            ++res.prefill_cached_rejections;
            continue;
        }
        bool tpl_built = sh.is_centered_disk;

        if (grid.find_overlap_lazy(sh, placed, probe_tpl, x, y, th, ct, st, tpl_built) == -1) {
            if (!tpl_built) {
                ct = std::cos(th);
                st = std::sin(th);
                build_rotated_template(sh, ct, st, probe_tpl);
            }
            int pid = static_cast<int>(placed.size());
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
            pp.rot_tpl = probe_tpl;
            placed.push_back(std::move(pp));
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact Conservative 3D Voxel-Elimination RSA Finisher
    // ------------------------------------------------------------------------
    res.requested_voxel_strategy = voxel_strategy_name(task.voxel_strategy);
    if (unresolved_time || !task.voxel_finish) {
        res.actual_voxel_strategy = "none";
        res.voxel_strategy_fallback = false;
        res.voxel_strategy_fallback_reason.clear();
        res.endpoint_status = unresolved_time ? "unresolved_event_time" : "rejection_stall";
        if (unresolved_time) res.residual_voxel_fraction = 1.0;
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();
        const char* inelig = (task.voxel_strategy != VoxelStrategy::Standard)
            ? global_clock_ineligible_reason(sh, task, grid, initial)
            : "";

        if (task.voxel_strategy != VoxelStrategy::Standard && inelig[0] == '\0') {
            res.actual_voxel_strategy = voxel_strategy_name(task.voxel_strategy);
            res.voxel_strategy_fallback = false;
            res.voxel_strategy_fallback_reason.clear();
            GlobalDirectSource reader{rng, tau_rng};
            run_global_clock_dispatch(task.voxel_strategy, sh, task, res, initial, grid, placed, insert_taus, reader);
            res.voxel_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vox_start).count();
        } else {
        res.actual_voxel_strategy = "standard";
        if (task.voxel_strategy != VoxelStrategy::Standard) {
            res.voxel_strategy_fallback = true;
            res.voxel_strategy_fallback_reason = inelig;
        } else {
            res.voxel_strategy_fallback = false;
            res.voxel_strategy_fallback_reason.clear();
        }
        double hx = initial.dx/2, hy = hx, ht = initial.dt/2;
        std::vector<double> delta_safe_arr, cluster_min_delta;
        double col_in_elim2 = fill_delta_safe_array(sh,hx,hy,ht,delta_safe_arr,cluster_min_delta,center_guard(0));
        double max_delta_sweep = std::hypot(hx,hy) + 2.0 * sh.r_core_max * std::sin(0.5 * ht);
        std::vector<Voxel> active;
        active.reserve(65536);
        initial.scan(sh, grid, placed, center_guard(0), &active);
        std::vector<int> nbs;
        nbs.reserve(64);

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        std::vector<Voxel> next_active;
        std::vector<double> new_delta_safe_arr, new_cluster_min_delta;
        RotatedTemplate vox_tpl, ch_tpl0, ch_tpl1;
        std::unordered_map<uint64_t, RotatedTemplate> parent_tpl_cache;
        std::unordered_map<uint64_t, RotatedTemplate> child_tpl_cache;
        bool aborted = false;

        while (!active.empty()) {
            // Late, persistent sheets merit a local cover search. Resource
            // limits never choose the schedule or perturb a replay prefix.
            if ((level >= 18 && active.size() >= 8192) || active.size() >= 131072) {
                LocalCover prover(sh, grid, placed, center_guard(level));
                prune_dead_groups(active, {hx,hy,ht}, prover, res);
                if (active.empty()) break;
            }
            // ----------------------------------------------------------------
            // Phase A: Uniform trial sampling over equal-volume active voxels
            // ----------------------------------------------------------------
            // Both rejection sampling and proof of a whole voxel use its center template.
            parent_tpl_cache.clear();
            child_tpl_cache.clear();
            auto get_tpl_cached = [&](
                double tc,
                std::unordered_map<uint64_t, RotatedTemplate>& cache,
                RotatedTemplate& scratch
            ) -> const RotatedTemplate* {
                if (sh.is_centered_disk) return &probe_tpl;
                uint64_t key = std::bit_cast<uint64_t>(tc);
                auto it = cache.find(key);
                if (it != cache.end()) return &it->second;
                if (cache.size() < 8192) {
                    auto& slot = cache[key];
                    build_rotated_template(sh, std::cos(tc), std::sin(tc), slot);
                    return &slot;
                }
                build_rotated_template(sh, std::cos(tc), std::sin(tc), scratch);
                return &scratch;
            };

            const int n_at_level_start = static_cast<int>(placed.size());
            const double* cur_cl_min = sh.use_clusters ? cluster_min_delta.data() : nullptr;

            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                double f_avail = (static_cast<double>(active.size()) * vox_vol_cur) / (area_box * theta_per);
                if (f_avail > 1.0) f_avail = 1.0;
                if (!advance_event_time(tau_phys, tau_rng.uniform01(), area_box * f_avail)) {
                    unresolved_time = true;
                    break;
                }

                uint64_t idx = rng.uniform_u64(active.size());
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                bool tpl_built = sh.is_centered_disk;
                ++vox_props;

                int killer = grid.find_overlap_lazy(sh, placed, probe_tpl, x, y, th, ct, st, tpl_built);
                if (killer == -1) {
                    if (!tpl_built) {
                        ct = std::cos(th);
                        st = std::sin(th);
                        build_rotated_template(sh, ct, st, probe_tpl);
                    }
                    int pid = static_cast<int>(placed.size());
                    PlacedParticle pp;
                    pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st;
                    pp.rot_tpl = probe_tpl;
                    placed.push_back(std::move(pp));
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* center_tpl = get_tpl_cached(v.tc, parent_tpl_cache, vox_tpl);
                        double dxp = grid.min_img(pnew.x, v.xc);
                        double dyp = grid.min_img(pnew.y, v.yc);
                        if (particle_eliminates_voxel(sh, *center_tpl, pnew, {{dxp,dyp}, {v.xc,v.yc}, &pnew, L},
                                                      delta_safe_arr.data(), cur_cl_min, col_in_elim2)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(200000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    ++streak;
                    // Exact soundness shortcut: every particle < n_at_level_start ALREADY failed to
                    // eliminate voxel v at delta_safe_arr when v entered active! Only newly added
                    // particles (killer >= n_at_level_start) can possibly eliminate v here!
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* center_tpl = get_tpl_cached(v.tc, parent_tpl_cache, vox_tpl);
                        double dxp = grid.min_img(pk.x, v.xc);
                        double dyp = grid.min_img(pk.y, v.yc);
                        if (particle_eliminates_voxel(sh, *center_tpl, pk, {{dxp,dyp}, {v.xc,v.yc}, &pk, L},
                                                      delta_safe_arr.data(), cur_cl_min, col_in_elim2)) {
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (unresolved_time || active.empty()) break;

            // ----------------------------------------------------------------
            // Phase B: Greedy-Optimal Single-Axis Equal-Volume Subdivision (2x)
            // ----------------------------------------------------------------
            if (level >= task.max_voxel_levels || max_delta_sweep <= center_guard(level)) {
                aborted = true;
                break;
            }

            double cur_xy = std::hypot(hx, hy);
            double red_x = cur_xy - std::hypot(0.5 * hx, hy);
            double red_y = cur_xy - std::hypot(hx, 0.5 * hy);
            double red_t = sh.is_centered_disk
                ? -1.0
                : (2.0 * sh.r_core_max * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));

            int axis = 0; // 0=x, 1=y, 2=theta
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            double nhx = (axis == 0) ? (0.5 * hx) : hx;
            double nhy = (axis == 1) ? (0.5 * hy) : hy;
            double nht = (axis == 2) ? (0.5 * ht) : ht;
            double new_col_in_elim2 = fill_delta_safe_array(
                sh, nhx, nhy, nht, new_delta_safe_arr, new_cluster_min_delta,center_guard(level+1));
            const double* new_cl_min = sh.use_clusters ? new_cluster_min_delta.data() : nullptr;
            double new_max_delta = std::hypot(nhx, nhy) + 2.0 * sh.r_core_max * std::sin(0.5 * nht);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));

            const double min_new_d = new_delta_safe_arr.empty()
                ? 0.0 : *std::min_element(new_delta_safe_arr.begin(), new_delta_safe_arr.end());
            const double child_step = (axis == 0) ? nhx : (axis == 1 ? nhy : 0.0);
            const double col_r_cur = (col_in_elim2 > 0.0) ? std::sqrt(col_in_elim2) : 0.0;
            const double col_r_new = (new_col_in_elim2 > 0.0) ? (std::sqrt(new_col_in_elim2) + child_step) : 0.0;
            const double base_r = sh.extreme_scale
                ? (2.0 * sh.r_max + cur_xy)
                : std::max({std::max(0.0, 2.0 * sh.r_max - min_new_d) + child_step + sh.geom_guard,
                            col_r_cur, col_r_new});
            double parent_search_r = base_r + roundoff(base_r);
            bool cap_hit = false;
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);

            double last_qx = -1e300, last_qy = -1e300;
            uint64_t last_p_tc_bits = ~0ULL;
            const RotatedTemplate* last_p_tpl = nullptr;

            for (const auto& pv : active) {
                if (pv.xc != last_qx || pv.yc != last_qy) {
                    grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                    last_qx = pv.xc;
                    last_qy = pv.yc;
                }

                const RotatedTemplate* p_tpl = nullptr;
                if (axis != 2 || any_new_in_phase_a || !grid.use_grid) {
                    if (sh.is_centered_disk) {
                        p_tpl = &probe_tpl;
                    } else {
                        uint64_t bits = std::bit_cast<uint64_t>(pv.tc);
                        if (bits == last_p_tc_bits && last_p_tpl != nullptr) {
                            p_tpl = last_p_tpl;
                        } else {
                            p_tpl = get_tpl_cached(pv.tc, parent_tpl_cache, vox_tpl);
                            if (p_tpl != &vox_tpl) {
                                last_p_tc_bits = bits;
                                last_p_tpl = p_tpl;
                            }
                        }
                    }
                }

                // Re-check parent ONLY against newly landed particles (or full if !use_grid)
                int hint = nbs.empty() ? -1 : nbs[0];
                if (any_new_in_phase_a || !grid.use_grid) {
                    int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_by_list(
                            sh, grid, placed, nbs, *p_tpl,
                            pv.xc, pv.yc, delta_safe_arr.data(), cur_cl_min, col_in_elim2, hint, min_p)) {
                        continue;
                    }
                }

                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *p_tpl,
                                cx_arr[k], pv.yc, new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *p_tpl,
                                pv.xc, cy_arr[k], new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedTemplate* tpls[2] = {
                        get_tpl_cached(tc_arr[0], child_tpl_cache, ch_tpl0),
                        get_tpl_cached(tc_arr[1], child_tpl_cache, ch_tpl1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(
                                sh, grid, placed, nbs, *tpls[k],
                                pv.xc, pv.yc, new_delta_safe_arr.data(), new_cl_min, new_col_in_elim2, hint)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[k]});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                }
                if (cap_hit) break;
            }

            if (cap_hit) {
                aborted = true;
                break;
            }

            active.swap(next_active);
            delta_safe_arr.swap(new_delta_safe_arr);
            cluster_min_delta.swap(new_cluster_min_delta);
            col_in_elim2 = new_col_in_elim2;
            hx = nhx;
            hy = nhy;
            ht = nht;
            max_delta_sweep = new_max_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        double tot_vol = area_box * theta_per;
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / tot_vol);
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = unresolved_time ? "unresolved_event_time" :
            (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
        }
    }

    // Exact kinetic quantiles & full log-time curve across BOTH Stage 1 + Stage 2
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = insert_taus[nf - nf / 10 - 1]; // ceil(9N/10), without FP rounding
        res.tau_95 = qtau(0.95);
        res.tau_98 = qtau(0.98);
        res.tau_99 = qtau(0.99);
        res.tau_995 = qtau(0.995);
        res.tau_last = insert_taus.back();
    }

    // ------------------------------------------------------------------------
    // Stage 3: Periodic overlap audit
    // ------------------------------------------------------------------------
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = 4.0 * sh.r_max * sh.r_max;
        if (grid.use_grid) {
            planar_rsa::detail::periodic_candidates(placed, L, sh.extreme_scale ? 0.0 : rmax2_sq,
                [&](const auto& a, const auto& b) {
                    double dx = grid.min_img(b.x, a.x);
                    double dy = grid.min_img(b.y, a.y);
                    if (!sh.extreme_scale && dx * dx + dy * dy >= rmax2_sq) return;
                    double pd = shapes_max_pd(sh,a.rot_tpl,b,{{dx,dy},{a.x,a.y},&b,L});
                    if (audit_overlap(sh,a.rot_tpl,b,{{dx,dy}, {a.x,a.y}, &b, L},pd)) ++ov;
                    if (pd > max_pd) max_pd = pd;
                });
        } else {
            const int plim = grid.periodic_lim;
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            double dx = grid.image_delta(b.x, a.x, sx);
                            double dy = grid.image_delta(b.y, a.y, sy);
                            if (!sh.extreme_scale && dx * dx + dy * dy >= rmax2_sq) continue;
                            double pd = shapes_max_pd(sh,a.rot_tpl,b,{{dx,dy},{a.x,a.y},&b,L});
                            if (audit_overlap(sh,a.rot_tpl,b,{{dx,dy}, {a.x,a.y}, &b, L},pd)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    }

    // Only a saturated box supports extending the curve indefinitely.
    const bool saturated = res.endpoint_status == "voxel_eliminated_fp64" && res.overlap_pairs <= 0;
    const double last_known = insert_taus.empty() ? 0.0 : insert_taus.back();
    for (double tm : miles) {
        if (!saturated && tm > last_known) break;
        const auto cnt = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm) - insert_taus.begin();
        res.tau_curve.emplace_back(tm, (static_cast<double>(cnt) * sh.area) / area_box);
    }

    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) {
            res.poses.push_back({p.x, p.y, p.theta});
        }
        res.arrival_taus = insert_taus;
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

} // namespace nonconvex_rsa
