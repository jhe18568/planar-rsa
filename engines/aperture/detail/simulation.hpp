#pragma once

#include "../../common/periodic_pairs.hpp"
#include "sampling.hpp"
#include "voxel_grid.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace keyhole_rsa {

// ============================================================================
// Core Continuous-Time Exact Voxel-Elimination RSA Simulation
// ============================================================================

static SimResult run_single_task(const KeyholeShape& sh, const SimTask& task) {
    const auto t_start = std::chrono::steady_clock::now();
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
    const size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);
    std::vector<double> insert_taus;
    insert_taus.reserve(est_n);

    TorusCellList grid;
    grid.init(L, sh.r_max_safe, est_n);

    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());

    InitialVoxelGrid initial(sh, task);
    auto center_guard = [&](int level) noexcept {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() *
               (4.0 * L + 4.0 * TWO_PI * sh.r_core_max);
    };
    double mask_at = (task.voxel_finish && initial.can_cache() && task.tau_prefill >= 64.0)
                     ? 24.0
                     : std::numeric_limits<double>::infinity();

    RotatedPose probe_pose;
    if (sh.is_isotropic) {
        build_rotated_pose(sh, 0.0, probe_pose);
    }

    // ------------------------------------------------------------------------
    // Stage 1: Exact Continuous-Time Poisson RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t props = 0;
    double tau_phys = 0.0;

    while (true) {
        const double u_exp = std::max(1e-16, 1.0 - tau_rng.uniform01());
        const double dt_arr = -std::log(u_exp) / area_box;
        if (tau_phys + dt_arr > task.tau_prefill) {
            tau_phys = task.tau_prefill;
            break;
        }
        tau_phys += dt_arr;
        ++props;

        const double x = rng.uniform01() * L;
        const double y = rng.uniform01() * L;
        const double th = rng.uniform01() * theta_per;
        if (tau_phys >= mask_at) {
            initial.scan(sh, grid, placed, center_guard(0), nullptr, &res.zero_measure_critical_pruned_leaves);
            mask_at = std::numeric_limits<double>::infinity();
        }
        if (initial.excludes(x, y, th)) {
            ++res.prefill_cached_rejections;
            continue;
        }
        if (!sh.is_isotropic) {
            build_rotated_pose(sh, th, probe_pose);
        }
        if (grid.find_overlap(sh, placed, probe_pose, x, y) == -1) {
            const int pid = static_cast<int>(placed.size());
            placed.push_back({x, y, th, probe_pose});
            insert_taus.push_back(tau_phys);
            grid.insert(pid, x, y);
        }
    }

    const auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = static_cast<double>(placed.size()) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact Conservative 3D Voxel-Elimination Continuous-Time Finisher
    // ------------------------------------------------------------------------
    if (!task.voxel_finish) {
        res.endpoint_status = "rejection_stall";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        const auto t_vox_start = std::chrono::steady_clock::now();

        double hx = 0.5 * initial.dx;
        double hy = hx;
        double ht = 0.5 * initial.dt;
        double h_xy = std::hypot(hx, hy);
        double cur_guard = center_guard(0);
        double delta_safe = compute_delta_safe(sh, hx, hy, ht, cur_guard);

        std::vector<Voxel> active;
        active.reserve(65536);
        initial.scan(sh, grid, placed, cur_guard, &active, &res.zero_measure_critical_pruned_leaves);

        std::vector<int> nbs;
        nbs.reserve(64);
        std::vector<Voxel> next_active;
        std::unordered_map<uint64_t, RotatedPose> parent_pose_cache;
        std::unordered_map<uint64_t, RotatedPose> child_pose_cache;
        RotatedPose scratch0, scratch1;

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        bool aborted = false;

        auto get_pose_cached = [&](
            double tc,
            std::unordered_map<uint64_t, RotatedPose>& cache,
            RotatedPose& scratch
        ) -> const RotatedPose* {
            if (sh.is_isotropic) return &probe_pose;
            const uint64_t key = std::bit_cast<uint64_t>(tc);
            auto it = cache.find(key);
            if (it != cache.end()) return &it->second;
            if (cache.size() < 8192) {
                auto& slot = cache[key];
                build_rotated_pose(sh, tc, slot);
                return &slot;
            }
            build_rotated_pose(sh, tc, scratch);
            return &scratch;
        };

        const bool track_crit = is_exact_critical_threshold(sh);
        while (!active.empty()) {
            // Invoke multi-owner affine cover + private DFS on persistent or large sheets
            if ((level >= 12 && active.size() >= 2048) ||
                active.size() >= 65536 ||
                (level >= 24 && active.size() >= 64)) {
                LocalCover prover(sh, grid, placed, cur_guard);
                prune_dead_groups(active, {hx, hy, ht}, prover, res);
                if (active.empty()) break;
            }

            // Phase A: Exact measure-preserving uniform sampling over equal-volume active voxels
            parent_pose_cache.clear();
            child_pose_cache.clear();
            const int n_at_level_start = static_cast<int>(placed.size());
            int last_swept_pid = n_at_level_start;

            auto compute_max_streak = [&]() noexcept -> uint64_t {
                uint64_t ms = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 4ULL * active.size()));
                if (active.size() <= 256) ms = std::max<uint64_t>(2048ULL, 32ULL * active.size());
                return ms;
            };
            uint64_t max_streak = compute_max_streak();
            uint64_t streak = 0;
            const double sweep_reach = sh.r_pair_safe + h_xy + cur_guard;
            const double sweep_reach2 = sweep_reach * sweep_reach;

            while (!active.empty() && streak < max_streak) {
                const double vox_vol_cur = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
                const double v_act = (static_cast<double>(active.size()) * vox_vol_cur) / theta_per;
                const double u_exp = std::max(1e-16, 1.0 - tau_rng.uniform01());
                tau_phys += (-std::log(u_exp)) / std::max(1e-300, v_act);

                const uint64_t idx = rng.uniform_u64(active.size());
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;

                if (!sh.is_isotropic) {
                    build_rotated_pose(sh, th, probe_pose);
                }
                ++vox_props;

                const int killer = grid.find_overlap(sh, placed, probe_pose, x, y);
                if (killer == -1) {
                    const int pid = static_cast<int>(placed.size());
                    placed.push_back({x, y, th, probe_pose});
                    insert_taus.push_back(tau_phys);
                    grid.insert(pid, x, y);
                    streak = 0;

                    if (grid.use_grid) {
                        const auto& pnew = placed[pid];
                        const auto* cpose = get_pose_cached(v.tc, parent_pose_cache, scratch0);
                        const Vec2 shift{grid.min_img(pnew.x, v.xc), grid.min_img(pnew.y, v.yc)};
                        bool used_anal = false;
                        if (particle_eliminates_voxel(sh, *cpose, pnew, shift, h_xy, ht, delta_safe, cur_guard, &used_anal)) {
                            if (track_crit && used_anal) ++res.zero_measure_critical_pruned_leaves;
                            active[idx] = active.back();
                            active.pop_back();
                        }
                        // Fast opportunistic sweep against newly accepted particles to clear filled keyholes immediately
                        if (!active.empty() && active.size() <= 16384 &&
                            (active.size() <= 2048 || (pid - last_swept_pid) >= 3)) {
                            size_t kept = 0;
                            for (size_t i = 0; i < active.size(); ++i) {
                                const auto& av = active[i];
                                bool killed = false;
                                for (int np = last_swept_pid; np <= pid; ++np) {
                                    const auto& pn = placed[np];
                                    const Vec2 shv{grid.min_img(pn.x, av.xc), grid.min_img(pn.y, av.yc)};
                                    if (norm2(shv) > sweep_reach2) continue;
                                    const auto* ap = get_pose_cached(av.tc, parent_pose_cache, scratch0);
                                    bool ua = false;
                                    if (particle_eliminates_voxel(sh, *ap, pn, shv, h_xy, ht, delta_safe, cur_guard, &ua)) {
                                        if (track_crit && ua) ++res.zero_measure_critical_pruned_leaves;
                                        killed = true;
                                        break;
                                    }
                                }
                                if (!killed) active[kept++] = av;
                            }
                            active.resize(kept);
                            last_swept_pid = pid + 1;
                        }
                    }
                    max_streak = compute_max_streak();
                } else {
                    ++streak;
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        const auto* cpose = get_pose_cached(v.tc, parent_pose_cache, scratch0);
                        const Vec2 shift{grid.min_img(pk.x, v.xc), grid.min_img(pk.y, v.yc)};
                        bool ua = false;
                        if (particle_eliminates_voxel(sh, *cpose, pk, shift, h_xy, ht, delta_safe, cur_guard, &ua)) {
                            if (track_crit && ua) ++res.zero_measure_critical_pruned_leaves;
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (active.empty()) break;

            // Phase B: Greedy-Optimal Single-Axis Equal-Volume Subdivision (2x)
            if (level >= task.max_voxel_levels || delta_safe <= 2.0 * cur_guard + sh.geom_guard) {
                aborted = true;
                break;
            }

            const double red_x = h_xy - std::hypot(0.5 * hx, hy);
            const double red_y = h_xy - std::hypot(hx, 0.5 * hy);
            const double red_t = sh.is_isotropic
                ? -1.0
                : (2.0 * sh.r_core_max * (std::sin(0.5 * ht) - std::sin(0.25 * ht)));

            int axis = 0;
            if (red_y > red_x && red_y >= red_t) axis = 1;
            else if (red_t > red_x && red_t > red_y) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * hx) : hx;
            const double nhy = (axis == 1) ? (0.5 * hy) : hy;
            const double nht = (axis == 2) ? (0.5 * ht) : ht;
            const double nh_xy = std::hypot(nhx, nhy);
            const double next_guard = center_guard(level + 1);
            const double next_delta = compute_delta_safe(sh, nhx, nhy, nht, next_guard);

            next_active.clear();
            next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));

            const double parent_search_r = sh.r_pair_safe + h_xy + cur_guard + roundoff(sh.r_pair_safe + h_xy);
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;
            uint64_t level_crit_pruned = 0;

            double last_qx = -1e300, last_qy = -1e300;
            uint64_t last_tc_bits = ~0ULL;
            const RotatedPose* last_p_pose = nullptr;

            for (const auto& pv : active) {
                if (pv.xc != last_qx || pv.yc != last_qy) {
                    grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);
                    last_qx = pv.xc;
                    last_qy = pv.yc;
                }

                const RotatedPose* p_pose = nullptr;
                if (axis != 2 || any_new_in_phase_a || !grid.use_grid) {
                    if (sh.is_isotropic) {
                        p_pose = &probe_pose;
                    } else {
                        const uint64_t bits = std::bit_cast<uint64_t>(pv.tc);
                        if (bits == last_tc_bits && last_p_pose != nullptr) {
                            p_pose = last_p_pose;
                        } else {
                            p_pose = get_pose_cached(pv.tc, parent_pose_cache, scratch0);
                            if (p_pose != &scratch0) {
                                last_tc_bits = bits;
                                last_p_pose = p_pose;
                            }
                        }
                    }
                }

                int hint = nbs.empty() ? -1 : nbs[0];
                if (any_new_in_phase_a || !grid.use_grid) {
                    const int min_p = grid.use_grid ? n_at_level_start : 0;
                    if (check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, pv.xc, pv.yc,
                                                   h_xy, ht, delta_safe, cur_guard, hint, min_p,
                                                   &level_crit_pruned)) {
                        continue;
                    }
                }

                if (axis == 0) {
                    const double cx_arr[2] = {pv.xc - nhx, pv.xc + nhx};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, cx_arr[k], pv.yc,
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
                            next_active.push_back({cx_arr[k], pv.yc, pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else if (axis == 1) {
                    const double cy_arr[2] = {pv.yc - nhy, pv.yc + nhy};
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *p_pose, pv.xc, cy_arr[k],
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
                            next_active.push_back({pv.xc, cy_arr[k], pv.tc});
                            if (next_active.size() > task.max_active_voxels) { cap_hit = true; break; }
                        }
                    }
                } else {
                    const double tc_arr[2] = {pv.tc - nht, pv.tc + nht};
                    const RotatedPose* cposes[2] = {
                        get_pose_cached(tc_arr[0], child_pose_cache, scratch0),
                        get_pose_cached(tc_arr[1], child_pose_cache, scratch1)
                    };
                    for (int k = 0; k < 2; ++k) {
                        if (!check_voxel_killed_by_list(sh, grid, placed, nbs, *cposes[k], pv.xc, pv.yc,
                                                        nh_xy, nht, next_delta, next_guard, hint, 0,
                                                        &level_crit_pruned)) {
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

            res.zero_measure_critical_pruned_leaves += level_crit_pruned;
            active.swap(next_active);
            hx = nhx;
            hy = nhy;
            ht = nht;
            h_xy = nh_xy;
            cur_guard = next_guard;
            delta_safe = next_delta;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        const auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = static_cast<double>(placed.size()) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        const double vox_vol = (2.0 * hx) * (2.0 * hy) * (2.0 * ht);
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / (area_box * theta_per));
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        res.endpoint_status = (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
    }

    // Exact kinetic quantiles (exact integer ceil(num * nf / den)), dense log-time curve, and late acceptance-time tail
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau_rat = [&](size_t num, size_t den) {
            size_t idx = (num * nf + den - 1) / den;
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = qtau_rat(90, 100);
        res.tau_95 = qtau_rat(95, 100);
        res.tau_98 = qtau_rat(98, 100);
        res.tau_99 = qtau_rat(99, 100);
        res.tau_995 = qtau_rat(995, 1000);
        res.tau_last = insert_taus.back();
        if (task.dump_late_taus) {
            const size_t start_i = std::min(nf, static_cast<size_t>(std::floor(std::clamp(task.late_tau_frac, 0.0, 1.0) * static_cast<double>(nf))));
            res.late_tau_start_idx = static_cast<int>(start_i);
            res.late_insert_taus.assign(insert_taus.begin() + static_cast<ptrdiff_t>(start_i), insert_taus.end());
        }
    }

    // Stage 3: Periodic overlap audit with long double displacements
    if (task.verify_overlap) {
        int ov = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = sh.r_pair_safe2;
        if (grid.use_grid) {
            planar_rsa::detail::periodic_candidates(placed, L, rmax2_sq,
                [&](const auto& a, const auto& b) {
                    const Vec2 shift{grid.min_img(b.x, a.x), grid.min_img(b.y, a.y)};
                    if (norm2(shift) > rmax2_sq) return;
                    const Vec2L shift_ld{grid.min_img_ld(b.x, a.x), grid.min_img_ld(b.y, a.y)};
                    const double pd = shapes_max_pd(sh, a.pose, b.pose, shift, &shift_ld);
                    if (shapes_strictly_overlap(sh, a.pose, b.pose, shift, &shift_ld)) ++ov;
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
                            const Vec2 shift{grid.image_delta(b.x, a.x, sx), grid.image_delta(b.y, a.y, sy)};
                            if (norm2(shift) > rmax2_sq) continue;
                            const Vec2L shift_ld{grid.image_delta_ld(b.x, a.x, sx), grid.image_delta_ld(b.y, a.y, sy)};
                            const double pd = shapes_max_pd(sh, a.pose, b.pose, shift, &shift_ld);
                            if (shapes_strictly_overlap(sh, a.pose, b.pose, shift, &shift_ld)) ++ov;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
        // Hard invariant: NEVER report voxel_eliminated_fp64 if ANY overlap pair was detected!
        if (res.overlap_pairs > 0) {
            res.endpoint_status = "overlap_audit_failed";
        }
    }

    // Only a saturated box supports extending the curve indefinitely.
    const bool saturated = res.endpoint_status == "voxel_eliminated_fp64" && res.overlap_pairs <= 0;
    const double last_known = insert_taus.empty() ? 0.0 : insert_taus.back();
    for (double tm : miles) {
        if (!saturated && tm > last_known) break;
        const auto cnt = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm) - insert_taus.begin();
        res.tau_curve.emplace_back(tm, static_cast<double>(cnt) / area_box);
    }

    if (task.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) res.poses.push_back({p.x, p.y, p.theta});
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

} // namespace keyhole_rsa
