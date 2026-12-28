#pragma once

#include "../../common/periodic_pairs.hpp"
#include "../../disk_rf/poisson_clock.hpp"
#include "sampling.hpp"
#include "voxel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace sphero_rsa {

// ============================================================================
// Single Reusable Pure-RSA Monte Carlo + 3D Voxel-Elimination Engine
// ============================================================================
namespace detail {
template <bool radial, class Geom, class Observer>
inline SimResult run_engine(const Geom& geom, const SimTask& task, Observer&& obs) {
    constexpr bool kObserve = !std::is_same_v<std::decay_t<Observer>, NoopObserver>;
    auto t_start = std::chrono::steady_clock::now();
    SimResult res;
    res.label = task.label;
    res.shape_id = task.shape_id;
    res.L = task.L;
    res.seed = task.seed;

    const double L = task.L;
    const double area_box = L * L;
    const double theta_per = geom.theta_period();
    const double r_max = geom.r_max();
    const double r_in = geom.r_in();
    const bool is_disk = geom.is_centered_disk();

    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);

    std::vector<PlacedParticle> placed;
    size_t est_n = static_cast<size_t>(0.65 * area_box) + 64;
    placed.reserve(est_n);

    TorusCellList grid;
    grid.init(L, r_max, est_n);

    // For a native disk with equal inner/outer bounds, the two distance
    // branches of shapes_overlap exhaust all cases. Keep the sampled angle,
    // but materialize sin/cos only for accepted poses. The grid still visits
    // neighbors in its usual order, including the small-box image checks.
    auto evaluate = [&](double x, double y, double th, double& ct, double& st) {
        if constexpr (radial) {
            const DiskContact disk{(2 * r_max) * (2 * r_max)};
            const TrialEval ev = grid.evaluate_trial(disk, placed, x, y, th, 1.0, 0.0);
            if (ev.verdict == PairVerdict::Overlap) return ev;
        }
        ct = std::cos(th);
        st = std::sin(th);
        if constexpr (radial) return TrialEval{PairVerdict::Disjoint, -1};
        return grid.evaluate_trial(geom, placed, x, y, th, ct, st);
    };

    // This backend observes coverage after round(tau * L^2) original trials.
    // The observation stream never supplies marks to the spatial sampler.
    std::vector<double> miles = task.tau_milestones;
    std::sort(miles.begin(), miles.end());
    size_t next_mile = 0;
    disk_rf::Rng64 count_rng(task.seed ^ 0x5A5A5A5AA5A5A5A5ULL);
    disk_rf::StepClockAccum count;
    auto observe_through = [&](long double n) {
        while (next_mile < miles.size() && std::round(miles[next_mile] * area_box) <= n) {
            res.tau_curve.emplace_back(miles[next_mile++], static_cast<double>(placed.size()) / area_box);
        }
    };

    // ------------------------------------------------------------------------
    // Stage 1: Fast Uniform RSA Prefill up to tau_prefill
    // ------------------------------------------------------------------------
    uint64_t target_props = static_cast<uint64_t>(std::llround(task.tau_prefill * area_box));
    uint64_t props = 0;
    bool hit_undecided = false;

    for (; props < target_props; ++props) {
        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * theta_per;
        double ct = 1.0, st = 0.0;

        const TrialEval ev = evaluate(x, y, th, ct, st);
        if (ev.verdict == PairVerdict::Undecided) {
            if constexpr (kObserve) obs.on_stage1_trial(props, x, y, th, ev.verdict, -1, -1);
            ++res.undecided_trials;
            hit_undecided = true;
            ++props;
            break;
        }
        int acc_pid = -1;
        if (ev.verdict == PairVerdict::Disjoint) {
            if (next_mile < miles.size()) observe_through(props);
            acc_pid = static_cast<int>(placed.size());
            placed.push_back({x, y, th, ct, st});
            grid.insert(acc_pid, x, y);
        }
        if constexpr (kObserve) obs.on_stage1_trial(props, x, y, th, ev.verdict, ev.killer_pid, acc_pid);

    }
    count.wait_ld = props - (hit_undecided ? 1 : 0);
    observe_through(count.wait_ld);

    auto t_pre_end = std::chrono::steady_clock::now();
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_coverage = static_cast<double>(placed.size()) / area_box;
    res.prefill_proposals = props;
    res.prefill_wall_s = std::chrono::duration<double>(t_pre_end - t_start).count();

    // ------------------------------------------------------------------------
    // Stage 2: Exact 3D Voxel-Elimination RSA Finisher (if enabled)
    // ------------------------------------------------------------------------
    if (hit_undecided) {
        res.endpoint_status = "undecided_geometry";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else if (!task.voxel_finish) {
        res.endpoint_status = "rejection_stall";
        res.final_accepted = res.prefill_accepted;
        res.final_coverage = res.prefill_coverage;
    } else {
        auto t_vox_start = std::chrono::steady_clock::now();

        // Determine initial equal-volume voxel grid covering [0, L)^2 x [0, theta_per)
        int nx = std::max(4, static_cast<int>(std::ceil(L / std::max(0.05, task.init_voxel_dx))));
        int ny = nx;
        // Scale init_voxel_nt proportionally to theta_period / (2*pi) (1 slice for exact centered disk)
        int nt = is_disk
            ? 1
            : std::max(8, static_cast<int>(std::round(task.init_voxel_nt * (theta_per / TWO_PI))));

        double dx_v = L / static_cast<double>(nx);
        double dy_v = L / static_cast<double>(ny);
        double dt_v = theta_per / static_cast<double>(nt);
        double hx = 0.5 * dx_v;
        double hy = 0.5 * dy_v;
        double ht = is_disk ? 0.0 : (0.5 * dt_v);
        double cell_fraction = 1.0 / (static_cast<double>(nx) * ny * nt);

        double h_xy = std::hypot(hx, hy);
        double delta_sweep = h_xy + (is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * ht)));
        double delta_safe = delta_sweep + VOXEL_SAFE_EPS;

        // Precompute cos/sin for all initial theta slices
        std::vector<double> t_centers(nt), t_cos(nt), t_sin(nt);
        for (int it = 0; it < nt; ++it) {
            double tc = (it + 0.5) * dt_v;
            t_centers[it] = tc;
            t_cos[it] = std::cos(tc);
            t_sin[it] = std::sin(tc);
        }

        // Build initial active voxel list with column-level inscribed-circle pruning
        std::vector<Voxel> active;
        active.reserve(65536);
        std::vector<int> nbs;
        nbs.reserve(64);
        double search_r = 2.0 * r_max + h_xy + 1e-6;
        if constexpr (requires(const Geom& g) { g.init_voxel_search_r(h_xy, delta_safe); }) {
            search_r = geom.init_voxel_search_r(h_xy, delta_safe);
        }
        double col_in_elim = 2.0 * r_in - h_xy - VOXEL_SAFE_EPS;
        double col_in_elim2 = (col_in_elim > 0.0) ? (col_in_elim * col_in_elim) : -1.0;

        for (int iy = 0; iy < ny; ++iy) {
            double yc = (iy + 0.5) * dy_v;
            for (int ix = 0; ix < nx; ++ix) {
                double xc = (ix + 0.5) * dx_v;
                grid.gather_neighbors(placed, xc, yc, search_r, nbs);

                // Fast theta-independent column elimination via inscribed circle!
                bool col_dead = false;
                int col_killer = -1;
                double col_dxp = 0.0, col_dyp = 0.0;
                if (col_in_elim2 > 0.0 && grid.use_grid) {
                    for (int pid : nbs) {
                        double dxp = grid.min_img(placed[pid].x - xc);
                        double dyp = grid.min_img(placed[pid].y - yc);
                        if (dxp * dxp + dyp * dyp < col_in_elim2) {
                            col_dead = true;
                            col_killer = pid;
                            col_dxp = dxp;
                            col_dyp = dyp;
                            break;
                        }
                    }
                }
                if (col_dead) {
                    if constexpr (kObserve) {
                        VoxelKillInfo ki;
                        ki.cert_kind = 1; // InnerDisk across entire [0, theta_per] column
                        ki.dx_p = col_dxp;
                        ki.dy_p = col_dyp;
                        obs.on_stage2_voxel_deleted(
                            0, 0, xc, yc, 0.5 * theta_per, hx, hy, 0.5 * theta_per,
                            col_killer, static_cast<int>(placed.size()), ki);
                    }
                    continue;
                }

                int hint = nbs.empty() ? -1 : nbs[0];
                for (int it = 0; it < nt; ++it) {
                    VoxelKillInfo ki;
                    VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                    if (!check_voxel_killed_by_list_geom(
                            geom, grid, placed, nbs,
                            xc, yc, t_centers[it], t_cos[it], t_sin[it],
                            hx, hy, ht, delta_safe, hint, ki_ptr)) {
                        active.push_back({xc, yc, t_centers[it]});
                    } else if constexpr (kObserve) {
                        obs.on_stage2_voxel_deleted(
                            0, 1, xc, yc, t_centers[it], hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            hint, static_cast<int>(placed.size()), ki);
                    }
                }
            }
        }

        uint64_t peak_vox = active.size();
        uint64_t vox_props = 0;
        int level = 0;
        std::vector<Voxel> next_active;
        bool aborted = false;

        while (!active.empty()) {
            // ----------------------------------------------------------------
            // Phase A: Uniform trial sampling over equal-volume active voxels
            // ----------------------------------------------------------------
            const int n_at_level_start = static_cast<int>(placed.size());
            uint64_t max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 3ULL * active.size()));
            if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
            uint64_t streak = 0;

            while (!active.empty() && streak < max_streak) {
                const uint64_t active_before = active.size();
                // A full-box trial hits a live cell with probability p. The
                // gap to this draw is geometric(p), including the draw itself.
                // Charge even a rejected draw, before removing any cells.
                if (next_mile < miles.size()) {
                    count.record_envelope_draw(active_before * cell_fraction, 1.0, count_rng);
                    observe_through(count.wait_ld - 1.0L);
                }
                uint64_t idx = rng.uniform_u64(active_before);
                const Voxel v = active[idx];
                double x = v.xc + (2.0 * rng.uniform01() - 1.0) * hx;
                double y = v.yc + (2.0 * rng.uniform01() - 1.0) * hy;
                double th = v.tc + (2.0 * rng.uniform01() - 1.0) * ht;
                if (x < 0.0) x += L; else if (x >= L) x -= L;
                if (y < 0.0) y += L; else if (y >= L) y -= L;
                if (th < 0.0) th += theta_per; else if (th >= theta_per) th -= theta_per;
                double ct = 1.0, st = 0.0;
                const uint64_t cur_vox_prop = vox_props;
                ++vox_props;

                const TrialEval ev = evaluate(x, y, th, ct, st);
                if (ev.verdict == PairVerdict::Undecided) {
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, -1, -1);
                    }
                    ++res.undecided_trials;
                    hit_undecided = true;
                    break;
                }
                if (ev.verdict == PairVerdict::Disjoint) {
                    // ACCEPT!
                    int pid = static_cast<int>(placed.size());
                    placed.push_back({x, y, th, ct, st});
                    grid.insert(pid, x, y);
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, -1, pid);
                    }
                    streak = 0;
                    double dxp = grid.min_img(x - v.xc);
                    double dyp = grid.min_img(y - v.yc);
                    VoxelKillInfo ki;
                    VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                    if (invoke_voxel_killed(
                            geom, dxp, dyp,
                            v.tc, std::cos(v.tc), std::sin(v.tc),
                            th, ct, st, hx, hy, ht, delta_safe, ki_ptr)) {
                        if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level, 2, v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                pid, static_cast<int>(placed.size()), ki);
                        }
                        active[idx] = active.back();
                        active.pop_back();
                    }
                    max_streak = std::max<uint64_t>(2048ULL, std::min<uint64_t>(250000ULL, 3ULL * active.size()));
                    if (active.size() <= 128) max_streak = std::max<uint64_t>(1024ULL, 16ULL * active.size());
                } else {
                    if constexpr (kObserve) {
                        obs.on_stage2_trial(
                            cur_vox_prop, level, active_before, idx,
                            v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                            x, y, th, ev.verdict, ev.killer_pid, -1);
                    }
                    ++streak;
                    const int killer = ev.killer_pid;
                    // Every pid < n_at_level_start already failed to eliminate voxel `v`
                    // at the current level's (hx, hy, ht, delta_safe) when `v` entered `active`.
                    if (killer >= n_at_level_start && grid.use_grid) {
                        const auto& pk = placed[killer];
                        double dxp = grid.min_img(pk.x - v.xc);
                        double dyp = grid.min_img(pk.y - v.yc);
                        VoxelKillInfo ki;
                        VoxelKillInfo* ki_ptr = kObserve ? &ki : nullptr;
                        if (invoke_voxel_killed(
                                geom, dxp, dyp,
                                v.tc, std::cos(v.tc), std::sin(v.tc),
                                pk.theta, pk.ct, pk.st, hx, hy, ht, delta_safe, ki_ptr)) {
                            if constexpr (kObserve) {
                                obs.on_stage2_voxel_deleted(
                                    level, 3, v.xc, v.yc, v.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                    killer, static_cast<int>(placed.size()), ki);
                            }
                            active[idx] = active.back();
                            active.pop_back();
                        }
                    }
                }
            }

            if (hit_undecided || active.empty()) break;

            // ----------------------------------------------------------------
            // Phase B: Anisotropic Equal-Volume Subdivision & Elimination
            // ----------------------------------------------------------------
            if (level >= task.max_voxel_levels || delta_sweep < 5e-12) {
                aborted = true;
                break;
            }

            double d_xy = std::hypot(hx, hy);
            double d_th = is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * ht));
            bool split_xy = true;
            bool split_t = !is_disk;
            if (is_disk || d_xy > 1.5 * d_th) {
                split_xy = true;
                split_t = false;
            } else if (d_th > 1.5 * d_xy) {
                split_xy = false;
                split_t = true;
            }

            double nhx = split_xy ? (0.5 * hx) : hx;
            double nhy = split_xy ? (0.5 * hy) : hy;
            double nht = split_t ? (0.5 * ht) : ht;
            double new_h_xy = std::hypot(nhx, nhy);
            double new_delta = new_h_xy + (is_disk ? 0.0 : (2.0 * r_max * std::sin(0.5 * nht)));
            double new_delta_safe = new_delta + VOXEL_SAFE_EPS;

            int mult = (split_xy ? 4 : 1) * (split_t ? 2 : 1);
            next_active.clear();
            if (active.size() * static_cast<size_t>(mult) > task.max_active_voxels) {
                next_active.reserve(std::min(task.max_active_voxels, active.size() * 2));
            } else {
                next_active.reserve(active.size() * static_cast<size_t>(mult));
            }

            double parent_search_r = 2.0 * r_max + std::hypot(hx, hy) + 1e-6;
            if constexpr (requires(const Geom& g) { g.parent_voxel_search_r(std::hypot(hx, hy), nht); }) {
                parent_search_r = geom.parent_voxel_search_r(std::hypot(hx, hy), nht);
            }
            const bool any_new_in_phase_a = (static_cast<int>(placed.size()) > n_at_level_start);
            bool cap_hit = false;

            for (const auto& pv : active) {
                grid.gather_neighbors(placed, pv.xc, pv.yc, parent_search_r, nbs);

                // Re-check parent itself ONLY against newly landed particles (pid >= n_at_level_start).
                bool have_pv_trig = false;
                double c_pv = 0.0, s_pv = 0.0;
                if (any_new_in_phase_a) {
                    bool p_dead = false;
                    int killer_par = -1;
                    VoxelKillInfo ki_par;
                    VoxelKillInfo* ki_par_ptr = kObserve ? &ki_par : nullptr;
                    if (grid.use_grid) {
                        for (int pid : nbs) {
                            if (pid < n_at_level_start) continue;
                            if (!have_pv_trig) {
                                c_pv = std::cos(pv.tc);
                                s_pv = std::sin(pv.tc);
                                have_pv_trig = true;
                            }
                            const auto& p = placed[pid];
                            double dx = grid.min_img(p.x - pv.xc);
                            double dy = grid.min_img(p.y - pv.yc);
                            if (invoke_voxel_killed(
                                    geom, dx, dy, pv.tc, c_pv, s_pv, p.theta, p.ct, p.st,
                                    hx, hy, ht, delta_safe, ki_par_ptr)) {
                                p_dead = true;
                                killer_par = pid;
                                break;
                            }
                        }
                    } else {
                        for (int pid : nbs) {
                            if (pid < n_at_level_start) continue;
                            if (!have_pv_trig) {
                                c_pv = std::cos(pv.tc);
                                s_pv = std::sin(pv.tc);
                                have_pv_trig = true;
                            }
                            const auto& p = placed[pid];
                            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim && !p_dead; ++sx) {
                                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                                    double dx = (p.x - pv.xc) + sx * grid.L;
                                    double dy = (p.y - pv.yc) + sy * grid.L;
                                    if (invoke_voxel_killed(
                                            geom, dx, dy, pv.tc, c_pv, s_pv, p.theta, p.ct, p.st,
                                            hx, hy, ht, delta_safe, ki_par_ptr)) {
                                        p_dead = true;
                                        killer_par = pid;
                                        break;
                                    }
                                }
                            }
                            if (p_dead) break;
                        }
                    }
                    if (p_dead) {
                        if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level, 4, pv.xc, pv.yc, pv.tc, hx, hy, is_disk ? (0.5 * theta_per) : ht,
                                killer_par, static_cast<int>(placed.size()), ki_par);
                        }
                        continue;
                    }
                }
                int hint = nbs.empty() ? -1 : nbs[0];

                const int n_t_ch = split_t ? 2 : 1;
                double tc_arr[2], tcos_arr[2], tsin_arr[2];
                if (split_t) {
                    tc_arr[0] = pv.tc - nht;
                    tc_arr[1] = pv.tc + nht;
                    for (int kt = 0; kt < 2; ++kt) {
                        tcos_arr[kt] = std::cos(tc_arr[kt]);
                        tsin_arr[kt] = std::sin(tc_arr[kt]);
                    }
                } else {
                    tc_arr[0] = pv.tc;
                    if (have_pv_trig) {
                        tcos_arr[0] = c_pv;
                        tsin_arr[0] = s_pv;
                    } else {
                        tcos_arr[0] = std::cos(pv.tc);
                        tsin_arr[0] = std::sin(pv.tc);
                    }
                }

                if (split_xy) {
                    const double ox[2] = {-nhx, nhx};
                    const double oy[2] = {-nhy, nhy};
                    for (int iy = 0; iy < 2; ++iy) {
                        double cy = pv.yc + oy[iy];
                        for (int ix = 0; ix < 2; ++ix) {
                            double cx = pv.xc + ox[ix];
                            for (int kt = 0; kt < n_t_ch; ++kt) {
                                VoxelKillInfo ki_ch;
                                VoxelKillInfo* ki_ch_ptr = kObserve ? &ki_ch : nullptr;
                                if (!check_voxel_killed_by_list_geom(
                                        geom, grid, placed, nbs,
                                        cx, cy, tc_arr[kt], tcos_arr[kt], tsin_arr[kt],
                                        nhx, nhy, nht, new_delta_safe, hint, ki_ch_ptr)) {
                                    next_active.push_back({cx, cy, tc_arr[kt]});
                                    if (next_active.size() > task.max_active_voxels) {
                                        cap_hit = true;
                                        break;
                                    }
                                } else if constexpr (kObserve) {
                                    obs.on_stage2_voxel_deleted(
                                        level + 1, 5, cx, cy, tc_arr[kt], nhx, nhy,
                                        is_disk ? (0.5 * theta_per) : nht,
                                        hint, static_cast<int>(placed.size()), ki_ch);
                                }
                            }
                            if (cap_hit) break;
                        }
                        if (cap_hit) break;
                    }
                } else {
                    for (int kt = 0; kt < n_t_ch; ++kt) {
                        VoxelKillInfo ki_ch;
                        VoxelKillInfo* ki_ch_ptr = kObserve ? &ki_ch : nullptr;
                        if (!check_voxel_killed_by_list_geom(
                                geom, grid, placed, nbs,
                                pv.xc, pv.yc, tc_arr[kt], tcos_arr[kt], tsin_arr[kt],
                                nhx, nhy, nht, new_delta_safe, hint, ki_ch_ptr)) {
                            next_active.push_back({pv.xc, pv.yc, tc_arr[kt]});
                            if (next_active.size() > task.max_active_voxels) {
                                cap_hit = true;
                                break;
                            }
                        } else if constexpr (kObserve) {
                            obs.on_stage2_voxel_deleted(
                                level + 1, 5, pv.xc, pv.yc, tc_arr[kt], nhx, nhy,
                                is_disk ? (0.5 * theta_per) : nht,
                                hint, static_cast<int>(placed.size()), ki_ch);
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
            cell_fraction /= mult;
            hx = nhx;
            hy = nhy;
            ht = nht;
            delta_sweep = new_delta;
            delta_safe = new_delta_safe;
            ++level;
            if (active.size() > peak_vox) peak_vox = active.size();
        }

        auto t_vox_end = std::chrono::steady_clock::now();
        res.voxel_inserted = static_cast<int>(placed.size()) - res.prefill_accepted;
        res.final_accepted = static_cast<int>(placed.size());
        res.final_coverage = static_cast<double>(placed.size()) / area_box;
        res.voxel_proposals = vox_props;
        res.voxel_wall_s = std::chrono::duration<double>(t_vox_end - t_vox_start).count();
        res.surviving_voxels = active.size();
        double vox_vol = (2.0 * hx) * (2.0 * hy) * (is_disk ? theta_per : (2.0 * ht));
        double tot_vol = area_box * theta_per;
        res.residual_voxel_fraction = active.empty() ? 0.0 : (static_cast<double>(active.size()) * vox_vol / tot_vol);
        res.peak_voxels = peak_vox;
        res.final_voxel_level = level;
        if (hit_undecided) {
            res.endpoint_status = "undecided_geometry";
        } else {
            res.endpoint_status = (!aborted && active.empty()) ? "voxel_eliminated_fp64" : "voxel_incomplete";
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Periodic overlap audit using the original pair predicate
    // ------------------------------------------------------------------------
    if (task.verify_overlap) {
        int ov = 0;
        int und = 0;
        double max_pd = -1e9;
        const int n = static_cast<int>(placed.size());
        const double rmax2_sq = (2.0 * r_max) * (2.0 * r_max);
        const int plim = grid.use_grid ? 0 : grid.periodic_lim;

        if (grid.use_grid) {
            planar_rsa::detail::periodic_candidates(placed, L, rmax2_sq,
                [&](const auto& a, const auto& b) {
                    double dx = grid.min_img(b.x - a.x);
                    double dy = grid.min_img(b.y - a.y);
                    if (dx * dx + dy * dy >= rmax2_sq) return;
                    const PairAuditResult ar = geom.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
                    if (ar.verdict == PairVerdict::Overlap) ++ov;
                    else if (ar.verdict == PairVerdict::Undecided) ++und;
                    if (ar.metric > max_pd) max_pd = ar.metric;
                });
        } else {
            for (int i = 0; i < n; ++i) {
                const auto& a = placed[i];
                for (int j = i; j < n; ++j) {
                    const auto& b = placed[j];
                    for (int sx = -plim; sx <= plim; ++sx) {
                        for (int sy = -plim; sy <= plim; ++sy) {
                            if (i == j && sx == 0 && sy == 0) continue;
                            double dx = (b.x - a.x) + sx * L;
                            double dy = (b.y - a.y) + sy * L;
                            if (dx * dx + dy * dy >= rmax2_sq) continue;
                            const PairAuditResult ar = geom.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
                            if (ar.verdict == PairVerdict::Overlap) ++ov;
                            else if (ar.verdict == PairVerdict::Undecided) ++und;
                            if (ar.metric > max_pd) max_pd = ar.metric;
                        }
                    }
                }
            }
        }
        res.overlap_pairs = ov;
        res.undecided_pairs = und;
        res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
        if (und > 0 && res.endpoint_status == "voxel_eliminated_fp64") {
            res.endpoint_status = "undecided_geometry";
        }
    }

    if (res.endpoint_status == "voxel_eliminated_fp64" && res.overlap_pairs <= 0)
        observe_through(std::numeric_limits<long double>::infinity());
    else if (!hit_undecided)
        observe_through(count.wait_ld);

    if (task.dump_poses) {
        res.poses = std::move(placed);
    }

    auto t_end = std::chrono::steady_clock::now();
    res.total_wall_s = std::chrono::duration<double>(t_end - t_start).count();
    return res;
}

} // namespace detail

// Dispatch once per simulation, outside the trial loops. Custom geometry
// adapters retain all three collision outcomes, including Undecided.
template <class Geom, class Observer = NoopObserver>
inline SimResult run_rsa_engine(const Geom& geom, const SimTask& task, Observer&& obs = NoopObserver{}) {
    if constexpr (std::is_same_v<Geom, ShapeDefGeom>) {
        if (geom.is_centered_disk() && geom.r_in() == geom.r_max())
            return detail::run_engine<true>(geom, task, std::forward<Observer>(obs));
    }
    return detail::run_engine<false>(geom, task, std::forward<Observer>(obs));
}

inline SimResult run_single_task(const ShapeDef& sh, const SimTask& task) {
    return run_rsa_engine(ShapeDefGeom{sh}, task);
}

} // namespace sphero_rsa
