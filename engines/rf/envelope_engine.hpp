#pragma once

// Adaptive sampling for particles with a continuous rotation coordinate.
// Each retained box bounds part of the accessible pose space. After a
// rejection we may split the box, or discard it if geometry rules out
// every pose. A work limit leaves the box unresolved.
// See the geometry adapters for the shape-specific decisions.

#include "physics.hpp"
#include "spatial_index.hpp"
#include "../disk_rf/bucket_sampler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rf {

template <class Adapter>
class AdaptiveEnvelopeSolver {
public:
    using PlacedPose = typename Adapter::PlacedPose;
    using ProbeState = typename Adapter::ProbeState;

    explicit AdaptiveEnvelopeSolver(Adapter adapter) : adapter_(std::move(adapter)) {}

    void init(const SolverConfig& cfg) {
        L_ = cfg.L;
        half_L_ = 0.5 * L_;
        area_box_ = L_ * L_;
        r_max_ = adapter_.r_max();
        r_core_max_ = adapter_.r_core_max();
        r_in_ = adapter_.r_in();
        theta_per_ = adapter_.theta_period();
        is_disk_ = adapter_.is_centered_disk();
        max_levels_ = std::min(cfg.max_subdiv_levels, 126);
        max_active_ = cfg.max_active_cells;
        split_misses_fine_ = std::max(1, cfg.split_misses_fine);
        prune_trigger_ = std::max<size_t>(4096, cfg.prune_trigger_cells);

        rng_ = Rng64(cfg.seed ^ 0xA5A5A5A55A5A5A5AULL);
        clock_rng_ = Rng64(cfg.seed ^ 0x5A5A5A5AA5A5A5A5ULL);
        ncache_ = NormalCache{};

        placed_.clear();
        peak_live_cells_ = live_cells_ = 0;

        fallback_reason_.clear();
        if (adapter_.is_extreme_scale()) {
            fallback_reason_ = "extreme_scale";
            return;
        }
        if (!(L_ > 0.0) || !std::isfinite(L_) || !(theta_per_ > 0.0)) {
            fallback_reason_ = "invalid_domain";
            return;
        }
        if (2.0 * r_in_ >= L_) {
            degenerate_empty_ = true;
            return;
        }
        degenerate_empty_ = false;

        adapter_.on_solver_init(L_, max_levels_);

        // Choose root spatial cell width h0: fine enough for O(1) inscribed-disk &
        // material-ball column kills, coarse enough for tiny O(L^2) root init.
        double target_h0 = (r_in_ > 0.25)
            ? std::clamp(0.65 * r_in_, 0.25, 0.55)
            : std::clamp(0.45 * r_max_, 0.25, 0.55);
        if (target_h0 > 0.5 * L_) target_h0 = 0.5 * L_;
        const double root_side = std::max(2.0, std::floor(L_ / target_h0));
        if (root_side * root_side > std::numeric_limits<int>::max() ||
            max_active_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
            fallback_reason_ = "index_range";
            return;
        }
        if (root_side * root_side > static_cast<double>(max_active_)) {
            fallback_reason_ = "max_active_cells";
            live_cells_ = static_cast<uint64_t>(root_side * root_side);
            return;
        }
        placed_.reserve(static_cast<size_t>(0.65 * area_box_) + 64);
        nx_ = static_cast<int>(root_side);
        ny_ = nx_;
        h0_ = L_ / static_cast<double>(nx_);
        inv_h0_ = static_cast<double>(nx_) / L_;
        hx0_ = 0.5 * h0_;
        ht0_ = is_disk_ ? 0.0 : (0.5 * theta_per_);
        mu0_ = h0_ * h0_; // normalized orientation measure = 1 => root measure = h0^2

        // Initialize Sterbenz-exact periodic neighbor grid
        const double search_cutoff = 2.0 * r_max_ + std::hypot(hx0_, hx0_) + 1e-4;
        grid_.init(L_, search_cutoff, static_cast<size_t>(0.65 * area_box_) + 64);

        // Precompute 1D half-width tables & 2D hypot table (eliminates hot-loop libm hypot/sin!)
        lt0_ = 0;
        for (int k = 0; k < kMaxDim; ++k) {
            hx_tbl_[k] = std::ldexp(hx0_, -k);
            ht_tbl_[k] = is_disk_ ? 0.0 : std::ldexp(ht0_, -k);
            dth_tbl_[k] = is_disk_ ? 0.0 : (2.0 * r_max_ * std::sin(0.5 * std::min(ht_tbl_[k], disk_rf::kPi)));
            dth_core_tbl_[k] = is_disk_ ? 0.0 : (2.0 * r_core_max_ * std::sin(0.5 * std::min(ht_tbl_[k], disk_rf::kPi)));
            red_t_tbl_[k] = is_disk_
                ? -1.0
                : (2.0 * r_core_max_ * (std::sin(0.5 * std::min(ht_tbl_[k], disk_rf::kPi)) -
                                        std::sin(0.25 * std::min(ht_tbl_[k], disk_rf::kPi))));
        }
        for (int lx = 0; lx < kMaxDim; ++lx) {
            for (int ly = 0; ly < kMaxDim; ++ly) {
                hxy_tbl_[lx][ly] = std::hypot(hx_tbl_[lx], hx_tbl_[ly]);
            }
        }

        // Precompute (cos(tc), sin(tc)) for lt <= kMaxTrigLevel (32 KiB L1-resident)
        trig_ct_.resize(1ULL << (kMaxTrigLevel + 1));
        trig_st_.resize(1ULL << (kMaxTrigLevel + 1));
        for (int lt = 0; lt <= kMaxTrigLevel; ++lt) {
            const uint32_t cnt = 1u << lt;
            const double dt = theta_per_ / static_cast<double>(cnt);
            const size_t base = static_cast<size_t>(cnt);
            for (uint32_t ti = 0; ti < cnt; ++ti) {
                const double tc = (static_cast<double>(ti) + 0.5) * dt;
                trig_ct_[base + ti] = std::cos(tc);
                trig_st_[base + ti] = std::sin(tc);
            }
        }

        // Initialize root columns & root cells
        const int n_cols = nx_ * ny_;
        col_head_.assign(static_cast<size_t>(n_cols), -1);
        col_live_.assign(static_cast<size_t>(n_cols), 1);
        const uint8_t init_touched = (!grid_.single_image() && 2.0 * r_max_ >= L_) ? 1 : 0;
        col_touched_.assign(static_cast<size_t>(n_cols), init_touched);

        cells_.clear();
        cells_.resize(static_cast<size_t>(n_cols));
        free_cell_ = -1;
        live_cells_ = static_cast<uint64_t>(n_cols);
        peak_live_cells_ = live_cells_;

        sampler_.init(static_cast<size_t>(n_cols), mu0_);
        for (int iy = 0; iy < ny_; ++iy) {
            const double yc = (iy + 0.5) * h0_;
            for (int ix = 0; ix < nx_; ++ix) {
                const int col = iy * nx_ + ix;
                Cell& c = cells_[static_cast<size_t>(col)];
                c.xc = (ix + 0.5) * h0_;
                c.yc = yc;
                c.tc = 0.5 * theta_per_;
                c.col = col;
                c.col_prev = -1;
                c.col_next = -1;
                c.checked_pid = 0;
                c.hint_killer = -1;
                c.t_idx = 0;
                c.lx = 0;
                c.ly = 0;
                c.lt = 0;
                c.set_alive_and_misses(true, 0);
                col_head_[static_cast<size_t>(col)] = col;
            }
        }

        nbs_scratch_.reserve(64);
        envelope_draws_ = 0;
        clean_accepts_ = 0;
        dirty_accepts_ = 0;
        lazy_cell_kills_ = 0;
        column_inscribed_kills_ = 0;
        ball_cell_kills_ = 0;
        corner_cell_kills_ = 0;
        multi_owner_kills_ = 0;
        local_prove_kills_ = 0;
        prune_passes_ = 0;
        point_rejects_ = 0;
        cell_splits_ = 0;
        child_pruned_ = 0;
    }

    // Legacy 5-argument init overload for compatibility with existing test harnesses.
    void init(double L, uint64_t seed, int max_levels = 120, size_t max_active = 2000000, int split_misses_fine = 2) {
        SolverConfig cfg;
        cfg.L = L;
        cfg.seed = seed;
        cfg.max_subdiv_levels = max_levels;
        cfg.max_active_cells = max_active;
        cfg.split_misses_fine = split_misses_fine;
        init(cfg);
    }

    void place_external_pose(double x, double y, double theta) {
        const double wx = wrap_periodic(x, L_);
        const double wy = wrap_periodic(y, L_);
        const double wt = wrap_periodic(theta, theta_per_);
        place_particle(adapter_.make_placed(wx, wy, wt));
    }

    struct ReplayOutcome {
        bool in_envelope = false;
        bool clean_col = false;
        bool killed_lazily = false;
        bool accepted = false;
        bool error = false;
        PairVerdict verdict = PairVerdict::Overlap;
    };

    // Exact-stream coupling helper: feeds an externally generated raw uniform
    // proposal (x, y, theta) directly through THIS solver's live envelope,
    // lazy/multi-owner/corner/local-prove/split elimination cascade, and
    // Sterbenz collision kernel, so an independent naive serial RSA reference
    // can assert 0 false deletions and 0 collision mismatches on the EXACT
    // same proposal stream.
    ReplayOutcome replay_external_proposal(double x, double y, double theta, bool allow_stage1_grid_only = false) {
        ReplayOutcome ro;
        const double px = wrap_periodic(x, L_);
        const double py = wrap_periodic(y, L_);
        const double pt = wrap_periodic(theta, theta_per_);

        if (allow_stage1_grid_only) {
            ro.in_envelope = true;
            adapter_.init_probe(px, py, pt, probe_scratch_);
            int killer_pid = -1;
            ro.verdict = evaluate_probe_direct(probe_scratch_, -1, killer_pid);
            if (ro.verdict == PairVerdict::Disjoint) {
                place_particle_grid_only(adapter_.finalize_probe(probe_scratch_));
                ro.accepted = true;
            }
            return ro;
        }

        const int ix = std::clamp(static_cast<int>(px * inv_h0_), 0, nx_ - 1);
        const int iy = std::clamp(static_cast<int>(py * inv_h0_), 0, ny_ - 1);
        const int col = iy * nx_ + ix;

        int cid = -1;
        const double eps_xy = 64.0 * std::numeric_limits<double>::epsilon() * (1.0 + L_);
        const double eps_t = 64.0 * std::numeric_limits<double>::epsilon() * (1.0 + theta_per_);
        for (int c = col_head_[static_cast<size_t>(col)]; c != -1; c = cells_[static_cast<size_t>(c)].col_next) {
            const Cell& cell = cells_[static_cast<size_t>(c)];
            const double hx = hx_tbl_[cell.lx];
            const double hy = hx_tbl_[cell.ly];
            const double ht = is_disk_ ? theta_per_ : ht_tbl_[cell.lt];
            if (std::abs(px - cell.xc) <= hx + eps_xy &&
                std::abs(py - cell.yc) <= hy + eps_xy &&
                (is_disk_ || std::abs(pt - cell.tc) <= ht + eps_t)) {
                cid = c;
                break;
            }
        }
        if (cid < 0) {
            ro.in_envelope = false;
            return ro;
        }
        ro.in_envelope = true;

        const Cell cur = cells_[static_cast<size_t>(cid)];
        const double hx = hx_tbl_[cur.lx];
        const double hy = hx_tbl_[cur.ly];
        const double ht = is_disk_ ? 0.0 : ht_tbl_[cur.lt];

        if (!col_touched_[static_cast<size_t>(cur.col)]) {
            ro.clean_col = true;
            ro.verdict = PairVerdict::Disjoint;
            ro.accepted = true;
            place_particle(adapter_.make_placed(px, py, pt));
            return ro;
        }

        const int level = static_cast<int>(cur.lx) + static_cast<int>(cur.ly) + static_cast<int>(cur.lt);
        const int rel_level = level - lt0_;
        const double c_guard = center_guard(level);
        const double d_safe = cell_delta_safe(cur.lx, cur.ly, cur.lt, c_guard);
        const int cur_n_placed = static_cast<int>(placed_.size());

        if (cur.checked_pid < cur_n_placed && adapter_.can_kill_level(hx, hy, ht, d_safe)) {
            const int gcell = grid_.cell_index(cur.xc, cur.yc);
            if (grid_.cell_max_pid(gcell) >= cur.checked_pid) {
                double c_t, s_t;
                cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
                if (is_cell_killed_direct(cur, gcell, c_t, s_t, hx, hy, ht, d_safe, c_guard, cur.checked_pid)) {
                    remove_cell(cid);
                    ++lazy_cell_kills_;
                    ro.killed_lazily = true;
                    ro.verdict = PairVerdict::Overlap;
                    return ro;
                }
            }
            cells_[static_cast<size_t>(cid)].checked_pid = cur_n_placed;
        }

        adapter_.init_probe(px, py, pt, probe_scratch_);
        int killer_pid = -1;
        ro.verdict = evaluate_probe_direct(probe_scratch_, cur.hint_killer, killer_pid);
        if (ro.verdict == PairVerdict::Undecided) {
            ro.error = true;
            return ro;
        }
        if (ro.verdict == PairVerdict::Disjoint) {
            ro.accepted = true;
            place_particle(adapter_.finalize_probe(probe_scratch_));
            return ro;
        }

        // Exercise the exact same blocking/splitting/multi-owner/corner/local-prove path as solve().
        ++point_rejects_;
        auto& cell_ref = cells_[static_cast<size_t>(cid)];
        const int prev_killer = cell_ref.hint_killer;
        const bool two_owner_hit = (prev_killer >= 0 && killer_pid >= 0 && killer_pid != prev_killer);
        if (killer_pid >= 0) cell_ref.hint_killer = killer_pid;
        const uint8_t new_misses = std::min<uint8_t>(127, static_cast<uint8_t>(cell_ref.misses() + 1));
        cell_ref.set_alive_and_misses(true, new_misses);

        const bool can_kill = adapter_.can_kill_level(hx, hy, ht, d_safe);
        if (two_owner_hit && can_kill && rel_level >= 2) {
            double c_t, s_t;
            cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
            if (adapter_.fast_two_owner_covers(
                    grid_, placed_[static_cast<size_t>(prev_killer)], placed_[static_cast<size_t>(killer_pid)],
                    cur.xc, cur.yc, cur.tc, c_t, s_t, hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                remove_cell(cid);
                ++multi_owner_kills_;
                return ro;
            }
        }
        const int thresh = can_kill ? split_misses_fine_ : 1;
        if (static_cast<int>(new_misses) >= thresh) {
            const double search_r = 2.0 * r_max_ + hxy_tbl_[cur.lx][cur.ly] + 1e-4;
            grid_.gather_neighbors(placed_, cur.xc, cur.yc, search_r, nbs_scratch_);
            if (can_kill && (rel_level >= 4 || two_owner_hit)) {
                double c_t, s_t;
                cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
                if (adapter_.corner_owner_covers(
                        grid_, placed_, nbs_scratch_, cur.xc, cur.yc, cur.tc, c_t, s_t,
                        hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                    remove_cell(cid);
                    ++corner_cell_kills_;
                    return ro;
                }
                if (adapter_.multi_owner_covers(
                        grid_, placed_, nbs_scratch_, cur.xc, cur.yc, cur.tc, c_t, s_t,
                        hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                    remove_cell(cid);
                    ++multi_owner_kills_;
                    return ro;
                }
                if (rel_level >= 10) {
                    int budget = 15;
                    if (local_prove_box(
                            cur.xc, cur.yc, cur.tc, hx, hy, ht, c_guard, nbs_scratch_, budget, 0, 6)) {
                        remove_cell(cid);
                        ++local_prove_kills_;
                        return ro;
                    }
                }
            }
            std::string split_err;
            (void)split_cell(cid, nbs_scratch_, killer_pid, split_err);
        }
        return ro;
    }

    bool trigger_stage2_seed() { return seed_stage2_envelope_after_prefill(); }
    void force_prune_dead_cells() { prune_dead_cells(); }
    uint64_t live_cells_count() const noexcept { return live_cells_; }
    uint64_t corner_kills_count() const noexcept { return corner_cell_kills_; }
    uint64_t multi_owner_kills_count() const noexcept { return multi_owner_kills_; }
    uint64_t local_prove_kills_count() const noexcept { return local_prove_kills_; }

    StepOutcome sample_next_step(bool track_clock, bool commit_particle, StepClockAccum* carry_clk = nullptr) {
        StepOutcome out;
        if (!fallback_reason_.empty()) {
            out.error = true;
            out.error_status = "fallback_" + fallback_reason_;
            out.detail_reason = fallback_reason_;
            return out;
        }
        if (degenerate_empty_) return out;

        StepClockAccum local_clk;
        StepClockAccum& clk = carry_clk ? *carry_clk : local_clk;

        while (true) {
            const double V_tot = sampler_.total_envelope();
            if (!(V_tot > 0.0) || sampler_.empty()) {
                out.accepted = false;
                return out;
            }

            if (track_clock) {
                clk.record_envelope_draw(V_tot, area_box_, clock_rng_);
            }

            ++envelope_draws_;
            int cid = -1;
            double v_ceil = 0.0, u_w = 0.0;
            if (!sampler_.sample_envelope_unbiased(rng_, cid, v_ceil, u_w)) {
                out.accepted = false;
                return out;
            }

            const Cell cur = cells_[static_cast<size_t>(cid)];
            const double hx = hx_tbl_[cur.lx];
            const double hy = hx_tbl_[cur.ly];
            const double ht = is_disk_ ? 0.0 : ht_tbl_[cur.lt];

            // Fast clean-cell path: NO placed particle within 2*r_max of this root column => 0 checks.
            if (!col_touched_[static_cast<size_t>(cur.col)]) {
                const double px = wrap_periodic(cur.xc + (2.0 * rng_.uniform01() - 1.0) * hx, L_);
                const double py = wrap_periodic(cur.yc + (2.0 * rng_.uniform01() - 1.0) * hy, L_);
                const double pt = is_disk_
                    ? (rng_.uniform01() * theta_per_)
                    : wrap_periodic(cur.tc + (2.0 * rng_.uniform01() - 1.0) * ht, theta_per_);
                ++clean_accepts_;
                if (commit_particle) place_particle(adapter_.make_placed(px, py, pt));
                out.accepted = true;
                out.x = px;
                out.y = py;
                out.theta = pt;
                finish_accept_clock(out, clk, track_clock);
                return out;
            }

            const int level = static_cast<int>(cur.lx) + static_cast<int>(cur.ly) + static_cast<int>(cur.lt);
            const int rel_level = level - lt0_;
            const double c_guard = center_guard(level);
            const double d_safe = cell_delta_safe(cur.lx, cur.ly, cur.lt, c_guard);
            const int cur_n_placed = static_cast<int>(placed_.size());

            // 1. O(1) freshness-gated lazy conservative cell elimination
            if (cur.checked_pid < cur_n_placed && adapter_.can_kill_level(hx, hy, ht, d_safe)) {
                const int gcell = grid_.cell_index(cur.xc, cur.yc);
                if (grid_.cell_max_pid(gcell) >= cur.checked_pid) {
                    double c_t, s_t;
                    cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
                    if (is_cell_killed_direct(cur, gcell, c_t, s_t, hx, hy, ht, d_safe, c_guard, cur.checked_pid)) {
                        remove_cell(cid);
                        ++lazy_cell_kills_;
                        continue;
                    }
                }
                cells_[static_cast<size_t>(cid)].checked_pid = cur_n_placed;
            }

            // 2. Exact continuous point test streaming directly over Sterbenz NeighborGrid
            const double px = wrap_periodic(cur.xc + (2.0 * rng_.uniform01() - 1.0) * hx, L_);
            const double py = wrap_periodic(cur.yc + (2.0 * rng_.uniform01() - 1.0) * hy, L_);
            const double pt = is_disk_
                ? (rng_.uniform01() * theta_per_)
                : wrap_periodic(cur.tc + (2.0 * rng_.uniform01() - 1.0) * ht, theta_per_);

            adapter_.init_probe(px, py, pt, probe_scratch_);
            int killer_pid = -1;
            const PairVerdict v = evaluate_probe_direct(probe_scratch_, cur.hint_killer, killer_pid);

            if (v == PairVerdict::Undecided) {
                out.error = true;
                out.error_status = "undecided_geometry";
                out.detail_reason = "undecided_pair_collision";
                return out;
            }
            if (v == PairVerdict::Disjoint) {
                ++dirty_accepts_;
                if (commit_particle) place_particle(adapter_.finalize_probe(probe_scratch_));
                out.accepted = true;
                out.x = px;
                out.y = py;
                out.theta = pt;
                finish_accept_clock(out, clk, track_clock);
                return out;
            }

            // 3. Blocked proposal in envelope (already counted in clk!)
            ++point_rejects_;
            auto& cell_ref = cells_[static_cast<size_t>(cid)];
            const int prev_killer = cell_ref.hint_killer;
            const bool two_owner_hit = (prev_killer >= 0 && killer_pid >= 0 && killer_pid != prev_killer);
            if (killer_pid >= 0) cell_ref.hint_killer = killer_pid;
            const uint8_t new_misses = std::min<uint8_t>(127, static_cast<uint8_t>(cell_ref.misses() + 1));
            cell_ref.set_alive_and_misses(true, new_misses);

            const bool can_kill = adapter_.can_kill_level(hx, hy, ht, d_safe);
            const int thresh = can_kill ? split_misses_fine_ : 1;

            // Fast O(1) 2-owner pair escape test when two distinct blockers hit this cell.
            if (two_owner_hit && can_kill && rel_level >= 6) {
                double c_t, s_t;
                cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
                if (adapter_.fast_two_owner_covers(
                        grid_, placed_[static_cast<size_t>(prev_killer)], placed_[static_cast<size_t>(killer_pid)],
                        cur.xc, cur.yc, cur.tc, c_t, s_t, hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                    remove_cell(cid);
                    ++multi_owner_kills_;
                    continue;
                }
            }

            if (static_cast<int>(new_misses) >= thresh) {
                const double search_r = 2.0 * r_max_ + hxy_tbl_[cur.lx][cur.ly] + 1e-4;
                grid_.gather_neighbors(placed_, cur.xc, cur.yc, search_r, nbs_scratch_);

                // 3a. Heavy multi-owner & 4-corner cover ONLY when genuinely congested or deep.
                const uint32_t clive = col_live_[static_cast<size_t>(cur.col)];
                const uint32_t congest_th = std::max<uint32_t>(48u, 2u * (1u << lt0_));
                const bool want_strong_cover = can_kill && (
                    clive >= congest_th ||
                    rel_level >= 22 ||
                    (two_owner_hit && (clive >= congest_th / 2u || rel_level >= 16))
                );
                if (want_strong_cover) {
                    double c_t, s_t;
                    cell_trig(cur.lt, cur.t_idx, cur.tc, c_t, s_t);
                    if (adapter_.corner_owner_covers(
                            grid_, placed_, nbs_scratch_, cur.xc, cur.yc, cur.tc, c_t, s_t,
                            hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                        remove_cell(cid);
                        ++corner_cell_kills_;
                        continue;
                    }
                    if (adapter_.multi_owner_covers(
                            grid_, placed_, nbs_scratch_, cur.xc, cur.yc, cur.tc, c_t, s_t,
                            hx, hy, ht, c_guard, cur.lt, cur.t_idx)) {
                        remove_cell(cid);
                        ++multi_owner_kills_;
                        continue;
                    }
                    if (rel_level >= 28 || clive >= congest_th * 2u) {
                        int budget = 15;
                        if (local_prove_box(
                                cur.xc, cur.yc, cur.tc, hx, hy, ht, c_guard, nbs_scratch_, budget, 0, 6)) {
                            remove_cell(cid);
                            ++local_prove_kills_;
                            continue;
                        }
                    }
                }

                // 3b. Bounded-memory global dead-cell pruning backstop before memory grows large
                if (live_cells_ >= prune_trigger_) {
                    prune_dead_cells();
                    if (!cells_[static_cast<size_t>(cid)].alive()) continue;
                    grid_.gather_neighbors(placed_, cur.xc, cur.yc, search_r, nbs_scratch_);
                }

                // 3c. Lazy 1-axis greedy binary split (2 children, exact power-of-2 bucket)
                std::string split_err;
                if (!split_cell(cid, nbs_scratch_, killer_pid, split_err)) {
                    // Last-resort intensive local proof on this cell before declaring incomplete.
                    int budget = 63;
                    if (local_prove_box(
                            cur.xc, cur.yc, cur.tc, hx, hy, ht, c_guard, nbs_scratch_, budget, 0, 12)) {
                        remove_cell(cid);
                        ++local_prove_kills_;
                        continue;
                    }
                    // Try one full prune pass if cap was hit
                    if (split_err == "max_active_cells") {
                        prune_dead_cells();
                        if (!cells_[static_cast<size_t>(cid)].alive()) continue;
                        grid_.gather_neighbors(placed_, cur.xc, cur.yc, search_r, nbs_scratch_);
                        if (split_cell(cid, nbs_scratch_, killer_pid, split_err)) continue;
                    }
                    out.error = true;
                    out.error_status = "envelope_incomplete";
                    out.detail_reason = split_err;
                    return out;
                }
            }
        }
    }

    SolverResult solve(const SolverConfig& cfg) {
        auto t0 = std::chrono::steady_clock::now();
        init(cfg);
        auto t_init_end = std::chrono::steady_clock::now();

        SolverResult res;
        res.shape_id = adapter_.id();
        res.engine_path = "general_adaptive_envelope";
        res.L = cfg.L;
        res.seed = cfg.seed;
        res.theta_period = theta_per_;
        res.init_wall_s = std::chrono::duration<double>(t_init_end - t0).count();

        if (!fallback_reason_.empty()) {
            res.endpoint_status = fallback_reason_ == "max_active_cells" ?
                "envelope_incomplete" : "fallback_" + fallback_reason_;
            res.remaining_live_cells = live_cells_;
            // These runs stop before the first particle is accepted.
            res.overlap_pairs = 0;
            res.needs_fallback = true;
            res.fallback_reason = fallback_reason_;
            res.total_wall_s = res.init_wall_s;
            return res;
        }

        std::vector<double> miles = cfg.tau_milestones;
        std::sort(miles.begin(), miles.end());
        size_t next_mile = 0;

        if (cfg.dump_events && cfg.track_clock) {
            res.events.reserve(static_cast<size_t>(0.65 * area_box_) + 64);
        }

        long double cur_tau_ld = 0.0L;
        long double tot_wait_ld = 0.0L;
        uint64_t tot_wait_u64 = 0;
        bool wait_u64_ovf = false;
        bool clock_fp64_ovf = false;
        std::string status = "exact_envelope_saturated";

        auto record_clock_accept = [&](const StepOutcome& step) {
            if (!cfg.track_clock) return;
            const long double next_tau_ld = cur_tau_ld + step.delta_tau_ld;
            const int prev_n = static_cast<int>(placed_.size()) - 1;
            while (next_mile < miles.size() && static_cast<long double>(miles[next_mile]) < next_tau_ld) {
                res.tau_curve.push_back({miles[next_mile], static_cast<double>(prev_n) / area_box_});
                ++next_mile;
            }
            cur_tau_ld = next_tau_ld;
            tot_wait_ld += step.wait_ld;
            if (step.wait_u64_overflow) {
                wait_u64_ovf = true;
                tot_wait_u64 = std::numeric_limits<uint64_t>::max();
            } else if (!wait_u64_ovf) {
                if (std::numeric_limits<uint64_t>::max() - tot_wait_u64 < step.wait_u64) {
                    wait_u64_ovf = true;
                    tot_wait_u64 = std::numeric_limits<uint64_t>::max();
                } else {
                    tot_wait_u64 += step.wait_u64;
                }
            }
            if (!std::isfinite(static_cast<double>(cur_tau_ld)) ||
                !std::isfinite(static_cast<double>(tot_wait_ld))) {
                clock_fp64_ovf = true;
            }
            if (cfg.dump_events) {
                res.events.push_back(StepEvent{
                    step.x, step.y, step.theta, step.wait_trials, step.delta_tau,
                    static_cast<double>(cur_tau_ld), step.wait_u64, step.wait_u64_overflow});
            }
        };

        // Optional Stage 1: Exact deterministic-count uniform Poisson prefill followed by
        // conservative initial 3D grid seeding. Carries trailing rejected count `carry_clk`
        // into the next phase so they contribute to the first waiting time.
        StepClockAccum carry_clk;
        const double auto_tau = (max_active_ < 32768) ? 0.0 : adapter_.default_prefill_tau(L_);
        const double pre_tau = (cfg.tau_prefill < 0.0) ? auto_tau : cfg.tau_prefill;
        if (!degenerate_empty_ && pre_tau > 0.0 && grid_.single_image()) {
            const uint64_t target_props = static_cast<uint64_t>(std::llround(pre_tau * area_box_));
            bool hit_undecided = false;
            for (uint64_t prop = 0; prop < target_props; ++prop) {
                if (cfg.track_clock) {
                    carry_clk.wait_ld += 1.0L;
                    if (!carry_clk.wait_u64_overflow) {
                        if (carry_clk.wait_u64 == std::numeric_limits<uint64_t>::max()) {
                            carry_clk.wait_u64_overflow = true;
                        } else {
                            ++carry_clk.wait_u64;
                        }
                    }
                }
                ++envelope_draws_;
                const double px = rng_.uniform01() * L_;
                const double py = rng_.uniform01() * L_;
                const double pt = rng_.uniform01() * theta_per_;
                adapter_.init_probe(px, py, pt, probe_scratch_);
                int killer_pid = -1;
                const PairVerdict v = evaluate_probe_direct(probe_scratch_, -1, killer_pid);
                if (v == PairVerdict::Undecided) {
                    status = "undecided_geometry";
                    res.needs_fallback = true;
                    res.fallback_reason = "undecided_stage1_collision";
                    hit_undecided = true;
                    break;
                }
                if (v == PairVerdict::Disjoint) {
                    ++dirty_accepts_;
                    place_particle_grid_only(adapter_.finalize_probe(probe_scratch_));
                    StepOutcome st;
                    st.accepted = true;
                    st.x = px; st.y = py; st.theta = pt;
                    finish_accept_clock(st, carry_clk, cfg.track_clock);
                    record_clock_accept(st);
                    carry_clk.reset();
                } else {
                    ++point_rejects_;
                }
            }
            if (!hit_undecided) {
                if (!seed_stage2_envelope_after_prefill()) {
                    status = "envelope_incomplete";
                    res.needs_fallback = true;
                    res.fallback_reason = "max_active_cells";
                }
            }
        }

        while (status == "exact_envelope_saturated") {
            StepOutcome step = sample_next_step(cfg.track_clock, true, &carry_clk);
            carry_clk.reset();
            if (step.error) {
                status = step.error_status;
                res.needs_fallback = true;
                res.fallback_reason = step.detail_reason.empty() ? step.error_status : step.detail_reason;
                break;
            }
            if (!step.accepted) {
                break;
            }
            record_clock_accept(step);
        }

        if (cfg.track_clock && status == "exact_envelope_saturated") {
            const double fin_cov = static_cast<double>(placed_.size()) / area_box_;
            while (next_mile < miles.size()) {
                res.tau_curve.push_back({miles[next_mile], fin_cov});
                ++next_mile;
            }
        }

        auto t_solve_end = std::chrono::steady_clock::now();
        res.solve_wall_s = std::chrono::duration<double>(t_solve_end - t_init_end).count();

        // Layer-1 Independent Stage-3 periodic overlap audit
        auto t_aud_start = std::chrono::steady_clock::now();
        if (cfg.verify_overlap) {
            const OverlapAuditSummary aud = audit_placed_overlaps(
                adapter_, placed_, L_, grid_.single_image(), grid_.periodic_lim());
            res.overlap_pairs = aud.overlap_pairs;
            res.undecided_pairs = aud.undecided_pairs;
            res.max_pair_pd = aud.max_pair_pd;
            if (aud.overlap_pairs > 0 || aud.undecided_pairs > 0) {
                status = (aud.overlap_pairs > 0) ? "audit_overlap_failed" : "undecided_geometry";
                res.needs_fallback = true;
                res.fallback_reason = status;
            }
        }
        auto t_aud_end = std::chrono::steady_clock::now();

        res.endpoint_status = status;
        res.final_accepted = static_cast<int>(placed_.size());
        res.final_coverage = static_cast<double>(placed_.size()) / area_box_;
        res.audit_wall_s = std::chrono::duration<double>(t_aud_end - t_aud_start).count();
        res.total_wall_s = std::chrono::duration<double>(t_aud_end - t0).count();

        res.envelope_draws = envelope_draws_;
        res.clean_accepts = clean_accepts_;
        res.dirty_accepts = dirty_accepts_;
        res.lazy_cell_kills = lazy_cell_kills_;
        res.column_inscribed_kills = column_inscribed_kills_;
        res.ball_cell_kills = ball_cell_kills_;
        res.corner_cell_kills = corner_cell_kills_;
        res.multi_owner_kills = multi_owner_kills_;
        res.local_prove_kills = local_prove_kills_;
        res.prune_passes = prune_passes_;
        res.point_rejects = point_rejects_;
        res.cell_splits = cell_splits_;
        res.child_pruned = child_pruned_;
        res.peak_live_cells = peak_live_cells_;
        res.remaining_live_cells = live_cells_;

        res.final_tau = static_cast<double>(cur_tau_ld);
        res.total_wait_trials = static_cast<double>(tot_wait_ld);
        res.total_wait_u64 = tot_wait_u64;
        res.wait_u64_overflow = wait_u64_ovf;
        res.clock_fp64_overflow = clock_fp64_ovf;

        if (cfg.dump_poses) {
            res.poses.reserve(placed_.size());
            for (const auto& p : placed_) res.poses.push_back(Pose3{p.x, p.y, p.theta});
        }
        return res;
    }

    const std::vector<PlacedPose>& placed() const noexcept { return placed_; }

private:
    static constexpr int kMaxDim = 42;
    static constexpr int kMaxTrigLevel = 10;

    struct Cell {
        double xc = 0.0, yc = 0.0, tc = 0.0;
        int32_t col = 0;
        int32_t col_prev = -1;
        int32_t col_next = -1;
        int32_t checked_pid = 0;
        int32_t hint_killer = -1;
        uint32_t t_idx = 0;
        uint8_t lx = 0;
        uint8_t ly = 0;
        uint8_t lt = 0;
        uint8_t flags = 0; // bit 7 = alive, bits 0..6 = misses

        inline bool alive() const noexcept { return (flags & 0x80u) != 0; }
        inline uint8_t misses() const noexcept { return static_cast<uint8_t>(flags & 0x7Fu); }
        inline void set_alive_and_misses(bool al, uint8_t m) noexcept {
            flags = static_cast<uint8_t>((al ? 0x80u : 0x00u) | (m & 0x7Fu));
        }
    };

    inline double center_guard(int level) const noexcept {
        return (4.0 + static_cast<double>(level)) * std::numeric_limits<double>::epsilon() *
               (4.0 * L_ + 4.0 * kTwoPi * r_core_max_);
    }

    inline double cell_delta_safe(int lx, int ly, int lt, double c_guard) const noexcept {
        const double h_xy = hxy_tbl_[lx][ly];
        const double d_sw = h_xy + (is_disk_ ? 0.0 : dth_tbl_[lt]);
        return d_sw + c_guard + sphero_rsa::VOXEL_SAFE_EPS;
    }

    inline void place_particle_grid_only(PlacedPose p) {
        const int32_t pid = static_cast<int32_t>(placed_.size());
        const double px = p.x, py = p.y;
        placed_.push_back(std::move(p));
        grid_.insert(pid, px, py);
    }

    // Build exact conservative initial Stage-2 3D envelope after Stage-1 uniform prefill.
    // Returns false (without exceeding max_active_) if initial surviving cells exceed max_active_.
    bool seed_stage2_envelope_after_prefill() {
        const double target_dx = 0.25;
        nx_ = std::max(4, static_cast<int>(std::ceil(L_ / target_dx)));
        ny_ = nx_;
        h0_ = L_ / static_cast<double>(nx_);
        inv_h0_ = static_cast<double>(nx_) / L_;
        hx0_ = 0.5 * h0_;

        if (is_disk_) {
            lt0_ = 0;
        } else {
            const int target_nt = std::max(8, static_cast<int>(std::round(32.0 * (theta_per_ / kTwoPi))));
            int lt = 3;
            while ((1 << lt) < target_nt && lt < 5) ++lt;
            lt0_ = lt;
        }
        const int nt = 1 << lt0_;
        const double dt = theta_per_ / static_cast<double>(nt);
        const double ht_init = 0.5 * dt;
        mu0_ = (h0_ * h0_) / static_cast<double>(nt);

        for (int k = 0; k < kMaxDim; ++k) {
            hx_tbl_[k] = std::ldexp(hx0_, -k);
        }
        for (int lx = 0; lx < kMaxDim; ++lx) {
            for (int ly = 0; ly < kMaxDim; ++ly) {
                hxy_tbl_[lx][ly] = std::hypot(hx_tbl_[lx], hx_tbl_[ly]);
            }
        }

        const int n_cols = nx_ * ny_;
        col_head_.assign(static_cast<size_t>(n_cols), -1);
        col_live_.assign(static_cast<size_t>(n_cols), 0);
        col_touched_.assign(static_cast<size_t>(n_cols), 1);

        const int cur_n = static_cast<int>(placed_.size());
        const double c_guard0 = center_guard(lt0_);

        std::vector<uint32_t> killed_mask;
        const bool swept = adapter_.sweep_initial_grid(
            grid_, placed_, nx_, nt, h0_, dt, c_guard0, killed_mask);

        std::vector<Cell> survivors;
        survivors.reserve(65536);

        if (swept) {
            const uint32_t all_bits = (nt == 32) ? UINT32_MAX : ((uint32_t{1} << nt) - 1u);
            for (int iy = 0; iy < ny_; ++iy) {
                const double yc = (static_cast<double>(iy) + 0.5) * h0_;
                const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(nx_);
                for (int ix = 0; ix < nx_; ++ix) {
                    uint32_t live_bits = all_bits & ~killed_mask[row + static_cast<size_t>(ix)];
                    if (!live_bits) continue;
                    const double xc = (static_cast<double>(ix) + 0.5) * h0_;
                    const int col = iy * nx_ + ix;
                    while (live_bits) {
                        const uint32_t ti = static_cast<uint32_t>(std::countr_zero(live_bits));
                        live_bits &= (live_bits - 1u);
                        Cell ch;
                        ch.xc = xc;
                        ch.yc = yc;
                        ch.tc = (static_cast<double>(ti) + 0.5) * dt;
                        ch.col = col;
                        ch.checked_pid = cur_n;
                        ch.hint_killer = -1;
                        ch.t_idx = ti;
                        ch.lx = 0;
                        ch.ly = 0;
                        ch.lt = static_cast<uint8_t>(lt0_);
                        survivors.push_back(ch);
                    }
                }
            }
        } else {
            std::vector<uint8_t> col_dead(static_cast<size_t>(n_cols), 0);
            const double kill_r = std::max(0.0, 2.0 * r_in_ - hxy_tbl_[0][0] - c_guard0 - sphero_rsa::VOXEL_SAFE_EPS);
            const double kill_r2 = kill_r * kill_r;
            auto paint_disk = [&](double bx, double by, double r2) {
                if (!(r2 > 0.0)) return;
                const double wbx = wrap_periodic(bx, L_), wby = wrap_periodic(by, L_);
                const double rho = std::sqrt(r2);
                const int rx0 = std::clamp(static_cast<int>(wbx * inv_h0_), 0, nx_ - 1);
                const int ry0 = std::clamp(static_cast<int>(wby * inv_h0_), 0, ny_ - 1);
                const int span = std::min(static_cast<int>(std::ceil((rho + h0_) * inv_h0_)), nx_ / 2);
                for (int dy = -span; dy <= span; ++dy) {
                    int ry = ry0 + dy;
                    if (ry < 0) ry += ny_; else if (ry >= ny_) ry -= ny_;
                    const double yc = (static_cast<double>(ry) + 0.5) * h0_;
                    const double maxy = std::abs(grid_.min_img(wby, yc)) + hx0_;
                    if (maxy * maxy >= r2) continue;
                    const size_t row = static_cast<size_t>(ry) * static_cast<size_t>(nx_);
                    for (int dx = -span; dx <= span; ++dx) {
                        int rx = rx0 + dx;
                        if (rx < 0) rx += nx_; else if (rx >= nx_) rx -= nx_;
                        const double xc = (static_cast<double>(rx) + 0.5) * h0_;
                        const double maxx = std::abs(grid_.min_img(wbx, xc)) + hx0_;
                        if (maxx * maxx + maxy * maxy < r2) col_dead[row + static_cast<size_t>(rx)] = 1;
                    }
                }
            };
            for (const auto& p : placed_) {
                if (kill_r2 > 0.0) paint_disk(p.x, p.y, kill_r2);
                for (const auto& b : adapter_.full_angle_balls()) {
                    if (b.rho2 > 0.0) {
                        paint_disk(p.x + (b.x * p.ct - b.y * p.st),
                                   p.y + (b.x * p.st + b.y * p.ct), b.rho2);
                    }
                }
            }

            const double d_safe0 = cell_delta_safe(0, 0, lt0_, c_guard0);
            const double search_r = 2.0 * r_max_ + hxy_tbl_[0][0] + 1e-4;
            const bool can_kill0 = adapter_.can_kill_level(hx0_, hx0_, ht_init, d_safe0);

            for (int iy = 0; iy < ny_; ++iy) {
                const double yc = (static_cast<double>(iy) + 0.5) * h0_;
                for (int ix = 0; ix < nx_; ++ix) {
                    const int col = iy * nx_ + ix;
                    if (col_dead[static_cast<size_t>(col)]) continue;
                    const double xc = (static_cast<double>(ix) + 0.5) * h0_;
                    grid_.gather_neighbors(placed_, xc, yc, search_r, nbs_scratch_);
                    int hint = nbs_scratch_.empty() ? -1 : nbs_scratch_[0];
                    for (int ti = 0; ti < nt; ++ti) {
                        const double tc = (static_cast<double>(ti) + 0.5) * dt;
                        double c_t, s_t;
                        cell_trig(lt0_, static_cast<uint32_t>(ti), tc, c_t, s_t);
                        if (can_kill0 && is_box_killed_by_list(
                                xc, yc, tc, c_t, s_t, hx0_, hx0_, ht_init, d_safe0, c_guard0,
                                lt0_, static_cast<uint32_t>(ti), nbs_scratch_, hint)) {
                            continue;
                        }
                        Cell ch;
                        ch.xc = xc;
                        ch.yc = yc;
                        ch.tc = tc;
                        ch.col = col;
                        ch.checked_pid = cur_n;
                        ch.hint_killer = hint;
                        ch.t_idx = static_cast<uint32_t>(ti);
                        ch.lx = 0;
                        ch.ly = 0;
                        ch.lt = static_cast<uint8_t>(lt0_);
                        survivors.push_back(ch);
                    }
                }
            }
        }

        const size_t n_surv = survivors.size();
        if (n_surv > max_active_) {
            live_cells_ = static_cast<uint64_t>(n_surv);
            peak_live_cells_ = std::max(peak_live_cells_, live_cells_);
            return false;
        }
        cells_.clear();
        cells_.resize(n_surv);
        free_cell_ = -1;
        live_cells_ = static_cast<uint64_t>(n_surv);
        peak_live_cells_ = std::max(peak_live_cells_, live_cells_);
        sampler_.init(n_surv, mu0_);
        for (size_t i = 0; i < n_surv; ++i) {
            cells_[i] = survivors[i];
            link_cell_to_col(static_cast<int>(i), survivors[i].col);
        }
        return true;
    }

    inline void cell_trig(int lt, uint32_t t_idx, double tc, double& ct, double& st) const noexcept {
        if (lt <= kMaxTrigLevel) {
            const size_t slot = (1ULL << lt) + static_cast<size_t>(t_idx);
            ct = trig_ct_[slot];
            st = trig_st_[slot];
        } else {
            ct = std::cos(tc);
            st = std::sin(tc);
        }
    }

    inline void finish_accept_clock(StepOutcome& out, const StepClockAccum& clk, bool track_clock) noexcept {
        if (!track_clock) return;
        const long double dt_ld = clk.sample_delta_tau_ld(area_box_, clock_rng_, ncache_);
        out.wait_ld = clk.wait_ld;
        out.delta_tau_ld = dt_ld;
        out.wait_trials = static_cast<double>(clk.wait_ld);
        out.delta_tau = static_cast<double>(dt_ld);
        out.wait_u64 = clk.wait_u64;
        out.wait_u64_overflow = clk.wait_u64_overflow;
    }

    int alloc_cell() {
        int cid;
        if (free_cell_ != -1) {
            cid = free_cell_;
            free_cell_ = cells_[static_cast<size_t>(cid)].col_next;
        } else {
            cid = static_cast<int>(cells_.size());
            cells_.push_back(Cell{});
        }
        ++live_cells_;
        if (live_cells_ > peak_live_cells_) peak_live_cells_ = live_cells_;
        return cid;
    }

    void link_cell_to_col(int cid, int col) noexcept {
        const int old_head = col_head_[static_cast<size_t>(col)];
        auto& c = cells_[static_cast<size_t>(cid)];
        c.col = col;
        c.col_prev = -1;
        c.col_next = old_head;
        c.set_alive_and_misses(true, 0);
        if (old_head != -1) cells_[static_cast<size_t>(old_head)].col_prev = cid;
        col_head_[static_cast<size_t>(col)] = cid;
        ++col_live_[static_cast<size_t>(col)];
    }

    void remove_cell(int cid) noexcept {
        auto& c = cells_[static_cast<size_t>(cid)];
        if (!c.alive()) return;
        c.set_alive_and_misses(false, 0);
        const int col = c.col;
        if (c.col_prev != -1) cells_[static_cast<size_t>(c.col_prev)].col_next = c.col_next;
        else col_head_[static_cast<size_t>(col)] = c.col_next;
        if (c.col_next != -1) cells_[static_cast<size_t>(c.col_next)].col_prev = c.col_prev;
        if (col_live_[static_cast<size_t>(col)] > 0) --col_live_[static_cast<size_t>(col)];

        sampler_.remove(static_cast<size_t>(cid));
        c.col_next = free_cell_;
        free_cell_ = cid;
        --live_cells_;
    }

    void kill_entire_column(int col) noexcept {
        int cid = col_head_[static_cast<size_t>(col)];
        col_head_[static_cast<size_t>(col)] = -1;
        col_live_[static_cast<size_t>(col)] = 0;
        while (cid != -1) {
            auto& c = cells_[static_cast<size_t>(cid)];
            const int nxt = c.col_next;
            c.set_alive_and_misses(false, 0);
            sampler_.remove(static_cast<size_t>(cid));
            c.col_next = free_cell_;
            free_cell_ = cid;
            --live_cells_;
            ++column_inscribed_kills_;
            cid = nxt;
        }
    }

    void kill_columns_within_disk(double bx, double by, double rho2) noexcept {
        if (!(rho2 > 0.0) || !grid_.single_image()) return;
        const double wbx = wrap_periodic(bx, L_);
        const double wby = wrap_periodic(by, L_);
        const double rho = std::sqrt(rho2);
        const int rx0 = std::clamp(static_cast<int>(wbx * inv_h0_), 0, nx_ - 1);
        const int ry0 = std::clamp(static_cast<int>(wby * inv_h0_), 0, ny_ - 1);
        const int span = std::min(static_cast<int>(std::ceil((rho + h0_) * inv_h0_)), nx_ / 2);
        for (int dy = -span; dy <= span; ++dy) {
            int ry = ry0 + dy;
            if (ry < 0) ry += ny_; else if (ry >= ny_) ry -= ny_;
            const double yc = (ry + 0.5) * h0_;
            const double maxy = std::abs(grid_.min_img(wby, yc)) + hx0_;
            const double maxy2 = maxy * maxy;
            if (maxy2 >= rho2) continue;
            const int row = ry * nx_;
            for (int dx = -span; dx <= span; ++dx) {
                int rx = rx0 + dx;
                if (rx < 0) rx += nx_; else if (rx >= nx_) rx -= nx_;
                const int col = row + rx;
                if (col_head_[static_cast<size_t>(col)] == -1) continue;
                const double xc = (rx + 0.5) * h0_;
                const double maxx = std::abs(grid_.min_img(wbx, xc)) + hx0_;
                if (maxx * maxx + maxy2 < rho2) {
                    kill_entire_column(col);
                }
            }
        }
    }

    void place_particle(PlacedPose p) {
        const int32_t pid = static_cast<int32_t>(placed_.size());
        const double px = p.x, py = p.y, pct = p.ct, pst = p.st;
        placed_.push_back(std::move(p));
        grid_.insert(pid, px, py);

        // Local root-column inscribed-disk kill + dirty marking
        const double touch_r = 2.0 * r_max_ + std::max(1e-6, center_guard(0));
        const double touch_r2 = touch_r * touch_r;
        const double kill_eps = std::max(1e-9, center_guard(0) + sphero_rsa::VOXEL_SAFE_EPS);
        const double kill_r = std::max(0.0, 2.0 * r_in_ - kill_eps);
        const double kill_r2 = kill_r * kill_r;

        if (grid_.single_image()) {
            const int rx0 = std::clamp(static_cast<int>(px * inv_h0_), 0, nx_ - 1);
            const int ry0 = std::clamp(static_cast<int>(py * inv_h0_), 0, ny_ - 1);
            const int rad_c = static_cast<int>(std::ceil((2.0 * r_max_ + h0_) * inv_h0_)) + 1;
            const int span = std::min(rad_c, nx_ / 2);

            for (int dy = -span; dy <= span; ++dy) {
                int ry = ry0 + dy;
                if (ry < 0) ry += ny_; else if (ry >= ny_) ry -= ny_;
                const double yc = (ry + 0.5) * h0_;
                const double ady = std::abs(grid_.min_img(py, yc));
                const double miny = std::max(0.0, ady - hx0_);
                const double miny2 = miny * miny;
                if (miny2 >= touch_r2) continue;
                const double maxy = ady + hx0_;
                const double maxy2 = maxy * maxy;
                const int row = ry * nx_;

                for (int dx = -span; dx <= span; ++dx) {
                    int rx = rx0 + dx;
                    if (rx < 0) rx += nx_; else if (rx >= nx_) rx -= nx_;
                    const int col = row + rx;
                    if (col_head_[static_cast<size_t>(col)] == -1) continue;
                    const double xc = (rx + 0.5) * h0_;
                    const double adx = std::abs(grid_.min_img(px, xc));
                    const double minx = std::max(0.0, adx - hx0_);
                    if (minx * minx + miny2 >= touch_r2) continue;
                    if (kill_r2 > 0.0) {
                        const double maxx = adx + hx0_;
                        if (maxx * maxx + maxy2 < kill_r2) {
                            kill_entire_column(col);
                            continue;
                        }
                    }
                    col_touched_[static_cast<size_t>(col)] = 1;
                }
            }
            // Additional full-angle material-ball column kills (non-convex / Fourier lobes!)
            for (const auto& b : adapter_.full_angle_balls()) {
                if (b.rho2 > 0.0) {
                    const double bx = px + (b.x * pct - b.y * pst);
                    const double by = py + (b.x * pst + b.y * pct);
                    kill_columns_within_disk(bx, by, b.rho2);
                }
            }
        } else {
            const int plim = grid_.periodic_lim();
            for (int ry = 0; ry < ny_; ++ry) {
                const double yc = (ry + 0.5) * h0_;
                for (int rx = 0; rx < nx_; ++rx) {
                    const int col = ry * nx_ + rx;
                    if (col_head_[static_cast<size_t>(col)] == -1) continue;
                    const double xc = (rx + 0.5) * h0_;
                    bool killed = false, touched = false;
                    for (int sx = -plim; sx <= plim && !killed; ++sx) {
                        const double adx = std::abs((px - xc) + sx * L_);
                        const double minx = std::max(0.0, adx - hx0_);
                        if (minx * minx >= touch_r2) continue;
                        const double maxx = adx + hx0_;
                        for (int sy = -plim; sy <= plim; ++sy) {
                            const double ady = std::abs((py - yc) + sy * L_);
                            const double miny = std::max(0.0, ady - hx0_);
                            if (minx * minx + miny * miny >= touch_r2) continue;
                            touched = true;
                            if (kill_r2 > 0.0) {
                                const double maxy = ady + hx0_;
                                if (maxx * maxx + maxy * maxy < kill_r2) {
                                    killed = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (killed) kill_entire_column(col);
                    else if (touched) col_touched_[static_cast<size_t>(col)] = 1;
                }
            }
        }
    }

    // Flat Sterbenz-exact direct point evaluation: hint_killer FIRST, then flat
    // contiguous cell_neighbors (center-cell first), with lazy probe trig/template.
    PairVerdict evaluate_probe_direct(ProbeState& probe, int hint_killer, int& killer_pid) const {
        const double rmax2_sq = (2.0 * r_max_) * (2.0 * r_max_);
        if (grid_.single_image()) {
            if (hint_killer >= 0 && hint_killer < static_cast<int>(placed_.size())) {
                const auto& p = placed_[static_cast<size_t>(hint_killer)];
                const double dx = grid_.min_img(p.x, probe.x);
                const double dy = grid_.min_img(p.y, probe.y);
                if (dx * dx + dy * dy < rmax2_sq) {
                    const PairVerdict v = adapter_.collide_probe(probe, p, dx, dy);
                    if (v == PairVerdict::Overlap) { killer_pid = hint_killer; return v; }
                    if (v == PairVerdict::Undecided) return v;
                }
            }
            int cell = 0;
            double qx = 0.0, qy = 0.0;
            grid_.query_cell_and_coords(probe.x, probe.y, cell, qx, qy);
            for (const auto& nb : grid_.cell_neighbors(cell)) {
                if (nb.pid == hint_killer) continue;
                const double dx = nb.x - qx;
                const double dy = nb.y - qy;
                if (dx * dx + dy * dy >= rmax2_sq) continue;
                const PairVerdict v = adapter_.collide_probe(probe, placed_[static_cast<size_t>(nb.pid)], dx, dy);
                if (v == PairVerdict::Overlap) { killer_pid = nb.pid; return v; }
                if (v == PairVerdict::Undecided) return v;
            }
            return PairVerdict::Disjoint;
        }
        // Small-box multi-image check (including self-image overlap!)
        const int plim = grid_.periodic_lim();
        for (int sx = -plim; sx <= plim; ++sx) {
            for (int sy = -plim; sy <= plim; ++sy) {
                if (sx == 0 && sy == 0) continue;
                const double dx = sx * L_, dy = sy * L_;
                if (dx * dx + dy * dy >= rmax2_sq) continue;
                const PairVerdict v = adapter_.collide_self_image(probe, dx, dy);
                if (v != PairVerdict::Disjoint) { killer_pid = -2; return v; }
            }
        }
        const int n = static_cast<int>(placed_.size());
        for (int pid = 0; pid < n; ++pid) {
            const auto& p = placed_[static_cast<size_t>(pid)];
            for (int sx = -plim; sx <= plim; ++sx) {
                for (int sy = -plim; sy <= plim; ++sy) {
                    const double dx = (p.x - probe.x) + sx * L_;
                    const double dy = (p.y - probe.y) + sy * L_;
                    if (dx * dx + dy * dy >= rmax2_sq) continue;
                    const PairVerdict v = adapter_.collide_probe(probe, p, dx, dy);
                    if (v == PairVerdict::Overlap) { killer_pid = pid; return v; }
                    if (v == PairVerdict::Undecided) return v;
                }
            }
        }
        return PairVerdict::Disjoint;
    }

    // Flat Sterbenz-exact lazy single-owner kill against newly placed neighbors (pid >= min_pid)
    bool is_cell_killed_direct(
        const Cell& c, int gcell, double c_t, double s_t,
        double hx, double hy, double ht, double d_safe, double c_guard, int min_pid
    ) const {
        if (grid_.single_image()) {
            int cell = 0;
            double qx = 0.0, qy = 0.0;
            grid_.query_cell_and_coords(c.xc, c.yc, cell, qx, qy);
            (void)gcell;
            const double sr = 2.0 * r_max_ + hxy_tbl_[c.lx][c.ly] + 1e-4;
            const double sr2 = sr * sr;
            for (const auto& nb : grid_.cell_neighbors(cell)) {
                if (nb.pid < min_pid) continue;
                const double dx = nb.x - qx;
                const double dy = nb.y - qy;
                if (dx * dx + dy * dy >= sr2) continue;
                if (adapter_.voxel_killed_by_particle(
                        dx, dy, c.xc, c.yc, c.tc, c_t, s_t,
                        placed_[static_cast<size_t>(nb.pid)],
                        hx, hy, ht, d_safe, c_guard, c.lt, c.t_idx, L_)) {
                    return true;
                }
            }
            return false;
        }
        const int n = static_cast<int>(placed_.size());
        for (int pid = min_pid; pid < n; ++pid) {
            if (is_box_killed_by_one(c.xc, c.yc, c.tc, c_t, s_t, hx, hy, ht, d_safe, c_guard, c.lt, c.t_idx, pid)) {
                return true;
            }
        }
        return false;
    }

    bool is_box_killed_by_one(
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double d_safe, double c_guard,
        int lt, uint32_t t_idx, int pid
    ) const {
        if (pid < 0 || pid >= static_cast<int>(placed_.size())) return false;
        const auto& p = placed_[static_cast<size_t>(pid)];
        if (grid_.single_image()) {
            const double dx = grid_.min_img(p.x, xc);
            const double dy = grid_.min_img(p.y, yc);
            return adapter_.voxel_killed_by_particle(
                dx, dy, xc, yc, tc, c_t, s_t, p, hx, hy, ht, d_safe, c_guard, lt, t_idx, L_);
        }
        const int plim = grid_.periodic_lim();
        for (int sx = -plim; sx <= plim; ++sx) {
            for (int sy = -plim; sy <= plim; ++sy) {
                const double dx = (p.x - xc) + sx * L_;
                const double dy = (p.y - yc) + sy * L_;
                if (adapter_.voxel_killed_by_particle(
                        dx, dy, xc, yc, tc, c_t, s_t, p, hx, hy, ht, d_safe, c_guard, lt, t_idx, L_)) {
                    return true;
                }
            }
        }
        return false;
    }

    bool is_box_killed_by_list(
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double d_safe, double c_guard,
        int lt, uint32_t t_idx, const std::vector<int>& nbs, int hint_pid
    ) const {
        if (hint_pid >= 0) {
            if (is_box_killed_by_one(xc, yc, tc, c_t, s_t, hx, hy, ht, d_safe, c_guard, lt, t_idx, hint_pid)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid == hint_pid) continue;
            if (is_box_killed_by_one(xc, yc, tc, c_t, s_t, hx, hy, ht, d_safe, c_guard, lt, t_idx, pid)) {
                return true;
            }
        }
        return false;
    }

    // Bounded recursive private-subdivision proof (exact analog of Atlas LocalCover::prove).
    // Returns true ONLY when every sub-box is formally certified covered; never modifies sampler.
    bool local_prove_box(
        double xc, double yc, double tc,
        double hx, double hy, double ht,
        double base_guard,
        const std::vector<int>& nbs,
        int& budget,
        int depth,
        int max_depth
    ) const {
        if (budget <= 0 || nbs.empty()) return false;
        --budget;

        const double guard = base_guard + static_cast<double>(depth) *
            (256.0 * std::numeric_limits<double>::epsilon() * (L_ + kTwoPi * r_core_max_));
        const double d_sw = std::hypot(hx, hy) +
            (is_disk_ ? 0.0 : (2.0 * r_max_ * std::sin(0.5 * std::min(ht, disk_rf::kPi))));
        const double d_safe = d_sw + guard + sphero_rsa::VOXEL_SAFE_EPS;
        if (!std::isfinite(d_safe)) return false;

        const double c_t = is_disk_ ? 1.0 : std::cos(tc);
        const double s_t = is_disk_ ? 0.0 : std::sin(tc);

        if (adapter_.can_kill_level(hx, hy, ht, d_safe)) {
            if (is_box_killed_by_list(xc, yc, tc, c_t, s_t, hx, hy, ht, d_safe, guard, -1, 0, nbs, -1)) {
                return true;
            }
        }
        if (adapter_.corner_owner_covers(
                grid_, placed_, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, guard, -1, 0)) {
            return true;
        }
        if (adapter_.multi_owner_covers(
                grid_, placed_, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, guard, -1, 0)) {
            return true;
        }
        if (budget < 2 || depth >= max_depth) return false;

        // Split along widest effective axis
        int axis = (hx >= hy) ? 0 : 1;
        const double max_xy = std::max(hx, hy);
        if (!is_disk_ && (r_core_max_ * ht > max_xy)) axis = 2;

        if (axis == 0) {
            const double step = 0.5 * hx;
            if (!(step > 0.0 && xc - step < xc && xc + step > xc)) return false;
            return local_prove_box(xc - step, yc, tc, step, hy, ht, base_guard, nbs, budget, depth + 1, max_depth) &&
                   local_prove_box(xc + step, yc, tc, step, hy, ht, base_guard, nbs, budget, depth + 1, max_depth);
        } else if (axis == 1) {
            const double step = 0.5 * hy;
            if (!(step > 0.0 && yc - step < yc && yc + step > yc)) return false;
            return local_prove_box(xc, yc - step, tc, hx, step, ht, base_guard, nbs, budget, depth + 1, max_depth) &&
                   local_prove_box(xc, yc + step, tc, hx, step, ht, base_guard, nbs, budget, depth + 1, max_depth);
        } else {
            const double step = 0.5 * ht;
            if (!(step > 0.0 && tc - step < tc && tc + step > tc)) return false;
            return local_prove_box(xc, yc, tc - step, hx, hy, step, base_guard, nbs, budget, depth + 1, max_depth) &&
                   local_prove_box(xc, yc, tc + step, hx, hy, step, base_guard, nbs, budget, depth + 1, max_depth);
        }
    }

    // Bounded-memory dead-cell pruning pass:
    // Sweeps congested columns (and stale cells) using exact single-owner, 4-corner,
    // multi-owner Farkas cover, and bounded local proofs. Never removes an unproved cell.
    void prune_dead_cells() {
        ++prune_passes_;
        const uint64_t before = live_cells_;
        const int cur_n_placed = static_cast<int>(placed_.size());
        const int n_cols = nx_ * ny_;

        for (int col = 0; col < n_cols; ++col) {
            const uint32_t clive = col_live_[static_cast<size_t>(col)];
            if (clive == 0 || !col_touched_[static_cast<size_t>(col)]) continue;
            // Prioritize congested columns first, plus any column with stale cells
            const bool congested = (clive >= 8);
            int cid = col_head_[static_cast<size_t>(col)];
            while (cid != -1) {
                const Cell c = cells_[static_cast<size_t>(cid)];
                const int nxt = c.col_next;
                const double hx = hx_tbl_[c.lx];
                const double hy = hx_tbl_[c.ly];
                const double ht = is_disk_ ? 0.0 : ht_tbl_[c.lt];
                const int level = static_cast<int>(c.lx) + static_cast<int>(c.ly) + static_cast<int>(c.lt);
                const double c_guard = center_guard(level);
                const double d_safe = cell_delta_safe(c.lx, c.ly, c.lt, c_guard);

                bool killed = false;
                if (c.checked_pid < cur_n_placed && adapter_.can_kill_level(hx, hy, ht, d_safe)) {
                    const int gcell = grid_.cell_index(c.xc, c.yc);
                    if (grid_.cell_max_pid(gcell) >= c.checked_pid) {
                        double c_t, s_t;
                        cell_trig(c.lt, c.t_idx, c.tc, c_t, s_t);
                        if (is_cell_killed_direct(c, gcell, c_t, s_t, hx, hy, ht, d_safe, c_guard, c.checked_pid)) {
                            remove_cell(cid);
                            ++lazy_cell_kills_;
                            killed = true;
                        }
                    }
                    if (!killed) cells_[static_cast<size_t>(cid)].checked_pid = cur_n_placed;
                }
                if (!killed && congested && level >= 6) {
                    const double search_r = 2.0 * r_max_ + hxy_tbl_[c.lx][c.ly] + 1e-4;
                    grid_.gather_neighbors(placed_, c.xc, c.yc, search_r, nbs_scratch_);
                    double c_t, s_t;
                    cell_trig(c.lt, c.t_idx, c.tc, c_t, s_t);
                    if (adapter_.corner_owner_covers(
                            grid_, placed_, nbs_scratch_, c.xc, c.yc, c.tc, c_t, s_t,
                            hx, hy, ht, c_guard, c.lt, c.t_idx)) {
                        remove_cell(cid);
                        ++corner_cell_kills_;
                        killed = true;
                    } else if (adapter_.multi_owner_covers(
                            grid_, placed_, nbs_scratch_, c.xc, c.yc, c.tc, c_t, s_t,
                            hx, hy, ht, c_guard, c.lt, c.t_idx)) {
                        remove_cell(cid);
                        ++multi_owner_kills_;
                        killed = true;
                    } else if (clive >= 24) {
                        int budget = 31;
                        if (local_prove_box(c.xc, c.yc, c.tc, hx, hy, ht, c_guard, nbs_scratch_, budget, 0, 10)) {
                            remove_cell(cid);
                            ++local_prove_kills_;
                            killed = true;
                        }
                    }
                }
                cid = nxt;
            }
        }
        // Adapt next prune trigger: if >25% was pruned, keep trigger tight; else raise by 1.5x (up to max_active_)
        if (live_cells_ * 4 > before * 3) {
            prune_trigger_ = std::min(max_active_, std::max<size_t>(prune_trigger_ + 16384, (live_cells_ * 3) / 2));
        }
    }

    // 1-Axis Greedy Binary Split (2 children, exact power-of-2 bucket b = lx + ly + lt)
    bool split_cell(int cid, const std::vector<int>& nbs, int hint_pid, std::string& err_reason) {
        const Cell par = cells_[static_cast<size_t>(cid)];

        const int cur_level = static_cast<int>(par.lx) + static_cast<int>(par.ly) + static_cast<int>(par.lt);
        if (cur_level >= max_levels_) {
            err_reason = "max_subdiv_levels";
            return false;
        }
        const double cur_xy = hxy_tbl_[par.lx][par.ly];
        const double cur_dsw = cur_xy + (is_disk_ ? 0.0 : dth_core_tbl_[par.lt]);
        if (cur_dsw <= center_guard(cur_level)) {
            err_reason = "fp64_resolution_limit";
            return false;
        }

        // Greedy axis minimizing new sweep radius using precomputed L1 tables (0 hypot, 0 sin!)
        const double red_x = (par.lx + 1 < kMaxDim) ? (cur_xy - hxy_tbl_[par.lx + 1][par.ly]) : -1.0;
        const double red_y = (par.ly + 1 < kMaxDim) ? (cur_xy - hxy_tbl_[par.lx][par.ly + 1]) : -1.0;
        const double red_t = red_t_tbl_[par.lt];

        int axis = 0;
        if (red_y > red_x && red_y >= red_t) axis = 1;
        else if (red_t > red_x && red_t > red_y) axis = 2;

        const int nlx = par.lx + (axis == 0 ? 1 : 0);
        const int nly = par.ly + (axis == 1 ? 1 : 0);
        const int nlt = par.lt + (axis == 2 ? 1 : 0);
        if (nlx >= kMaxDim || nly >= kMaxDim || nlt >= kMaxDim) {
            err_reason = "axis_dim_limit";
            return false;
        }
        const int child_bucket = nlx + nly + (nlt - lt0_);
        if (child_bucket < 0 || child_bucket >= disk_rf::BucketSampler::kMaxBuckets) {
            err_reason = "bucket_limit";
            return false;
        }
        if (live_cells_ + 2 > max_active_) {
            err_reason = "max_active_cells";
            return false;
        }

        const double nhx = hx_tbl_[nlx];
        const double nhy = hx_tbl_[nly];
        const double nht = is_disk_ ? 0.0 : ht_tbl_[nlt];
        const double c_guard = center_guard(nlx + nly + nlt);
        const double nd_safe = cell_delta_safe(nlx, nly, nlt, c_guard);
        const bool can_kill = adapter_.can_kill_level(nhx, nhy, nht, nd_safe);
        const int cur_n = static_cast<int>(placed_.size());
        const uint32_t child_congest_th = std::max<uint32_t>(64u, 2u * (1u << lt0_));
        const bool try_strong_on_child =
            (child_bucket >= 24) || (col_live_[static_cast<size_t>(par.col)] >= child_congest_th);

        remove_cell(cid);
        ++cell_splits_;

        double par_ct = 1.0, par_st = 0.0;
        if (axis != 2) cell_trig(par.lt, par.t_idx, par.tc, par_ct, par_st);

        for (int k = 0; k < 2; ++k) {
            const double sign = (k == 0) ? -1.0 : 1.0;
            Cell ch;
            ch.xc = par.xc + ((axis == 0) ? (sign * nhx) : 0.0);
            ch.yc = par.yc + ((axis == 1) ? (sign * nhy) : 0.0);
            ch.tc = par.tc + ((axis == 2) ? (sign * nht) : 0.0);
            ch.col = par.col;
            ch.checked_pid = cur_n;
            ch.hint_killer = hint_pid;
            ch.t_idx = (axis == 2) ? ((par.t_idx << 1) | static_cast<uint32_t>(k)) : par.t_idx;
            ch.lx = static_cast<uint8_t>(nlx);
            ch.ly = static_cast<uint8_t>(nly);
            ch.lt = static_cast<uint8_t>(nlt);

            double c_t = par_ct, s_t = par_st;
            if (axis == 2) cell_trig(nlt, ch.t_idx, ch.tc, c_t, s_t);

            if (can_kill) {
                if (is_box_killed_by_list(
                        ch.xc, ch.yc, ch.tc, c_t, s_t, nhx, nhy, nht, nd_safe, c_guard,
                        nlt, ch.t_idx, nbs, hint_pid)) {
                    ++child_pruned_;
                    continue;
                }
                if (try_strong_on_child) {
                    if (adapter_.corner_owner_covers(
                            grid_, placed_, nbs, ch.xc, ch.yc, ch.tc, c_t, s_t,
                            nhx, nhy, nht, c_guard, nlt, ch.t_idx)) {
                        ++corner_cell_kills_;
                        ++child_pruned_;
                        continue;
                    }
                    if (adapter_.multi_owner_covers(
                            grid_, placed_, nbs, ch.xc, ch.yc, ch.tc, c_t, s_t,
                            nhx, nhy, nht, c_guard, nlt, ch.t_idx)) {
                        ++multi_owner_kills_;
                        ++child_pruned_;
                        continue;
                    }
                }
            }

            const int nid = alloc_cell();
            cells_[static_cast<size_t>(nid)] = ch;
            link_cell_to_col(nid, par.col);
            sampler_.set_exact_bucket(static_cast<size_t>(nid), child_bucket);
        }
        return true;
    }

    Adapter adapter_;
    double L_ = 0.0, half_L_ = 0.0, area_box_ = 0.0;
    double r_max_ = 0.0, r_core_max_ = 0.0, r_in_ = 0.0, theta_per_ = kTwoPi;
    bool is_disk_ = false;
    bool degenerate_empty_ = false;
    std::string fallback_reason_;

    int max_levels_ = 120;
    size_t max_active_ = 2000000;
    int split_misses_fine_ = 2;
    size_t prune_trigger_ = 32768;

    int nx_ = 0, ny_ = 0, lt0_ = 0;
    double h0_ = 0.0, inv_h0_ = 0.0, hx0_ = 0.0, ht0_ = 0.0, mu0_ = 0.0;

    PeriodicNeighborGrid grid_;

    double hx_tbl_[kMaxDim] = {};
    double ht_tbl_[kMaxDim] = {};
    double dth_tbl_[kMaxDim] = {};
    double dth_core_tbl_[kMaxDim] = {};
    double red_t_tbl_[kMaxDim] = {};
    double hxy_tbl_[kMaxDim][kMaxDim] = {};
    std::vector<double> trig_ct_;
    std::vector<double> trig_st_;

    Rng64 rng_{0};
    Rng64 clock_rng_{0};
    NormalCache ncache_{};

    std::vector<PlacedPose> placed_;
    ProbeState probe_scratch_{};
    std::vector<int> nbs_scratch_;
    std::vector<int> col_head_;
    std::vector<uint32_t> col_live_;
    std::vector<uint8_t> col_touched_;
    std::vector<Cell> cells_;
    int free_cell_ = -1;
    uint64_t live_cells_ = 0;
    uint64_t peak_live_cells_ = 0;
    disk_rf::BucketSampler sampler_;

    uint64_t envelope_draws_ = 0;
    uint64_t clean_accepts_ = 0;
    uint64_t dirty_accepts_ = 0;
    uint64_t lazy_cell_kills_ = 0;
    uint64_t column_inscribed_kills_ = 0;
    uint64_t ball_cell_kills_ = 0;
    uint64_t corner_cell_kills_ = 0;
    uint64_t multi_owner_kills_ = 0;
    uint64_t local_prove_kills_ = 0;
    uint64_t prune_passes_ = 0;
    uint64_t point_rejects_ = 0;
    uint64_t cell_splits_ = 0;
    uint64_t child_pruned_ = 0;
};

} // namespace rf
