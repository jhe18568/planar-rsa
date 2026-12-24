#include "strict_barrier/finishing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <omp.h>
#include <stdexcept>
#include <unordered_map>

namespace strict_barrier {

// -------------------- MeasurePreservingStepper --------------------

MeasurePreservingStepper::MeasurePreservingStepper(
    const JsonValue& scene,
    uint64_t seed,
    int depth,
    int64_t grid_override,
    Rule rule,
    int workers,
    double arrival_rate,
    uint64_t k_prev,
    double t_prev,
    int trace_active_cap)
    : scene_(scene),
      depth_limit_(depth),
      rule_(rule),
      n_workers_(workers),
      arrival_rate_(arrival_rate),
      trace_active_cap_(trace_active_cap),
      rng_(seed) {
    const JsonValue* field_v = scene_.find("field");
    if (field_v != nullptr && !field_v->is_null()) {
        throw std::invalid_argument(
            "MeasurePreservingStepper requires rational coordinates (field=null)");
    }
    if (depth < 0 || depth > 60) throw std::invalid_argument("depth must be in [0,60]");
    if (arrival_rate <= 0.0 || !std::isfinite(arrival_rate)) {
        throw std::invalid_argument("arrival_rate must be positive");
    }

    // Rule 4: O(N) zero-tolerance gate before entering exact pruning!
    validate_scene_zero_overlap_linear(scene_);

    mpfr_init2(tmp_, 53);
    SceneData sd = parse_and_lift_scene(scene_, n_workers_);
    period_ = sd.period;
    probes_ = std::move(sd.candidate_parts);
    grid_ = (grid_override > 0) ? grid_override : compute_default_grid(period_, probes_);
    if (grid_ <= 0) {
        mpfr_clear(tmp_);
        throw std::invalid_argument("invalid grid size");
    }

    double L_d = period_.get_d();
    space_haar_volume_ = 2.0 * std::numbers::pi * L_d * L_d;

    // Build tile image incidence even when an empty tile exists (some tiles non-empty, some empty)
    mpq_class step = period_ / mpq_class(mpz_class(std::to_string(grid_)));
    tile_imgs_.assign(static_cast<size_t>(grid_ * grid_), {});
    for (int i = 0; i < static_cast<int>(sd.images.size()); ++i) {
        const auto& im = sd.images[static_cast<size_t>(i)];
        mpz_class zx0 = ceil_mpq(im.bbox[0] / step) - 1;
        mpz_class zy0 = ceil_mpq(im.bbox[2] / step) - 1;
        int64_t x0 = std::max<int64_t>(0, zx0.get_si());
        int64_t x1 = std::min<int64_t>(grid_ - 1, floor_mpq(im.bbox[1] / step).get_si());
        int64_t y0 = std::max<int64_t>(0, zy0.get_si());
        int64_t y1 = std::min<int64_t>(grid_ - 1, floor_mpq(im.bbox[3] / step).get_si());
        for (int64_t ix = x0; ix <= x1; ++ix) {
            for (int64_t iy = y0; iy <= y1; ++iy) {
                tile_imgs_[static_cast<size_t>(ix * grid_ + iy)].push_back(i);
            }
        }
    }

    build_both_branch_worlds(sd.images, world_pos_, world_neg_, n_workers_);

    const int64_t n_tiles = grid_ * grid_;
    cells_.reserve(static_cast<size_t>(2 * n_tiles));
    for (int branch : {1, -1}) {
        for (int64_t j = 0; j < n_tiles; ++j) {
            AliveCell c;
            c.branch = branch;
            c.tile_j = j;
            c.depth = 0;
            c.box = make_tile_box(period_, grid_, j, tmp_);
            c.haar_vol = compute_cell_haar_volume(c.box);
            c.active_global_imgs = tile_imgs_[static_cast<size_t>(j)];
            cells_.push_back(std::move(c));
        }
    }

    prune_refine_impl(0, true);

    total_proposals_ = k_prev;
    wait_proposals_ = k_prev;
    if (t_prev >= 0.0) {
        total_time_ = t_prev;
        wait_time_ = t_prev;
    } else if (k_prev > 0) {
        double dt0 = draw_gamma_wait(k_prev);
        total_time_ = dt0;
        wait_time_ = dt0;
    }
}

MeasurePreservingStepper::~MeasurePreservingStepper() {
    mpfr_clear(tmp_);
}

double MeasurePreservingStepper::mu_U() const noexcept {
    if (cells_.empty() || space_haar_volume_ <= 0.0) return 0.0;
    return std::clamp(total_vol_ / space_haar_volume_, 0.0, 1.0);
}

double MeasurePreservingStepper::compute_cell_haar_volume(const Box& b) {
    mpq_class dx = b.q[1] - b.q[0];
    mpq_class dy = b.q[3] - b.q[2];
    mpq_class dt = b.q[5] - b.q[4];
    mpq_class den = 1 + b.q[4] * b.q[5];
    double dtheta = 2.0 * std::atan2(dt.get_d(), den.get_d());
    return std::max(0.0, dx.get_d() * dy.get_d() * dtheta);
}

void MeasurePreservingStepper::rebuild_cum_vols() {
    cum_vols_.resize(cells_.size());
    double acc = 0.0;
    for (size_t i = 0; i < cells_.size(); ++i) {
        acc += cells_[i].haar_vol;
        cum_vols_[i] = acc;
    }
    total_vol_ = acc;
}

uint64_t MeasurePreservingStepper::draw_geom_ge1(double p_m) {
    if (p_m >= 1.0) return 1;
    if (p_m <= 0.0) throw std::invalid_argument("surviving measure fraction p_m must be positive");
    double neg_log_1mp = -std::log1p(-p_m);
    std::exponential_distribution<double> exp1(1.0);
    double e = exp1(rng_);
    double ratio = std::floor(e / neg_log_1mp);
    if (ratio >= 1e18) return 1000000000000000000ULL;
    return 1ULL + static_cast<uint64_t>(ratio);
}

double MeasurePreservingStepper::draw_gamma_wait(uint64_t k_m) {
    if (k_m == 0) return 0.0;
    std::gamma_distribution<double> gd(static_cast<double>(k_m), 1.0 / arrival_rate_);
    return gd(rng_);
}

MeasurePreservingStepper::HaarSample MeasurePreservingStepper::sample_haar_uniform_pose() {
    if (cells_.empty() || total_vol_ <= 0.0) {
        throw std::runtime_error("cannot sample from empty surviving union");
    }
    std::uniform_real_distribution<double> uvol(0.0, total_vol_);
    double pick = uvol(rng_);
    auto it = std::upper_bound(cum_vols_.begin(), cum_vols_.end(), pick);
    size_t ci = static_cast<size_t>(it - cum_vols_.begin());
    if (ci >= cells_.size()) ci = cells_.size() - 1;

    const AliveCell& cell = cells_[ci];
    const Box& bx = cell.box;
    auto rand_53 = [&]() -> double {
        return std::ldexp(static_cast<double>(rng_() >> 11), -53);
    };

    mpq_class qux, quy;
    mpq_set_d(qux.get_mpq_t(), rand_53());
    mpq_set_d(quy.get_mpq_t(), rand_53());
    mpq_class x = bx.q[0] + qux * (bx.q[1] - bx.q[0]);
    mpq_class y = bx.q[2] + quy * (bx.q[3] - bx.q[2]);

    double t0_d = bx.q[4].get_d();
    mpq_class dt_q = bx.q[5] - bx.q[4];
    mpq_class den_q = 1 + bx.q[4] * bx.q[5];
    double dt_d = dt_q.get_d();
    double den_d = den_q.get_d();
    double theta0 = 2.0 * std::atan(t0_d);
    double dtheta = 2.0 * std::atan2(dt_d, den_d);

    double theta_local = 0.0;
    mpq_class t_q;
    for (int guard = 0;; ++guard) {
        double ut = rand_53();
        theta_local = theta0 + ut * dtheta;
        double t_flt = std::tan(0.5 * theta_local);
        mpq_set_d(t_q.get_mpq_t(), t_flt);
        if (bx.q[4] <= t_q && t_q <= bx.q[5]) break;
        if (guard > 32) {
            // Fall back safely within [t0, t1] if endpoints are razor thin
            if (t_q < bx.q[4]) t_q = bx.q[4];
            if (t_q > bx.q[5]) t_q = bx.q[5];
            break;
        }
    }
    constexpr double TWO_PI = 2.0 * std::numbers::pi;
    double theta_phys = std::fmod((cell.branch == 1 ? 0.0 : std::numbers::pi) + theta_local, TWO_PI);
    if (theta_phys < 0.0) theta_phys += TWO_PI;

    return {ci, cell.branch, std::move(x), std::move(y), std::move(t_q), theta_phys};
}

bool MeasurePreservingStepper::test_single_candidate_free(const HaarSample& s) {
    const AliveCell& cell = cells_[s.cell_idx];
    const BranchWorld& w = (cell.branch == 1) ? world_pos_ : world_neg_;
    DInterval dx = DInterval::from_mpq(s.x, tmp_);
    DInterval dy = DInterval::from_mpq(s.y, tmp_);
    DInterval dt = DInterval::from_mpq(s.t, tmp_);
    for (int gid : cell.active_global_imgs) {
        if (owner_blocks_point<false>(w, w.images[static_cast<size_t>(gid)],
                                      s.x, s.y, s.t, dx, dy, dt)) {
            return false;
        }
    }
    return true;
}

void MeasurePreservingStepper::prune_refine_impl(int max_splits, bool use_traces) {
    const int n_threads = (n_workers_ > 0) ? n_workers_ : omp_get_max_threads();

    auto process_cell = [&](AliveCell c, mpfr_t ltmp, SturmCache& sc,
                            std::vector<AliveCell>& out, size_t& loc_p_own,
                            size_t& loc_p_tr, size_t& loc_a_lim) {
        const BranchWorld& w = (c.branch == 1) ? world_pos_ : world_neg_;

        // Filter active images to current box AABB
        {
            std::vector<int> filtered;
            filtered.reserve(c.active_global_imgs.size());
            for (int gid : c.active_global_imgs) {
                if (aabb_overlaps_box(w.images[static_cast<size_t>(gid)], c.box)) {
                    filtered.push_back(gid);
                }
            }
            c.active_global_imgs = std::move(filtered);
        }

        // 1. Check owner cover
        {
            std::unordered_map<int, bool> bcache;
            for (int gid : c.active_global_imgs) {
                if (covers_box_owner<false>(w, w.images[static_cast<size_t>(gid)], c.box,
                                            bcache, nullptr, nullptr)) {
                    ++loc_p_own;
                    return;
                }
            }
        }

        // 2. Check trace exclusion when at depth_limit or trace_active_cap
        auto trace_kills = [&](const AliveCell& cand) -> bool {
            if (!use_traces) return false;
            bool run_now = (cand.depth >= depth_limit_) ||
                           (trace_active_cap_ > 0 &&
                            static_cast<int>(cand.active_global_imgs.size()) <= trace_active_cap_);
            if (!run_now) return false;
            TileLocalChart tchart = build_tile_chart(w, cand.active_global_imgs);
            std::vector<int> act(tchart.owners.size());
            for (size_t i = 0; i < act.size(); ++i) act[i] = static_cast<int>(i);
            std::vector<std::string> words;
            LeafWitness bad;
            const char* err = nullptr;
            run_leaf_cpp_tasks(w, tchart, act, cand.box, cand.branch, rule_,
                               (n_threads <= 1 ? &sc : nullptr),
                               words, bad, nullptr, err, n_threads, nullptr, nullptr, false);
            return !bad.found;
        };

        if (max_splits == 0 || c.depth >= depth_limit_) {
            if (trace_kills(c)) {
                ++loc_p_tr;
                return;
            }
            if (c.depth >= depth_limit_) ++loc_a_lim;
            c.haar_vol = compute_cell_haar_volume(c.box);
            out.push_back(std::move(c));
            return;
        }

        // 3. Split cell once by dyadic bisection
        auto [b0, b1] = split_box_cpp(c.box, c.depth, ltmp);
        for (Box* bp : {&b0, &b1}) {
            AliveCell child;
            child.branch = c.branch;
            child.tile_j = c.tile_j;
            child.depth = c.depth + 1;
            child.box = std::move(*bp);
            for (int gid : c.active_global_imgs) {
                if (aabb_overlaps_box(w.images[static_cast<size_t>(gid)], child.box)) {
                    child.active_global_imgs.push_back(gid);
                }
            }
            bool killed_own = false;
            std::unordered_map<int, bool> bcache;
            for (int gid : child.active_global_imgs) {
                if (covers_box_owner<false>(w, w.images[static_cast<size_t>(gid)], child.box,
                                            bcache, nullptr, nullptr)) {
                    killed_own = true;
                    break;
                }
            }
            if (killed_own) {
                ++loc_p_own;
                continue;
            }
            if (trace_kills(child)) {
                ++loc_p_tr;
                continue;
            }
            if (child.depth >= depth_limit_) ++loc_a_lim;
            child.haar_vol = compute_cell_haar_volume(child.box);
            out.push_back(std::move(child));
        }
    };

    const size_t n_in = cells_.size();
    size_t tot_p_own = 0, tot_p_tr = 0, tot_a_lim = 0;

    if (n_threads <= 1 || n_in == 0) {
        std::vector<AliveCell> next_cells;
        next_cells.reserve(max_splits > 0 ? n_in * 2 : n_in);
        SturmCache sc;
        for (size_t i = 0; i < n_in; ++i) {
            process_cell(std::move(cells_[i]), tmp_, sc, next_cells, tot_p_own, tot_p_tr, tot_a_lim);
        }
        cells_ = std::move(next_cells);
    } else {
        // Order trace-eligible & heavy cells first (LPT), and keep full team alive so
        // pair-level OpenMP tasks inside run_leaf_cpp_tasks saturate all n_threads even when n_in < n_threads!
        std::vector<size_t> order(n_in);
        for (size_t i = 0; i < n_in; ++i) order[i] = i;
        if (use_traces && n_in > 1) {
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                bool ta = cells_[a].depth >= depth_limit_ - 1;
                bool tb = cells_[b].depth >= depth_limit_ - 1;
                if (ta != tb) return ta > tb;
                return cells_[a].active_global_imgs.size() > cells_[b].active_global_imgs.size();
            });
        }

        std::vector<std::vector<AliveCell>> buckets(static_cast<size_t>(n_threads));
        std::vector<size_t> t_p_own(static_cast<size_t>(n_threads), 0);
        std::vector<size_t> t_p_tr(static_cast<size_t>(n_threads), 0);
        std::vector<size_t> t_a_lim(static_cast<size_t>(n_threads), 0);

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            mpfr_t ltmp;
            mpfr_init2(ltmp, 53);
            SturmCache sc;
            auto& local_out = buckets[static_cast<size_t>(tid)];
            size_t lo = 0, lt = 0, la = 0;

            #pragma omp for schedule(dynamic, 1) nowait
            for (size_t oi = 0; oi < n_in; ++oi) {
                process_cell(std::move(cells_[order[oi]]), ltmp, sc, local_out, lo, lt, la);
            }
            mpfr_clear(ltmp);
            t_p_own[static_cast<size_t>(tid)] = lo;
            t_p_tr[static_cast<size_t>(tid)] = lt;
            t_a_lim[static_cast<size_t>(tid)] = la;
        }

        size_t total_out = 0;
        for (int t = 0; t < n_threads; ++t) {
            total_out += buckets[static_cast<size_t>(t)].size();
            tot_p_own += t_p_own[static_cast<size_t>(t)];
            tot_p_tr += t_p_tr[static_cast<size_t>(t)];
            tot_a_lim += t_a_lim[static_cast<size_t>(t)];
        }
        std::vector<AliveCell> merged;
        merged.reserve(total_out);
        for (auto& b : buckets) {
            merged.insert(merged.end(), std::make_move_iterator(b.begin()), std::make_move_iterator(b.end()));
        }
        cells_ = std::move(merged);
    }

    pruned_owner_ += tot_p_own;
    pruned_trace_ += tot_p_tr;
    alive_at_limit_ = tot_a_lim;
    if (max_splits > 0) ++refinements_;
    rebuild_cum_vols();
}

void MeasurePreservingStepper::refine_once(bool use_traces) {
    prune_refine_impl(1, use_traces);
}

std::pair<bool, int> MeasurePreservingStepper::step_batch(int batch_size) {
    if (cells_.empty() || total_vol_ <= 0.0 || batch_size <= 0) return {false, 0};

    double p_m = mu_U();
    std::vector<HaarSample> candidates;
    candidates.reserve(static_cast<size_t>(batch_size));
    for (int i = 0; i < batch_size; ++i) {
        candidates.push_back(sample_haar_uniform_pose());
    }

    int hit = -1;
    for (int i = 0; i < batch_size; ++i) {
        if (test_single_candidate_free(candidates[static_cast<size_t>(i)])) {
            hit = i;
            break;
        }
    }
    int used = (hit >= 0) ? (hit + 1) : batch_size;

    // Exact Theorem 2 waiting recovery across EVERY executed U_m-proposal 0..used-1
    for (int i = 0; i < used; ++i) {
        uint64_t k_m = draw_geom_ge1(p_m);
        double dt_m = draw_gamma_wait(k_m);
        total_proposals_ += k_m;
        wait_proposals_ += k_m;
        total_time_ += dt_m;
        wait_time_ += dt_m;
        ++u_proposals_total_;
    }

    if (hit < 0) return {false, used};

    const HaarSample& acc = candidates[static_cast<size_t>(hit)];
    mpq_class wx = mod_period(acc.x, period_);
    mpq_class wy = mod_period(acc.y, period_);
    JsonValue new_owner = make_rotated_owner(probes_, wx, wy, acc.branch, acc.t);
    size_t p_idx = scene_.at("owners").as_array().size();
    scene_.obj_val["owners"].arr_val.push_back(new_owner);

    inserted_poses_.push_back({wx, wy, acc.t, acc.branch, acc.theta_rad});
    acceptance_events_.push_back({
        p_idx,
        wait_proposals_,
        wait_time_,
        p_m,
        total_proposals_,
        total_time_,
    });
    wait_proposals_ = 0;
    wait_time_ = 0.0;

    // Incrementally add periodic lifts to world_pos_ and world_neg_ and prune surviving cells!
    auto new_imgs = compute_owner_lifts_against_probes(new_owner, probes_, period_, tmp_);
    int old_count = static_cast<int>(world_pos_.images.size());
    int new_count = static_cast<int>(new_imgs.size());
    for (const auto& ni : new_imgs) {
        add_image_to_world(world_pos_, ni, tmp_);
        add_image_to_world(world_neg_, ni, tmp_);
    }

    const size_t n_cells = cells_.size();
    const int n_threads = (n_workers_ > 0) ? n_workers_ : omp_get_max_threads();
    if (n_cells < 64 || n_threads == 1) {
        std::vector<AliveCell> kept;
        kept.reserve(n_cells);
        for (auto& cell : cells_) {
            const BranchWorld& w = (cell.branch == 1) ? world_pos_ : world_neg_;
            bool killed = false;
            std::unordered_map<int, bool> cache;
            for (int gid = old_count; gid < old_count + new_count; ++gid) {
                if (aabb_overlaps_box(w.images[static_cast<size_t>(gid)], cell.box)) {
                    cell.active_global_imgs.push_back(gid);
                    if (!killed && covers_box_owner<false>(w, w.images[static_cast<size_t>(gid)],
                                                           cell.box, cache, nullptr, nullptr)) {
                        killed = true;
                        break;
                    }
                }
            }
            if (!killed) kept.push_back(std::move(cell));
        }
        cells_ = std::move(kept);
    } else {
        std::vector<uint8_t> keep_flag(n_cells, 1);
        #pragma omp parallel for schedule(dynamic, 32) num_threads(n_threads)
        for (size_t ci = 0; ci < n_cells; ++ci) {
            auto& cell = cells_[ci];
            const BranchWorld& w = (cell.branch == 1) ? world_pos_ : world_neg_;
            bool killed = false;
            std::unordered_map<int, bool> cache;
            for (int gid = old_count; gid < old_count + new_count; ++gid) {
                if (aabb_overlaps_box(w.images[static_cast<size_t>(gid)], cell.box)) {
                    cell.active_global_imgs.push_back(gid);
                    if (!killed && covers_box_owner<false>(w, w.images[static_cast<size_t>(gid)],
                                                           cell.box, cache, nullptr, nullptr)) {
                        killed = true;
                        break;
                    }
                }
            }
            if (killed) keep_flag[ci] = 0;
        }
        std::vector<AliveCell> kept;
        kept.reserve(n_cells);
        for (size_t ci = 0; ci < n_cells; ++ci) {
            if (keep_flag[ci]) kept.push_back(std::move(cells_[ci]));
        }
        cells_ = std::move(kept);
    }

    rebuild_cum_vols();
    return {true, used};
}

// -------------------- Public Finishing Workflows --------------------

namespace {

JsonValue serialize_inserted_poses(const std::vector<AcceptedPoseRecord>& poses) {
    std::vector<JsonValue> arr;
    arr.reserve(poses.size());
    for (const auto& p : poses) {
        JsonValue rec = JsonValue::make_object();
        rec.obj_val["x"] = mpq_to_json(p.x);
        rec.obj_val["y"] = mpq_to_json(p.y);
        rec.obj_val["branch"] = JsonValue::make_int(p.branch);
        rec.obj_val["t"] = mpq_to_json(p.t);
        rec.obj_val["theta_rad"] = JsonValue::make_double(p.theta_rad);
        arr.push_back(std::move(rec));
    }
    return JsonValue::make_array(std::move(arr));
}

JsonValue serialize_acceptance_events(const std::vector<AcceptanceEventRecord>& events) {
    std::vector<JsonValue> arr;
    arr.reserve(events.size());
    for (const auto& ev : events) {
        JsonValue rec = JsonValue::make_object();
        rec.obj_val["particle_index"] = JsonValue::make_int(static_cast<int64_t>(ev.particle_index));
        rec.obj_val["wait_proposals"] = JsonValue::make_int_str(std::to_string(ev.wait_proposals));
        rec.obj_val["wait_time"] = JsonValue::make_double(ev.wait_time);
        rec.obj_val["mu_U_before_accept"] = JsonValue::make_double(ev.mu_U_before_accept);
        rec.obj_val["cumulative_proposals"] =
            JsonValue::make_int_str(std::to_string(ev.cumulative_proposals));
        rec.obj_val["cumulative_time"] = JsonValue::make_double(ev.cumulative_time);
        arr.push_back(std::move(rec));
    }
    return JsonValue::make_array(std::move(arr));
}

// Exact rational root solver inside (l, r) for linear & quadratic primitive polynomials.
bool solve_rational_root_in_interval(const ZPoly& p, const mpq_class& l, const mpq_class& r,
                                     mpq_class& out_root) {
    if (p.degree() == 1) {
        mpq_class cand(-p.c[0], p.c[1]);
        cand.canonicalize();
        if (l < cand && cand < r) {
            out_root = cand;
            return true;
        }
        return false;
    }
    if (p.degree() == 2) {
        const mpz_class& c = p.c[0];
        const mpz_class& b = p.c[1];
        const mpz_class& a = p.c[2];
        mpz_class disc = b * b - 4 * a * c;
        if (disc < 0 || !mpz_perfect_square_p(disc.get_mpz_t())) return false;
        mpz_class sq;
        mpz_sqrt(sq.get_mpz_t(), disc.get_mpz_t());
        for (int sgn_sq : {-1, 1}) {
            mpq_class cand(-b + sgn_sq * sq, 2 * a);
            cand.canonicalize();
            if (l < cand && cand < r) {
                out_root = cand;
                return true;
            }
        }
    }
    return false;
}

AcceptedPoseRecord extract_witness_pose_cpp(
    const JsonValue& scene,
    const JsonValue& witness_v,
    int64_t grid,
    Rule rule) {
    SceneData sd = parse_and_lift_scene(scene);
    const auto& warr = witness_v.as_array();
    int64_t tile = warr[0].as_int64();
    int branch = static_cast<int>(warr[1].as_int64());
    const std::string& path = warr[2].as_string();

    mpfr_t tmp;
    mpfr_init2(tmp, 53);
    Box init_box = make_tile_box(sd.period, grid, tile, tmp);
    Box box = init_box;
    for (int d = 0; d < static_cast<int>(path.size()); ++d) {
        auto [a, b] = split_box_cpp(box, d, tmp);
        box = (path[static_cast<size_t>(d)] == '0') ? std::move(a) : std::move(b);
    }

    auto to_theta = [&](const mpq_class& t_val) -> double {
        constexpr double TWO_PI = 2.0 * std::numbers::pi;
        double th = std::fmod((branch == 1 ? 0.0 : std::numbers::pi) + 2.0 * std::atan(t_val.get_d()),
                              TWO_PI);
        return th < 0.0 ? th + TWO_PI : th;
    };

    if (warr.size() == 4 && warr[3].is_string() && warr[3].as_string() == "center") {
        mpfr_clear(tmp);
        mpq_class x = (box.q[0] + box.q[1]) / 2;
        mpq_class y = (box.q[2] + box.q[3]) / 2;
        mpq_class t = (box.q[4] + box.q[5]) / 2;
        return {x, y, t, branch, to_theta(t)};
    }

    int wi = static_cast<int>(warr[3].as_int64());
    int wj = static_cast<int>(warr[4].as_int64());
    const std::string& addr = warr[5].as_string();
    const std::string& label = warr[6].as_string();

    std::vector<Image> subset;
    std::vector<int> sub_idx;
    for (const auto& im : sd.images) {
        if (im.bbox[0] <= init_box.q[1] && im.bbox[1] >= init_box.q[0] &&
            im.bbox[2] <= init_box.q[3] && im.bbox[3] >= init_box.q[2]) {
            subset.push_back(im);
            sub_idx.push_back(static_cast<int>(subset.size()) - 1);
        }
    }
    BranchWorld world = build_branch_world(subset, branch, tmp);
    TileLocalChart tchart = build_tile_chart(world, sub_idx);
    mpfr_clear(tmp);

    std::vector<int> active;
    for (size_t i = 0; i < world.images.size(); ++i) {
        if (aabb_overlaps_box(world.images[i], box)) active.push_back(static_cast<int>(i));
    }
    std::vector<int> used;
    for (int ok : active) {
        for (const auto& row : tchart.owners[static_cast<size_t>(ok)].groups) {
            for (int lid : row) used.push_back(lid);
        }
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    const int wall = static_cast<int>(used.size());
    std::unordered_map<int, int> l2arr;
    for (int i = 0; i < wall; ++i) l2arr[used[static_cast<size_t>(i)]] = i;
    struct ArrLine { ZPoly a, b, c; };
    std::vector<ArrLine> lines(static_cast<size_t>(wall + 4));
    for (int i = 0; i < wall; ++i) {
        const auto& lt = tchart.lines[static_cast<size_t>(used[static_cast<size_t>(i)])];
        lines[i] = {lt.a, lt.b, lt.c};
    }
    auto set_wall = [&](int idx, int ca, int cb, const mpq_class& qc) {
        const mpz_class& den = qc.get_den();
        const mpz_class& num = qc.get_num();
        if (ca != 0) lines[idx].a = ZPoly{{mpz_class(ca) * den}};
        if (cb != 0) lines[idx].b = ZPoly{{mpz_class(cb) * den}};
        if (num != 0) lines[idx].c = ZPoly{{num}};
        lines[idx].a.trim(); lines[idx].b.trim(); lines[idx].c.trim();
    };
    set_wall(wall + 0, 1, 0, -box.q[0]);
    set_wall(wall + 1, -1, 0, box.q[1]);
    set_wall(wall + 2, 0, 1, -box.q[2]);
    set_wall(wall + 3, 0, -1, box.q[3]);

    SturmCache sc;
    std::vector<int> keys;
    const ArrLine& u = lines[static_cast<size_t>(wi)];
    const ArrLine& v = lines[static_cast<size_t>(wj)];
    ZPoly d_raw = u.a * v.b - v.a * u.b;
    ZPoly x_raw = u.b * v.c - v.b * u.c;
    ZPoly y_raw = u.c * v.a - v.c * u.a;
    keys.push_back(sc.intern(d_raw.primitive_pos()));
    for (int m = 0; m < wall + 4; ++m) {
        keys.push_back(sc.intern((lines[m].a * x_raw + lines[m].b * y_raw + lines[m].c * d_raw).primitive_pos()));
    }
    if (rule == Rule::Balanced) {
        std::vector<int> dids;
        for (int i = 0; i < wall; ++i) dids.push_back(tchart.line_dir[used[i]]);
        std::sort(dids.begin(), dids.end());
        dids.erase(std::unique(dids.begin(), dids.end()), dids.end());
        for (size_t i = 0; i < dids.size(); ++i)
            for (size_t j = i + 1; j < dids.size(); ++j) {
                const auto& da = tchart.dirs[dids[i]];
                const auto& db = tchart.dirs[dids[j]];
                keys.push_back(sc.intern((da.a * db.b - da.b * db.a).primitive_pos()));
                keys.push_back(sc.intern((da.a * db.a + da.b * db.b).primitive_pos()));
            }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    mpq_class lo = box.q[4], hi = box.q[5];
    mpq_class t_val = 0;
    if (label == "anchor") {
        t_val = 0;
    } else {
        for (char bit : addr) {
            mpq_class mid = (lo + hi) / 2;
            if (bit == '0') hi = std::move(mid);
            else lo = std::move(mid);
        }
        auto get_common = [&](bool& has_common) -> ZPoly {
            has_common = false;
            ZPoly common;
            for (int kpid : keys) {
                if (sc.endpoint_data(kpid, lo, hi).roots == 1) {
                    const ZPoly& sf = sc.get_sturm(kpid)[0];
                    if (!has_common) { common = sf; has_common = true; }
                    else common = ZPoly::gcd(common, sf);
                }
            }
            return common;
        };
        if (label == "lo") {
            t_val = lo;
        } else if (label == "hi") {
            t_val = hi;
        } else if (label == "left" || label == "right") {
            bool has_c = false;
            ZPoly common = get_common(has_c);
            if (!has_c) {
                t_val = (lo + hi) / 2;
            } else {
                int cpid = sc.intern(common);
                const auto& seq = sc.get_sturm(cpid);
                mpq_class a = lo, b_hi = hi;
                int s_l = SturmCache::side_sign(common, a, 1);
                bool ok = false;
                for (int step = 0; step < 120; ++step) {
                    mpq_class mid = (a + b_hi) / 2;
                    int sm = common.eval_sgn_mpq(mid);
                    if (label == "left") {
                        if (sm == s_l && sm != 0 && SturmCache::count_roots(seq, lo, mid) == 0) {
                            t_val = mid; ok = true; break;
                        }
                        b_hi = mid;
                    } else {
                        if (sm != s_l && sm != 0 && SturmCache::count_roots(seq, mid, hi) == 0) {
                            t_val = mid; ok = true; break;
                        }
                        a = mid;
                    }
                }
                if (!ok) throw std::runtime_error("failed to isolate rational point in open sector");
            }
        } else if (label == "root") {
            bool has_c = false;
            ZPoly common = get_common(has_c);
            if (!has_c || !solve_rational_root_in_interval(common, lo, hi, t_val)) {
                throw std::invalid_argument(
                    "algebraic root witness of degree >= 2 has no rational coordinates");
            }
        } else {
            throw std::invalid_argument("unknown witness label: " + label);
        }
    }

    mpq_class dv = d_raw.eval(t_val);
    if (dv == 0) throw std::invalid_argument("witness intersection denominator vanished");
    mpq_class xv = x_raw.eval(t_val) / dv;
    mpq_class yv = y_raw.eval(t_val) / dv;
    return {xv, yv, t_val, branch, to_theta(t_val)};
}

}  // namespace

JsonValue rsa_uniform_finish(const JsonValue& scene, const RsaFinishConfig& cfg) {
    auto t0 = std::chrono::steady_clock::now();
    if (cfg.refine_trigger < 1) throw std::invalid_argument("refine_trigger must be positive");

    MeasurePreservingStepper stepper(
        scene, cfg.seed, cfg.depth, cfg.grid, cfg.rule, cfg.workers,
        cfg.arrival_rate, cfg.k_prev, cfg.t_prev, cfg.trace_active_cap);

    size_t initial_count = stepper.scene().at("owners").as_array().size();
    int64_t rejects_since_refine = 0;
    int64_t stalled_at_limit = 0;
    bool at_limit_checked = false;
    std::string stop_reason;

    while (stepper.num_cells() > 0) {
        if (cfg.max_steps >= 0 &&
            static_cast<int64_t>(stepper.inserted_poses().size()) >= cfg.max_steps) {
            stop_reason = "MAX_STEPS_REACHED";
            break;
        }
        if (cfg.max_total_proposals >= 0 &&
            stepper.total_proposals() >= static_cast<uint64_t>(cfg.max_total_proposals)) {
            stop_reason = "MAX_PROPOSALS_REACHED";
            break;
        }
        int batch = std::min<int>(64, std::max<int>(1, static_cast<int>(cfg.refine_trigger - rejects_since_refine)));
        auto [accepted, used] = stepper.step_batch(batch);
        if (accepted) {
            rejects_since_refine = 0;
            stalled_at_limit = 0;
            at_limit_checked = false;
        } else {
            rejects_since_refine += used;
            if (rejects_since_refine >= cfg.refine_trigger) {
                if (!at_limit_checked) {
                    stepper.refine_once(true);
                }
                rejects_since_refine = 0;
                if (stepper.num_cells() > 0 && stepper.alive_at_limit() == stepper.num_cells()) {
                    at_limit_checked = true;
                    stalled_at_limit += cfg.refine_trigger;
                    if (stalled_at_limit >= cfg.max_stalled_at_limit) {
                        stop_reason = "DEPTH_LIMIT_ALIVENESS_CHECK";
                        break;
                    }
                } else {
                    at_limit_checked = false;
                    stalled_at_limit = 0;
                }
            }
        }
    }

    JsonValue cert = JsonValue::make_null();
    JsonValue term_cert = JsonValue::make_null();
    JsonValue verified_v = JsonValue::make_null();
    std::string status;

    if (stop_reason == "MAX_STEPS_REACHED" || stop_reason == "MAX_PROPOSALS_REACHED") {
        status = stop_reason;
    } else {
        term_cert = certify_terminal(
            stepper.scene(), cfg.depth, stepper.grid(), cfg.rule, cfg.workers, cfg.closed_depth);
        status = term_cert.at("terminal_status").as_string();
        if (status == "STRICT_SATURATED") cert = term_cert.at("strict_certificate");
        if (cfg.verify_final) {
            verified_v = JsonValue::make_string(verify_terminal(stepper.scene(), term_cert, cfg.workers));
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    JsonValue stats = JsonValue::make_object();
    stats.obj_val["initial_owners"] = JsonValue::make_int(static_cast<int64_t>(initial_count));
    stats.obj_val["inserted_count"] = JsonValue::make_int(static_cast<int64_t>(stepper.inserted_poses().size()));
    stats.obj_val["final_owners"] =
        JsonValue::make_int(static_cast<int64_t>(stepper.scene().at("owners").as_array().size()));
    stats.obj_val["u_proposals"] = JsonValue::make_int_str(std::to_string(stepper.u_proposals_total()));
    stats.obj_val["total_proposals"] = JsonValue::make_int_str(std::to_string(stepper.total_proposals()));
    stats.obj_val["total_time"] = JsonValue::make_double(stepper.total_time());
    stats.obj_val["k_prev"] = JsonValue::make_int_str(std::to_string(cfg.k_prev));
    stats.obj_val["arrival_rate"] = JsonValue::make_double(cfg.arrival_rate);
    stats.obj_val["refinements"] = JsonValue::make_int(static_cast<int64_t>(stepper.refinements()));
    stats.obj_val["remaining_cells"] = JsonValue::make_int(static_cast<int64_t>(stepper.num_cells()));
    stats.obj_val["remaining_mu_U"] = JsonValue::make_double(stepper.mu_U());
    stats.obj_val["pruned_by_owner"] = JsonValue::make_int(static_cast<int64_t>(stepper.pruned_by_owner()));
    stats.obj_val["pruned_by_trace"] = JsonValue::make_int(static_cast<int64_t>(stepper.pruned_by_trace()));
    stats.obj_val["grid"] = JsonValue::make_int(stepper.grid());
    stats.obj_val["depth"] = JsonValue::make_int(cfg.depth);
    stats.obj_val["rule"] = JsonValue::make_string(rule_name(cfg.rule));
    stats.obj_val["seed"] = JsonValue::make_int_str(std::to_string(cfg.seed));
    stats.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);

    JsonValue out = JsonValue::make_object();
    out.obj_val["schema"] = JsonValue::make_string("strict-rsa-finish/v1");
    out.obj_val["status"] = JsonValue::make_string(status);
    out.obj_val["mode"] = JsonValue::make_string("rsa_uniform");
    out.obj_val["distribution_preserving"] = JsonValue::make_bool(true);
    out.obj_val["soundness_completeness_decoupled"] = JsonValue::make_bool(true);
    out.obj_val["scene"] = stepper.scene();
    out.obj_val["certificate"] = std::move(cert);
    out.obj_val["terminal_certificate"] = std::move(term_cert);
    out.obj_val["verified_verdict"] = std::move(verified_v);
    out.obj_val["inserted_poses"] = serialize_inserted_poses(stepper.inserted_poses());
    out.obj_val["acceptance_events"] = serialize_acceptance_events(stepper.acceptance_events());
    out.obj_val["stats"] = std::move(stats);
    return out;
}

JsonValue deterministic_finish(const JsonValue& scene, const DetFinishConfig& cfg) {
    auto t0 = std::chrono::steady_clock::now();
    const JsonValue* field_v = scene.find("field");
    if (field_v != nullptr && !field_v->is_null()) {
        throw std::invalid_argument("deterministic_finish requires rational coordinates (field=null)");
    }
    if (cfg.depth < 0 || cfg.depth > 60) throw std::invalid_argument("depth must be in [0,60]");

    JsonValue work_scene = scene;
    validate_scene_zero_overlap_linear(work_scene);

    SceneData init_sd = parse_and_lift_scene(work_scene);
    int64_t used_grid = (cfg.grid > 0) ? cfg.grid : compute_default_grid(init_sd.period, init_sd.candidate_parts);
    size_t initial_count = work_scene.at("owners").as_array().size();
    std::vector<AcceptedPoseRecord> inserted_poses;

    while (true) {
        JsonValue cert = solve_open(work_scene, cfg.depth, used_grid, cfg.rule, cfg.workers);
        if (cert.at("verdict").as_string() == "SATURATED") {
            JsonValue verified_v = cfg.verify_final
                                       ? JsonValue::make_string(verify_open(work_scene, cert, cfg.workers))
                                       : JsonValue::make_null();
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            JsonValue stats = JsonValue::make_object();
            stats.obj_val["initial_owners"] = JsonValue::make_int(static_cast<int64_t>(initial_count));
            stats.obj_val["inserted_count"] = JsonValue::make_int(static_cast<int64_t>(inserted_poses.size()));
            stats.obj_val["final_owners"] =
                JsonValue::make_int(static_cast<int64_t>(work_scene.at("owners").as_array().size()));
            stats.obj_val["grid"] = JsonValue::make_int(used_grid);
            stats.obj_val["depth"] = JsonValue::make_int(cfg.depth);
            stats.obj_val["rule"] = JsonValue::make_string(rule_name(cfg.rule));
            stats.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);

            JsonValue out = JsonValue::make_object();
            out.obj_val["schema"] = JsonValue::make_string("strict-rsa-finish/v1");
            out.obj_val["status"] = JsonValue::make_string("STRICT_SATURATED");
            out.obj_val["mode"] = JsonValue::make_string("deterministic_witness");
            out.obj_val["distribution_preserving"] = JsonValue::make_bool(false);
            out.obj_val["scene"] = std::move(work_scene);
            out.obj_val["certificate"] = std::move(cert);
            out.obj_val["verified_verdict"] = std::move(verified_v);
            out.obj_val["inserted_poses"] = serialize_inserted_poses(inserted_poses);
            out.obj_val["stats"] = std::move(stats);
            return out;
        }
        if (cfg.max_steps >= 0 && static_cast<int64_t>(inserted_poses.size()) >= cfg.max_steps) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            JsonValue stats = JsonValue::make_object();
            stats.obj_val["initial_owners"] = JsonValue::make_int(static_cast<int64_t>(initial_count));
            stats.obj_val["inserted_count"] = JsonValue::make_int(static_cast<int64_t>(inserted_poses.size()));
            stats.obj_val["final_owners"] =
                JsonValue::make_int(static_cast<int64_t>(work_scene.at("owners").as_array().size()));
            stats.obj_val["grid"] = JsonValue::make_int(used_grid);
            stats.obj_val["depth"] = JsonValue::make_int(cfg.depth);
            stats.obj_val["rule"] = JsonValue::make_string(rule_name(cfg.rule));
            stats.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);

            JsonValue out = JsonValue::make_object();
            out.obj_val["schema"] = JsonValue::make_string("strict-rsa-finish/v1");
            out.obj_val["status"] = JsonValue::make_string("MAX_STEPS_REACHED");
            out.obj_val["mode"] = JsonValue::make_string("deterministic_witness");
            out.obj_val["distribution_preserving"] = JsonValue::make_bool(false);
            out.obj_val["scene"] = std::move(work_scene);
            out.obj_val["certificate"] = std::move(cert);
            out.obj_val["verified_verdict"] = JsonValue::make_null();
            out.obj_val["inserted_poses"] = serialize_inserted_poses(inserted_poses);
            out.obj_val["stats"] = std::move(stats);
            return out;
        }
        AcceptedPoseRecord pose =
            extract_witness_pose_cpp(work_scene, cert.at("witness"), used_grid, cfg.rule);
        mpq_class wx = mod_period(pose.x, init_sd.period);
        mpq_class wy = mod_period(pose.y, init_sd.period);
        JsonValue new_owner = make_rotated_owner(init_sd.candidate_parts, wx, wy, pose.branch, pose.t);
        work_scene.obj_val["owners"].arr_val.push_back(std::move(new_owner));
        pose.x = wx;
        pose.y = wy;
        inserted_poses.push_back(std::move(pose));
    }
}

}  // namespace strict_barrier
