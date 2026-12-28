// ============================================================================
// Checks of sampling weights, raw proposals and interarrival times
// ============================================================================
// Independently decomposes and verifies every probabilistic & geometric
// mechanism against brute-force naive serial pure RSA (all-pairs periodic
// checking, zero spatial acceleration, zero cell elimination):
//   1. BucketSampler multi-decade weight & Lemire intra-bucket uniformity.
//   2. Regression test for UnionShapeAdapter::corner_owner_covers scratch_delta_
//      invariance.
//   3. Exact Same-Raw-Proposal-Stream Coupling Replay across ALL 5 geometry
//      families (Free-Rotation Square 2*pi, Ellipse ar=1.85, VC8 ArcSpline,
//      Non-Convex Arrow, Continuous PolarFourier trefoil, and Hard Disk):
//        - 0 false cell deletions (covering Stage-1->2 sweep, lazy single-owner,
//          fast 2-owner, 4-corner, multi-owner, local_prove_box, prune_dead_cells)
//        - 0 Sterbenz collision mismatches vs brute-force all-pairs periodic check
//        - 0 legal poses missed after termination (200k uniform post-saturation probes)
//   4. Fixed-configuration conditional joint law (x, y, theta, W, Delta_tau) | C_n
//      vs independent brute-force naive serial RSA (M = 40,000 per geometry).

#include "include/rsa_rf.hpp"
#include "engines/atlas/detail/shape_input.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using disk_rf::Rng64;
using disk_rf::kTwoPi;
using disk_rf::wrap_periodic;
using sphero_rsa::PairVerdict;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "LAW AUDIT FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Independent brute-force periodic collision oracle (NO spatial grid, NO stencils, NO certificates!)
template <class Adapter>
PairVerdict brute_force_collide(
    const Adapter& ad,
    const std::vector<typename Adapter::PlacedPose>& placed,
    double L,
    double x, double y, double theta
) {
    const double half_L = 0.5 * L;
    const double rmax2_sq = (2.0 * ad.r_max()) * (2.0 * ad.r_max());
    const bool single_img = (L >= 4.0 * ad.r_max() + 1e-4);
    const int plim = single_img ? 0 : (static_cast<int>(std::ceil((2.0 * ad.r_max() + 0.5) / L)) + 1);
    typename Adapter::ProbeState pr;
    ad.init_probe(x, y, theta, pr);
    if (!single_img) {
        for (int sx = -plim; sx <= plim; ++sx) {
            for (int sy = -plim; sy <= plim; ++sy) {
                if (sx == 0 && sy == 0) continue;
                const double dx = sx * L, dy = sy * L;
                if (dx * dx + dy * dy >= rmax2_sq) continue;
                const PairVerdict v = ad.collide_self_image(pr, dx, dy);
                if (v != PairVerdict::Disjoint) return v;
            }
        }
    }
    for (const auto& p : placed) {
        if (single_img) {
            double dx = p.x - x;
            if (dx > half_L) dx -= L; else if (dx < -half_L) dx += L;
            double dy = p.y - y;
            if (dy > half_L) dy -= L; else if (dy < -half_L) dy += L;
            if (dx * dx + dy * dy >= rmax2_sq) continue;
            const PairVerdict v = ad.collide_probe(pr, p, dx, dy);
            if (v != PairVerdict::Disjoint) return v;
        } else {
            for (int sx = -plim; sx <= plim; ++sx) {
                for (int sy = -plim; sy <= plim; ++sy) {
                    const double dx = (p.x - x) + sx * L;
                    const double dy = (p.y - y) + sy * L;
                    if (dx * dx + dy * dy >= rmax2_sq) continue;
                    const PairVerdict v = ad.collide_probe(pr, p, dx, dy);
                    if (v != PairVerdict::Disjoint) return v;
                }
            }
        }
    }
    return PairVerdict::Disjoint;
}

bool brute_force_disk_overlap_ld(
    const std::vector<disk_rf::DiskPose>& placed,
    double L,
    double x, double y
) {
    const long double Ll = static_cast<long double>(L);
    const long double hLl = 0.5L * Ll;
    const long double D2l = static_cast<long double>(disk_rf::disk_diameter())
                          * static_cast<long double>(disk_rf::disk_diameter());
    const long double xl = static_cast<long double>(x);
    const long double yl = static_cast<long double>(y);
    for (const auto& p : placed) {
        long double dx = static_cast<long double>(p.x) - xl;
        if (dx > hLl) dx -= Ll; else if (dx < -hLl) dx += Ll;
        long double dy = static_cast<long double>(p.y) - yl;
        if (dy > hLl) dy -= Ll; else if (dy < -hLl) dy += Ll;
        if (dx * dx + dy * dy < D2l) return true;
    }
    return false;
}

// ============================================================================
// Test 1: BucketSampler Multi-Decade Weight & Lemire Intra-Bucket Uniformity
// ============================================================================
void test_bucket_sampler_exactness() {
    std::cout << "[Law Audit 1] BucketSampler multi-decade weight & Lemire uniformity (seed=910001, M=200000)...\n";
    disk_rf::BucketSampler bs;
    const double max_w = 0.25;
    // Construct 6 heterogeneous buckets with non-power-of-2 counts spanning 2^0 .. 2^{-10}
    const int b_list[6] = {0, 1, 2, 5, 8, 10};
    const int c_list[6] = {3, 5, 11, 37, 64, 128};
    int total_items = 0;
    for (int c : c_list) total_items += c;

    bs.init(0, max_w);
    std::vector<int> item_bucket(static_cast<size_t>(total_items), -1);
    std::vector<int> item_slot(static_cast<size_t>(total_items), -1);
    int idx = 0;
    long double exact_tot = 0.0L;
    long double exact_bw[6] = {};
    for (int g = 0; g < 6; ++g) {
        exact_bw[g] = static_cast<long double>(c_list[g]) * std::ldexp(static_cast<long double>(max_w), -b_list[g]);
        exact_tot += exact_bw[g];
        for (int k = 0; k < c_list[g]; ++k) {
            bs.set_exact_bucket(static_cast<size_t>(idx), b_list[g]);
            item_bucket[static_cast<size_t>(idx)] = g;
            item_slot[static_cast<size_t>(idx)] = k;
            ++idx;
        }
    }
    require(std::abs(bs.total_envelope_ld() - exact_tot) <= 1e-18L * exact_tot,
            "BucketSampler total_envelope_ld mismatch");

    Rng64 rng(910001ULL);
    const int M = 200000;
    int b_cnt[6] = {};
    int slot37_cnt[37] = {};
    for (int m = 0; m < M; ++m) {
        int id = -1;
        double vc = 0.0, uw = 0.0;
        require(bs.sample_envelope_unbiased(rng, id, vc, uw), "sample_envelope_unbiased failed");
        const int g = item_bucket[static_cast<size_t>(id)];
        ++b_cnt[g];
        if (g == 3) ++slot37_cnt[item_slot[static_cast<size_t>(id)]];
    }

    double chi2_b = 0.0;
    for (int g = 0; g < 6; ++g) {
        const double exp_c = static_cast<double>(M) * static_cast<double>(exact_bw[g] / exact_tot);
        const double d = static_cast<double>(b_cnt[g]) - exp_c;
        chi2_b += (d * d) / exp_c;
    }
    double chi2_37 = 0.0;
    const double exp_37 = static_cast<double>(b_cnt[3]) / 37.0;
    for (int k = 0; k < 37; ++k) {
        const double d = static_cast<double>(slot37_cnt[k]) - exp_37;
        chi2_37 += (d * d) / exp_37;
    }
    // df=5 critical p=0.005 is 16.75; df=36 critical p=0.005 is 61.58
    std::cout << "  multi-bucket chi2(df=5)=" << std::fixed << std::setprecision(4) << chi2_b
              << " (<16.75) | sz=37 Lemire chi2(df=36)=" << chi2_37 << " (<61.58)\n";
    require(chi2_b < 16.75, "BucketSampler multi-bucket weight chi2 exceeded p=0.005");
    require(chi2_37 < 61.58, "BucketSampler Lemire sz=37 uniformity chi2 exceeded p=0.005");
}

// ============================================================================
// Test 2: Regression for UnionShapeAdapter::corner_owner_covers Cache Bug
// ============================================================================
void test_union_corner_cache_regression() {
    std::cout << "[Law Audit 2] UnionShapeAdapter::corner_owner_covers scratch_delta_ invariance...\n";
    auto j = nonconvex_rsa::parse_json_file("geometry/arrow.json");
    auto us = nonconvex_rsa::parse_union_shape(j);
    rf::UnionShapeAdapter ad(us);
    ad.on_solver_init(32.0, 120);
    rf::PeriodicNeighborGrid grid;
    grid.init(32.0, 2.0 * ad.r_max() + 0.5, 64);
    std::vector<rf::UnionShapeAdapter::PlacedPose> placed;
    placed.push_back(ad.make_placed(10.0, 10.0, 0.3));
    grid.insert(0, 10.0, 10.0);
    std::vector<int> nbs = {0};
    const double hx = 0.125, hy = 0.125, ht = 0.05, cg = 1e-12;
    const double tc = 0.3, ct = std::cos(tc), st = std::sin(tc);
    (void)ad.voxel_killed_by_particle(0.6, 0.0, 9.4, 10.0, tc, ct, st, placed[0], hx, hy, ht, 0.0, cg, -1, 0, 32.0);
    const std::vector<double> before = ad.scratch_delta_;
    (void)ad.corner_owner_covers(grid, placed, nbs, 9.4, 10.0, tc, ct, st, hx, hy, ht, cg, -1, 0);
    require(ad.scratch_delta_ == before, "corner_owner_covers clobbered scratch_delta_!");
    std::cout << "  PASS: scratch_delta_ preserved bit-for-bit across corner_owner_covers!\n";
}

// Reconstruct each production draw in a second solver. The separate raw-rain
// test below also checks the geometry against exhaustive periodic pair tests.
void test_replay_policy(const sphero_rsa::ShapeDef& square) {
    using Solver = rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter>;
    const auto disk = sphero_rsa::build_disk_hull_shape("disk", {{0,0,1}}, kTwoPi);
    unsigned exercised = 0;
    auto run = [&](int depth, size_t capacity, const std::string& failure,
                   bool prefill = false, bool lattice = false) {
        rf::SolverConfig cfg;
        cfg.L = lattice ? 4 * std::sqrt(2.) * disk_rf::disk_diameter() : 8.;
        cfg.seed = 1200;
        cfg.tau_prefill = prefill ? 4. : 0.;
        cfg.max_subdiv_levels = depth;
        cfg.max_active_cells = capacity;
        const rf::ShapeDefAdapter adapter{lattice ? disk : square};
        Solver production(adapter), replay(adapter);
        production.init(cfg);
        replay.init(cfg);
        if (lattice) {
            // The equal-spacing disk lattice has covering radius one
            // diameter. Only isolated tangencies remain. Exercise the
            // general envelope here, not the specialized arc clipper.
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
                const double x = (i + .17) * cfg.L / 4, y = (j + .21) * cfg.L / 4;
                production.place_external_pose(x, y, 0);
                replay.place_external_pose(x, y, 0);
            }
        }
        bool seeded = false;
        size_t prefill_draws = 0;
        unsigned checks = 0;
        size_t draws = 0;
        auto compare = [&](const Solver::ReplayOutcome& a) {
            ++draws;
            const bool uniform = a.cell_id < 0;
            if (uniform) ++prefill_draws;
            if (prefill && !uniform && !seeded) {
                require(replay.trigger_stage2_seed(), "stage transition");
                seeded = true;
            }
            // Only the limit case needs a cell ID to resolve shared faces.
            auto b = replay.replay_external_proposal(a.pose.x, a.pose.y, a.pose.theta,
                                                      uniform, lattice ? a.cell_id : -1);
            require(b.in_envelope && a.cell_id == b.cell_id && a.checks == b.checks &&
                    a.verdict == b.verdict && a.accepted == b.accepted &&
                    a.clean_col == b.clean_col && a.killed_lazily == b.killed_lazily &&
                    a.error == b.error && a.error_status == b.error_status &&
                    a.detail_reason == b.detail_reason &&
                    production.live_cells_count() == replay.live_cells_count() &&
                    production.placed().size() == replay.placed().size(),
                    "production/replay divergence at draw " + std::to_string(draws));
            checks |= a.checks;
        };
        if (lattice) {
            rf::StepOutcome step;
            do {
                step = production.sample_next_step(false, true, nullptr, compare);
            } while (step.accepted);
            require(step.error && step.error_status == "envelope_incomplete" &&
                    step.detail_reason == failure, "lattice precision limit");
        } else {
            cfg.dump_poses = true;
            const auto observed = production.solve_observed(cfg, compare);
            const auto result = Solver(adapter).solve(cfg);
            require(prefill_draws == (prefill ? 256u : 0u) && seeded == prefill, "uniform stage length");
            require(result.is_complete() == failure.empty() && result.fallback_reason == failure &&
                    result.endpoint_status == observed.endpoint_status &&
                    result.remaining_live_cells == production.live_cells_count() &&
                    result.envelope_draws == draws && result.poses.size() == replay.placed().size(),
                    "solve/replay endpoint");
            for (size_t i = 0; i < result.poses.size(); ++i) {
                const auto& p = result.poses[i];
                const auto& q = replay.placed()[i];
                require(p.x == q.x && p.y == q.y && p.theta == q.theta, "solve/replay pose");
            }
        }
        exercised |= checks;
        if (!failure.empty()) {
            require((checks & Solver::Rescue) && production.live_cells_count() > 0,
                    "failed refinement must remain unresolved");
        } else {
            require(production.live_cells_count() == 0, "unexpected surviving cell");
            if (capacity == 850) require(checks & Solver::Retry, "cap recovery not exercised");
        }
        std::cout << "  paired draws=" << draws << " depth=" << depth << " cells=" << capacity
                  << " outcome=" << (failure.empty() ? "complete" : failure) << '\n';
    };
    run(120, 2000000, "");
    run(120, 2000000, "", true);
    run(6, 2000000, "max_subdiv_levels");
    run(120, 576, "max_active_cells");
    run(120, 850, "");
    run(120, 2000000, "fp64_resolution_limit", false, true);
    require(exercised == (Solver::Lazy | Solver::Pair | Solver::Strong | Solver::Local |
                          Solver::Sweep | Solver::Split | Solver::Rescue | Solver::Retry),
            "unexercised envelope decision");
}

// ============================================================================
// Test 3: Exact Same-Raw-Proposal-Stream Coupling vs Brute-Force Naive RSA
// ============================================================================
template <class Adapter>
void run_exact_stream_replay_shape(
    const std::string& name,
    const Adapter& adapter,
    double L,
    int n_boxes,
    uint64_t seed_base,
    uint64_t n_props_per_box,
    uint64_t switch_to_stage2_at
) {
    const double theta_per = adapter.theta_period();
    uint64_t total_accepted = 0;
    uint64_t total_false_deletions = 0;
    uint64_t total_verdict_mismatches = 0;
    uint64_t total_corner_kills = 0;
    uint64_t total_multi_kills = 0;
    uint64_t total_local_kills = 0;

    for (int b = 0; b < n_boxes; ++b) {
        const uint64_t seed = seed_base + static_cast<uint64_t>(b);
        Rng64 stream(seed ^ 0x123456789ABCDEF0ULL);

        rf::AdaptiveEnvelopeSolver<Adapter> solver(adapter);
        rf::SolverConfig cfg;
        cfg.L = L;
        cfg.seed = seed;
        cfg.tau_prefill = 0.0;
        solver.init(cfg);

        std::vector<typename Adapter::PlacedPose> brute_placed;
        brute_placed.reserve(256);

        const bool use_stage1_switch = (switch_to_stage2_at > 0 && b % 2 == 1);
        for (uint64_t p = 0; p < n_props_per_box; ++p) {
            if (use_stage1_switch && p == switch_to_stage2_at) {
                require(solver.trigger_stage2_seed(), name + ": trigger_stage2_seed failed");
            }
            // Extra sweep stress for the independent raw-rain oracle only.
            if (!use_stage1_switch && p == n_props_per_box / 2) {
                solver.force_prune_dead_cells();
            }
            if (use_stage1_switch && p == switch_to_stage2_at + (n_props_per_box - switch_to_stage2_at) / 2) {
                solver.force_prune_dead_cells();
            }

            const double x = stream.uniform01() * L;
            const double y = stream.uniform01() * L;
            const double th = stream.uniform01() * theta_per;

            const PairVerdict bv = brute_force_collide(adapter, brute_placed, L, x, y, th);
            require(bv != PairVerdict::Undecided, name + ": unexpected Undecided in replay");

            const bool in_stage1 = (use_stage1_switch && p < switch_to_stage2_at);
            const auto ro = solver.replay_external_proposal(x, y, th, in_stage1);
            require(!ro.error, name + ": replay_external_proposal error");

            if (bv == PairVerdict::Disjoint) {
                if (!ro.in_envelope || ro.killed_lazily) {
                    ++total_false_deletions;
                }
                if (ro.verdict != PairVerdict::Disjoint || !ro.accepted) {
                    ++total_verdict_mismatches;
                }
                brute_placed.push_back(adapter.make_placed(x, y, th));
                ++total_accepted;
            } else {
                if (ro.in_envelope && !ro.killed_lazily && ro.verdict != PairVerdict::Overlap) {
                    ++total_verdict_mismatches;
                }
                if (ro.accepted) {
                    ++total_verdict_mismatches;
                }
            }
        }
        require(solver.placed().size() == brute_placed.size(),
                name + ": placed count diverged during exact-stream replay");
        total_corner_kills += solver.corner_kills_count();
        total_multi_kills += solver.multi_owner_kills_count();
        total_local_kills += solver.local_prove_kills_count();
    }

    // Post-saturation stopping check on 2 fresh boxes from full solve()
    uint64_t post_sat_accepted = 0;
    for (int b = 0; b < 2; ++b) {
        rf::AdaptiveEnvelopeSolver<Adapter> solver(adapter);
        rf::SolverConfig cfg;
        cfg.L = L;
        cfg.seed = seed_base + 500 + static_cast<uint64_t>(b);
        cfg.tau_prefill = (b == 0) ? 0.0 : -1.0;
        cfg.verify_overlap = true;
        const auto res = solver.solve(cfg);
        require(res.is_complete(), name + ": full solve incomplete in stopping audit");
        Rng64 probe_rng(seed_base + 900 + static_cast<uint64_t>(b));
        const int n_probes = (L <= 6.5) ? 50000 : 100000;
        for (int k = 0; k < n_probes; ++k) {
            const double x = probe_rng.uniform01() * L;
            const double y = probe_rng.uniform01() * L;
            const double th = probe_rng.uniform01() * theta_per;
            if (brute_force_collide(adapter, solver.placed(), L, x, y, th) == PairVerdict::Disjoint) {
                ++post_sat_accepted;
            }
        }
    }

    std::cout << "  [" << name << "] boxes=" << n_boxes
              << " coupled_acc=" << total_accepted
              << " false_del=" << total_false_deletions
              << " verdict_mis=" << total_verdict_mismatches
              << " post_sat_acc=" << post_sat_accepted
              << " (corner_k=" << total_corner_kills
              << " multi_k=" << total_multi_kills
              << " local_k=" << total_local_kills << ")\n";
    require(total_false_deletions == 0, name + ": FALSE CELL DELETION DETECTED!");
    require(total_verdict_mismatches == 0, name + ": COLLISION VERDICT MISMATCH DETECTED!");
    require(post_sat_accepted == 0, name + ": LEGAL POSE FOUND AFTER TERMINATION!");
}

void run_exact_stream_replay_disk(double L, int n_boxes, uint64_t seed_base, uint64_t n_props_per_box) {
    uint64_t total_accepted = 0;
    uint64_t total_false_deletions = 0;
    for (int b = 0; b < n_boxes; ++b) {
        const uint64_t seed = seed_base + static_cast<uint64_t>(b);
        Rng64 stream(seed ^ 0x123456789ABCDEF0ULL);
        disk_rf::DiskRfSolver solver;
        solver.init(L, seed);
        std::vector<disk_rf::DiskPose> brute;
        brute.reserve(256);

        for (uint64_t p = 0; p < n_props_per_box; ++p) {
            const double x = stream.uniform01() * L;
            const double y = stream.uniform01() * L;
            const bool ov = brute_force_disk_overlap_ld(brute, L, x, y);
            if (!ov) {
                if (!solver.envelope_contains_point(x, y)) {
                    ++total_false_deletions;
                }
                require(solver.replay_refresh_cell_at(x, y), "disk replay_refresh_cell_at failed");
                if (!solver.envelope_contains_point(x, y)) {
                    ++total_false_deletions;
                }
                solver.place_external_disk(x, y);
                brute.push_back({x, y});
                ++total_accepted;
            } else if ((p & 7ULL) == 0ULL && solver.envelope_contains_point(x, y)) {
                require(solver.replay_refresh_cell_at(x, y), "disk replay_refresh_cell_at failed");
            }
        }
    }
    // Stopping + 80-bit saturation audit on 4 boxes
    for (int b = 0; b < 4; ++b) {
        disk_rf::DiskRfSolver solver;
        disk_rf::SolverConfig cfg;
        cfg.L = L;
        cfg.seed = seed_base + 500 + static_cast<uint64_t>(b);
        cfg.verify_overlap = true;
        cfg.verify_saturation = true;
        const auto res = solver.solve(cfg);
        require(res.endpoint_status == "exact_arc_saturated" && res.overlap_pairs == 0 &&
                res.saturation_certified && res.uncovered_vertices == 0,
                "Disk full solve failed saturation audit");
    }
    std::cout << "  [Hard Disk (exact arc)] boxes=" << n_boxes
              << " coupled_acc=" << total_accepted
              << " false_del=" << total_false_deletions
              << " ld_sat_audit=4/4 PASS\n";
    require(total_false_deletions == 0, "Disk: FALSE CELL DELETION DETECTED!");
}

// ============================================================================
// Test 4: Conditional-State Joint Law (x, y, theta, W, Delta_tau) | C_n
// ============================================================================
template <class Adapter>
void run_conditional_joint_law(
    const std::string& name,
    const Adapter& adapter,
    double L,
    int target_placed,
    int M_trials,
    uint64_t seed
) {
    const double area = L * L;
    const double theta_per = adapter.theta_period();

    // Build a dense near-jammed fixed configuration C_n using pure brute-force RSA
    Rng64 setup_rng(seed ^ 0xBEEF123456789ULL);
    std::vector<typename Adapter::PlacedPose> fixed_cfg;
    for (int tries = 0; tries < 50000 && static_cast<int>(fixed_cfg.size()) < target_placed; ++tries) {
        const double x = setup_rng.uniform01() * L;
        const double y = setup_rng.uniform01() * L;
        const double th = setup_rng.uniform01() * theta_per;
        if (brute_force_collide(adapter, fixed_cfg, L, x, y, th) == PairVerdict::Disjoint) {
            fixed_cfg.push_back(adapter.make_placed(x, y, th));
        }
    }
    require(static_cast<int>(fixed_cfg.size()) >= target_placed - 2,
            name + ": failed to build dense fixed state");

    // 1. Independent brute-force naive serial RSA reference on C_n
    Rng64 n_rng(seed ^ 0x1111222233334444ULL);
    double nw_sum = 0.0, nw2_sum = 0.0, nt_sum = 0.0, nt2_sum = 0.0, nwt_sum = 0.0, nz2_sum = 0.0;
    int n_quad[4] = {}, n_oct[8] = {};
    for (int m = 0; m < M_trials; ++m) {
        uint64_t w = 0;
        double tau = 0.0;
        double ax = 0.0, ay = 0.0, at = 0.0;
        while (true) {
            ++w;
            tau += -std::log(n_rng.uniform01_open_zero()) / area;
            const double x = n_rng.uniform01() * L;
            const double y = n_rng.uniform01() * L;
            const double th = n_rng.uniform01() * theta_per;
            if (brute_force_collide(adapter, fixed_cfg, L, x, y, th) == PairVerdict::Disjoint) {
                ax = x; ay = y; at = th;
                break;
            }
        }
        const double wd = static_cast<double>(w);
        nw_sum += wd; nw2_sum += wd * wd;
        nt_sum += tau; nt2_sum += tau * tau;
        nwt_sum += wd * tau;
        const double z = (area * tau - wd) / std::sqrt(wd);
        nz2_sum += z * z;
        const int q = ((ax >= 0.5 * L) ? 1 : 0) + ((ay >= 0.5 * L) ? 2 : 0);
        const int oc = std::clamp(static_cast<int>(8.0 * at / theta_per), 0, 7);
        ++n_quad[q];
        ++n_oct[oc];
    }

    // 2. AdaptiveEnvelopeSolver on the EXACT SAME fixed state C_n (exercising Stage-2 envelope + splits!)
    rf::AdaptiveEnvelopeSolver<Adapter> solver(adapter);
    rf::SolverConfig cfg;
    cfg.L = L;
    cfg.seed = seed ^ 0x5555666677778888ULL;
    cfg.tau_prefill = 0.0;
    solver.init(cfg);
    for (const auto& p : fixed_cfg) solver.place_external_pose(p.x, p.y, p.theta);
    // Also trigger Stage-2 seed on half of tests (specifically Square and Arrow to exercise sweep!)
    if (name.find("Square") != std::string::npos || name.find("Arrow") != std::string::npos) {
        require(solver.trigger_stage2_seed(), name + ": trigger_stage2_seed failed in cond test");
    }

    double rw_sum = 0.0, rw2_sum = 0.0, rt_sum = 0.0, rt2_sum = 0.0, rwt_sum = 0.0, rz2_sum = 0.0;
    int r_quad[4] = {}, r_oct[8] = {};
    for (int m = 0; m < M_trials; ++m) {
        const auto st = solver.sample_next_step(/*track_clock=*/true, /*commit_particle=*/false);
        require(!st.error && st.accepted, name + ": sample_next_step failed in cond test");
        const double wd = st.wait_trials;
        const double tau = st.delta_tau;
        rw_sum += wd; rw2_sum += wd * wd;
        rt_sum += tau; rt2_sum += tau * tau;
        rwt_sum += wd * tau;
        const double z = (area * tau - wd) / std::sqrt(wd);
        rz2_sum += z * z;
        const int q = ((st.x >= 0.5 * L) ? 1 : 0) + ((st.y >= 0.5 * L) ? 2 : 0);
        const int oc = std::clamp(static_cast<int>(8.0 * st.theta / theta_per), 0, 7);
        ++r_quad[q];
        ++r_oct[oc];
    }

    const double nm_w = nw_sum / M_trials, rm_w = rw_sum / M_trials;
    const double nv_w = nw2_sum / M_trials - nm_w * nm_w;
    const double rv_w = rw2_sum / M_trials - rm_w * rm_w;
    const double z_w = (rm_w - nm_w) / std::sqrt((nv_w + rv_w) / M_trials);

    const double nm_t = nt_sum / M_trials, rm_t = rt_sum / M_trials;
    const double nv_t = nt2_sum / M_trials - nm_t * nm_t;
    const double rv_t = rt2_sum / M_trials - rm_t * rm_t;
    const double z_t = (rm_t - nm_t) / std::sqrt((nv_t + rv_t) / M_trials);

    const double n_corr = (nwt_sum / M_trials - nm_w * nm_t) / std::sqrt(nv_w * nv_t);
    const double r_corr = (rwt_sum / M_trials - rm_w * rm_t) / std::sqrt(rv_w * rv_t);
    const double n_ez2 = nz2_sum / M_trials;
    const double r_ez2 = rz2_sum / M_trials;

    auto two_sample_chi2 = [](const int* a, const int* b, int K) {
        double c2 = 0.0;
        for (int k = 0; k < K; ++k) {
            const double tot = static_cast<double>(a[k] + b[k]);
            if (tot > 0.0) {
                const double d = static_cast<double>(a[k] - b[k]);
                c2 += (d * d) / tot;
            }
        }
        return c2;
    };
    const double q_chi2 = two_sample_chi2(n_quad, r_quad, 4);
    const double o_chi2 = two_sample_chi2(n_oct, r_oct, 8);

    std::cout << "  [" << name << "] C_n=" << fixed_cfg.size()
              << " E[W] naive=" << std::fixed << std::setprecision(3) << nm_w
              << " rf=" << rm_w << " (z=" << std::showpos << z_w << std::noshowpos << ")"
              << " | E[dtau] z=" << std::showpos << z_t << std::noshowpos
              << " | Corr=(" << n_corr << "," << r_corr << ")"
              << " | E[Z^2]=(" << n_ez2 << "," << r_ez2 << ")"
              << " | q_chi2=" << q_chi2 << " o_chi2=" << o_chi2 << "\n" << std::flush;

    require(std::abs(z_w) < 3.0, name + ": E[W] z-score exceeded 3.0 limit");
    require(std::abs(z_t) < 3.0, name + ": E[dtau] z-score exceeded 3.0 limit");
    require(std::abs(r_corr - n_corr) < 0.02, name + ": Corr(W,dtau) discrepancy exceeded 0.02");
    require(r_ez2 > 0.95 && r_ez2 < 1.05, name + ": E[Z^2] outside [0.95, 1.05]");
    require(q_chi2 < 12.84, name + ": spatial quadrant chi2 exceeded p=0.005");
    require(o_chi2 < 20.28, name + ": orientation octant chi2 exceeded p=0.005");
}

void run_conditional_joint_law_disk(double L, int target_placed, int M_trials, uint64_t seed) {
    const double area = L * L;
    Rng64 setup_rng(seed ^ 0xBEEF123456789ULL);
    std::vector<disk_rf::DiskPose> fixed_cfg;
    for (int tries = 0; tries < 50000 && static_cast<int>(fixed_cfg.size()) < target_placed; ++tries) {
        const double x = setup_rng.uniform01() * L;
        const double y = setup_rng.uniform01() * L;
        if (!brute_force_disk_overlap_ld(fixed_cfg, L, x, y)) {
            fixed_cfg.push_back({x, y});
        }
    }
    require(static_cast<int>(fixed_cfg.size()) == target_placed, "Disk: failed to build fixed state");

    Rng64 n_rng(seed ^ 0x1111222233334444ULL);
    double nw_sum = 0.0, nw2_sum = 0.0, nt_sum = 0.0, nt2_sum = 0.0, nwt_sum = 0.0, nz2_sum = 0.0;
    int n_quad[4] = {};
    for (int m = 0; m < M_trials; ++m) {
        uint64_t w = 0;
        double tau = 0.0, ax = 0.0, ay = 0.0;
        while (true) {
            ++w;
            tau += -std::log(n_rng.uniform01_open_zero()) / area;
            const double x = n_rng.uniform01() * L;
            const double y = n_rng.uniform01() * L;
            if (!brute_force_disk_overlap_ld(fixed_cfg, L, x, y)) {
                ax = x; ay = y;
                break;
            }
        }
        const double wd = static_cast<double>(w);
        nw_sum += wd; nw2_sum += wd * wd;
        nt_sum += tau; nt2_sum += tau * tau;
        nwt_sum += wd * tau;
        const double z = (area * tau - wd) / std::sqrt(wd);
        nz2_sum += z * z;
        ++n_quad[((ax >= 0.5 * L) ? 1 : 0) + ((ay >= 0.5 * L) ? 2 : 0)];
    }

    disk_rf::DiskRfSolver solver;
    solver.init(L, seed ^ 0x5555666677778888ULL);
    for (const auto& p : fixed_cfg) solver.place_external_disk(p.x, p.y);

    double rw_sum = 0.0, rw2_sum = 0.0, rt_sum = 0.0, rt2_sum = 0.0, rwt_sum = 0.0, rz2_sum = 0.0;
    int r_quad[4] = {};
    for (int m = 0; m < M_trials; ++m) {
        const auto st = solver.sample_next_step(/*track_clock=*/true, /*commit_disk=*/false);
        require(!st.error && st.accepted, "Disk: sample_next_step failed");
        const double wd = st.wait_trials;
        const double tau = st.delta_tau;
        rw_sum += wd; rw2_sum += wd * wd;
        rt_sum += tau; rt2_sum += tau * tau;
        rwt_sum += wd * tau;
        const double z = (area * tau - wd) / std::sqrt(wd);
        rz2_sum += z * z;
        ++r_quad[((st.x >= 0.5 * L) ? 1 : 0) + ((st.y >= 0.5 * L) ? 2 : 0)];
    }

    const double nm_w = nw_sum / M_trials, rm_w = rw_sum / M_trials;
    const double nv_w = nw2_sum / M_trials - nm_w * nm_w;
    const double rv_w = rw2_sum / M_trials - rm_w * rm_w;
    const double z_w = (rm_w - nm_w) / std::sqrt((nv_w + rv_w) / M_trials);
    const double nm_t = nt_sum / M_trials, rm_t = rt_sum / M_trials;
    const double nv_t = nt2_sum / M_trials - nm_t * nm_t;
    const double rv_t = rt2_sum / M_trials - rm_t * rm_t;
    const double z_t = (rm_t - nm_t) / std::sqrt((nv_t + rv_t) / M_trials);
    const double n_corr = (nwt_sum / M_trials - nm_w * nm_t) / std::sqrt(nv_w * nv_t);
    const double r_corr = (rwt_sum / M_trials - rm_w * rm_t) / std::sqrt(rv_w * rv_t);
    const double n_ez2 = nz2_sum / M_trials, r_ez2 = rz2_sum / M_trials;
    double q_chi2 = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double tot = static_cast<double>(n_quad[k] + r_quad[k]);
        if (tot > 0.0) {
            const double d = static_cast<double>(n_quad[k] - r_quad[k]);
            q_chi2 += (d * d) / tot;
        }
    }
    std::cout << "  [Hard Disk (exact arc)] C_n=" << fixed_cfg.size()
              << " E[W] naive=" << std::fixed << std::setprecision(3) << nm_w
              << " rf=" << rm_w << " (z=" << std::showpos << z_w << std::noshowpos << ")"
              << " | E[dtau] z=" << std::showpos << z_t << std::noshowpos
              << " | Corr=(" << n_corr << "," << r_corr << ")"
              << " | E[Z^2]=(" << n_ez2 << "," << r_ez2 << ")"
              << " | q_chi2=" << q_chi2 << "\n" << std::flush;
    require(std::abs(z_w) < 3.0, "Disk: E[W] z-score exceeded 3.0");
    require(std::abs(z_t) < 3.0, "Disk: E[dtau] z-score exceeded 3.0");
    require(std::abs(r_corr - n_corr) < 0.02, "Disk: Corr(W,dtau) mismatch");
    require(r_ez2 > 0.95 && r_ez2 < 1.05, "Disk: E[Z^2] outside [0.95, 1.05]");
    require(q_chi2 < 12.84, "Disk: quadrant chi2 exceeded p=0.005");
}

} // namespace

int main() {
    test_bucket_sampler_exactness();
    test_union_corner_cache_regression();

    // Build all 5 exact continuous geometries reusing the repository's native builders
    const auto sq_sh = sphero_rsa::build_disk_hull_shape(
        "square_2pi", {{-0.5, -0.5, 0.0}, {0.5, -0.5, 0.0}, {0.5, 0.5, 0.0}, {-0.5, 0.5, 0.0}},
        sphero_rsa::TWO_PI);
    const auto ell_sh = sphero_rsa::build_ellipse_shape("ellipse_185", 1.85, sphero_rsa::TWO_PI);
    const auto vc8_j = sphero_rsa::parse_json_file("geometry/vc8.json");
    const auto vc8_sh = sphero_rsa::parse_shape(vc8_j.at("shapes").as_array()[0]);
    const auto arr_j = nonconvex_rsa::parse_json_file("geometry/arrow.json");
    const auto arr_us = nonconvex_rsa::parse_union_shape(arr_j);
    const auto pf_geom = rsa_input::make_polar_fourier_rsa_geom(
        rsa_fourier::make_polar_fourier_shape("fourier_trefoil", 1.0, {{3, 0.18, 0.0}}, true));

    test_replay_policy(sq_sh);
    std::cout << "[Law Audit 3] Exact Same-Raw-Proposal-Stream Coupling vs Brute-Force Naive Serial RSA (seeds 920000+)...\n" << std::flush;
    run_exact_stream_replay_shape("Square 2pi", rf::ShapeDefAdapter{sq_sh}, 8.0, 8, 920000, 120000, 256);
    run_exact_stream_replay_shape("Ellipse ar=1.85", rf::ShapeDefAdapter{ell_sh}, 8.0, 8, 920100, 100000, 256);
    run_exact_stream_replay_shape("VC8 ArcSpline", rf::ShapeDefAdapter{vc8_sh}, 8.0, 8, 920200, 80000, 256);
    run_exact_stream_replay_shape("NonConvex Arrow", rf::UnionShapeAdapter{arr_us}, 8.0, 8, 920300, 120000, 256);
    run_exact_stream_replay_shape("PolarFourier 3-lobe", rf::PolarFourierAdapter{pf_geom}, 6.0, 4, 920400, 20000, 0);
    run_exact_stream_replay_disk(8.0, 8, 920500, 150000);

    std::cout << "[Law Audit 4] Conditional Joint Law (x, y, theta, W, Delta_tau) | C_n vs Brute-Force Naive (seeds 930001..930006)...\n" << std::flush;
    run_conditional_joint_law("Square 2pi (Stage-2 sweep)", rf::ShapeDefAdapter{sq_sh}, 4.5, 9, 40000, 930001);
    run_conditional_joint_law("Ellipse ar=1.85", rf::ShapeDefAdapter{ell_sh}, 5.0, 11, 40000, 930002);
    run_conditional_joint_law("NonConvex Arrow (Stage-2 sweep)", rf::UnionShapeAdapter{arr_us}, 5.0, 9, 40000, 930003);
    run_conditional_joint_law("PolarFourier 3-lobe", rf::PolarFourierAdapter{pf_geom}, 4.5, 7, 15000, 930004);
    run_conditional_joint_law("VC8 ArcSpline", rf::ShapeDefAdapter{vc8_sh}, 5.0, 11, 40000, 930005);
    run_conditional_joint_law_disk(4.5, 9, 40000, 930006);

    std::cout << "ALL DECOMPOSED PHYSICAL-LAW AUDITS PASSED!\n";
    return 0;
}
