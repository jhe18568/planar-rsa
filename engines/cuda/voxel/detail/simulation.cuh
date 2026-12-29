#pragma once

// Commit proposals in counter order and record the final coverage and stopping condition.

#if !defined(__CUDA_ARCH__)

#include "proposals.cuh"
#include "host_grid.cuh"
#include "run_types.cuh"
#include "host_cells.cuh"
#include "device_workspace.cuh"
#include "refinement.cuh"
#include "diagnostics.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ratio>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace rsa_voxel {

// ============================================================================
// Complete Unified GPU/CPU Voxel-Strict RSA Engine Entrypoint
// ============================================================================

struct UndecidedOverlap {};

inline bool require_decided_overlap(int verdict) {
    if (verdict < 0) throw UndecidedOverlap{};
    return verdict != 0;
}

// Independent exact Stage-3 periodic overlap audit for non-strict FP64 mode.
// Uses a standalone X-axis sweep (zero dependence on HostCsrGrid) whenever the
// periodic cutoff 2*r_max + 1e-6 is strictly below L/2, falling back to full
// O(N^2) pairwise checks for small boxes or out-of-range coordinates.
template<class PairOverlapFn>
inline int audit_overlaps_fp64_independent(
    const Shape2D& sh,
    double L,
    bool use_grid,
    const std::vector<DevicePose>& placed,
    HostThreadPool& pool,
    const PairOverlapFn& pair_overlap
) {
    const size_t n_pl = placed.size();
    if (n_pl < 2u) return 0;

    const double r_sweep = 2.0 * sh.r_max + 1e-6 + 1e-9;
    bool can_sweep = use_grid && (n_pl >= 128u) && (2.0 * r_sweep < L);
    if (can_sweep) {
        for (size_t i = 0; i < n_pl; ++i) {
            if (!(placed[i].x >= 0.0 && placed[i].x < L)) {
                can_sweep = false;
                break;
            }
        }
    }

    std::atomic<int> ov_atom{0};
    if (can_sweep) {
        struct SweepEntry { double x; uint32_t idx; };
        std::vector<SweepEntry> order(n_pl);
        for (size_t i = 0; i < n_pl; ++i) order[i] = {placed[i].x, static_cast<uint32_t>(i)};
        std::sort(order.begin(), order.end(), [](const SweepEntry& a, const SweepEntry& b) {
            return a.x < b.x;
        });
        pool.parallel_chunks(n_pl, 64, [&](size_t /*cid*/, size_t a0, size_t a1) {
            int local_ov = 0;
            for (size_t a = a0; a < a1; ++a) {
                const double xa = order[a].x;
                const auto& pa = placed[order[a].idx];
                // Case 1: forward non-wrapping pairs x_b - x_a <= r_sweep.
                for (size_t b = a + 1u; b < n_pl; ++b) {
                    if (order[b].x - xa > r_sweep) break;
                    if (pair_overlap(pa, placed[order[b].idx])) ++local_ov;
                }
                // Case 2: periodic wrap-around pairs (x_a + L) - x_b <= r_sweep.
                // Mutually exclusive with Case 1 because 2 * r_sweep < L.
                if (xa <= r_sweep) {
                    const double wrap_min = xa + (L - r_sweep);
                    for (size_t b = n_pl; b-- > a + 1u;) {
                        if (order[b].x < wrap_min) break;
                        if (pair_overlap(pa, placed[order[b].idx])) ++local_ov;
                    }
                }
            }
            if (local_ov > 0) ov_atom.fetch_add(local_ov, std::memory_order_relaxed);
        });
    } else {
        pool.parallel_chunks(n_pl, 256, [&](size_t /*cid*/, size_t i0, size_t i1) {
            int local_ov = 0;
            for (size_t i = i0; i < i1; ++i) {
                for (size_t j = i + 1; j < n_pl; ++j) {
                    if (pair_overlap(placed[i], placed[j])) ++local_ov;
                }
            }
            if (local_ov > 0) ov_atom.fetch_add(local_ov, std::memory_order_relaxed);
        });
    }
    return ov_atom.load(std::memory_order_relaxed);
}

inline VoxelRunResult run_voxel_strict_rsa_impl(const Shape2D& sh, const VoxelRunConfig& cfg) {
    const auto wall_t0 = std::chrono::steady_clock::now();

    VoxelRunResult res{};
    res.shape_name = sh.name;
    res.L = cfg.L;
    res.seed = cfg.seed;
    res.strict_cert_mode = cfg.strict_cert;
    res.rng_kind = cfg.rng_kind;

    const bool half_angle_mode = cfg.strict_cert;
    const bool strict_iv_mode = cfg.strict_cert;
    const double L = cfg.L;
    const double area_box = L * L;
    const int32_t n_charts = half_angle_mode ? sh.strict_n_charts() : 1;
    const double domain_theta_measure = sh.is_centered_disk
        ? 1.0
        : (half_angle_mode ? (static_cast<double>(n_charts) * VX_PI) : sh.theta_period);

    std::vector<DevicePose> placed;
    placed.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64);
    std::vector<double> insert_taus;
    insert_taus.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64);

    const int host_threads = std::max(1, cfg.host_threads);
    std::unique_ptr<HostThreadPool> local_pool;
    HostThreadPool* pool_ptr = cfg.host_pool;
    if (!pool_ptr) {
        local_pool = std::make_unique<HostThreadPool>(host_threads);
        pool_ptr = local_pool.get();
    }
    HostThreadPool& pool = *pool_ptr;

    HostCsrGrid grid;
    grid.init(L, sh.r_max);
    grid.rebuild(placed);

    auto strict_pair_overlap = [&](const DevicePose& a, const DevicePose& b, int sx, int sy) {
        {
            rsa_iv::FpuRoundUpGuard guard;
            const auto delta = [&](double x1, double x2, int shift) {
                return rsa_iv::add(rsa_iv::sub(Iv(x2), Iv(x1)), rsa_iv::mul(Iv(static_cast<double>(shift)), Iv(L)));
            };
            const Iv dx = delta(a.x, b.x, sx);
            const Iv dy = delta(a.y, b.y, sy);
            const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
            if (d2.lo > rsa_iv::sqr(rsa_iv::mul(Iv(2), Iv(sh.r_max))).hi) return false;
            const IvSinCos cs1 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(a.t), a.chart_sign);
            const IvSinCos cs2 = sh.is_centered_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : rsa_iv::half_angle_sincos(Iv(b.t), b.chart_sign);
            const TriBool r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
            if (r == TriBool::CertainTrue) return true;
            if (r == TriBool::CertainFalse) return false;
        }
        const CertPose ca{a.x, a.y, a.t, a.chart_sign, 0};
        const CertPose cb{b.x, b.y, b.t, b.chart_sign, 0};
        return require_decided_overlap(rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, L));
    };

    // Helper: exact host pair overlap check (handles both Mode A and Mode B, including strict rational!)
    auto exact_host_pair_overlap = [&](const DevicePose& a, const DevicePose& b) -> bool {
        if (grid.use_grid) {
            const int8_t sx = (b.x - a.x > grid.half_L) ? -1 : ((b.x - a.x < -grid.half_L) ? +1 : 0);
            const int8_t sy = (b.y - a.y > grid.half_L) ? -1 : ((b.y - a.y < -grid.half_L) ? +1 : 0);
            const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
            const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
            if (!half_angle_mode && dx * dx + dy * dy >= (2.0 * sh.r_max + 1e-6) * (2.0 * sh.r_max + 1e-6)) return false;
            if (half_angle_mode) return strict_pair_overlap(a, b, sx, sy);
            const TriBool r = shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st);
            return r != TriBool::CertainFalse;
        }
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (half_angle_mode) {
                    if (strict_pair_overlap(a, b, sx, sy)) return true;
                } else {
                    const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
                    const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
                    if (shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st) != TriBool::CertainFalse) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    auto exact_host_against_all_placed = [&](const DevicePose& cand) -> bool {
        if (!grid.use_grid) {
            // Check self periodic overlap
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (half_angle_mode) {
                        if (strict_pair_overlap(cand, cand, sx, sy)) return true;
                    } else {
                        if (shape_overlap_tri_fp64(sh, sx * L, sy * L, cand.t, cand.ct, cand.st, cand.t, cand.ct, cand.st) != TriBool::CertainFalse) {
                            return true;
                        }
                    }
                }
            }
        }
        for (const auto& p : placed) {
            if (exact_host_pair_overlap(cand, p)) return true;
        }
        return false;
    };

    uint64_t global_prop_idx = 0ULL;
    uint64_t gross_proposals = 0;
    double tau_phys = 0.0;
    double kernel_ms_accum = 0.0;
    const uint32_t prefill_batch = cfg.prefill_batch_size ? cfg.prefill_batch_size : cfg.phase_a_batch_size;
#if defined(__CUDACC__)
    DeviceWorkspace local_workspace;
    auto& ws = cfg.workspace ? *cfg.workspace : local_workspace;
    if (cfg.use_gpu) {
        const size_t pose_hint = static_cast<size_t>(std::min(0.75 * area_box, 131072.0)) + 512u;
        ws.begin_shard(cfg.gpu_id, sh, std::max(prefill_batch, cfg.phase_a_batch_size), cfg.voxel_finish,
                       std::max<size_t>(4096u, pose_hint));
    }
    const bool gpu_resident = cfg.use_gpu && !cfg.strict_cert;
#else
    const bool gpu_resident = false;
#endif

    // Helper: run one deterministic speculative batch (on GPU when CUDA, on host otherwise)
    std::vector<ProposalCandidate> batch_cands;
    auto run_proposal_batch = [&](
        const DyadicVoxel* active_ptr,
        uint32_t n_active,
        uint8_t lx, uint8_t ly, uint8_t lt,
        uint32_t batch_sz,
        double rate_env,
        double tau_limit,
        std::vector<uint32_t>* out_accepted_voxels,
        uint64_t active_gen = 0ULL,
        bool use_resident_active = false
    ) -> uint32_t {
        batch_cands.clear();
        double gpu_dt_sum = 0.0;
        bool has_gpu_dt_sum = false;
#if defined(__CUDACC__)
        if (cfg.use_gpu) {
            double* dt_out = (gpu_resident && tau_limit < 0.0) ? &gpu_dt_sum : nullptr;
            if (use_resident_active) {
                kernel_ms_accum += ws.propose_resident(ws.grid_view(grid, placed), n_active,
                    lx, ly, lt, cfg.seed, global_prop_idx, batch_sz, cfg.rng_kind, batch_cands, dt_out);
            } else {
                kernel_ms_accum += ws.propose(ws.grid_view(grid, placed), active_ptr, n_active,
                    lx, ly, lt, cfg.seed, global_prop_idx, batch_sz, strict_iv_mode, cfg.rng_kind,
                    batch_cands, active_gen, dt_out);
            }
            has_gpu_dt_sum = (dt_out != nullptr);
        } else
#endif
        {
            (void)active_gen;
            (void)use_resident_active;
            const auto gv = grid.view(placed);
            if (pool.size() <= 1 || batch_sz < 256u) {
                auto evaluate = [&]<bool Strict>() {
                    for (uint32_t k = 0; k < batch_sz; ++k) {
                        ProposalCandidate candidate{};
                        eval_batched_proposal_one<Strict>(sh, gv, active_ptr, n_active, lx, ly, lt,
                            cfg.seed, global_prop_idx + k, candidate, cfg.rng_kind);
                        if (candidate.status == PROP_SURVIVOR || candidate.status == PROP_AMBIGUOUS)
                            batch_cands.push_back(candidate);
                    }
                };
                if (strict_iv_mode) {
                    rsa_iv::FpuRoundUpGuard guard;
                    evaluate.template operator()<true>();
                } else {
                    evaluate.template operator()<false>();
                }
            } else {
                std::vector<std::vector<ProposalCandidate>> chunk_cands(static_cast<size_t>(pool.size()));
                const size_t used_p = pool.parallel_chunks(batch_sz, 128, [&](size_t cid, size_t k0, size_t k1) {
                    auto& out = chunk_cands[cid];
                    auto eval_range = [&]<bool Strict>() {
                        for (size_t k = k0; k < k1; ++k) {
                            ProposalCandidate candidate{};
                            eval_batched_proposal_one<Strict>(sh, gv, active_ptr, n_active, lx, ly, lt,
                                cfg.seed, global_prop_idx + static_cast<uint64_t>(k), candidate, cfg.rng_kind);
                            if (candidate.status == PROP_SURVIVOR || candidate.status == PROP_AMBIGUOUS)
                                out.push_back(candidate);
                        }
                    };
                    if (strict_iv_mode) {
                        rsa_iv::FpuRoundUpGuard guard;
                        eval_range.template operator()<true>();
                    } else {
                        eval_range.template operator()<false>();
                    }
                });
                size_t total_c = 0;
                for (size_t p = 0; p < used_p; ++p) total_c += chunk_cands[p].size();
                batch_cands.reserve(total_c);
                for (size_t p = 0; p < used_p; ++p) {
                    batch_cands.insert(batch_cands.end(), chunk_cands[p].begin(), chunk_cands[p].end());
                }
            }
        }

        // Fast-path deterministic GPU clock advance on zero-survivor Phase A batches
        // (tau_limit < 0, zero accepted proposals -> skips 4096 serial host std::log calls).
        if (tau_limit < 0.0 && batch_cands.empty() && has_gpu_dt_sum) {
            tau_phys += gpu_dt_sum / std::max(1e-300, rate_env);
            gross_proposals += static_cast<uint64_t>(batch_sz);
            global_prop_idx += static_cast<uint64_t>(batch_sz);
            return 0u;
        }

        // Resolve accepted proposals in their original counter order.
        std::vector<DevicePose> batch_accepted;
        const bool use_batch_grid = (grid.use_grid != 0) && (batch_cands.size() >= 64u);
        std::vector<int32_t> batch_head;
        std::vector<int32_t> batch_next;
        if (use_batch_grid) {
            batch_head.assign(static_cast<size_t>(grid.nc) * static_cast<size_t>(grid.nc), -1);
            batch_next.reserve(std::min<size_t>(batch_cands.size(), 1024u));
        }
        auto batch_cell_xy = [&](double x, double y, int32_t& ix, int32_t& iy) noexcept {
            ix = static_cast<int32_t>(x * grid.inv_cell);
            iy = static_cast<int32_t>(y * grid.inv_cell);
            if (ix < 0) ix = 0; else if (ix >= grid.nc) ix = grid.nc - 1;
            if (iy < 0) iy = 0; else if (iy >= grid.nc) iy = grid.nc - 1;
        };
        uint32_t processed = 0u;
        auto survivor = batch_cands.cbegin();
        for (uint32_t k = 0; k < batch_sz; ++k) {
            const uint64_t pidx = global_prop_idx + static_cast<uint64_t>(k);
            const double u_exp = std::max(1e-16, 1.0 - u64_to_unit_double(cbrng_u64(cfg.seed, pidx, 7ULL, cfg.rng_kind)));
            const double dt = (-std::log(u_exp)) / std::max(1e-300, rate_env);
            if (tau_limit > 0.0 && tau_phys + dt > tau_limit) {
                tau_phys = tau_limit;
                ++processed; // this waiting-time stream value was examined and conditioned
                break;
            }
            tau_phys += dt;
            ++gross_proposals;
            ++processed;

            if (survivor == batch_cands.cend() || survivor->proposal_idx != pidx) continue;
            const auto& c = *survivor++;

            if (c.status == PROP_AMBIGUOUS) {
                ++res.n_ambiguous_proposals_resolved;
                if (exact_host_against_all_placed(c.pose)) continue;
            }

            // Check against earlier accepted survivors in THIS SAME batch (strictly ascending k!)
            bool conflict = false;
            int32_t cix = 0, ciy = 0;
            if (use_batch_grid) {
                batch_cell_xy(c.pose.x, c.pose.y, cix, ciy);
                for (int32_t dyc = -1; dyc <= 1 && !conflict; ++dyc) {
                    int32_t ny = ciy + dyc;
                    if (ny < 0) ny += grid.nc;
                    else if (ny >= grid.nc) ny -= grid.nc;
                    const int32_t row = ny * grid.nc;
                    for (int32_t dxc = -1; dxc <= 1 && !conflict; ++dxc) {
                        int32_t nx = cix + dxc;
                        if (nx < 0) nx += grid.nc;
                        else if (nx >= grid.nc) nx -= grid.nc;
                        for (int32_t bi = batch_head[static_cast<size_t>(row + nx)]; bi >= 0; bi = batch_next[static_cast<size_t>(bi)]) {
                            if (exact_host_pair_overlap(c.pose, batch_accepted[static_cast<size_t>(bi)])) {
                                conflict = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                for (const auto& prev : batch_accepted) {
                    if (exact_host_pair_overlap(c.pose, prev)) {
                        conflict = true;
                        break;
                    }
                }
            }
            if (conflict) continue;

            if (use_batch_grid) {
                const int32_t cell = ciy * grid.nc + cix;
                const int32_t idx = static_cast<int32_t>(batch_accepted.size());
                batch_next.push_back(batch_head[static_cast<size_t>(cell)]);
                batch_head[static_cast<size_t>(cell)] = idx;
            }
            batch_accepted.push_back(c.pose);
            placed.push_back(c.pose);
            insert_taus.push_back(tau_phys);
            if (out_accepted_voxels) out_accepted_voxels->push_back(c.voxel_idx);
        }
        global_prop_idx += static_cast<uint64_t>(processed);
        if (!batch_accepted.empty()) {
            grid.rebuild(placed);
        }
        return static_cast<uint32_t>(batch_accepted.size());
    };

    // ------------------------------------------------------------------------
    // Stage 1: Counter-Indexed Batched Speculative Prefill
    // ------------------------------------------------------------------------
    // Continuous envelope used to set the finite-precision proposal clock: each chart covers t in [-1,1] with envelope density 2*dt,
    // so envelope measure = L^2 * (n_charts * 4) vs true Haar measure L^2 * (n_charts * pi).
    // Thinning rate = pi / 4 -> rate_env = L^2 * (4 / pi) for non-disk half-angle, or L^2 otherwise!
    const double prefill_rate_env = (!sh.is_centered_disk && half_angle_mode)
        ? (area_box * (4.0 / VX_PI))
        : area_box;

    const uint64_t pre_prop_start = gross_proposals;
    // On an empty grid every disk proposal reaches the serial conflict scan.
    // Use the larger transfer batch once its projected survivor count fits
    // within one ordinary batch. The prefill domain and rate stay fixed.
    uint32_t prefill_window = std::min(prefill_batch, cfg.phase_a_batch_size);
    while (tau_phys < cfg.tau_prefill) {
        const double rem_tau = cfg.tau_prefill - tau_phys;
        const double est_props = rem_tau * prefill_rate_env;
        const uint32_t bsz = std::max<uint32_t>(
            256u,
            std::min<uint32_t>(prefill_window,
                               static_cast<uint32_t>(std::min<double>(1e8, est_props + 64.0))));
        run_proposal_batch(nullptr, 0u, 0u, 0u, 0u, bsz, prefill_rate_env, cfg.tau_prefill, nullptr);
        if (batch_cands.size() * uint64_t(prefill_batch) <= uint64_t(bsz) * prefill_window)
            prefill_window = prefill_batch;
    }
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_proposals = gross_proposals - pre_prop_start;

    // ------------------------------------------------------------------------
    // Stage 2: Exact Dyadic 3D Voxel-Elimination Finisher (Tiers A + B + C)
    // ------------------------------------------------------------------------
    std::vector<CertLeaf> cert_leaves;
    bool strict_complete = false;

    if (!cfg.voxel_finish) {
        res.endpoint_status = "rejection_stall";
    } else {
        // Choose initial dyadic levels (power of 2 on every axis for exact partition!)
        int lx_i = static_cast<int>(std::ceil(std::log2(std::max(4.0, L / std::max(0.05, cfg.init_voxel_dx)))));
        lx_i = std::max(2, std::min(10, lx_i));
        uint8_t lx = static_cast<uint8_t>(lx_i);
        uint8_t ly = lx;
        uint8_t lt = sh.is_centered_disk ? 0u : static_cast<uint8_t>(std::max(2, std::min(7, cfg.init_lt)));

        const uint32_t nx0 = 1u << lx;
        const uint32_t ny0 = 1u << ly;
        const uint32_t nt_per_chart = 1u << lt;
        const uint32_t nt_tot = static_cast<uint32_t>(n_charts) * nt_per_chart;

        std::vector<DyadicVoxel> active;
        uint32_t active_n = 0u;

        const double column_cutoff = init_column_cutoff(sh, L, lx, strict_iv_mode);
#if defined(__CUDACC__)
        if (gpu_resident) {
            kernel_ms_accum += ws.init_grid_resident(ws.grid_view(grid, placed), nx0, ny0, nt_tot,
                lx, ly, lt, column_cutoff, active_n);
        } else if (cfg.use_gpu) {
            active.reserve(65536);
            kernel_ms_accum += ws.init_grid(ws.grid_view(grid, placed), nx0, ny0, nt_tot,
                lx, ly, lt, strict_iv_mode, column_cutoff, active, cert_leaves);
            active_n = static_cast<uint32_t>(active.size());
        } else
#endif
        {
            active.reserve(65536);
            init_grid_host(sh, grid.view(placed), nx0, ny0, nt_tot, lx, ly, lt,
                           strict_iv_mode, column_cutoff, active, cert_leaves, &pool);
            active_n = static_cast<uint32_t>(active.size());
        }

        uint64_t peak_vox = active_n;
        uint64_t active_gen = 1ULL;
        const uint64_t vox_prop_start = gross_proposals;
        int level = 0;
        bool aborted = false;
        bool in_narrow_rescue = false;

        std::vector<DyadicVoxel> next_active;
        std::vector<uint8_t> killed_flags;
        std::vector<CertLeaf> tmp_leaves;

        // Increase the number of proposals on small active sets. Each proposal
        // still uses the active measure for its waiting time and sampling law.
        auto phase_a_max_streak = [&](size_t n_act, int eff_depth, bool rescue_active) noexcept -> uint64_t {
            uint64_t ms = std::max<uint64_t>(2048ULL, std::min<uint64_t>(65536ULL, 4ULL * n_act));
            if (n_act <= 128) ms = std::max<uint64_t>(1024ULL, 16ULL * n_act);
            if (cfg.narrow_pocket_rescue && n_act <= 64) {
                if (eff_depth >= 16 || rescue_active) ms = std::max<uint64_t>(ms, 32768ULL);
                if (n_act <= 16 && (eff_depth >= 20 || rescue_active)) ms = std::max<uint64_t>(ms, 131072ULL);
                if (n_act <= 4 && (eff_depth >= 24 || rescue_active)) ms = std::max<uint64_t>(ms, 262144ULL);
            }
            return ms;
        };

        // Record the remaining cells separately from certified leaves.
        auto run_residual_diagnostics = [&](const std::vector<DyadicVoxel>& rem, uint8_t rlx, uint8_t rly, uint8_t rlt) {
            if (rem.empty()) return;
            const size_t n_rem = rem.size();
            std::vector<uint8_t> is_live(n_rem, 0u);
            pool.parallel_chunks(n_rem, 1, [&](size_t /*cid*/, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if (diagnose_residual_voxel_exact(sh, grid, placed, rem[i], rlx, rly, rlt, half_angle_mode)) {
                        is_live[i] = 1u;
                    }
                }
            });
            for (size_t i = 0; i < n_rem; ++i) {
                if (is_live[i]) ++res.deep_live_witness_voxels;
                else ++res.deep_tight_undecided_voxels;
            }
        };

        // Keep input order when pruning: voxel indices drive subsequent counter-based sampling.
        auto prune_tier_a = [&](std::vector<DyadicVoxel>& cells, uint8_t xbits, uint8_t ybits,
                                uint8_t tbits, int32_t min_pid, uint64_t gen = 0ULL) {
#if defined(__CUDACC__)
            if (cfg.use_gpu && cells.size() >= 512) {
                kernel_ms_accum += ws.prune<false>(ws.grid_view(grid, placed), cells, xbits, ybits,
                    tbits, cfg.strict_cert, min_pid, killed_flags, tmp_leaves, gen);
                size_t kept = 0;
                for (size_t i = 0; i < cells.size(); ++i) {
                    if (!killed_flags[i]) cells[kept++] = cells[i];
                    else if (cfg.strict_cert) cert_leaves.push_back(tmp_leaves[i]);
                }
                cells.resize(kept);
                return;
            }
#endif
            (void)gen;
            const auto gv = grid.view(placed);
            const size_t n_cells = cells.size();
            if (pool.size() <= 1 || n_cells < 128) {
                size_t kept = 0;
                if (cfg.strict_cert) {
                    rsa_iv::FpuRoundUpGuard guard;
                    for (const auto v : cells) {
                        CertLeaf leaf{};
                        if (tier_a_single_owner_kill_iv(sh, gv, v, xbits, ybits, tbits, true, min_pid, leaf))
                            cert_leaves.push_back(leaf);
                        else cells[kept++] = v;
                    }
                } else {
                    for (const auto v : cells)
                        if (!tier_a_single_owner_kill_fp64(sh, gv, v, xbits, ybits, tbits, min_pid))
                            cells[kept++] = v;
                }
                cells.resize(kept);
                return;
            }
            killed_flags.assign(n_cells, 0u);
            if (cfg.strict_cert) tmp_leaves.resize(n_cells);
            pool.parallel_chunks(n_cells, 64, [&](size_t /*cid*/, size_t b, size_t e) {
                if (cfg.strict_cert) {
                    rsa_iv::FpuRoundUpGuard guard;
                    for (size_t i = b; i < e; ++i) {
                        CertLeaf leaf{};
                        if (tier_a_single_owner_kill_iv(sh, gv, cells[i], xbits, ybits, tbits, true, min_pid, leaf)) {
                            killed_flags[i] = 1u;
                            tmp_leaves[i] = leaf;
                        }
                    }
                } else {
                    for (size_t i = b; i < e; ++i) {
                        if (tier_a_single_owner_kill_fp64(sh, gv, cells[i], xbits, ybits, tbits, min_pid)) {
                            killed_flags[i] = 1u;
                        }
                    }
                }
            });
            size_t kept = 0;
            for (size_t i = 0; i < n_cells; ++i) {
                if (killed_flags[i]) {
                    if (cfg.strict_cert) cert_leaves.push_back(tmp_leaves[i]);
                } else {
                    cells[kept++] = cells[i];
                }
            }
            cells.resize(kept);
        };

        while (active_n > 0u) {
            // Sort active voxels by 3D Morton Z-order key (with exact tiebreak) for L2 cache locality!
            if (active_n > 64u) {
#if defined(__CUDACC__)
                if (gpu_resident) {
                    kernel_ms_accum += ws.morton_sort_resident(active_n, lx, ly, lt);
                } else
#endif
                {
                    sort_voxels_morton_host(active, lx, ly, lt, n_charts > 1);
                    ++active_gen;
                }
            }

            // ----------------------------------------------------------------
            // Phase A: Counter-Indexed Batched Speculative Sampling
            // ----------------------------------------------------------------
            const int32_t n_at_level_start = static_cast<int32_t>(placed.size());
            const double vox_dx = L * std::ldexp(1.0, -static_cast<int>(lx));
            const double vox_dy = L * std::ldexp(1.0, -static_cast<int>(ly));
            const double vox_dt_env = sh.is_centered_disk
                ? 1.0
                : (half_angle_mode ? std::ldexp(4.0, -static_cast<int>(lt)) // 2 * (2 / 2^lt) = 4 / 2^lt
                                   : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));

            uint64_t streak = 0ULL;
            uint64_t max_streak = phase_a_max_streak(active_n, level, in_narrow_rescue);

            while (active_n > 0u && streak < max_streak) {
                const double env_vol = static_cast<double>(active_n) * vox_dx * vox_dy * vox_dt_env;
                const double rate_env = env_vol / domain_theta_measure;
                const uint32_t bsz = std::max<uint32_t>(
                    512u,
                    std::min<uint32_t>(cfg.phase_a_batch_size, static_cast<uint32_t>(max_streak - streak + 511ULL)));
                const uint32_t n_acc = run_proposal_batch(
                    gpu_resident ? nullptr : active.data(), active_n,
                    lx, ly, lt, bsz, rate_env, -1.0, nullptr, active_gen, gpu_resident);
                if (n_acc > 0u) {
                    streak = 0ULL;
                    // Immediately prune voxels killed by newly inserted particles
                    const int32_t new_min_pid = static_cast<int32_t>(placed.size()) - static_cast<int32_t>(n_acc);
#if defined(__CUDACC__)
                    if (gpu_resident) {
                        kernel_ms_accum += ws.prune_tier_a_inc_resident(
                            ws.grid_view(grid, placed), active_n, lx, ly, lt, new_min_pid);
                    } else
#endif
                    {
                        const size_t before_prune = active.size();
                        prune_tier_a(active, lx, ly, lt, new_min_pid, active_gen);
                        if (active.size() != before_prune) ++active_gen;
                        active_n = static_cast<uint32_t>(active.size());
                    }

                    max_streak = phase_a_max_streak(active_n, level, in_narrow_rescue);
                } else {
                    streak += bsz;
                }
            }
            if (active_n == 0u) break;

            // ----------------------------------------------------------------
            // Tier B: Multi-Body Affine Farkas + 4-Corner Convexity + Private DFS
            // ----------------------------------------------------------------
            const bool run_tier_b = (sh.n_prims > 4)
                ? ((level >= 10 && active_n <= 8192u) || active_n <= 1024u || level >= 14)
                : ((level >= 6) || (active_n <= 2048u) || (active_n >= 32768u));
            if (run_tier_b) {
                const CsrGridView gv = grid.view(placed);
                if (cfg.strict_cert) {
                    const size_t na = active.size();
                    killed_flags.assign(na, 0u);
                    tmp_leaves.resize(na);

#if defined(__CUDACC__)
                    if (cfg.use_gpu && na >= 256) {
                        kernel_ms_accum += ws.prune<true>(ws.grid_view(grid, placed), active, lx, ly, lt,
                                                     true, 0, killed_flags, tmp_leaves, active_gen, false);
                    } else
#endif
                    {
                        pool.parallel_chunks(na, 32, [&](size_t /*cid*/, size_t b, size_t e) {
                            rsa_iv::FpuRoundUpGuard guard;
                            for (size_t i = b; i < e; ++i) {
                                CertLeaf lf{};
                                bool dead = tier_b_four_corner_kill_iv(sh, gv, active[i], lx, ly, lt, true, lf);
                                if (!dead) {
                                    dead = tier_b_farkas_kill_iv(sh, gv, active[i], lx, ly, lt, true, lf);
                                }
                                if (dead) {
                                    killed_flags[i] = 1u;
                                    tmp_leaves[i] = lf;
                                }
                            }
                        });
                    }

                    size_t kept = 0;
                    for (size_t i = 0; i < na; ++i) {
                        if (killed_flags[i]) {
                            cert_leaves.push_back(tmp_leaves[i]);
                        } else {
                            active[kept++] = active[i];
                        }
                    }
                    if (kept != na) ++active_gen;
                    active.resize(kept);
                    active_n = static_cast<uint32_t>(kept);
                    if (active_n == 0u) break;
                } else {
                    // Combine both FP64 tests before discarding a cell.
#if defined(__CUDACC__)
                    if (gpu_resident) {
                        kernel_ms_accum += ws.prune_tier_b_4c_farkas_resident(
                            ws.grid_view(grid, placed), active_n, lx, ly, lt);
                        if (active_n == 0u) break;
                    } else
#endif
                    {
                        const size_t na = active.size();
                        killed_flags.assign(na, 0u);
                        pool.parallel_chunks(na, 32, [&](size_t /*cid*/, size_t b, size_t e) {
                            for (size_t i = b; i < e; ++i) {
                                if (tier_b_four_corner_kill_fp64(sh, gv, active[i], lx, ly, lt) ||
                                    tier_b_farkas_kill_fp64(sh, gv, active[i], lx, ly, lt)) {
                                    killed_flags[i] = 1u;
                                }
                            }
                        });
                        size_t kept = 0;
                        for (size_t i = 0; i < na; ++i) {
                            if (!killed_flags[i]) active[kept++] = active[i];
                        }
                        if (kept != na) ++active_gen;
                        active.resize(kept);
                        active_n = static_cast<uint32_t>(kept);
                        if (active_n == 0u) break;
                    }
                }

                // Adaptive bounded private DFS on persistent sheets (deterministic parallel,
                // unified FP64 DFS on both CPU and GPU so active trajectories match 1:1).
                const int dfs_min_level = (sh.n_prims > 4) ? 9 : 8;
                if (level >= dfs_min_level && active_n <= 32768u) {
                    int dfs_budget = 15;
                    int dfs_max_depth = 4;
                    if (active_n <= 64u) {
                        dfs_budget = 255;
                        dfs_max_depth = 12;
                    } else if (active_n <= 512u) {
                        dfs_budget = 127;
                        dfs_max_depth = 10;
                    } else if (active_n <= 4096u) {
                        dfs_budget = 63;
                        dfs_max_depth = 8;
                    }
                    if (!cfg.strict_cert && active_n >= 32u) {
#if defined(__CUDACC__)
                        if (gpu_resident) {
                            kernel_ms_accum += ws.prune_tier_b_dfs_resident(
                                ws.grid_view(grid, placed), active_n, lx, ly, lt,
                                dfs_budget, dfs_max_depth);
                            if (active_n == 0u) break;
                        } else
#endif
                        {
                            const size_t n_dfs_fp = active.size();
                            killed_flags.assign(n_dfs_fp, 0u);
                            pool.parallel_chunks(n_dfs_fp, 8, [&](size_t /*cid*/, size_t b, size_t e) {
                                for (size_t i = b; i < e; ++i) {
                                    if (private_dfs_prove_voxel_fp64(sh, gv, active[i], lx, ly, lt,
                                                                     dfs_budget, dfs_max_depth, true)) {
                                        killed_flags[i] = 1u;
                                    }
                                }
                            });
                            size_t kept_fp = 0;
                            for (size_t i = 0; i < n_dfs_fp; ++i) {
                                if (!killed_flags[i]) active[kept_fp++] = active[i];
                            }
                            if (kept_fp != n_dfs_fp) ++active_gen;
                            active.resize(kept_fp);
                            active_n = static_cast<uint32_t>(kept_fp);
                            if (active_n == 0u) break;
                        }
                    }
                    const bool run_host_dfs = cfg.strict_cert || active_n <= 64u;
                    if (run_host_dfs && active_n > 0u) {
#if defined(__CUDACC__)
                        if (gpu_resident) ws.download_active(active, active_n);
#endif
                        const size_t n_dfs = active.size();
                        std::vector<uint8_t> dfs_killed(n_dfs, 0u);
                        std::vector<std::vector<CertLeaf>> dfs_out(cfg.strict_cert ? n_dfs : 0);
                        pool.parallel_chunks(n_dfs, 8, [&](size_t /*cid*/, size_t b, size_t e) {
                            std::vector<CertLeaf> local_sub;
                            auto run_range = [&]() {
                                for (size_t i = b; i < e; ++i) {
                                    local_sub.clear();
                                    int budget = dfs_budget;
                                    if (private_dfs_prove_voxel(sh, gv, active[i], lx, ly, lt, half_angle_mode,
                                                                budget, 0, dfs_max_depth, local_sub, true)) {
                                        dfs_killed[i] = 1u;
                                        if (cfg.strict_cert) dfs_out[i] = std::move(local_sub);
                                    }
                                }
                            };
                            if (half_angle_mode) {
                                rsa_iv::FpuRoundUpGuard guard;
                                run_range();
                            } else {
                                // Non-strict Farkas checks scope FE_UPWARD internally in refinement.cuh;
                                // FP64 Tier A and 4-corner checks run in FE_TONEAREST matching GPU.
                                run_range();
                            }
                        });
                        size_t kept2 = 0;
                        for (size_t i = 0; i < n_dfs; ++i) {
                            if (dfs_killed[i]) {
                                if (cfg.strict_cert) {
                                    cert_leaves.insert(cert_leaves.end(), dfs_out[i].begin(), dfs_out[i].end());
                                }
                            } else {
                                active[kept2++] = active[i];
                            }
                        }
                        if (kept2 != n_dfs) ++active_gen;
                        active.resize(kept2);
                        active_n = static_cast<uint32_t>(kept2);
#if defined(__CUDACC__)
                        if (gpu_resident && active_n > 0u && kept2 != n_dfs) {
                            ws.upload_active_resident(active);
                        }
#endif
                        if (active_n == 0u) break;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Tier C Cutoff / Single-Axis Equal-Volume Dyadic Subdivision (2x)
            // ----------------------------------------------------------------
            const bool can_split_further = (lx < 30u || ly < 30u || (!sh.is_centered_disk && lt < 30u));
            bool deep_hit = !can_split_further;
            if (!deep_hit && level >= cfg.max_voxel_levels) {
                if (cfg.narrow_pocket_rescue &&
                    ((!in_narrow_rescue && active_n <= 64u) ||
                     (in_narrow_rescue && active_n <= 128u && res.narrow_rescue_rounds < 48ULL))) {
                    in_narrow_rescue = true;
                    ++res.narrow_rescue_rounds;
                } else {
                    deep_hit = true;
                }
            }
            if (deep_hit) {
                if (cfg.strict_cert) {
                    // Deterministic parallel Tier C exact GMP/MPFR resolution!
                    const size_t n_tc = active.size();
                    std::vector<uint8_t> tc_killed(n_tc, 0u);
                    std::vector<std::vector<CertLeaf>> tc_out(n_tc);
                    pool.parallel_chunks(n_tc, 1, [&](size_t /*cid*/, size_t b, size_t e) {
                        for (size_t i = b; i < e; ++i) {
                            std::vector<CertLeaf> ex_sub;
                            if (tier_c_resolve_leaf_exact_gmp(sh, grid, placed, active[i], lx, ly, lt, 0, 6, ex_sub)) {
                                tc_killed[i] = 1u;
                                tc_out[i] = std::move(ex_sub);
                            }
                        }
                    });
                    std::vector<DyadicVoxel> still_alive;
                    for (size_t i = 0; i < n_tc; ++i) {
                        if (tc_killed[i]) {
                            cert_leaves.insert(cert_leaves.end(), tc_out[i].begin(), tc_out[i].end());
                        } else {
                            still_alive.push_back(active[i]);
                        }
                    }
                    active.swap(still_alive);
                    active_n = static_cast<uint32_t>(active.size());
                    if (active_n == 0u) break;
                }
#if defined(__CUDACC__)
                if (gpu_resident) ws.download_active(active, active_n);
#endif
                // Diagnostic hits do not change the incomplete verdict.
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }

            // Choose optimal single split axis minimizing max displacement delta (up to 30 bits/axis)
            const double hx = 0.5 * vox_dx;
            const double hy = 0.5 * vox_dy;
            const double hxy = std::hypot(hx, hy);
            const double red_x = (lx < 30u) ? (hxy - std::hypot(0.5 * hx, hy)) : -1.0;
            const double red_y = (ly < 30u) ? (hxy - std::hypot(hx, 0.5 * hy)) : -1.0;
            const double ht_eff = sh.is_centered_disk
                ? 0.0
                : (half_angle_mode ? std::ldexp(2.0, -static_cast<int>(lt))
                                   : (0.5 * sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));
            const double red_t = (sh.is_centered_disk || lt >= 30u)
                ? -1.0
                : (sh.r_core_max * 0.5 * ht_eff);

            int axis = -1;
            double best_red = -1.0;
            if (red_x > best_red) { best_red = red_x; axis = 0; }
            if (red_y > best_red) { best_red = red_y; axis = 1; }
            if (red_t > best_red) { best_red = red_t; axis = 2; }
            if (axis < 0) {
#if defined(__CUDACC__)
                if (gpu_resident) ws.download_active(active, active_n);
#endif
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }

            const uint8_t nlx = (axis == 0) ? static_cast<uint8_t>(lx + 1u) : lx;
            const uint8_t nly = (axis == 1) ? static_cast<uint8_t>(ly + 1u) : ly;
            const uint8_t nlt = (axis == 2) ? static_cast<uint8_t>(lt + 1u) : lt;

            // The device can split resident voxels and prune the children in one pass.
            const size_t n_children = static_cast<size_t>(active_n) * 2u;
            if (n_children > cfg.max_active_voxels) {
#if defined(__CUDACC__)
                if (gpu_resident) ws.download_active(active, active_n);
#endif
                run_residual_diagnostics(active, lx, ly, lt);
                aborted = true;
                break;
            }
#if defined(__CUDACC__)
            if (gpu_resident) {
                kernel_ms_accum += ws.subdiv_and_prune_resident(
                    ws.grid_view(grid, placed), active_n, nlx, nly, nlt, axis);
            } else
#endif
            {
                next_active.clear();
                next_active.reserve(n_children);
                for (const auto& pv : active) {
                    DyadicVoxel c0 = pv, c1 = pv;
                    if (axis == 0) { c0.ix = (pv.ix << 1); c1.ix = c0.ix | 1u; }
                    else if (axis == 1) { c0.iy = (pv.iy << 1); c1.iy = c0.iy | 1u; }
                    else { c0.it = (pv.it << 1); c1.it = c0.it | 1u; }
                    next_active.push_back(c0);
                    next_active.push_back(c1);
                }
                prune_tier_a(next_active, nlx, nly, nlt, 0, 0ULL);
                active.swap(next_active);
                ++active_gen;
                active_n = static_cast<uint32_t>(active.size());
            }
            lx = nlx; ly = nly; lt = nlt;
            ++level;
            if (active_n > peak_vox) peak_vox = active_n;
            (void)n_at_level_start;
        }

        res.voxel_proposals = gross_proposals - vox_prop_start;
        res.surviving_voxels = active_n;
        res.peak_voxels = peak_vox;
        res.final_level = level;
        strict_complete = (!aborted && active_n == 0u);
    }

    // ------------------------------------------------------------------------
    // Stage 3: Exhaustive Zero-Overlap Audit & Strict Certificate Emission
    // ------------------------------------------------------------------------
    res.final_accepted = static_cast<int>(placed.size());
    res.voxel_inserted = res.final_accepted - res.prefill_accepted;
    res.final_coverage = (static_cast<double>(placed.size()) * sh.area) / area_box;
    res.gross_proposals = gross_proposals;
    res.accepted_moves = static_cast<uint64_t>(placed.size());

    std::atomic<int> ov_atom{0};
    const size_t n_pl = placed.size();
    if (half_angle_mode) {
        std::vector<std::vector<std::array<int, 4>>> ambig_chunks(static_cast<size_t>(pool.size()));
        const size_t used_p = pool.parallel_chunks(n_pl, 16, [&](size_t cid, size_t i0, size_t i1) {
            rsa_iv::FpuRoundUpGuard guard;
            const Iv cutoff2 = rsa_iv::sqr(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)));
            int local_ov = 0;
            auto& amb = ambig_chunks[cid];
            for (size_t i = i0; i < i1; ++i) {
                const auto& a = placed[i];
                const IvSinCos cs1 = sh.is_centered_disk
                    ? IvSinCos{Iv(1.0), Iv(0.0)}
                    : rsa_iv::half_angle_sincos(Iv(a.t), a.chart_sign);
                for (size_t j = i + 1; j < n_pl; ++j) {
                    const auto& b = placed[j];
                    auto check_img = [&](int sx, int sy) -> bool {
                        const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(b.x), Iv(a.x)), rsa_iv::mul(Iv(static_cast<double>(sx)), Iv(L)));
                        const Iv dx2 = rsa_iv::sqr(dx);
                        if (dx2.lo > cutoff2.hi) return false;
                        const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(b.y), Iv(a.y)), rsa_iv::mul(Iv(static_cast<double>(sy)), Iv(L)));
                        if (rsa_iv::add(dx2, rsa_iv::sqr(dy)).lo > cutoff2.hi) return false;
                        const IvSinCos cs2 = sh.is_centered_disk
                            ? IvSinCos{Iv(1.0), Iv(0.0)}
                            : rsa_iv::half_angle_sincos(Iv(b.t), b.chart_sign);
                        const TriBool r = shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
                        if (r == TriBool::CertainTrue) { ++local_ov; return true; }
                        if (r == TriBool::Ambiguous) amb.push_back({static_cast<int>(i), static_cast<int>(j), sx, sy});
                        return false;
                    };
                    if (grid.use_grid) {
                        const int8_t sx = (b.x - a.x > grid.half_L) ? -1 : ((b.x - a.x < -grid.half_L) ? +1 : 0);
                        const int8_t sy = (b.y - a.y > grid.half_L) ? -1 : ((b.y - a.y < -grid.half_L) ? +1 : 0);
                        check_img(sx, sy);
                    } else {
                        bool hit = false;
                        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim && !hit; ++sx) {
                            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim && !hit; ++sy) {
                                hit = check_img(sx, sy);
                            }
                        }
                    }
                }
            }
            if (local_ov > 0) ov_atom.fetch_add(local_ov, std::memory_order_relaxed);
        });
        // Resolve any ambiguous pairs outside FpuRoundUpGuard in exact GMP/MPFR
        for (size_t p = 0; p < used_p; ++p) {
            for (const auto& q : ambig_chunks[p]) {
                const auto& a = placed[static_cast<size_t>(q[0])];
                const auto& b = placed[static_cast<size_t>(q[1])];
                const CertPose ca{a.x, a.y, a.t, a.chart_sign, 0};
                const CertPose cb{b.x, b.y, b.t, b.chart_sign, 0};
                if (require_decided_overlap(rsa_exact::exact_poses_overlap_strict(sh, ca, cb, q[2], q[3], L))) {
                    ov_atom.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    } else {
        ov_atom.store(
            audit_overlaps_fp64_independent(sh, L, grid.use_grid != 0, placed, pool, exact_host_pair_overlap),
            std::memory_order_relaxed
        );
    }
    const int ov = ov_atom.load(std::memory_order_relaxed);
    res.overlap_pairs = ov;

    // Certificate stats & optional binary *.rsa_cert write
    if (cfg.strict_cert && strict_complete && ov == 0) {
        for (const auto& lf : cert_leaves) {
            const WitnessKind wk = static_cast<WitnessKind>(lf.witness_kind);
            if (wk == WitnessKind::SingleOwner) ++res.n_single_owner_leaves;
            else if (wk == WitnessKind::MultiBodyFarkas) ++res.n_farkas_leaves;
            else if (wk == WitnessKind::FourCornerConvex) ++res.n_corner_leaves;
            else if (wk == WitnessKind::ExactRationalFallback) ++res.n_exact_fallback_leaves;
        }
        res.n_cert_leaves = cert_leaves.size();

        // Independently verify exact dyadic partition right before writing
        std::string part_err;
        const bool part_ok = rsa_exact::verify_exact_dyadic_partition(
            cert_leaves, static_cast<uint32_t>(n_charts), sh.is_centered_disk != 0, part_err);

        std::vector<CertPose> cposes;
        cposes.reserve(placed.size());
        for (const auto& p : placed) cposes.push_back(CertPose{p.x, p.y, p.t, p.chart_sign, 0});

        CertHeader hdr{};
        std::memcpy(hdr.magic, "RSACERT2", 8);
        hdr.version = 1u;
        hdr.n_charts = static_cast<uint32_t>(n_charts);
        hdr.is_centered_disk = sh.is_centered_disk;
        hdr.shape_bytes = sizeof(Shape2D);
        hdr.L = L;
        hdr.seed = cfg.seed;
        hdr.n_placed = static_cast<uint32_t>(cposes.size());
        hdr.n_leaves = static_cast<uint64_t>(cert_leaves.size());
        hdr.n_single_owner_leaves = res.n_single_owner_leaves;
        hdr.n_farkas_leaves = res.n_farkas_leaves;
        hdr.n_corner_leaves = res.n_corner_leaves;
        hdr.n_exact_fallback_leaves = res.n_exact_fallback_leaves;
        hdr.final_coverage = res.final_coverage;

        if (!cfg.cert_out_path.empty()) {
            if (!rsa_exact::write_rsa_cert_file(cfg.cert_out_path, hdr, sh, cposes, cert_leaves,
                                                &res.cert_sha256, &res.cert_bytes)) {
                throw std::runtime_error("certificate write failed: " + cfg.cert_out_path);
            }
        } else {
            const auto bytes = rsa_exact::serialize_rsa_cert(hdr, sh, cposes, cert_leaves);
            res.cert_bytes = bytes.size();
            res.cert_sha256 = rsa_devices::Sha256::hash_bytes(bytes.data(), bytes.size());
        }

        // Note: STRICT_SATURATED requires full partition + zero overlap + zero surviving voxels!
        if (part_ok) {
            res.zero_tolerance_verified = true;
            res.endpoint_status = "STRICT_SATURATED";
        } else {
            res.zero_tolerance_verified = false;
            res.endpoint_status = "voxel_incomplete";
        }
    } else if (!cfg.voxel_finish) {
        res.endpoint_status = "rejection_stall";
    } else if (strict_complete && ov == 0) {
        res.endpoint_status = "voxel_eliminated_fp64";
    } else {
        res.endpoint_status = "voxel_incomplete";
    }

    // ------------------------------------------------------------------------
    // Stage 4: Built-In Pure C++ Physics Observables (theta(tau) up to 1e12, S(k))
    // ------------------------------------------------------------------------
    if (!insert_taus.empty()) {
        const size_t nf = insert_taus.size();
        auto qtau = [&](double q) -> double {
            size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
            if (idx == 0) idx = 1;
            if (idx > nf) idx = nf;
            return insert_taus[idx - 1];
        };
        res.tau_90 = qtau(0.90);
        res.tau_95 = qtau(0.95);
        res.tau_99 = qtau(0.99);
        res.tau_last = insert_taus.back();

        static constexpr double kTauGrid[] = {
            1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12
        };
        for (double tm : kTauGrid) {
            auto it = std::upper_bound(insert_taus.begin(), insert_taus.end(), tm);
            const size_t cnt = static_cast<size_t>(it - insert_taus.begin());
            res.tau_milestones.push_back({tm, (static_cast<double>(cnt) * sh.area) / area_box});
        }
    }

    if (cfg.compute_structure_factor) {
        res.structure_factor = compute_structure_factor_2d(placed, L, cfg.sk_k_max, cfg.sk_n_bins);
    }

    if (cfg.dump_poses) {
        res.poses.reserve(placed.size());
        for (const auto& p : placed) res.poses.push_back(CertPose{p.x, p.y, p.t, p.chart_sign, 0});
    }

    const auto wall_t1 = std::chrono::steady_clock::now();
    res.wall_ms = std::max(1e-6, std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count());
#if defined(__CUDACC__)
    local_workspace.release();
#endif
    res.kernel_ms = kernel_ms_accum;
    const double wall_s = res.wall_ms / 1000.0;
    res.gross_proposals_per_sec = static_cast<double>(res.gross_proposals) / wall_s;
    res.accepted_moves_per_sec = static_cast<double>(res.accepted_moves) / wall_s;
    return res;
}

inline VoxelRunResult run_voxel_strict_rsa(const Shape2D& sh, const VoxelRunConfig& cfg) {
    try {
        return run_voxel_strict_rsa_impl(sh, cfg);
    } catch (const UndecidedOverlap&) {
        VoxelRunResult res{};
        res.shape_name = sh.name;
        res.L = cfg.L;
        res.seed = cfg.seed;
        res.strict_cert_mode = cfg.strict_cert;
        res.rng_kind = cfg.rng_kind;
        res.endpoint_status = "voxel_undecided";
        return res;
    }
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
