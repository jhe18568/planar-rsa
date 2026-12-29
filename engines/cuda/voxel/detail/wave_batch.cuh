#pragma once

// Lockstep cross-box wave batching engine for non-strict FP64 voxel RSA.
// Drives B independent boxes simultaneously on a single CUDA stream (or host wave
// simulator in CPU builds) with continuous slot refill, GPU-resident active sets,
// and shares stream synchronization across the active boxes.

#if !defined(__CUDA_ARCH__)

#include "simulation.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

struct WaveTelemetry {
    uint64_t boxes_completed = 0;
    uint64_t super_ticks = 0;
    uint64_t gpu_syncs = 0;
    uint64_t propose_launches = 0;
    uint64_t propose_blocks_total = 0;
    uint64_t prune_launches = 0;
    uint64_t prune_blocks_total = 0;
    uint64_t subdiv_launches = 0;
    uint64_t subdiv_blocks_total = 0;
    uint64_t init_launches = 0;
    uint64_t morton_sorts = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
};

enum class WaveBoxPhase : uint8_t {
    Empty = 0,
    Prefill,
    NeedInitGrid,
    NeedMorton,
    PhaseAPropose,
    PhaseAPruneInc,
    TierB4CFarkas,
    TierBDfsFp64,
    TierBDfsDownload,
    TierBDfsHost,
    NeedSubdiv,
    Finishing,
};

struct WaveBoxSlotState {
    WaveBoxPhase phase = WaveBoxPhase::Empty;
    uint64_t seed = 0;
    uint64_t user_tag = 0;
    std::chrono::steady_clock::time_point wall_t0{};

    std::vector<DevicePose> placed;
    std::vector<double> insert_taus;
    HostCsrGrid grid;

    uint64_t global_prop_idx = 0;
    uint64_t gross_proposals = 0;
    uint64_t pre_prop_start = 0;
    uint64_t vox_prop_start = 0;
    int prefill_accepted = 0;
    uint64_t prefill_proposals = 0;
    double tau_phys = 0.0;
    double kernel_ms_accum = 0.0;
    uint64_t n_ambiguous_resolved = 0;

    uint32_t prefill_window = 4096;
    uint8_t lx = 0, ly = 0, lt = 0;
    uint8_t nlx = 0, nly = 0, nlt = 0;
    int split_axis = -1;
    uint32_t init_nx = 0, init_ny = 0, init_nt = 0;
    uint32_t init_next_col = 0;
    double init_cutoff2 = -1.0;

    uint32_t active_n = 0;
    uint64_t peak_vox = 0;
    int level = 0;
    bool aborted = false;
    bool in_narrow_rescue = false;
    uint64_t narrow_rescue_rounds = 0;
    uint64_t deep_live_witness_voxels = 0;
    uint64_t deep_tight_undecided_voxels = 0;

    uint64_t streak = 0;
    uint64_t max_streak = 0;
    int32_t new_min_pid = 0;
    int dfs_budget = 15;
    int dfs_max_depth = 4;

    // Pending tick parameters
    uint32_t tick_bsz = 0;
    double tick_rate_env = 1.0;
    uint32_t tick_dt_block_offset = 0;
    uint32_t tick_dt_block_count = 0;
    uint32_t tick_init_nc = 0;
    bool tick_participated = false;

    // Host active buffer (always used in CPU builds; only used on <=64 DFS / abort / max_l>21 in CUDA builds)
    std::vector<DyadicVoxel> host_active;
    std::vector<ProposalCandidate> batch_cands;

#if defined(__CUDACC__)
    size_t uploaded_poses = SIZE_MAX;
    DeviceBuffer<DevicePose> d_poses;
    DeviceBuffer<int32_t> d_offsets;
    DeviceBuffer<int32_t> d_pids;
    DeviceBuffer<DyadicVoxel> d_voxels;
    DeviceBuffer<DyadicVoxel> d_voxels_alt;
    DeviceBuffer<DyadicVoxel> d_voxels_children;
    DeviceBuffer<uint8_t> d_killed;
    DeviceBuffer<ProposalCandidate> d_proposals;

    void release_device(cudaStream_t stream) {
        d_poses.release(stream);
        d_offsets.release(stream);
        d_pids.release(stream);
        d_voxels.release(stream);
        d_voxels_alt.release(stream);
        d_voxels_children.release(stream);
        d_killed.release(stream);
        d_proposals.release(stream);
        uploaded_poses = SIZE_MAX;
    }

    CsrGridView sync_grid_device(cudaStream_t stream, uint64_t* h2d_bytes) {
        if (uploaded_poses != placed.size()) {
            const size_t n = placed.size();
            if (n > 0u) {
                if (uploaded_poses != SIZE_MAX && n > uploaded_poses &&
                    d_poses.ptr != nullptr && n <= d_poses.capacity) {
                    const size_t delta = n - uploaded_poses;
                    check_cuda(
                        cudaMemcpyAsync(
                            d_poses.ptr + uploaded_poses,
                            placed.data() + uploaded_poses,
                            delta * sizeof(DevicePose),
                            cudaMemcpyHostToDevice,
                            stream
                        ),
                        "wave H2D poses append"
                    );
                    if (h2d_bytes) *h2d_bytes += delta * sizeof(DevicePose);
                } else {
                    d_poses.upload(placed.data(), n, stream);
                    if (h2d_bytes) *h2d_bytes += n * sizeof(DevicePose);
                }
            }
            d_offsets.upload(grid.cell_offsets.data(), grid.cell_offsets.size(), stream);
            d_pids.upload(grid.cell_pids.data(), grid.cell_pids.size(), stream);
            if (h2d_bytes) {
                *h2d_bytes += grid.cell_offsets.size() * sizeof(int32_t) +
                              grid.cell_pids.size() * sizeof(int32_t);
            }
            uploaded_poses = n;
        }
        CsrGridView v = grid.view(placed);
        v.placed = d_poses.ptr;
        v.cell_offsets = d_offsets.ptr;
        v.cell_pids = d_pids.ptr;
        return v;
    }
#endif
};

// Reusable wave runner bound to one physical GPU / worker slot.
struct WaveBatchRunner {
    static constexpr uint32_t kInlinePhaseA = 16u;
    static constexpr uint32_t kInlinePrefill = 256u;

    int gpu_id = 0;
    uint32_t wave_size = 1;
    std::vector<WaveBoxSlotState> slots;

#if defined(__CUDACC__)
    DeviceWorkspace* shared_ws = nullptr;
    DeviceWorkspace owned_ws;
    bool initialized = false;

    DeviceBuffer<uint32_t> d_wave_counts;
    DeviceBuffer<double> d_wave_dt_sums;
    DeviceBuffer<WaveProposeSlot> d_prop_slots;
    DeviceBuffer<WavePruneSlot> d_prune_slots;
    DeviceBuffer<WaveSubdivSlot> d_subdiv_slots;
    DeviceBuffer<WaveDfsSlot> d_dfs_slots;
    DeviceBuffer<uint16_t> d_b2s;
    DeviceBuffer<uint32_t> d_blocal;

    uint32_t* host_wave_counts = nullptr;
    size_t host_wave_counts_cap = 0;
    ProposalCandidate* host_inline_props = nullptr;
    size_t host_inline_props_cap = 0;
    ProposalCandidate* host_overflow_props = nullptr;
    size_t host_overflow_props_cap = 0;
    double* host_wave_dt_sums = nullptr;
    size_t host_wave_dt_cap = 0;

    DeviceWorkspace& ws() { return shared_ws ? *shared_ws : owned_ws; }

    void ensure_host_buffers(uint32_t B, uint32_t total_dt_blocks) {
        if (B > host_wave_counts_cap) {
            if (host_wave_counts) check_cuda(cudaFreeHost(host_wave_counts), "wave cudaFreeHost counts");
            host_wave_counts = nullptr;
            host_wave_counts_cap = 0;
            check_cuda(cudaMallocHost(&host_wave_counts, B * sizeof(uint32_t)), "wave cudaMallocHost counts");
            host_wave_counts_cap = B;
        }
        const size_t inline_need = static_cast<size_t>(B) * kInlinePrefill;
        if (inline_need > host_inline_props_cap) {
            if (host_inline_props) check_cuda(cudaFreeHost(host_inline_props), "wave cudaFreeHost inline");
            host_inline_props = nullptr;
            host_inline_props_cap = 0;
            check_cuda(cudaMallocHost(&host_inline_props, inline_need * sizeof(ProposalCandidate)),
                       "wave cudaMallocHost inline");
            host_inline_props_cap = inline_need;
        }
        if (total_dt_blocks > host_wave_dt_cap) {
            if (host_wave_dt_sums) check_cuda(cudaFreeHost(host_wave_dt_sums), "wave cudaFreeHost dt");
            host_wave_dt_sums = nullptr;
            host_wave_dt_cap = 0;
            const size_t cap = std::max<size_t>(256u, total_dt_blocks);
            check_cuda(cudaMallocHost(&host_wave_dt_sums, cap * sizeof(double)), "wave cudaMallocHost dt");
            host_wave_dt_cap = cap;
        }
    }

    void ensure_overflow_buffer(size_t need) {
        if (need > host_overflow_props_cap) {
            if (host_overflow_props) check_cuda(cudaFreeHost(host_overflow_props), "wave cudaFreeHost overflow");
            host_overflow_props = nullptr;
            host_overflow_props_cap = 0;
            check_cuda(cudaMallocHost(&host_overflow_props, need * sizeof(ProposalCandidate)),
                       "wave cudaMallocHost overflow");
            host_overflow_props_cap = need;
        }
    }

    void release() {
        if (!initialized) return;
        auto& w = ws();
        if (w.device != -1) {
            check_cuda(cudaSetDevice(w.device), "wave cudaSetDevice release");
            for (auto& s : slots) s.release_device(w.stream);
            d_wave_counts.release(w.stream);
            d_wave_dt_sums.release(w.stream);
            d_prop_slots.release(w.stream);
            d_prune_slots.release(w.stream);
            d_subdiv_slots.release(w.stream);
            d_dfs_slots.release(w.stream);
            d_b2s.release(w.stream);
            d_blocal.release(w.stream);
            w.sync();
        }
        if (host_wave_counts) { check_cuda(cudaFreeHost(host_wave_counts), "wave free counts"); host_wave_counts = nullptr; }
        host_wave_counts_cap = 0;
        if (host_inline_props) { check_cuda(cudaFreeHost(host_inline_props), "wave free inline"); host_inline_props = nullptr; }
        host_inline_props_cap = 0;
        if (host_overflow_props) { check_cuda(cudaFreeHost(host_overflow_props), "wave free overflow"); host_overflow_props = nullptr; }
        host_overflow_props_cap = 0;
        if (host_wave_dt_sums) { check_cuda(cudaFreeHost(host_wave_dt_sums), "wave free dt"); host_wave_dt_sums = nullptr; }
        host_wave_dt_cap = 0;
        if (!shared_ws) owned_ws.release();
        initialized = false;
    }

    ~WaveBatchRunner() {
        try { release(); }
        catch (const CudaFailure& err) { std::fprintf(stderr, "wave runner cleanup: %s\n", err.what()); }
    }
#else
    void release() {}
#endif

    // Run continuous-refill lockstep waves until claim_next returns false AND all active slots complete.
    // claim_next(uint64_t& out_seed, uint64_t& out_tag) -> bool
    // on_complete(uint64_t tag, VoxelRunResult&& result) -> void
    template<class ClaimFn, class CompleteFn>
    void run_stream(
        const Shape2D& sh,
        const VoxelRunConfig& base_cfg,
        uint32_t max_wave_boxes,
        ClaimFn&& claim_next,
        CompleteFn&& on_complete,
        WaveTelemetry* telemetry = nullptr
    ) {
        if (base_cfg.strict_cert || !base_cfg.voxel_finish) {
            throw std::logic_error("WaveBatchRunner only supports non-strict FP64 voxel finish mode");
        }
        wave_size = std::max<uint32_t>(1u, max_wave_boxes);
        gpu_id = base_cfg.gpu_id;
        slots.resize(wave_size);

        const double L = base_cfg.L;
        const double area_box = L * L;
        const double domain_theta_measure = sh.is_centered_disk ? 1.0 : sh.theta_period;
        const double prefill_rate_env = area_box;
        const uint32_t prefill_batch = base_cfg.prefill_batch_size ? base_cfg.prefill_batch_size : base_cfg.phase_a_batch_size;
        const uint32_t max_batch = std::max<uint32_t>(512u, std::max(prefill_batch, base_cfg.phase_a_batch_size));
        const size_t pose_hint = std::max<size_t>(4096u, static_cast<size_t>(std::min(0.75 * area_box, 131072.0)) + 512u);

        const int host_threads = std::max(1, base_cfg.host_threads);
        std::unique_ptr<HostThreadPool> local_pool;
        HostThreadPool* pool_ptr = base_cfg.host_pool;
        if (!pool_ptr) {
            local_pool = std::make_unique<HostThreadPool>(host_threads);
            pool_ptr = local_pool.get();
        }
        HostThreadPool& pool = *pool_ptr;

#if defined(__CUDACC__)
        const bool use_gpu = base_cfg.use_gpu;
        if (use_gpu) {
            shared_ws = base_cfg.workspace;
            ws().begin_shard(gpu_id, sh, max_batch, true, 0u);
            d_wave_counts.reserve(wave_size, ws().stream);
            ensure_host_buffers(wave_size, wave_size * ((max_batch + 127u) / 128u));
            initialized = true;
        }
#else
        (void)max_batch;
        (void)pose_hint;
#endif

        // Exact FP64 pair overlap helper (identical to simulation.cuh)
        auto exact_host_pair_overlap = [&](const HostCsrGrid& grid, const DevicePose& a, const DevicePose& b) -> bool {
            if (grid.use_grid) {
                const int8_t sx = (b.x - a.x > grid.half_L) ? -1 : ((b.x - a.x < -grid.half_L) ? +1 : 0);
                const int8_t sy = (b.y - a.y > grid.half_L) ? -1 : ((b.y - a.y < -grid.half_L) ? +1 : 0);
                const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
                const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
                if (dx * dx + dy * dy >= (2.0 * sh.r_max + 1e-6) * (2.0 * sh.r_max + 1e-6)) return false;
                return shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st) != TriBool::CertainFalse;
            }
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
                    const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
                    if (shape_overlap_tri_fp64(sh, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st) != TriBool::CertainFalse) {
                        return true;
                    }
                }
            }
            return false;
        };

        auto exact_host_against_all_placed = [&](const HostCsrGrid& grid, const std::vector<DevicePose>& placed,
                                                 const DevicePose& cand) -> bool {
            if (!grid.use_grid) {
                for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                    for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                        if (sx == 0 && sy == 0) continue;
                        if (shape_overlap_tri_fp64(sh, sx * L, sy * L, cand.t, cand.ct, cand.st,
                                                   cand.t, cand.ct, cand.st) != TriBool::CertainFalse) {
                            return true;
                        }
                    }
                }
            }
            for (const auto& p : placed) {
                if (exact_host_pair_overlap(grid, cand, p)) return true;
            }
            return false;
        };

        auto phase_a_max_streak = [&](size_t n_act, int eff_depth, bool rescue_active) noexcept -> uint64_t {
            uint64_t ms = std::max<uint64_t>(2048ULL, std::min<uint64_t>(65536ULL, 4ULL * n_act));
            if (n_act <= 128) ms = std::max<uint64_t>(1024ULL, 16ULL * n_act);
            if (base_cfg.narrow_pocket_rescue && n_act <= 64) {
                if (eff_depth >= 16 || rescue_active) ms = std::max<uint64_t>(ms, 32768ULL);
                if (n_act <= 16 && (eff_depth >= 20 || rescue_active)) ms = std::max<uint64_t>(ms, 131072ULL);
                if (n_act <= 4 && (eff_depth >= 24 || rescue_active)) ms = std::max<uint64_t>(ms, 262144ULL);
            }
            return ms;
        };

        auto init_slot = [&](WaveBoxSlotState& s, uint64_t seed, uint64_t tag) {
            s.seed = seed;
            s.user_tag = tag;
            s.wall_t0 = std::chrono::steady_clock::now();
            s.placed.clear();
            s.placed.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64u);
            s.insert_taus.clear();
            s.insert_taus.reserve(static_cast<size_t>(std::min(0.68 * area_box, 65536.0)) + 64u);
            s.grid.init(L, sh.r_max);
            s.grid.rebuild(s.placed);

            s.global_prop_idx = 0;
            s.gross_proposals = 0;
            s.pre_prop_start = 0;
            s.vox_prop_start = 0;
            s.prefill_accepted = 0;
            s.prefill_proposals = 0;
            s.tau_phys = 0.0;
            s.kernel_ms_accum = 0.0;
            s.n_ambiguous_resolved = 0;
            s.prefill_window = std::min(prefill_batch, base_cfg.phase_a_batch_size);

            int lx_i = static_cast<int>(std::ceil(std::log2(std::max(4.0, L / std::max(0.05, base_cfg.init_voxel_dx)))));
            lx_i = std::max(2, std::min(10, lx_i));
            s.lx = static_cast<uint8_t>(lx_i);
            s.ly = s.lx;
            s.lt = sh.is_centered_disk ? 0u : static_cast<uint8_t>(std::max(2, std::min(7, base_cfg.init_lt)));
            s.init_nx = 1u << s.lx;
            s.init_ny = 1u << s.ly;
            s.init_nt = 1u << s.lt;
            s.init_next_col = 0u;
            s.init_cutoff2 = init_column_cutoff(sh, L, s.lx, false);

            s.active_n = 0;
            s.peak_vox = 0;
            s.level = 0;
            s.aborted = false;
            s.in_narrow_rescue = false;
            s.narrow_rescue_rounds = 0;
            s.deep_live_witness_voxels = 0;
            s.deep_tight_undecided_voxels = 0;
            s.streak = 0;
            s.max_streak = 0;
            s.host_active.clear();
            s.batch_cands.clear();
#if defined(__CUDACC__)
            if (use_gpu) {
                s.uploaded_poses = SIZE_MAX;
                s.d_poses.reserve(pose_hint, ws().stream);
                s.d_proposals.reserve(max_batch, ws().stream);
            }
#endif
            s.phase = (base_cfg.tau_prefill > 0.0) ? WaveBoxPhase::Prefill : WaveBoxPhase::NeedInitGrid;
        };

        auto run_residual_diagnostics = [&](WaveBoxSlotState& s) {
#if defined(__CUDACC__)
            if (use_gpu && s.active_n > 0u) {
                s.host_active.resize(s.active_n);
                s.d_voxels.download(s.host_active.data(), s.active_n, ws().stream);
                ws().sync();
                if (telemetry) {
                    ++telemetry->gpu_syncs;
                    telemetry->d2h_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                }
            }
#endif
            if (s.host_active.empty()) return;
            const size_t n_rem = s.host_active.size();
            std::vector<uint8_t> is_live(n_rem, 0u);
            pool.parallel_chunks(n_rem, 1, [&](size_t /*cid*/, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if (diagnose_residual_voxel_exact(sh, s.grid, s.placed, s.host_active[i], s.lx, s.ly, s.lt, false)) {
                        is_live[i] = 1u;
                    }
                }
            });
            for (size_t i = 0; i < n_rem; ++i) {
                if (is_live[i]) ++s.deep_live_witness_voxels;
                else ++s.deep_tight_undecided_voxels;
            }
        };

        auto prepare_subdiv_or_abort = [&](WaveBoxSlotState& s) {
            if (s.active_n == 0u) {
                s.phase = WaveBoxPhase::Finishing;
                return;
            }
            const bool can_split_further = (s.lx < 30u || s.ly < 30u || (!sh.is_centered_disk && s.lt < 30u));
            bool deep_hit = !can_split_further;
            if (!deep_hit && s.level >= base_cfg.max_voxel_levels) {
                if (base_cfg.narrow_pocket_rescue &&
                    ((!s.in_narrow_rescue && s.active_n <= 64u) ||
                     (s.in_narrow_rescue && s.active_n <= 128u && s.narrow_rescue_rounds < 48ULL))) {
                    s.in_narrow_rescue = true;
                    ++s.narrow_rescue_rounds;
                } else {
                    deep_hit = true;
                }
            }
            if (deep_hit) {
                run_residual_diagnostics(s);
                s.aborted = true;
                s.phase = WaveBoxPhase::Finishing;
                return;
            }
            const double vox_dx = L * std::ldexp(1.0, -static_cast<int>(s.lx));
            const double vox_dy = L * std::ldexp(1.0, -static_cast<int>(s.ly));
            const double hx = 0.5 * vox_dx;
            const double hy = 0.5 * vox_dy;
            const double hxy = std::hypot(hx, hy);
            const double red_x = (s.lx < 30u) ? (hxy - std::hypot(0.5 * hx, hy)) : -1.0;
            const double red_y = (s.ly < 30u) ? (hxy - std::hypot(hx, 0.5 * hy)) : -1.0;
            const double ht_eff = sh.is_centered_disk
                ? 0.0
                : (0.5 * sh.theta_period * std::ldexp(1.0, -static_cast<int>(s.lt)));
            const double red_t = (sh.is_centered_disk || s.lt >= 30u)
                ? -1.0
                : (sh.r_core_max * 0.5 * ht_eff);

            int axis = -1;
            double best_red = -1.0;
            if (red_x > best_red) { best_red = red_x; axis = 0; }
            if (red_y > best_red) { best_red = red_y; axis = 1; }
            if (red_t > best_red) { best_red = red_t; axis = 2; }
            if (axis < 0 || static_cast<size_t>(s.active_n) * 2u > base_cfg.max_active_voxels) {
                run_residual_diagnostics(s);
                s.aborted = true;
                s.phase = WaveBoxPhase::Finishing;
                return;
            }
            s.split_axis = axis;
            s.nlx = (axis == 0) ? static_cast<uint8_t>(s.lx + 1u) : s.lx;
            s.nly = (axis == 1) ? static_cast<uint8_t>(s.ly + 1u) : s.ly;
            s.nlt = (axis == 2) ? static_cast<uint8_t>(s.lt + 1u) : s.lt;
            s.phase = WaveBoxPhase::NeedSubdiv;
        };

        auto enter_after_tier_b_farkas = [&](WaveBoxSlotState& s) {
            if (s.active_n == 0u) {
                s.phase = WaveBoxPhase::Finishing;
                return;
            }
            const int dfs_min_level = (sh.n_prims > 4) ? 9 : 8;
            if (s.level >= dfs_min_level && s.active_n <= 32768u) {
                s.dfs_budget = 15;
                s.dfs_max_depth = 4;
                if (s.active_n <= 64u) { s.dfs_budget = 255; s.dfs_max_depth = 12; }
                else if (s.active_n <= 512u) { s.dfs_budget = 127; s.dfs_max_depth = 10; }
                else if (s.active_n <= 4096u) { s.dfs_budget = 63; s.dfs_max_depth = 8; }
                if (s.active_n >= 32u) {
                    s.phase = WaveBoxPhase::TierBDfsFp64;
                } else {
#if defined(__CUDACC__)
                    s.phase = use_gpu ? WaveBoxPhase::TierBDfsDownload : WaveBoxPhase::TierBDfsHost;
#else
                    s.phase = WaveBoxPhase::TierBDfsHost;
#endif
                }
            } else {
                prepare_subdiv_or_abort(s);
            }
        };

        auto finalize_slot = [&](WaveBoxSlotState& s) {
            VoxelRunResult res{};
            res.shape_name = sh.name;
            res.L = L;
            res.seed = s.seed;
            res.strict_cert_mode = false;
            res.rng_kind = base_cfg.rng_kind;
            res.prefill_accepted = s.prefill_accepted;
            res.prefill_proposals = s.prefill_proposals;
            res.voxel_proposals = s.gross_proposals - s.vox_prop_start;
            res.surviving_voxels = s.active_n;
            res.peak_voxels = s.peak_vox;
            res.final_level = s.level;
            res.narrow_rescue_rounds = s.narrow_rescue_rounds;
            res.n_ambiguous_proposals_resolved = s.n_ambiguous_resolved;
            res.deep_live_witness_voxels = s.deep_live_witness_voxels;
            res.deep_tight_undecided_voxels = s.deep_tight_undecided_voxels;

            res.final_accepted = static_cast<int>(s.placed.size());
            res.voxel_inserted = res.final_accepted - res.prefill_accepted;
            res.final_coverage = (static_cast<double>(s.placed.size()) * sh.area) / area_box;
            res.gross_proposals = s.gross_proposals;
            res.accepted_moves = static_cast<uint64_t>(s.placed.size());

            const bool strict_complete = (!s.aborted && s.active_n == 0u);
            const int ov = audit_overlaps_fp64_independent(
                sh, L, s.grid.use_grid != 0, s.placed, pool,
                [&](const DevicePose& a, const DevicePose& b) {
                    return exact_host_pair_overlap(s.grid, a, b);
                }
            );
            res.overlap_pairs = ov;
            res.endpoint_status = (strict_complete && ov == 0) ? "voxel_eliminated_fp64" : "voxel_incomplete";

            if (!s.insert_taus.empty()) {
                const size_t nf = s.insert_taus.size();
                auto qtau = [&](double q) -> double {
                    size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(nf)));
                    if (idx == 0) idx = 1;
                    if (idx > nf) idx = nf;
                    return s.insert_taus[idx - 1];
                };
                res.tau_90 = qtau(0.90);
                res.tau_95 = qtau(0.95);
                res.tau_99 = qtau(0.99);
                res.tau_last = s.insert_taus.back();
                static constexpr double kTauGrid[] = {
                    1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12
                };
                for (double tm : kTauGrid) {
                    auto it = std::upper_bound(s.insert_taus.begin(), s.insert_taus.end(), tm);
                    const size_t cnt = static_cast<size_t>(it - s.insert_taus.begin());
                    res.tau_milestones.push_back({tm, (static_cast<double>(cnt) * sh.area) / area_box});
                }
            }
            if (base_cfg.compute_structure_factor) {
                res.structure_factor = compute_structure_factor_2d(s.placed, L, base_cfg.sk_k_max, base_cfg.sk_n_bins);
            }
            if (base_cfg.dump_poses) {
                res.poses.reserve(s.placed.size());
                for (const auto& p : s.placed) res.poses.push_back(CertPose{p.x, p.y, p.t, p.chart_sign, 0});
            }

            const auto wall_t1 = std::chrono::steady_clock::now();
            res.wall_ms = std::max(1e-6, std::chrono::duration<double, std::milli>(wall_t1 - s.wall_t0).count());
            res.kernel_ms = s.kernel_ms_accum;
            const double wall_s = res.wall_ms / 1000.0;
            res.gross_proposals_per_sec = static_cast<double>(res.gross_proposals) / wall_s;
            res.accepted_moves_per_sec = static_cast<double>(res.accepted_moves) / wall_s;

            const uint64_t tag = s.user_tag;
            s.phase = WaveBoxPhase::Empty;
            if (telemetry) ++telemetry->boxes_completed;
            on_complete(tag, std::move(res));
        };

        auto resolve_proposal_survivors = [&](WaveBoxSlotState& s, double tau_limit,
                                              bool has_fast_dt, double fast_dt_sum) -> uint32_t {
            const uint32_t batch_sz = s.tick_bsz;
            const double rate_env = s.tick_rate_env;
            if (tau_limit < 0.0 && s.batch_cands.empty() && has_fast_dt) {
                s.tau_phys += fast_dt_sum / std::max(1e-300, rate_env);
                s.gross_proposals += static_cast<uint64_t>(batch_sz);
                s.global_prop_idx += static_cast<uint64_t>(batch_sz);
                return 0u;
            }
            std::vector<DevicePose> batch_accepted;
            const bool use_batch_grid = (s.grid.use_grid != 0) && (s.batch_cands.size() >= 64u);
            std::vector<int32_t> batch_head;
            std::vector<int32_t> batch_next;
            if (use_batch_grid) {
                batch_head.assign(static_cast<size_t>(s.grid.nc) * static_cast<size_t>(s.grid.nc), -1);
                batch_next.reserve(std::min<size_t>(s.batch_cands.size(), 1024u));
            }
            auto batch_cell_xy = [&](double x, double y, int32_t& ix, int32_t& iy) noexcept {
                ix = static_cast<int32_t>(x * s.grid.inv_cell);
                iy = static_cast<int32_t>(y * s.grid.inv_cell);
                if (ix < 0) ix = 0; else if (ix >= s.grid.nc) ix = s.grid.nc - 1;
                if (iy < 0) iy = 0; else if (iy >= s.grid.nc) iy = s.grid.nc - 1;
            };
            uint32_t processed = 0u;
            auto survivor = s.batch_cands.cbegin();
            for (uint32_t k = 0; k < batch_sz; ++k) {
                const uint64_t pidx = s.global_prop_idx + static_cast<uint64_t>(k);
                const double u_exp = std::max(1e-16, 1.0 - u64_to_unit_double(cbrng_u64(s.seed, pidx, 7ULL, base_cfg.rng_kind)));
                const double dt = (-std::log(u_exp)) / std::max(1e-300, rate_env);
                if (tau_limit > 0.0 && s.tau_phys + dt > tau_limit) {
                    s.tau_phys = tau_limit;
                    ++processed;
                    break;
                }
                s.tau_phys += dt;
                ++s.gross_proposals;
                ++processed;

                if (survivor == s.batch_cands.cend() || survivor->proposal_idx != pidx) continue;
                const auto& c = *survivor++;

                if (c.status == PROP_AMBIGUOUS) {
                    ++s.n_ambiguous_resolved;
                    if (exact_host_against_all_placed(s.grid, s.placed, c.pose)) continue;
                }

                bool conflict = false;
                int32_t cix = 0, ciy = 0;
                if (use_batch_grid) {
                    batch_cell_xy(c.pose.x, c.pose.y, cix, ciy);
                    for (int32_t dyc = -1; dyc <= 1 && !conflict; ++dyc) {
                        int32_t ny = ciy + dyc;
                        if (ny < 0) ny += s.grid.nc;
                        else if (ny >= s.grid.nc) ny -= s.grid.nc;
                        const int32_t row = ny * s.grid.nc;
                        for (int32_t dxc = -1; dxc <= 1 && !conflict; ++dxc) {
                            int32_t nx = cix + dxc;
                            if (nx < 0) nx += s.grid.nc;
                            else if (nx >= s.grid.nc) nx -= s.grid.nc;
                            for (int32_t bi = batch_head[static_cast<size_t>(row + nx)]; bi >= 0; bi = batch_next[static_cast<size_t>(bi)]) {
                                if (exact_host_pair_overlap(s.grid, c.pose, batch_accepted[static_cast<size_t>(bi)])) {
                                    conflict = true;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    for (const auto& prev : batch_accepted) {
                        if (exact_host_pair_overlap(s.grid, c.pose, prev)) {
                            conflict = true;
                            break;
                        }
                    }
                }
                if (conflict) continue;

                if (use_batch_grid) {
                    const int32_t cell = ciy * s.grid.nc + cix;
                    const int32_t idx = static_cast<int32_t>(batch_accepted.size());
                    batch_next.push_back(batch_head[static_cast<size_t>(cell)]);
                    batch_head[static_cast<size_t>(cell)] = idx;
                }
                batch_accepted.push_back(c.pose);
                s.placed.push_back(c.pose);
                s.insert_taus.push_back(s.tau_phys);
            }
            s.global_prop_idx += static_cast<uint64_t>(processed);
            if (!batch_accepted.empty()) {
                s.grid.rebuild(s.placed);
            }
            return static_cast<uint32_t>(batch_accepted.size());
        };

        auto advance_after_propose = [&](WaveBoxSlotState& s, uint32_t n_acc, size_t n_cands) {
            if (s.phase == WaveBoxPhase::Prefill) {
                if (n_cands * uint64_t(prefill_batch) <= uint64_t(s.tick_bsz) * s.prefill_window) {
                    s.prefill_window = prefill_batch;
                }
                if (s.tau_phys >= base_cfg.tau_prefill) {
                    s.prefill_accepted = static_cast<int>(s.placed.size());
                    s.prefill_proposals = s.gross_proposals - s.pre_prop_start;
                    s.vox_prop_start = s.gross_proposals;
                    s.phase = WaveBoxPhase::NeedInitGrid;
                }
            } else {
                // PhaseAPropose
                if (n_acc > 0u) {
                    s.streak = 0ULL;
                    s.new_min_pid = static_cast<int32_t>(s.placed.size()) - static_cast<int32_t>(n_acc);
                    s.phase = WaveBoxPhase::PhaseAPruneInc;
                } else {
                    s.streak += s.tick_bsz;
                    if (s.streak >= s.max_streak) {
                        const bool run_tier_b = (sh.n_prims > 4)
                            ? ((s.level >= 10 && s.active_n <= 8192u) || s.active_n <= 1024u || s.level >= 14)
                            : ((s.level >= 6) || (s.active_n <= 2048u) || (s.active_n >= 32768u));
                        if (run_tier_b) {
                            s.phase = WaveBoxPhase::TierB4CFarkas;
                        } else {
                            prepare_subdiv_or_abort(s);
                        }
                    }
                }
            }
        };

        // Persistent host staging vectors across steps (zero per-tick heap churn)
        std::vector<uint32_t> init_idx, inc_idx, b4cf_idx, bdfs_idx, dfs_dl_idx, sub_idx, prop_idx;
#if defined(__CUDACC__)
        std::vector<WaveProposeSlot> h_prop_slots;
        std::vector<WavePruneSlot> h_prune_slots;
        std::vector<WaveSubdivSlot> h_subdiv_slots;
        std::vector<WaveDfsSlot> h_dfs_slots;
        std::vector<uint16_t> h_b2s;
        std::vector<uint32_t> h_blocal;
#endif
        bool input_exhausted = false;

        for (;;) {
            // 1. Process Finishing & TierBDfsHost & refill Empty slots until steady
            bool progress_host = true;
            while (progress_host) {
                progress_host = false;
                for (uint32_t j = 0u; j < wave_size; ++j) {
                    auto& s = slots[j];
                    if (s.phase == WaveBoxPhase::Finishing) {
                        finalize_slot(s);
                        progress_host = true;
                    }
                    if (s.phase == WaveBoxPhase::Empty && !input_exhausted) {
                        uint64_t next_seed = 0, next_tag = 0;
                        if (claim_next(next_seed, next_tag)) {
                            init_slot(s, next_seed, next_tag);
                            progress_host = true;
                        } else {
                            input_exhausted = true;
                        }
                    }
                    if (s.phase == WaveBoxPhase::TierBDfsHost) {
                        // Tiny active set (<= 64 voxels): host_active was already piggyback-downloaded
                        // during the previous batch transfer.
                        const CsrGridView gv = s.grid.view(s.placed);
                        const size_t n_dfs = s.host_active.size();
                        std::vector<uint8_t> dfs_killed(n_dfs, 0u);
                        pool.parallel_chunks(n_dfs, 8, [&](size_t /*cid*/, size_t b, size_t e) {
                            std::vector<CertLeaf> local_sub;
                            for (size_t i = b; i < e; ++i) {
                                local_sub.clear();
                                int budget = s.dfs_budget;
                                if (private_dfs_prove_voxel(sh, gv, s.host_active[i], s.lx, s.ly, s.lt, false,
                                                            budget, 0, s.dfs_max_depth, local_sub, true)) {
                                    dfs_killed[i] = 1u;
                                }
                            }
                        });
                        size_t kept2 = 0;
                        for (size_t i = 0; i < n_dfs; ++i) {
                            if (!dfs_killed[i]) s.host_active[kept2++] = s.host_active[i];
                        }
                        s.host_active.resize(kept2);
                        s.active_n = static_cast<uint32_t>(kept2);
#if defined(__CUDACC__)
                        if (use_gpu && s.active_n > 0u && kept2 != n_dfs) {
                            s.d_voxels.upload(s.host_active.data(), s.active_n, ws().stream);
                            if (telemetry) telemetry->h2d_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                        }
#endif
                        prepare_subdiv_or_abort(s);
                        progress_host = true;
                    }
                }
            }

            // 2. Process NeedMorton slots (handle rare max_l > 21 on host; defer GPU radix passes into timed burst)
#if defined(__CUDACC__)
            struct MortonGpuTask {
                uint32_t j;
                uint32_t n_passes;
                uint32_t nb;
                DyadicVoxel* orig_src;
                DyadicVoxel* orig_alt;
            };
            std::vector<MortonGpuTask> morton_gpu_tasks;
#endif
            uint32_t live_boxes = 0u;
            for (uint32_t j = 0u; j < wave_size; ++j) {
                auto& s = slots[j];
                if (s.phase == WaveBoxPhase::Empty) continue;
                ++live_boxes;
                if (s.phase == WaveBoxPhase::NeedMorton) {
                    if (s.active_n > 64u) {
                        if (telemetry) ++telemetry->morton_sorts;
#if defined(__CUDACC__)
                        if (use_gpu) {
                            const uint8_t max_l = std::max(s.lx, std::max(s.ly, s.lt));
                            if (max_l > 21u) {
                                s.host_active.resize(s.active_n);
                                s.d_voxels.download(s.host_active.data(), s.active_n, ws().stream);
                                ws().sync();
                                sort_voxels_morton_host(s.host_active, s.lx, s.ly, s.lt, false);
                                s.d_voxels.upload(s.host_active.data(), s.active_n, ws().stream);
                                if (telemetry) {
                                    ++telemetry->gpu_syncs;
                                    telemetry->d2h_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                                    telemetry->h2d_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                                }
                            } else {
                                const uint32_t bx = (s.lx > 0u) ? (3u * s.lx - 2u) : 0u;
                                const uint32_t by = (s.ly > 0u) ? (3u * s.ly - 1u) : 0u;
                                const uint32_t bt = (s.lt > 0u) ? (3u * s.lt) : 0u;
                                const uint32_t max_bits = std::max(bx, std::max(by, bt));
                                const uint32_t n_passes = (max_bits + 3u) / 4u;
                                if (n_passes > 0u) {
                                    auto& w = ws();
                                    const uint32_t nb = (s.active_n + 255u) / 256u;
                                    s.d_voxels_alt.reserve(s.active_n, w.stream);
                                    morton_gpu_tasks.push_back(MortonGpuTask{
                                        j, n_passes, nb, s.d_voxels.ptr, s.d_voxels_alt.ptr
                                    });
                                    // Single-block sort (n <= 1024) always writes dst = d_voxels_alt;
                                    // multi-block sort writes d_voxels_alt iff n_passes is odd.
                                    if (s.active_n <= 1024u || (n_passes & 1u)) std::swap(s.d_voxels, s.d_voxels_alt);
                                }
                            }
                        } else
#endif
                        {
                            sort_voxels_morton_host(s.host_active, s.lx, s.ly, s.lt, false);
                        }
                    }
                    s.streak = 0ULL;
                    s.max_streak = phase_a_max_streak(s.active_n, s.level, s.in_narrow_rescue);
                    s.phase = WaveBoxPhase::PhaseAPropose;
                }
            }
            if (live_boxes == 0u) break;

            // 3. Group active slots by the kernel they need next.
            init_idx.clear(); inc_idx.clear(); b4cf_idx.clear();
            bdfs_idx.clear(); dfs_dl_idx.clear(); sub_idx.clear(); prop_idx.clear();
            for (uint32_t j = 0u; j < wave_size; ++j) {
                auto& s = slots[j];
                s.tick_participated = false;
                switch (s.phase) {
                    case WaveBoxPhase::NeedInitGrid:     init_idx.push_back(j);   s.tick_participated = true; break;
                    case WaveBoxPhase::PhaseAPruneInc:   inc_idx.push_back(j);    s.tick_participated = true; break;
                    case WaveBoxPhase::TierB4CFarkas:    b4cf_idx.push_back(j);   s.tick_participated = true; break;
                    case WaveBoxPhase::TierBDfsFp64:     bdfs_idx.push_back(j);   s.tick_participated = true; break;
                    case WaveBoxPhase::TierBDfsDownload: dfs_dl_idx.push_back(j); break;
                    case WaveBoxPhase::NeedSubdiv:       sub_idx.push_back(j);    s.tick_participated = true; break;
                    case WaveBoxPhase::Prefill:
                    case WaveBoxPhase::PhaseAPropose:    prop_idx.push_back(j);   s.tick_participated = true; break;
                    default: break;
                }
            }
            if (telemetry) ++telemetry->super_ticks;

#if defined(__CUDACC__)
            if (use_gpu) {
                auto& w = ws();
                cudaStream_t st = w.stream;
                uint64_t* h2d_ctr = telemetry ? &telemetry->h2d_bytes : nullptr;

                // Clear wave counts once for all B slots
                check_cuda(cudaMemsetAsync(d_wave_counts.ptr, 0, wave_size * sizeof(uint32_t), st),
                           "wave clear counts");

                // Prepare descriptors for all buckets in disjoint slices of staging arrays
                h_prop_slots.clear();
                h_prune_slots.clear();
                h_subdiv_slots.clear();
                h_dfs_slots.clear();
                h_b2s.clear();
                h_blocal.clear();

                // Bucket descriptors: (slot_offset, b2s_offset, total_blocks)
                struct SliceInfo { uint32_t slot_off = 0, b_off = 0, n_blocks = 0; };
                SliceInfo inc_sl{}, b4cf_sl{}, bdfs_sl{}, sub_sl{}, prop_sl{};

                auto pack_prune = [&](const std::vector<uint32_t>& idxs, bool use_min_pid) -> SliceInfo {
                    SliceInfo si{};
                    si.slot_off = static_cast<uint32_t>(h_prune_slots.size());
                    si.b_off = static_cast<uint32_t>(h_b2s.size());
                    for (uint32_t local_i = 0u; local_i < idxs.size(); ++local_i) {
                        auto& s = slots[idxs[local_i]];
                        const CsrGridView gv = s.sync_grid_device(st, h2d_ctr);
                        auto* kill = s.d_killed.reserve(s.active_n, st);
                        s.d_voxels_alt.reserve(s.active_n, st);
                        h_prune_slots.push_back(WavePruneSlot{
                            gv, s.d_voxels.ptr, s.active_n,
                            use_min_pid ? s.new_min_pid : 0,
                            kill, s.lx, s.ly, s.lt, 0u
                        });
                        const uint32_t nb = (s.active_n - 1u) / 128u + 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            h_b2s.push_back(static_cast<uint16_t>(local_i));
                            h_blocal.push_back(b);
                        }
                        si.n_blocks += nb;
                    }
                    return si;
                };

                if (!inc_idx.empty())  inc_sl  = pack_prune(inc_idx, true);
                if (!b4cf_idx.empty()) b4cf_sl = pack_prune(b4cf_idx, false);

                if (!bdfs_idx.empty()) {
                    bdfs_sl.slot_off = static_cast<uint32_t>(h_dfs_slots.size());
                    bdfs_sl.b_off = static_cast<uint32_t>(h_b2s.size());
                    for (uint32_t local_i = 0u; local_i < bdfs_idx.size(); ++local_i) {
                        auto& s = slots[bdfs_idx[local_i]];
                        const CsrGridView gv = s.sync_grid_device(st, h2d_ctr);
                        auto* kill = s.d_killed.reserve(s.active_n, st);
                        s.d_voxels_alt.reserve(s.active_n, st);
                        h_dfs_slots.push_back(WaveDfsSlot{
                            gv, s.d_voxels.ptr, s.active_n,
                            s.dfs_budget, s.dfs_max_depth,
                            kill, s.lx, s.ly, s.lt, 0u
                        });
                        const uint32_t nb = (s.active_n - 1u) / 32u + 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            h_b2s.push_back(static_cast<uint16_t>(local_i));
                            h_blocal.push_back(b);
                        }
                        bdfs_sl.n_blocks += nb;
                    }
                }

                if (!sub_idx.empty()) {
                    sub_sl.slot_off = static_cast<uint32_t>(h_subdiv_slots.size());
                    sub_sl.b_off = static_cast<uint32_t>(h_b2s.size());
                    for (uint32_t local_i = 0u; local_i < sub_idx.size(); ++local_i) {
                        auto& s = slots[sub_idx[local_i]];
                        const CsrGridView gv = s.sync_grid_device(st, h2d_ctr);
                        const uint32_t n_ch = s.active_n * 2u;
                        auto* ch = s.d_voxels_children.reserve(n_ch, st);
                        auto* kill = s.d_killed.reserve(n_ch, st);
                        s.d_voxels_alt.reserve(n_ch, st);
                        h_subdiv_slots.push_back(WaveSubdivSlot{
                            gv, s.d_voxels.ptr, s.active_n, s.split_axis,
                            ch, kill, s.nlx, s.nly, s.nlt, 0u
                        });
                        const uint32_t nb = (n_ch - 1u) / 128u + 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            h_b2s.push_back(static_cast<uint16_t>(local_i));
                            h_blocal.push_back(b);
                        }
                        sub_sl.n_blocks += nb;
                    }
                }

                uint32_t total_dt_blocks = 0u;
                if (!prop_idx.empty()) {
                    prop_sl.slot_off = 0u;
                    prop_sl.b_off = static_cast<uint32_t>(h_b2s.size());
                    for (uint32_t local_i = 0u; local_i < prop_idx.size(); ++local_i) {
                        const uint32_t j = prop_idx[local_i];
                        auto& s = slots[j];
                        const CsrGridView gv = s.sync_grid_device(st, h2d_ctr);
                        uint32_t bsz = 0u;
                        uint8_t compute_dt = 0u;
                        const DyadicVoxel* act_ptr = nullptr;
                        uint32_t n_act = 0u;
                        uint8_t lx = 0u, ly = 0u, lt = 0u;
                        if (s.phase == WaveBoxPhase::Prefill) {
                            const double rem_tau = base_cfg.tau_prefill - s.tau_phys;
                            const double est_props = rem_tau * prefill_rate_env;
                            bsz = std::max<uint32_t>(
                                256u,
                                std::min<uint32_t>(s.prefill_window,
                                                   static_cast<uint32_t>(std::min<double>(1e8, est_props + 64.0))));
                            s.tick_rate_env = prefill_rate_env;
                        } else {
                            const double vox_dx = L * std::ldexp(1.0, -static_cast<int>(s.lx));
                            const double vox_dy = L * std::ldexp(1.0, -static_cast<int>(s.ly));
                            const double vox_dt = sh.is_centered_disk
                                ? 1.0
                                : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(s.lt)));
                            s.tick_rate_env = (static_cast<double>(s.active_n) * vox_dx * vox_dy * vox_dt) / domain_theta_measure;
                            bsz = std::max<uint32_t>(
                                512u,
                                std::min<uint32_t>(base_cfg.phase_a_batch_size,
                                                   static_cast<uint32_t>(s.max_streak - s.streak + 511ULL)));
                            compute_dt = 1u;
                            act_ptr = s.d_voxels.ptr;
                            n_act = s.active_n;
                            lx = s.lx; ly = s.ly; lt = s.lt;
                        }
                        s.tick_bsz = bsz;
                        s.d_proposals.reserve(bsz, st);
                        const uint32_t nb = (bsz - 1u) / 128u + 1u;
                        s.tick_dt_block_offset = prop_sl.n_blocks;
                        s.tick_dt_block_count = nb;
                        h_prop_slots.push_back(WaveProposeSlot{
                            gv, act_ptr, n_act, bsz, s.seed, s.global_prop_idx,
                            d_wave_counts.ptr + j, s.d_proposals.ptr,
                            lx, ly, lt, compute_dt
                        });
                        for (uint32_t b = 0u; b < nb; ++b) {
                            h_b2s.push_back(static_cast<uint16_t>(local_i));
                            h_blocal.push_back(b);
                        }
                        prop_sl.n_blocks += nb;
                    }
                    total_dt_blocks = prop_sl.n_blocks;
                }

                // Upload the descriptors once per batch.
                if (!h_prop_slots.empty()) {
                    d_prop_slots.upload(h_prop_slots.data(), h_prop_slots.size(), st);
                    if (h2d_ctr) *h2d_ctr += h_prop_slots.size() * sizeof(WaveProposeSlot);
                }
                if (!h_prune_slots.empty()) {
                    d_prune_slots.upload(h_prune_slots.data(), h_prune_slots.size(), st);
                    if (h2d_ctr) *h2d_ctr += h_prune_slots.size() * sizeof(WavePruneSlot);
                }
                if (!h_subdiv_slots.empty()) {
                    d_subdiv_slots.upload(h_subdiv_slots.data(), h_subdiv_slots.size(), st);
                    if (h2d_ctr) *h2d_ctr += h_subdiv_slots.size() * sizeof(WaveSubdivSlot);
                }
                if (!h_dfs_slots.empty()) {
                    d_dfs_slots.upload(h_dfs_slots.data(), h_dfs_slots.size(), st);
                    if (h2d_ctr) *h2d_ctr += h_dfs_slots.size() * sizeof(WaveDfsSlot);
                }
                if (!h_b2s.empty()) {
                    d_b2s.upload(h_b2s.data(), h_b2s.size(), st);
                    d_blocal.upload(h_blocal.data(), h_blocal.size(), st);
                    if (h2d_ctr) *h2d_ctr += h_b2s.size() * sizeof(uint16_t) + h_blocal.size() * sizeof(uint32_t);
                }
                if (total_dt_blocks > 0u) {
                    ensure_host_buffers(wave_size, total_dt_blocks);
                    d_wave_dt_sums.reserve(total_dt_blocks, st);
                }

                // Prepare init buffers before timing kernels
                std::vector<CsrGridView> init_gvs;
                init_gvs.reserve(init_idx.size());
                for (uint32_t j : init_idx) {
                    auto& s = slots[j];
                    init_gvs.push_back(s.sync_grid_device(st, h2d_ctr));
                    const uint32_t ncol = s.init_nx * s.init_ny;
                    const uint32_t chunk = std::min(ncol, std::max<uint32_t>(1u, 262144u / std::max<uint32_t>(1u, s.init_nt)));
                    const uint32_t nc = std::min(chunk, ncol - s.init_next_col);
                    s.tick_init_nc = nc;
                    const size_t needed = static_cast<size_t>(s.active_n) + static_cast<size_t>(nc) * s.init_nt;
                    if (needed > s.d_voxels.capacity) {
                        if (s.active_n > 0u) {
                            const size_t grown = std::max(needed, s.d_voxels.capacity + s.d_voxels.capacity / 2);
                            s.d_voxels_alt.reserve(grown, st);
                            check_cuda(
                                cudaMemcpyAsync(s.d_voxels_alt.ptr, s.d_voxels.ptr,
                                                static_cast<size_t>(s.active_n) * sizeof(DyadicVoxel),
                                                cudaMemcpyDeviceToDevice, st),
                                "wave D2D grow init"
                            );
                            std::swap(s.d_voxels, s.d_voxels_alt);
                        } else {
                            s.d_voxels.reserve(needed, st);
                        }
                    }
                }

                // Pre-reserve scan scratch buffers before timed burst (zero mid-burst reallocs)
                uint32_t max_scan_len = 0u;
                for (const auto& mt : morton_gpu_tasks) {
                    if (slots[mt.j].active_n > 1024u) {
                        max_scan_len = std::max(max_scan_len, 16u * mt.nb);
                    }
                }
                auto acc_compact_nb = [&](const std::vector<uint32_t>& idxs, bool dbl) {
                    for (uint32_t j : idxs) {
                        const uint32_t n = dbl ? (slots[j].active_n * 2u) : slots[j].active_n;
                        if (n > 4096u) max_scan_len = std::max(max_scan_len, (n + 255u) / 256u);
                    }
                };
                acc_compact_nb(inc_idx, false);
                acc_compact_nb(b4cf_idx, false);
                acc_compact_nb(bdfs_idx, false);
                acc_compact_nb(sub_idx, true);
                if (max_scan_len > 0u) {
                    w.scan_counts.reserve(max_scan_len, st);
                    w.scan_offsets.reserve(max_scan_len, st);
                    if (max_scan_len > 256u) {
                        const uint32_t nb1 = (max_scan_len + 255u) / 256u;
                        w.scan_block_sums.reserve(nb1, st);
                        w.scan_block_offsets.reserve(nb1, st);
                        if (nb1 > 256u) {
                            const uint32_t nb2 = (nb1 + 255u) / 256u;
                            w.scan_l2_sums.reserve(nb2, st);
                            w.scan_l2_offsets.reserve(nb2, st);
                        }
                    }
                }

                // Enqueue all shape-specialized kernels in ONE timed wave burst
                const ShapeDispatch kind = w.cached_kind;
                w.start_kernel();
                for (const auto& mt : morton_gpu_tasks) {
                    const uint32_t n_act = slots[mt.j].active_n;
                    if (n_act <= 1024u) {
                        kernel_radix4_morton_single_block<<<1, 256, 0, st>>>(
                            mt.orig_src, mt.orig_alt, n_act, mt.n_passes);
                    } else {
                        const uint32_t hist_len = 16u * mt.nb;
                        DyadicVoxel* cur_src = mt.orig_src;
                        DyadicVoxel* cur_dst = mt.orig_alt;
                        for (uint32_t pass = 0u; pass < mt.n_passes; ++pass) {
                            const int shift = static_cast<int>(pass * 4u);
                            kernel_radix4_morton_hist<<<mt.nb, 256, 0, st>>>(
                                cur_src, n_act, shift, mt.nb, w.scan_counts.ptr);
                            w.exclusive_scan_u32(w.scan_counts.ptr, w.scan_offsets.ptr, nullptr, hist_len);
                            kernel_radix4_morton_scatter<<<mt.nb, 256, 0, st>>>(
                                cur_src, n_act, shift, mt.nb, w.scan_offsets.ptr, cur_dst);
                            std::swap(cur_src, cur_dst);
                        }
                    }
                }
                for (size_t k = 0; k < init_idx.size(); ++k) {
                    const uint32_t j = init_idx[k];
                    auto& s = slots[j];
                    const uint32_t blocks = (s.tick_init_nc + 127u) / 128u;
                    if (kind == ShapeDispatch::Disk) {
                        kernel_init_grid_prune<false, ShapeDispatch::Disk><<<blocks, 128, 0, st>>>(
                            w.shape.ptr, init_gvs[k], s.init_nx, s.init_next_col, s.tick_init_nc,
                            s.lx, s.ly, s.lt, s.init_nt, s.init_cutoff2,
                            d_wave_counts.ptr + j, s.d_voxels.ptr + s.active_n, nullptr);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_init_grid_prune<false, ShapeDispatch::ArcSpline><<<blocks, 128, 0, st>>>(
                            w.shape.ptr, init_gvs[k], s.init_nx, s.init_next_col, s.tick_init_nc,
                            s.lx, s.ly, s.lt, s.init_nt, s.init_cutoff2,
                            d_wave_counts.ptr + j, s.d_voxels.ptr + s.active_n, nullptr);
                    } else {
                        kernel_init_grid_prune<false, ShapeDispatch::PrimUnion><<<blocks, 128, 0, st>>>(
                            w.shape.ptr, init_gvs[k], s.init_nx, s.init_next_col, s.tick_init_nc,
                            s.lx, s.ly, s.lt, s.init_nt, s.init_cutoff2,
                            d_wave_counts.ptr + j, s.d_voxels.ptr + s.active_n, nullptr);
                    }
                    if (telemetry) ++telemetry->init_launches;
                }
                auto compact_slot_list = [&](const std::vector<uint32_t>& idxs, bool from_children) {
                    for (uint32_t j : idxs) {
                        auto& s = slots[j];
                        const uint32_t n = from_children ? (s.active_n * 2u) : s.active_n;
                        const DyadicVoxel* src = from_children ? s.d_voxels_children.ptr : s.d_voxels.ptr;
                        if (n <= 4096u) {
                            kernel_compact_single_block<<<1, 256, 0, st>>>(
                                src, s.d_killed.ptr, n, s.d_voxels_alt.ptr, d_wave_counts.ptr + j);
                        } else {
                            const uint32_t nb = (n + 255u) / 256u;
                            kernel_compact_count_blocks<<<nb, 256, 0, st>>>(s.d_killed.ptr, n, w.scan_counts.ptr);
                            w.exclusive_scan_u32(w.scan_counts.ptr, w.scan_offsets.ptr, d_wave_counts.ptr + j, nb);
                            kernel_compact_scatter_voxels<<<nb, 256, 0, st>>>(
                                src, s.d_killed.ptr, w.scan_offsets.ptr, n, s.d_voxels_alt.ptr);
                        }
                    }
                };
                if (inc_sl.n_blocks > 0u) {
                    if (kind == ShapeDispatch::Disk) {
                        kernel_wave_tier_a_inc_fp64<ShapeDispatch::Disk><<<inc_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + inc_sl.slot_off,
                            d_b2s.ptr + inc_sl.b_off, d_blocal.ptr + inc_sl.b_off, inc_sl.n_blocks);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_wave_tier_a_inc_fp64<ShapeDispatch::ArcSpline><<<inc_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + inc_sl.slot_off,
                            d_b2s.ptr + inc_sl.b_off, d_blocal.ptr + inc_sl.b_off, inc_sl.n_blocks);
                    } else {
                        kernel_wave_tier_a_inc_fp64<ShapeDispatch::PrimUnion><<<inc_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + inc_sl.slot_off,
                            d_b2s.ptr + inc_sl.b_off, d_blocal.ptr + inc_sl.b_off, inc_sl.n_blocks);
                    }
                    compact_slot_list(inc_idx, false);
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += inc_sl.n_blocks; }
                }
                if (b4cf_sl.n_blocks > 0u) {
                    if (kind == ShapeDispatch::Disk) {
                        kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::Disk><<<b4cf_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + b4cf_sl.slot_off,
                            d_b2s.ptr + b4cf_sl.b_off, d_blocal.ptr + b4cf_sl.b_off, b4cf_sl.n_blocks);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::ArcSpline><<<b4cf_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + b4cf_sl.slot_off,
                            d_b2s.ptr + b4cf_sl.b_off, d_blocal.ptr + b4cf_sl.b_off, b4cf_sl.n_blocks);
                    } else {
                        kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::PrimUnion><<<b4cf_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prune_slots.ptr + b4cf_sl.slot_off,
                            d_b2s.ptr + b4cf_sl.b_off, d_blocal.ptr + b4cf_sl.b_off, b4cf_sl.n_blocks);
                    }
                    compact_slot_list(b4cf_idx, false);
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += b4cf_sl.n_blocks; }
                }
                if (bdfs_sl.n_blocks > 0u) {
                    if (kind == ShapeDispatch::Disk) {
                        kernel_wave_tier_b_dfs_fp64<ShapeDispatch::Disk><<<bdfs_sl.n_blocks, 32, 0, st>>>(
                            w.shape.ptr, d_dfs_slots.ptr + bdfs_sl.slot_off,
                            d_b2s.ptr + bdfs_sl.b_off, d_blocal.ptr + bdfs_sl.b_off, bdfs_sl.n_blocks);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_wave_tier_b_dfs_fp64<ShapeDispatch::ArcSpline><<<bdfs_sl.n_blocks, 32, 0, st>>>(
                            w.shape.ptr, d_dfs_slots.ptr + bdfs_sl.slot_off,
                            d_b2s.ptr + bdfs_sl.b_off, d_blocal.ptr + bdfs_sl.b_off, bdfs_sl.n_blocks);
                    } else {
                        kernel_wave_tier_b_dfs_fp64<ShapeDispatch::PrimUnion><<<bdfs_sl.n_blocks, 32, 0, st>>>(
                            w.shape.ptr, d_dfs_slots.ptr + bdfs_sl.slot_off,
                            d_b2s.ptr + bdfs_sl.b_off, d_blocal.ptr + bdfs_sl.b_off, bdfs_sl.n_blocks);
                    }
                    compact_slot_list(bdfs_idx, false);
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += bdfs_sl.n_blocks; }
                }
                if (sub_sl.n_blocks > 0u) {
                    if (kind == ShapeDispatch::Disk) {
                        kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::Disk><<<sub_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_subdiv_slots.ptr + sub_sl.slot_off,
                            d_b2s.ptr + sub_sl.b_off, d_blocal.ptr + sub_sl.b_off, sub_sl.n_blocks);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::ArcSpline><<<sub_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_subdiv_slots.ptr + sub_sl.slot_off,
                            d_b2s.ptr + sub_sl.b_off, d_blocal.ptr + sub_sl.b_off, sub_sl.n_blocks);
                    } else {
                        kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::PrimUnion><<<sub_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_subdiv_slots.ptr + sub_sl.slot_off,
                            d_b2s.ptr + sub_sl.b_off, d_blocal.ptr + sub_sl.b_off, sub_sl.n_blocks);
                    }
                    compact_slot_list(sub_idx, true);
                    if (telemetry) { ++telemetry->subdiv_launches; telemetry->subdiv_blocks_total += sub_sl.n_blocks; }
                }
                if (prop_sl.n_blocks > 0u) {
                    if (kind == ShapeDispatch::Disk) {
                        kernel_wave_propose_fp64<ShapeDispatch::Disk><<<prop_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prop_slots.ptr,
                            d_b2s.ptr + prop_sl.b_off, d_blocal.ptr + prop_sl.b_off,
                            prop_sl.n_blocks, d_wave_dt_sums.ptr, base_cfg.rng_kind);
                    } else if (kind == ShapeDispatch::ArcSpline) {
                        kernel_wave_propose_fp64<ShapeDispatch::ArcSpline><<<prop_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prop_slots.ptr,
                            d_b2s.ptr + prop_sl.b_off, d_blocal.ptr + prop_sl.b_off,
                            prop_sl.n_blocks, d_wave_dt_sums.ptr, base_cfg.rng_kind);
                    } else {
                        kernel_wave_propose_fp64<ShapeDispatch::PrimUnion><<<prop_sl.n_blocks, 128, 0, st>>>(
                            w.shape.ptr, d_prop_slots.ptr,
                            d_b2s.ptr + prop_sl.b_off, d_blocal.ptr + prop_sl.b_off,
                            prop_sl.n_blocks, d_wave_dt_sums.ptr, base_cfg.rng_kind);
                    }
                    if (telemetry) { ++telemetry->propose_launches; telemetry->propose_blocks_total += prop_sl.n_blocks; }
                }
                w.end_kernel();

                // Queue all batch results before synchronizing the stream.
                const bool need_counts_d2h = (!init_idx.empty() || !inc_idx.empty() || !b4cf_idx.empty() ||
                                              !bdfs_idx.empty() || !sub_idx.empty() || !prop_idx.empty());
                if (need_counts_d2h) {
                    d_wave_counts.download(host_wave_counts, wave_size, st);
                    if (telemetry) telemetry->d2h_bytes += static_cast<uint64_t>(wave_size) * sizeof(uint32_t);
                }
                if (total_dt_blocks > 0u) {
                    d_wave_dt_sums.download(host_wave_dt_sums, total_dt_blocks, st);
                    if (telemetry) telemetry->d2h_bytes += static_cast<uint64_t>(total_dt_blocks) * sizeof(double);
                }
                for (uint32_t j : dfs_dl_idx) {
                    auto& s = slots[j];
                    s.host_active.resize(s.active_n);
                    if (s.active_n > 0u) {
                        s.d_voxels.download(s.host_active.data(), s.active_n, st);
                        if (telemetry) telemetry->d2h_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                    }
                }
                for (uint32_t j : prop_idx) {
                    const uint32_t inline_cap = (slots[j].phase == WaveBoxPhase::PhaseAPropose)
                        ? kInlinePhaseA : kInlinePrefill;
                    const uint32_t inline_n = std::min<uint32_t>(slots[j].tick_bsz, inline_cap);
                    check_cuda(
                        cudaMemcpyAsync(
                            host_inline_props + static_cast<size_t>(j) * kInlinePrefill,
                            slots[j].d_proposals.ptr,
                            static_cast<size_t>(inline_n) * sizeof(ProposalCandidate),
                            cudaMemcpyDeviceToHost,
                            st
                        ),
                        "wave D2H inline proposals"
                    );
                    if (telemetry) telemetry->d2h_bytes += static_cast<uint64_t>(inline_n) * sizeof(ProposalCandidate);
                }

                const double tick_ms = w.elapsed_ms();
                if (telemetry) ++telemetry->gpu_syncs;

                // Attribute GPU kernel time across participating slots so sum_single_gpu_kernel_ms stays exact
                uint32_t part_cnt = 0u;
                for (uint32_t j = 0u; j < wave_size; ++j) if (slots[j].tick_participated) ++part_cnt;
                const double per_slot_ms = (part_cnt > 0u) ? (tick_ms / static_cast<double>(part_cnt)) : 0.0;
                for (uint32_t j = 0u; j < wave_size; ++j) if (slots[j].tick_participated) slots[j].kernel_ms_accum += per_slot_ms;

                // Handle rare proposal overflow (> inline_cap) in a single batched secondary sync
                struct OverflowCopy { uint32_t slot_j; uint32_t inline_n; uint32_t extra_n; size_t off; };
                std::vector<OverflowCopy> overflows;
                size_t total_overflow = 0u;
                for (uint32_t j : prop_idx) {
                    const uint32_t k = host_wave_counts[j];
                    if (k > slots[j].tick_bsz) throw std::runtime_error("invalid wave GPU proposal count");
                    const uint32_t inline_cap = (slots[j].phase == WaveBoxPhase::PhaseAPropose)
                        ? kInlinePhaseA : kInlinePrefill;
                    const uint32_t inline_n = std::min<uint32_t>(slots[j].tick_bsz, inline_cap);
                    if (k > inline_n) {
                        overflows.push_back({j, inline_n, k - inline_n, total_overflow});
                        total_overflow += (k - inline_n);
                    }
                }
                if (!overflows.empty()) {
                    ensure_overflow_buffer(total_overflow);
                    for (const auto& ov : overflows) {
                        check_cuda(
                            cudaMemcpyAsync(
                                host_overflow_props + ov.off,
                                slots[ov.slot_j].d_proposals.ptr + ov.inline_n,
                                static_cast<size_t>(ov.extra_n) * sizeof(ProposalCandidate),
                                cudaMemcpyDeviceToHost,
                                st
                            ),
                            "wave D2H overflow proposals"
                        );
                        if (telemetry) telemetry->d2h_bytes += static_cast<uint64_t>(ov.extra_n) * sizeof(ProposalCandidate);
                    }
                    w.sync();
                    if (telemetry) ++telemetry->gpu_syncs;
                }

                // 4. Advance all slots deterministically from the downloaded results
                for (uint32_t j : init_idx) {
                    auto& s = slots[j];
                    const uint32_t kept = host_wave_counts[j];
                    if (kept > s.tick_init_nc * s.init_nt) throw std::runtime_error("invalid wave init count");
                    s.active_n += kept;
                    s.init_next_col += s.tick_init_nc;
                    if (s.init_next_col >= s.init_nx * s.init_ny) {
                        if (s.active_n > 1u && s.active_n <= 64u) {
                            s.host_active.resize(s.active_n);
                            s.d_voxels.download(s.host_active.data(), s.active_n, st);
                            w.sync();
                            if (telemetry) {
                                ++telemetry->gpu_syncs;
                                telemetry->d2h_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                            }
                            std::sort(s.host_active.begin(), s.host_active.end(), [](const DyadicVoxel& a, const DyadicVoxel& b) {
                                if (a.iy != b.iy) return a.iy < b.iy;
                                if (a.ix != b.ix) return a.ix < b.ix;
                                return a.it < b.it;
                            });
                            s.d_voxels.upload(s.host_active.data(), s.active_n, st);
                            if (telemetry) telemetry->h2d_bytes += static_cast<uint64_t>(s.active_n) * sizeof(DyadicVoxel);
                        }
                        s.peak_vox = s.active_n;
                        s.phase = (s.active_n == 0u) ? WaveBoxPhase::Finishing : WaveBoxPhase::NeedMorton;
                    }
                }
                for (uint32_t j : inc_idx) {
                    auto& s = slots[j];
                    const uint32_t kept = host_wave_counts[j];
                    if (kept > s.active_n) throw std::runtime_error("invalid wave inc prune count");
                    std::swap(s.d_voxels, s.d_voxels_alt);
                    s.active_n = kept;
                    if (s.active_n == 0u) s.phase = WaveBoxPhase::Finishing;
                    else {
                        s.max_streak = phase_a_max_streak(s.active_n, s.level, s.in_narrow_rescue);
                        s.phase = WaveBoxPhase::PhaseAPropose;
                    }
                }
                for (uint32_t j : b4cf_idx) {
                    auto& s = slots[j];
                    const uint32_t kept = host_wave_counts[j];
                    if (kept > s.active_n) throw std::runtime_error("invalid wave 4c+farkas count");
                    std::swap(s.d_voxels, s.d_voxels_alt);
                    s.active_n = kept;
                    enter_after_tier_b_farkas(s);
                }
                for (uint32_t j : dfs_dl_idx) {
                    slots[j].phase = WaveBoxPhase::TierBDfsHost;
                }
                for (uint32_t j : bdfs_idx) {
                    auto& s = slots[j];
                    const uint32_t kept = host_wave_counts[j];
                    if (kept > s.active_n) throw std::runtime_error("invalid wave dfs count");
                    std::swap(s.d_voxels, s.d_voxels_alt);
                    s.active_n = kept;
                    if (s.active_n == 0u) s.phase = WaveBoxPhase::Finishing;
                    else if (s.active_n <= 64u) s.phase = WaveBoxPhase::TierBDfsDownload;
                    else prepare_subdiv_or_abort(s);
                }
                for (uint32_t j : sub_idx) {
                    auto& s = slots[j];
                    const uint32_t kept = host_wave_counts[j];
                    if (kept > s.active_n * 2u) throw std::runtime_error("invalid wave subdiv count");
                    std::swap(s.d_voxels, s.d_voxels_alt);
                    s.active_n = kept;
                    s.lx = s.nlx; s.ly = s.nly; s.lt = s.nlt;
                    ++s.level;
                    if (s.active_n > s.peak_vox) s.peak_vox = s.active_n;
                    s.phase = (s.active_n == 0u) ? WaveBoxPhase::Finishing : WaveBoxPhase::NeedMorton;
                }
                size_t ov_cursor = 0u;
                for (uint32_t j : prop_idx) {
                    auto& s = slots[j];
                    const uint32_t k = host_wave_counts[j];
                    const uint32_t inline_cap = (s.phase == WaveBoxPhase::PhaseAPropose)
                        ? kInlinePhaseA : kInlinePrefill;
                    const uint32_t inline_n = std::min<uint32_t>(s.tick_bsz, inline_cap);
                    s.batch_cands.clear();
                    s.batch_cands.reserve(k);
                    const auto* inl_ptr = host_inline_props + static_cast<size_t>(j) * kInlinePrefill;
                    s.batch_cands.insert(s.batch_cands.end(), inl_ptr, inl_ptr + std::min<uint32_t>(k, inline_n));
                    if (k > inline_n) {
                        const auto& ov = overflows[ov_cursor++];
                        s.batch_cands.insert(s.batch_cands.end(),
                                             host_overflow_props + ov.off,
                                             host_overflow_props + ov.off + ov.extra_n);
                    }
                    if (k > 1u) {
                        std::sort(s.batch_cands.begin(), s.batch_cands.end(), [](const auto& a, const auto& b) {
                            return a.proposal_idx < b.proposal_idx;
                        });
                    }
                    double dt_sum = 0.0;
                    const bool is_phase_a = (s.phase == WaveBoxPhase::PhaseAPropose);
                    if (is_phase_a && k == 0u) {
                        for (uint32_t b = 0u; b < s.tick_dt_block_count; ++b) {
                            dt_sum += host_wave_dt_sums[s.tick_dt_block_offset + b];
                        }
                    }
                    const double tau_limit = is_phase_a ? -1.0 : base_cfg.tau_prefill;
                    const uint32_t n_acc = resolve_proposal_survivors(s, tau_limit, is_phase_a, dt_sum);
                    advance_after_propose(s, n_acc, k);
                }
            } else
#endif
            {
                // The host follows the same state transitions (for deterministic
                // verification, telemetry accounting, and CPU --wave-batch parity testing).
                if (telemetry) ++telemetry->gpu_syncs;

                for (uint32_t j : init_idx) {
                    auto& s = slots[j];
                    std::vector<CertLeaf> dummy_leaves;
                    s.host_active.clear();
                    init_grid_host(sh, s.grid.view(s.placed), s.init_nx, s.init_ny, s.init_nt,
                                   s.lx, s.ly, s.lt, false, s.init_cutoff2, s.host_active, dummy_leaves, &pool);
                    s.active_n = static_cast<uint32_t>(s.host_active.size());
                    s.peak_vox = s.active_n;
                    s.init_next_col = s.init_nx * s.init_ny;
                    if (telemetry) ++telemetry->init_launches;
                    s.phase = (s.active_n == 0u) ? WaveBoxPhase::Finishing : WaveBoxPhase::NeedMorton;
                }
                if (!inc_idx.empty()) {
                    uint32_t blk = 0u;
                    for (uint32_t j : inc_idx) {
                        auto& s = slots[j];
                        blk += (s.active_n - 1u) / 128u + 1u;
                        const auto gv = s.grid.view(s.placed);
                        size_t kept = 0;
                        for (const auto& v : s.host_active) {
                            if (!tier_a_single_owner_kill_fp64(sh, gv, v, s.lx, s.ly, s.lt, s.new_min_pid)) {
                                s.host_active[kept++] = v;
                            }
                        }
                        s.host_active.resize(kept);
                        s.active_n = static_cast<uint32_t>(kept);
                        if (s.active_n == 0u) s.phase = WaveBoxPhase::Finishing;
                        else {
                            s.max_streak = phase_a_max_streak(s.active_n, s.level, s.in_narrow_rescue);
                            s.phase = WaveBoxPhase::PhaseAPropose;
                        }
                    }
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += blk; }
                }
                if (!b4cf_idx.empty()) {
                    uint32_t blk = 0u;
                    for (uint32_t j : b4cf_idx) {
                        auto& s = slots[j];
                        blk += (s.active_n - 1u) / 128u + 1u;
                        const auto gv = s.grid.view(s.placed);
                        std::vector<uint8_t> kf(s.host_active.size(), 0u);
                        pool.parallel_chunks(s.host_active.size(), 32, [&](size_t /*cid*/, size_t b, size_t e) {
                            for (size_t i = b; i < e; ++i) {
                                if (tier_b_four_corner_kill_fp64(sh, gv, s.host_active[i], s.lx, s.ly, s.lt) ||
                                    tier_b_farkas_kill_fp64(sh, gv, s.host_active[i], s.lx, s.ly, s.lt)) {
                                    kf[i] = 1u;
                                }
                            }
                        });
                        size_t kept = 0;
                        for (size_t i = 0; i < s.host_active.size(); ++i) {
                            if (!kf[i]) s.host_active[kept++] = s.host_active[i];
                        }
                        s.host_active.resize(kept);
                        s.active_n = static_cast<uint32_t>(kept);
                        enter_after_tier_b_farkas(s);
                    }
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += blk; }
                }
                if (!bdfs_idx.empty()) {
                    uint32_t blk = 0u;
                    for (uint32_t j : bdfs_idx) {
                        auto& s = slots[j];
                        blk += (s.active_n - 1u) / 128u + 1u;
                        const auto gv = s.grid.view(s.placed);
                        std::vector<uint8_t> kf(s.host_active.size(), 0u);
                        pool.parallel_chunks(s.host_active.size(), 8, [&](size_t /*cid*/, size_t b, size_t e) {
                            for (size_t i = b; i < e; ++i) {
                                if (private_dfs_prove_voxel_fp64(sh, gv, s.host_active[i], s.lx, s.ly, s.lt,
                                                                 s.dfs_budget, s.dfs_max_depth, true)) {
                                    kf[i] = 1u;
                                }
                            }
                        });
                        size_t kept = 0;
                        for (size_t i = 0; i < s.host_active.size(); ++i) {
                            if (!kf[i]) s.host_active[kept++] = s.host_active[i];
                        }
                        s.host_active.resize(kept);
                        s.active_n = static_cast<uint32_t>(kept);
                        if (s.active_n == 0u) s.phase = WaveBoxPhase::Finishing;
                        else if (s.active_n <= 64u) s.phase = WaveBoxPhase::TierBDfsHost;
                        else prepare_subdiv_or_abort(s);
                    }
                    if (telemetry) { ++telemetry->prune_launches; telemetry->prune_blocks_total += blk; }
                }
                if (!sub_idx.empty()) {
                    uint32_t blk = 0u;
                    for (uint32_t j : sub_idx) {
                        auto& s = slots[j];
                        const uint32_t n_ch = s.active_n * 2u;
                        blk += (n_ch - 1u) / 128u + 1u;
                        const auto gv = s.grid.view(s.placed);
                        std::vector<DyadicVoxel> next_act;
                        next_act.reserve(n_ch);
                        for (const auto& pv : s.host_active) {
                            DyadicVoxel c0 = pv, c1 = pv;
                            if (s.split_axis == 0) { c0.ix = (pv.ix << 1); c1.ix = c0.ix | 1u; }
                            else if (s.split_axis == 1) { c0.iy = (pv.iy << 1); c1.iy = c0.iy | 1u; }
                            else { c0.it = (pv.it << 1); c1.it = c0.it | 1u; }
                            if (!tier_a_single_owner_kill_fp64(sh, gv, c0, s.nlx, s.nly, s.nlt, 0)) next_act.push_back(c0);
                            if (!tier_a_single_owner_kill_fp64(sh, gv, c1, s.nlx, s.nly, s.nlt, 0)) next_act.push_back(c1);
                        }
                        s.host_active.swap(next_act);
                        s.active_n = static_cast<uint32_t>(s.host_active.size());
                        s.lx = s.nlx; s.ly = s.nly; s.lt = s.nlt;
                        ++s.level;
                        if (s.active_n > s.peak_vox) s.peak_vox = s.active_n;
                        s.phase = (s.active_n == 0u) ? WaveBoxPhase::Finishing : WaveBoxPhase::NeedMorton;
                    }
                    if (telemetry) { ++telemetry->subdiv_launches; telemetry->subdiv_blocks_total += blk; }
                }
                if (!prop_idx.empty()) {
                    uint32_t blk = 0u;
                    for (uint32_t j : prop_idx) {
                        auto& s = slots[j];
                        const bool is_phase_a = (s.phase == WaveBoxPhase::PhaseAPropose);
                        uint32_t bsz = 0u;
                        const DyadicVoxel* act_ptr = nullptr;
                        uint32_t n_act = 0u;
                        uint8_t lx = 0u, ly = 0u, lt = 0u;
                        if (!is_phase_a) {
                            const double rem_tau = base_cfg.tau_prefill - s.tau_phys;
                            const double est_props = rem_tau * prefill_rate_env;
                            bsz = std::max<uint32_t>(
                                256u,
                                std::min<uint32_t>(s.prefill_window,
                                                   static_cast<uint32_t>(std::min<double>(1e8, est_props + 64.0))));
                            s.tick_rate_env = prefill_rate_env;
                        } else {
                            const double vox_dx = L * std::ldexp(1.0, -static_cast<int>(s.lx));
                            const double vox_dy = L * std::ldexp(1.0, -static_cast<int>(s.ly));
                            const double vox_dt = sh.is_centered_disk
                                ? 1.0
                                : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(s.lt)));
                            s.tick_rate_env = (static_cast<double>(s.active_n) * vox_dx * vox_dy * vox_dt) / domain_theta_measure;
                            bsz = std::max<uint32_t>(
                                512u,
                                std::min<uint32_t>(base_cfg.phase_a_batch_size,
                                                   static_cast<uint32_t>(s.max_streak - s.streak + 511ULL)));
                            act_ptr = s.host_active.data();
                            n_act = s.active_n;
                            lx = s.lx; ly = s.ly; lt = s.lt;
                        }
                        s.tick_bsz = bsz;
                        blk += (bsz - 1u) / 128u + 1u;
                        s.batch_cands.clear();
                        const auto gv = s.grid.view(s.placed);
                        for (uint32_t k = 0; k < bsz; ++k) {
                            ProposalCandidate c{};
                            eval_batched_proposal_one<false>(sh, gv, act_ptr, n_act, lx, ly, lt,
                                s.seed, s.global_prop_idx + k, c, base_cfg.rng_kind);
                            if (c.status == PROP_SURVIVOR || c.status == PROP_AMBIGUOUS) {
                                s.batch_cands.push_back(c);
                            }
                        }
                        const size_t k_cnt = s.batch_cands.size();
                        const double tau_limit = is_phase_a ? -1.0 : base_cfg.tau_prefill;
                        const uint32_t n_acc = resolve_proposal_survivors(s, tau_limit, false, 0.0);
                        advance_after_propose(s, n_acc, k_cnt);
                    }
                    if (telemetry) { ++telemetry->propose_launches; telemetry->propose_blocks_total += blk; }
                }
            }
        }
    }
};

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
