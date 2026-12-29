#pragma once

#if defined(__CUDACC__)

#include "proposals.cuh"
#include "initial_grid.cuh"
#include "joint_cover.cuh"

#include <cstdint>

namespace rsa_voxel {

// ============================================================================
// 256-Thread Exact Block Exclusive Scan (Zero-Dependency Compaction & Radix)
// ============================================================================

__device__ inline uint32_t block_exclusive_scan_256(
    uint32_t val, uint32_t* s_buf, uint32_t& block_total
) noexcept {
    const uint32_t t = threadIdx.x;
    s_buf[t] = val;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint32_t add = (t >= off) ? s_buf[t - off] : 0u;
        __syncthreads();
        s_buf[t] += add;
        __syncthreads();
    }
    block_total = s_buf[255];
    const uint32_t excl = (t == 0u) ? 0u : s_buf[t - 1u];
    __syncthreads();
    return excl;
}

__global__ __launch_bounds__(256, 4) void kernel_scan_256_blocks(
    const uint32_t* in, uint32_t* out, uint32_t* block_sums, uint32_t n
) {
    __shared__ uint32_t s_buf[256];
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t val = (i < n) ? in[i] : 0u;
    uint32_t total = 0u;
    const uint32_t excl = block_exclusive_scan_256(val, s_buf, total);
    if (i < n) out[i] = excl;
    if (threadIdx.x == 0u && block_sums != nullptr) block_sums[blockIdx.x] = total;
}

__global__ void kernel_scan_small_serial(
    const uint32_t* in, uint32_t* out, uint32_t* total_out, uint32_t n
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        out[i] = sum;
        sum += in[i];
    }
    if (total_out != nullptr) *total_out = sum;
}

__global__ __launch_bounds__(256, 4) void kernel_scan_256_add_offsets(
    uint32_t* out, const uint32_t* block_offsets, uint32_t n
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) out[i] += block_offsets[blockIdx.x];
}

// Order-preserving stream compaction for GPU-resident active voxel arrays.
__global__ __launch_bounds__(256, 4) void kernel_compact_count_blocks(
    const uint8_t* killed, uint32_t n, uint32_t* block_counts
) {
    __shared__ uint32_t s_buf[256];
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t alive = (i < n && killed[i] == 0u) ? 1u : 0u;
    uint32_t total = 0u;
    (void)block_exclusive_scan_256(alive, s_buf, total);
    if (threadIdx.x == 0u) block_counts[blockIdx.x] = total;
}

__global__ __launch_bounds__(256, 4) void kernel_compact_scatter_voxels(
    const DyadicVoxel* src, const uint8_t* killed, const uint32_t* block_offsets,
    uint32_t n, DyadicVoxel* dst
) {
    __shared__ uint32_t s_buf[256];
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    const uint32_t alive = (i < n && killed[i] == 0u) ? 1u : 0u;
    uint32_t total = 0u;
    const uint32_t local_off = block_exclusive_scan_256(alive, s_buf, total);
    if (alive != 0u) {
        dst[block_offsets[blockIdx.x] + local_off] = src[i];
    }
}

// Stable 4-bit (16-bin) LSD radix sort on 63-bit Morton Z-order keys (lx,ly,lt <= 21).
__global__ __launch_bounds__(256, 4) void kernel_radix4_morton_hist(
    const DyadicVoxel* src, uint32_t n, int shift, uint32_t num_blocks, uint32_t* hist
) {
    __shared__ uint32_t s_hist[16];
    const uint32_t t = threadIdx.x;
    if (t < 16u) s_hist[t] = 0u;
    __syncthreads();
    const uint32_t i = blockIdx.x * 256u + t;
    if (i < n) {
        const DyadicVoxel v = src[i];
        const uint32_t d = static_cast<uint32_t>((morton3d(v.ix, v.iy, v.it) >> shift) & 15u);
        atomicAdd(&s_hist[d], 1u);
    }
    __syncthreads();
    if (t < 16u) hist[t * num_blocks + blockIdx.x] = s_hist[t];
}

__global__ __launch_bounds__(256, 4) void kernel_radix4_morton_scatter(
    const DyadicVoxel* src, uint32_t n, int shift, uint32_t num_blocks,
    const uint32_t* offsets, DyadicVoxel* dst
) {
    __shared__ uint8_t s_digit[256];
    __shared__ uint16_t s_grp[128];
    const uint32_t t = threadIdx.x;
    const uint32_t i = blockIdx.x * 256u + t;
    const bool valid = (i < n);
    const DyadicVoxel v = valid ? src[i] : DyadicVoxel{0u, 0u, 0u};
    const uint8_t digit = valid
        ? static_cast<uint8_t>((morton3d(v.ix, v.iy, v.it) >> shift) & 15u)
        : static_cast<uint8_t>(16u);
    s_digit[t] = digit;
    __syncthreads();

    // 8 groups of 32 threads x 16 digits = 128 parallel counts (1 barrier).
    if (t < 128u) {
        const uint32_t g = t >> 4;
        const uint8_t d = static_cast<uint8_t>(t & 15u);
        const uint32_t base = g * 32u;
        uint16_t cnt = 0u;
        for (uint32_t k = 0u; k < 32u; ++k) {
            if (s_digit[base + k] == d) ++cnt;
        }
        s_grp[t] = cnt;
    }
    __syncthreads();

    // 16 parallel exclusive scans across the 8 groups (1 barrier).
    if (t < 16u) {
        uint16_t sum = 0u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint16_t c = s_grp[g * 16u + t];
            s_grp[g * 16u + t] = sum;
            sum = static_cast<uint16_t>(sum + c);
        }
    }
    __syncthreads();

    if (valid) {
        const uint32_t g = t >> 5;
        const uint32_t base = g * 32u;
        uint32_t intra = 0u;
        for (uint32_t k = base; k < t; ++k) {
            if (s_digit[k] == digit) ++intra;
        }
        const uint32_t lrank = static_cast<uint32_t>(s_grp[g * 16u + digit]) + intra;
        dst[offsets[static_cast<uint32_t>(digit) * num_blocks + blockIdx.x] + lrank] = v;
    }
}

// One block compacts up to 4096 entries in input order.
__global__ __launch_bounds__(256, 4) void kernel_compact_single_block(
    const DyadicVoxel* src, const uint8_t* killed, uint32_t n,
    DyadicVoxel* dst, uint32_t* total_out
) {
    __shared__ uint32_t s_buf[256];
    uint32_t running = 0u;
    for (uint32_t base = 0u; base < n; base += 256u) {
        const uint32_t i = base + threadIdx.x;
        const uint32_t alive = (i < n && killed[i] == 0u) ? 1u : 0u;
        uint32_t btot = 0u;
        const uint32_t off = block_exclusive_scan_256(alive, s_buf, btot);
        if (alive != 0u) dst[running + off] = src[i];
        running += btot;
    }
    if (threadIdx.x == 0u && total_out != nullptr) *total_out = running;
}

// Sort up to 1024 Morton keys in shared memory, four bits per pass.
__global__ __launch_bounds__(256, 2) void kernel_radix4_morton_single_block(
    const DyadicVoxel* src, DyadicVoxel* dst, uint32_t n, uint32_t n_passes
) {
    __shared__ DyadicVoxel s_buf[2][1024];
    __shared__ uint8_t s_dig[1024];
    __shared__ uint16_t s_grp[512]; // 32 groups x 16 digits
    __shared__ uint32_t s_hist[16];
    __shared__ uint32_t s_off[16];
    const uint32_t t = threadIdx.x;
    for (uint32_t k = t; k < n; k += 256u) s_buf[0][k] = src[k];
    __syncthreads();

    uint32_t in_idx = 0u;
    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint32_t out_idx = in_idx ^ 1u;
        const int shift = static_cast<int>(pass * 4u);
        for (uint32_t k = t; k < 1024u; k += 256u) {
            if (k < n) {
                const DyadicVoxel v = s_buf[in_idx][k];
                s_dig[k] = static_cast<uint8_t>((morton3d(v.ix, v.iy, v.it) >> shift) & 15u);
            } else {
                s_dig[k] = 16u;
            }
        }
        __syncthreads();

        // 32 groups of 32 elements x 16 digits = 512 counts (2 per thread)
        for (uint32_t idx = t; idx < 512u; idx += 256u) {
            const uint32_t g = idx >> 4;
            const uint8_t d = static_cast<uint8_t>(idx & 15u);
            const uint32_t base = g << 5;
            uint16_t cnt = 0u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (s_dig[base + j] == d) ++cnt;
            }
            s_grp[idx] = cnt;
        }
        __syncthreads();

        if (t < 16u) {
            uint16_t sum = 0u;
            for (uint32_t g = 0u; g < 32u; ++g) {
                const uint16_t c = s_grp[g * 16u + t];
                s_grp[g * 16u + t] = sum;
                sum = static_cast<uint16_t>(sum + c);
            }
            s_hist[t] = sum;
        }
        __syncthreads();

        if (t == 0u) {
            uint32_t acc = 0u;
            for (uint32_t d = 0u; d < 16u; ++d) {
                s_off[d] = acc;
                acc += s_hist[d];
            }
        }
        __syncthreads();

        for (uint32_t k = t; k < n; k += 256u) {
            const uint8_t d = s_dig[k];
            const uint32_t g = k >> 5;
            const uint32_t base = g << 5;
            uint32_t intra = 0u;
            for (uint32_t j = base; j < k; ++j) {
                if (s_dig[j] == d) ++intra;
            }
            s_buf[out_idx][s_off[d] + static_cast<uint32_t>(s_grp[g * 16u + d]) + intra] = s_buf[in_idx][k];
        }
        __syncthreads();
        in_idx = out_idx;
    }

    for (uint32_t k = t; k < n; k += 256u) dst[k] = s_buf[in_idx][k];
}

// ============================================================================
// Single-Box Kernels (Exact Speculative Proposals, Init, Tier A/B, Subdiv)
// Shape-specific templates omit unused geometry branches.
// ============================================================================

template<bool Strict, ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Strict ? 1 : (Kind == ShapeDispatch::PrimUnion ? 2 : 4)) void kernel_phase_a_propose(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base_idx, uint32_t batch_size,
    uint32_t* count, ProposalCandidate* survivors, RngKind rng = RngKind::SplitMix64,
    double* block_dt_sums = nullptr
) {
    __shared__ double s_dt[128];
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < batch_size) {
        ProposalCandidate c{};
        eval_batched_proposal_one<Strict, Kind>(*shape, grid, active, n_active, lx, ly, lt, seed, base_idx + tid, c, rng);
        if (c.status == PROP_SURVIVOR || c.status == PROP_AMBIGUOUS) survivors[atomicAdd(count, 1u)] = c;
    }
    if (block_dt_sums != nullptr) {
        double dt = 0.0;
        if (tid < batch_size) {
            const double raw = 1.0 - u64_to_unit_double(cbrng_u64(seed, base_idx + tid, 7ULL, rng));
            const double u_exp = (raw > 1e-16) ? raw : 1e-16;
            dt = -vx_log(u_exp);
        }
        s_dt[threadIdx.x] = dt;
        __syncthreads();
        for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
            if (threadIdx.x < stride) s_dt[threadIdx.x] += s_dt[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0u) block_dt_sums[blockIdx.x] = s_dt[0];
    }
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_tier_a_prune_fp64(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) killed[i] = tier_a_single_owner_kill_fp64<Kind>(*shape, g, active[i], lx, ly, lt, min_pid);
}

// Fast shared-memory incremental Tier A prune when 1 <= (g.n_placed - min_pid) <= 64:
// loads newly accepted poses once per block and skips 9-25 CSR grid lookups.
template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_tier_a_prune_inc_fp64(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed
) {
    __shared__ DevicePose s_new[64];
    const int32_t n_new = g.n_placed - min_pid;
    if (static_cast<int32_t>(threadIdx.x) < n_new) {
        s_new[threadIdx.x] = g.placed[min_pid + static_cast<int32_t>(threadIdx.x)];
    }
    __syncthreads();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        killed[i] = tier_a_single_owner_kill_pose_slice_fp64<Kind>(
            *shape, g, active[i], lx, ly, lt, s_new, n_new);
    }
}

// Fused device-side 2x dyadic subdivision + Tier A FP64 pruning (zero host expand/H2D).
template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_subdiv_tier_a_fp64(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* parents, uint32_t n_parents,
    uint8_t nlx, uint8_t nly, uint8_t nlt, int axis,
    DyadicVoxel* children, uint8_t* killed
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_parents * 2u) return;
    DyadicVoxel c = parents[i >> 1];
    const uint32_t bit = i & 1u;
    if (axis == 0) c.ix = (c.ix << 1) | bit;
    else if (axis == 1) c.iy = (c.iy << 1) | bit;
    else c.it = (c.it << 1) | bit;
    children[i] = c;
    killed[i] = tier_a_single_owner_kill_fp64<Kind>(*shape, g, c, nlx, nly, nlt, 0);
}

__global__ void kernel_tier_a_prune_strict(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed, CertLeaf* leaves
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CertLeaf lf{};
    killed[i] = tier_a_single_owner_kill_iv(*shape, g, active[i], lx, ly, lt, true, min_pid, lf);
    if (killed[i]) leaves[i] = lf;
}

template<bool Strict, ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Strict ? 1 : (Kind == ShapeDispatch::PrimUnion ? 2 : 4)) void kernel_init_grid_prune(
    const Shape2D* shape, CsrGridView grid, uint32_t nx, uint32_t first, uint32_t columns,
    uint8_t lx, uint8_t ly, uint8_t lt, uint32_t nt, double cutoff2,
    uint32_t* counts, DyadicVoxel* active, CertLeaf* leaves
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= columns) return;
    const uint32_t i = first + tid;
    auto keep = [&](DyadicVoxel v) { active[atomicAdd(counts, 1u)] = v; };
    auto kill = [&](const CertLeaf& lf) {
        if constexpr (Strict) leaves[atomicAdd(counts + 1, 1u)] = lf;
    };
    init_column<Strict, Kind>(*shape, grid, i % nx, i / nx, lx, ly, lt, nt, cutoff2, keep, kill);
}

__global__ void kernel_tier_b_farkas_corner(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, bool half_angle_mode, uint8_t* killed_flags, CertLeaf* out_leaves,
    bool skip_four_corner = false
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_active) return;
    CertLeaf lf{};
    bool dead = skip_four_corner ? false : tier_b_four_corner_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    if (!dead) dead = tier_b_farkas_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    killed_flags[tid] = dead;
    if (dead && out_leaves != nullptr) out_leaves[tid] = lf;
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::Disk ? 4 : 2) void kernel_tier_b_farkas_fp64(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint8_t* killed_flags
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_active) {
        killed_flags[tid] = tier_b_farkas_kill_fp64<Kind>(*shape, grid, active[tid], lx, ly, lt);
    }
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_tier_b_four_corner_fp64(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint8_t* killed_flags
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_active) {
        killed_flags[tid] = tier_b_four_corner_kill_fp64<Kind>(*shape, grid, active[tid], lx, ly, lt);
    }
}

// Check the four corners and the FP64 Farkas condition before compacting.
template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::Disk ? 4 : 2) void kernel_tier_b_4c_farkas_fp64(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint8_t* killed_flags
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_active) {
        const DyadicVoxel v = active[tid];
        uint8_t dead = tier_b_four_corner_kill_fp64<Kind>(*shape, grid, v, lx, ly, lt);
        if (!dead) dead = tier_b_farkas_kill_fp64<Kind>(*shape, grid, v, lx, ly, lt);
        killed_flags[tid] = dead;
    }
}

// Use one warp per block for small active sets.
template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(32, 4) void kernel_tier_b_dfs_fp64(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, int budget, int max_depth, uint8_t* killed_flags
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_active) {
        killed_flags[tid] = private_dfs_prove_voxel_fp64<Kind>(*shape, grid, active[tid], lx, ly, lt, budget, max_depth, true);
    }
}

// ============================================================================
// Cross-Box Wave-Batched Kernels (Zero Inter-Box Warp Divergence)
// Each block handles one independent box.
// ============================================================================

struct WaveProposeSlot {
    CsrGridView grid;
    const DyadicVoxel* active;
    uint32_t n_active;
    uint32_t batch_size;
    uint64_t seed;
    uint64_t base_idx;
    uint32_t* count_ptr;
    ProposalCandidate* survivors_ptr;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t compute_dt_sum; // 1 for Phase A (tau_limit < 0), 0 for prefill
};

struct WavePruneSlot {
    CsrGridView grid;
    const DyadicVoxel* active;
    uint32_t n_active;
    int32_t min_pid;
    uint8_t* killed_ptr;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t pad;
};

struct WaveSubdivSlot {
    CsrGridView grid;
    const DyadicVoxel* parents;
    uint32_t n_parents;
    int32_t axis;
    DyadicVoxel* children_ptr;
    uint8_t* killed_ptr;
    uint8_t nlx;
    uint8_t nly;
    uint8_t nlt;
    uint8_t pad;
};

struct WaveDfsSlot {
    CsrGridView grid;
    const DyadicVoxel* active;
    uint32_t n_active;
    int32_t budget;
    int32_t max_depth;
    uint8_t* killed_ptr;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t pad;
};

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_wave_propose_fp64(
    const Shape2D* shape, const WaveProposeSlot* slots,
    const uint16_t* block_to_slot, const uint32_t* block_local_idx,
    uint32_t total_blocks, double* block_dt_sums, RngKind rng
) {
    __shared__ double s_dt[128];
    const uint32_t gbid = blockIdx.x;
    if (gbid >= total_blocks) return;
    const WaveProposeSlot sl = slots[block_to_slot[gbid]];
    const uint32_t tid = block_local_idx[gbid] * 128u + threadIdx.x;
    if (tid < sl.batch_size) {
        ProposalCandidate c{};
        eval_batched_proposal_one<false, Kind>(
            *shape, sl.grid, sl.active, sl.n_active,
            sl.lx, sl.ly, sl.lt, sl.seed, sl.base_idx + tid, c, rng);
        if (c.status == PROP_SURVIVOR || c.status == PROP_AMBIGUOUS) {
            sl.survivors_ptr[atomicAdd(sl.count_ptr, 1u)] = c;
        }
    }
    if (block_dt_sums != nullptr) {
        double dt = 0.0;
        if (sl.compute_dt_sum != 0u && tid < sl.batch_size) {
            const double raw = 1.0 - u64_to_unit_double(cbrng_u64(sl.seed, sl.base_idx + tid, 7ULL, rng));
            const double u_exp = (raw > 1e-16) ? raw : 1e-16;
            dt = -vx_log(u_exp);
        }
        s_dt[threadIdx.x] = dt;
        __syncthreads();
        for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
            if (threadIdx.x < stride) s_dt[threadIdx.x] += s_dt[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0u) block_dt_sums[gbid] = s_dt[0];
    }
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_wave_tier_a_inc_fp64(
    const Shape2D* shape, const WavePruneSlot* slots,
    const uint16_t* block_to_slot, const uint32_t* block_local_idx,
    uint32_t total_blocks
) {
    __shared__ DevicePose s_new[64];
    const uint32_t gbid = blockIdx.x;
    if (gbid >= total_blocks) return;
    const WavePruneSlot sl = slots[block_to_slot[gbid]];
    const int32_t n_new = sl.grid.n_placed - sl.min_pid;
    const bool use_shared = (sl.min_pid > 0 && n_new > 0 && n_new <= 64);
    if (use_shared && static_cast<int32_t>(threadIdx.x) < n_new) {
        s_new[threadIdx.x] = sl.grid.placed[sl.min_pid + static_cast<int32_t>(threadIdx.x)];
    }
    __syncthreads();
    const uint32_t i = block_local_idx[gbid] * 128u + threadIdx.x;
    if (i < sl.n_active) {
        if (use_shared) {
            sl.killed_ptr[i] = tier_a_single_owner_kill_pose_slice_fp64<Kind>(
                *shape, sl.grid, sl.active[i], sl.lx, sl.ly, sl.lt, s_new, n_new);
        } else {
            sl.killed_ptr[i] = tier_a_single_owner_kill_fp64<Kind>(
                *shape, sl.grid, sl.active[i], sl.lx, sl.ly, sl.lt, sl.min_pid);
        }
    }
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::PrimUnion ? 2 : 4) void kernel_wave_subdiv_tier_a_fp64(
    const Shape2D* shape, const WaveSubdivSlot* slots,
    const uint16_t* block_to_slot, const uint32_t* block_local_idx,
    uint32_t total_blocks
) {
    const uint32_t gbid = blockIdx.x;
    if (gbid >= total_blocks) return;
    const WaveSubdivSlot sl = slots[block_to_slot[gbid]];
    const uint32_t i = block_local_idx[gbid] * 128u + threadIdx.x;
    if (i >= sl.n_parents * 2u) return;
    DyadicVoxel c = sl.parents[i >> 1];
    const uint32_t bit = i & 1u;
    if (sl.axis == 0) c.ix = (c.ix << 1) | bit;
    else if (sl.axis == 1) c.iy = (c.iy << 1) | bit;
    else c.it = (c.it << 1) | bit;
    sl.children_ptr[i] = c;
    sl.killed_ptr[i] = tier_a_single_owner_kill_fp64<Kind>(*shape, sl.grid, c, sl.nlx, sl.nly, sl.nlt, 0);
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(128, Kind == ShapeDispatch::Disk ? 4 : 2) void kernel_wave_tier_b_4c_farkas_fp64(
    const Shape2D* shape, const WavePruneSlot* slots,
    const uint16_t* block_to_slot, const uint32_t* block_local_idx,
    uint32_t total_blocks
) {
    const uint32_t gbid = blockIdx.x;
    if (gbid >= total_blocks) return;
    const WavePruneSlot sl = slots[block_to_slot[gbid]];
    const uint32_t i = block_local_idx[gbid] * 128u + threadIdx.x;
    if (i < sl.n_active) {
        const DyadicVoxel v = sl.active[i];
        uint8_t dead = tier_b_four_corner_kill_fp64<Kind>(*shape, sl.grid, v, sl.lx, sl.ly, sl.lt);
        if (!dead) dead = tier_b_farkas_kill_fp64<Kind>(*shape, sl.grid, v, sl.lx, sl.ly, sl.lt);
        sl.killed_ptr[i] = dead;
    }
}

template<ShapeDispatch Kind = ShapeDispatch::Any>
__global__ __launch_bounds__(32, 4) void kernel_wave_tier_b_dfs_fp64(
    const Shape2D* shape, const WaveDfsSlot* slots,
    const uint16_t* block_to_slot, const uint32_t* block_local_idx,
    uint32_t total_blocks
) {
    const uint32_t gbid = blockIdx.x;
    if (gbid >= total_blocks) return;
    const WaveDfsSlot sl = slots[block_to_slot[gbid]];
    const uint32_t i = block_local_idx[gbid] * 32u + threadIdx.x;
    if (i < sl.n_active) {
        sl.killed_ptr[i] = private_dfs_prove_voxel_fp64<Kind>(
            *shape, sl.grid, sl.active[i], sl.lx, sl.ly, sl.lt, sl.budget, sl.max_depth, true);
    }
}

// Host launch sites are excluded from the device-only compilation pass.
template __global__ void kernel_phase_a_propose<true, ShapeDispatch::Any>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind, double*);
template __global__ void kernel_phase_a_propose<false, ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind, double*);
template __global__ void kernel_phase_a_propose<false, ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind, double*);
template __global__ void kernel_phase_a_propose<false, ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind, double*);
template __global__ void kernel_init_grid_prune<true, ShapeDispatch::Any>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_init_grid_prune<false, ShapeDispatch::Disk>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_init_grid_prune<false, ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_init_grid_prune<false, ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_tier_a_prune_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_tier_a_prune_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_tier_a_prune_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_tier_a_prune_inc_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_tier_a_prune_inc_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_tier_a_prune_inc_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int32_t, uint8_t*);
template __global__ void kernel_subdiv_tier_a_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, DyadicVoxel*, uint8_t*);
template __global__ void kernel_subdiv_tier_a_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, DyadicVoxel*, uint8_t*);
template __global__ void kernel_subdiv_tier_a_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, DyadicVoxel*, uint8_t*);
template __global__ void kernel_tier_b_four_corner_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_four_corner_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_four_corner_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_farkas_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_farkas_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_farkas_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_4c_farkas_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_4c_farkas_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_4c_farkas_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, uint8_t*);
template __global__ void kernel_tier_b_dfs_fp64<ShapeDispatch::Disk>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, int, uint8_t*);
template __global__ void kernel_tier_b_dfs_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, int, uint8_t*);
template __global__ void kernel_tier_b_dfs_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, CsrGridView, const DyadicVoxel*, uint32_t, uint8_t, uint8_t, uint8_t, int, int, uint8_t*);
template __global__ void kernel_wave_propose_fp64<ShapeDispatch::Disk>(const Shape2D*, const WaveProposeSlot*, const uint16_t*, const uint32_t*, uint32_t, double*, RngKind);
template __global__ void kernel_wave_propose_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, const WaveProposeSlot*, const uint16_t*, const uint32_t*, uint32_t, double*, RngKind);
template __global__ void kernel_wave_propose_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, const WaveProposeSlot*, const uint16_t*, const uint32_t*, uint32_t, double*, RngKind);
template __global__ void kernel_wave_tier_a_inc_fp64<ShapeDispatch::Disk>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_a_inc_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_a_inc_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::Disk>(const Shape2D*, const WaveSubdivSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, const WaveSubdivSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_subdiv_tier_a_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, const WaveSubdivSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::Disk>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_4c_farkas_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, const WavePruneSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_dfs_fp64<ShapeDispatch::Disk>(const Shape2D*, const WaveDfsSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_dfs_fp64<ShapeDispatch::ArcSpline>(const Shape2D*, const WaveDfsSlot*, const uint16_t*, const uint32_t*, uint32_t);
template __global__ void kernel_wave_tier_b_dfs_fp64<ShapeDispatch::PrimUnion>(const Shape2D*, const WaveDfsSlot*, const uint16_t*, const uint32_t*, uint32_t);

} // namespace rsa_voxel

#endif // defined(__CUDACC__)
