#pragma once

#if defined(__CUDACC__)

#include "proposals.cuh"
#include "initial_grid.cuh"
#include "joint_cover.cuh"

#include <cstdint>

namespace rsa_voxel {

// Atomic compaction order is private to the kernel. The host restores counter
// order before resolving conflicts, including the finite prefill clock cutoff.
template<bool Strict>
__global__ __launch_bounds__(128, Strict ? 1 : 4) void kernel_phase_a_propose(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base_idx, uint32_t batch_size,
    uint32_t* count, ProposalCandidate* survivors, RngKind rng = RngKind::SplitMix64
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    ProposalCandidate c{};
    eval_batched_proposal_one<Strict>(*shape, grid, active, n_active, lx, ly, lt, seed, base_idx + tid, c, rng);
    if (c.status == PROP_SURVIVOR || c.status == PROP_AMBIGUOUS) survivors[atomicAdd(count, 1u)] = c;
}

__global__ __launch_bounds__(128, 4) void kernel_tier_a_prune_fp64(
    const Shape2D* shape, CsrGridView g, const DyadicVoxel* active, uint32_t n,
    uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid, uint8_t* killed
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) killed[i] = tier_a_single_owner_kill_fp64(*shape, g, active[i], lx, ly, lt, min_pid);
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

template<bool Strict>
__global__ __launch_bounds__(128, Strict ? 1 : 4) void kernel_init_grid_prune(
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
    init_column<Strict>(*shape, grid, i % nx, i / nx, lx, ly, lt, nt, cutoff2, keep, kill);
}

__global__ void kernel_tier_b_farkas_corner(
    const Shape2D* shape, CsrGridView grid, const DyadicVoxel* active, uint32_t n_active,
    uint8_t lx, uint8_t ly, uint8_t lt, bool half_angle_mode, uint8_t* killed_flags, CertLeaf* out_leaves
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_active) return;
    CertLeaf lf{};
    bool dead = tier_b_four_corner_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    if (!dead) dead = tier_b_farkas_kill_iv(*shape, grid, active[tid], lx, ly, lt, half_angle_mode, lf);
    killed_flags[tid] = dead;
    if (dead && out_leaves != nullptr) out_leaves[tid] = lf;
}

// Host launch sites are excluded from the device-only compilation pass.
template __global__ void kernel_phase_a_propose<true>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind);
template __global__ void kernel_phase_a_propose<false>(const Shape2D*, CsrGridView, const DyadicVoxel*,
    uint32_t, uint8_t, uint8_t, uint8_t, uint64_t, uint64_t, uint32_t, uint32_t*, ProposalCandidate*, RngKind);
template __global__ void kernel_init_grid_prune<true>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);
template __global__ void kernel_init_grid_prune<false>(const Shape2D*, CsrGridView, uint32_t, uint32_t,
    uint32_t, uint8_t, uint8_t, uint8_t, uint32_t, double, uint32_t*, DyadicVoxel*, CertLeaf*);

} // namespace rsa_voxel

#endif // defined(__CUDACC__)
