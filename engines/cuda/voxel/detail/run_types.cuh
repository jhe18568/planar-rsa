#pragma once

// Configuration and results for both execution paths.

#if !defined(__CUDA_ARCH__)

#include "sampling.cuh"
#include "dyadic.cuh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

class HostThreadPool;

#if defined(__CUDACC__)
struct DeviceWorkspace;
#endif

struct VoxelRunConfig {
#if defined(__CUDACC__)
    DeviceWorkspace* workspace = nullptr;
#endif
    HostThreadPool* host_pool = nullptr;
    double L = 20.0;
    uint64_t seed = 0;
    double tau_prefill = 1024.0;
    bool voxel_finish = true;
    bool strict_cert = false;      // Per-sample finite-box certificate on the half-angle representation
    std::string cert_out_path;     // Optional path to write binary *.rsa_cert
    double init_voxel_dx = 0.35;
    int init_lt = 4;               // 2^4 = 16 angle bins per chart
    int max_voxel_levels = 44;
    size_t max_active_voxels = 4000000;
    uint32_t phase_a_batch_size = 4096; // Adaptive feedback boundary: rebuilding the active set changes the next sampled voxel.
    bool compute_structure_factor = false;
    double sk_k_max = 18.0;
    int sk_n_bins = 60;
    bool dump_poses = false;
    bool use_gpu = true;           // Automatically falls back to host CPU when compiled without CUDA
    int gpu_id = 0;
    uint32_t prefill_batch_size = 0;    // Zero inherits phase_a_batch_size for existing programmatic callers.
    RngKind rng_kind = RngKind::SplitMix64;
    bool narrow_pocket_rescue = true;   // Measure-preserving tiny-active (<=64) focused sampling & local rescue
    int host_threads = 1;               // Intra-shard deterministic host CPU parallelism (1..affinity_cpus)
};

struct StructureFactorBin {
    double k_mean = 0.0;
    double S_k = 0.0;
    uint64_t n_modes = 0;
};

struct VoxelRunResult {
    std::string shape_name;
    double L = 0.0;
    uint64_t seed = 0;
    std::string endpoint_status; // STRICT_SATURATED | voxel_eliminated_fp64 | voxel_incomplete | rejection_stall
    bool zero_tolerance_verified = false;
    bool strict_cert_mode = false;
    RngKind rng_kind = RngKind::SplitMix64;

    int prefill_accepted = 0;
    int voxel_inserted = 0;
    int final_accepted = 0;
    double final_coverage = 0.0;

    // Rule 4 telemetry: strictly separated gross proposals vs accepted moves, kernel vs wall
    uint64_t gross_proposals = 0;
    uint64_t prefill_proposals = 0;
    uint64_t voxel_proposals = 0;
    uint64_t accepted_moves = 0;
    double kernel_ms = 0.0;
    double wall_ms = 0.0;
    double gross_proposals_per_sec = 0.0;
    double accepted_moves_per_sec = 0.0;

    // Voxel & certificate statistics
    uint64_t surviving_voxels = 0;
    uint64_t peak_voxels = 0;
    int final_level = 0;
    uint64_t n_cert_leaves = 0;
    uint64_t n_single_owner_leaves = 0;
    uint64_t n_farkas_leaves = 0;
    uint64_t n_corner_leaves = 0;
    uint64_t n_exact_fallback_leaves = 0;
    uint64_t n_ambiguous_proposals_resolved = 0;
    uint64_t deep_live_witness_voxels = 0;
    uint64_t deep_tight_undecided_voxels = 0;
    uint64_t narrow_rescue_rounds = 0;
    int overlap_pairs = -1;
    size_t cert_bytes = 0;
    std::string cert_sha256;

    // Physics observables
    double tau_90 = 0.0;
    double tau_95 = 0.0;
    double tau_99 = 0.0;
    double tau_last = 0.0;
    std::vector<std::pair<double, double>> tau_milestones; // (tau, theta(tau)) up to 1e12
    std::vector<StructureFactorBin> structure_factor;
    std::vector<CertPose> poses;
};

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
