#pragma once

// ============================================================================
// GPU-STRICT-2D: Compact 12-Byte Dyadic Voxel + 3D Morton Z-Order +
//                Counter-Indexed Batched Speculative Phase A +
//                Three-Tier Pruning Funnel (Single-Owner Iv, Multi-Body Iv
//                Affine Farkas, 4-Corner Convexity, Private DFS, Tier-C GMP)
//                + Physics Observables (theta(tau) up to 10^12, S(k))
//
// Dual-target C++20 + CUDA:
//   - CUDA: nvcc -arch=native -O3 --fmad=false -std=c++20
//   - Host: g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20
//
// Zero x87 long double in any device/shared kernel!
// Zero std::vector or heap allocation inside __device__ / VX_HD code!
// ============================================================================

#include "voxel_geometry.cuh"
#include "../include/philox.cuh"

#if !defined(__CUDA_ARCH__)
#include "exact_fallback_gmp.hpp"
#include "voxel_host_threads.hpp"
#endif

// Both execution paths use the same proposal stream and voxel predicates.
#include "detail/sampling.cuh"
#include "detail/grid_view.cuh"
#include "detail/affine_cover.cuh"
#include "detail/cover_owners.cuh"
#include "detail/single_owner.cuh"
#include "detail/joint_cover.cuh"
#include "detail/proposals.cuh"
#include "detail/initial_grid.cuh"
#include "detail/cuda_kernels.cuh"

#if !defined(__CUDA_ARCH__)
// The host orders survivors, resolves ambiguous cases and advances the clock.
#include "detail/host_grid.cuh"
#include "detail/run_types.cuh"
#include "detail/host_cells.cuh"
#include "detail/device_workspace.cuh"
#include "detail/refinement.cuh"
#include "detail/diagnostics.cuh"
#include "detail/simulation.cuh"
#include "detail/wave_batch.cuh"
#endif
