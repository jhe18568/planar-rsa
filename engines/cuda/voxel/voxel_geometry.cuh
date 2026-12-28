#pragma once

// ============================================================================
// GPU-STRICT-2D: Unified 2D Shape Geometry, double-double + Iv Trig,
//                Zero-Register-Spill Gauss-Map Merge, & Tri-State Exact PD
//
// Dual-target header for:
//   - CUDA GPU: nvcc -arch=native -O3 --fmad=false -std=c++20
//   - Host CPU: g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20
//
// Hard invariants:
//   - Zero x87 long double in any device/shared path
//   - Zero std::vector / dynamic allocation in any __device__ / VX_HD function
//   - Zero per-thread double[MAX_ARCS] arrays in Gauss-map support merge
//   - Compact Shape2D (< 32 KB) fits directly in __constant__ memory
// ============================================================================

#include "detail/geometry_math.cuh"
#include "detail/shape.cuh"
#include "detail/dyadic.cuh"

#include "detail/arc_contact.cuh"
#include "detail/capsule_contact.cuh"
#include "detail/polygon_contact.cuh"
#include "detail/shape_contact.cuh"

#if !defined(__CUDA_ARCH__)
// Only the host constructs and normalizes shapes.
#include "detail/host_primitives.cuh"
#include "detail/arc_builder.cuh"
#include "detail/union_moments.cuh"
#include "detail/union_builder.cuh"
#include "detail/builtin_shapes.cuh"
#include "detail/shape_json.cuh"
#endif
