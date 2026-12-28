#pragma once

// ============================================================================
// Standalone C++20 Particle Geometry Input & Validation Layer for Planar RSA
//
// Design principles:
//   - Pure C++20 standard library only (zero Python, Boost, OpenMP, GMP, CUDA).
//   - One-time geometry construction, validation, and diagnostic reporting.
//   - Completely decoupled from Monte Carlo sampling, collision, voxel pruning,
//     and termination: deleting this header leaves every solver core callable
//     directly from native C++ / CUDA.
//   - Never silently takes a convex hull of a nonconvex contour, never silently
//     downgrades resolution to fit backend limits, and never fabricates formal
//     error guarantees for arbitrary black-box C++ callables/lambdas.
// ============================================================================

#include "rsa_input/types.hpp"
#include "rsa_input/polygon.hpp"
#include "rsa_input/arcs.hpp"
#include "rsa_input/json_format.hpp"

#include "rsa_input/builders.hpp"
#include "rsa_input/sampled_curves.hpp"
#include "rsa_input/polar_fourier.hpp"
#include "rsa_input/support_fourier.hpp"
#include "rsa_input/json.hpp"
