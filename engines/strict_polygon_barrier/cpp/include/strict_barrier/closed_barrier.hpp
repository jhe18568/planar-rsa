#pragma once

#include "strict_barrier/open_barrier.hpp"

#include <cstdint>
#include <string>

namespace strict_barrier {

// Completeness-layer dual-terminal classifier and prover (Theorem 4):
// Returns strict-rsa-terminal/v1 JSON with terminal_status in:
//   - "STRICT_SATURATED"          (F_empty=true,  mu_F_zero=true,  embeds strict_certificate)
//   - "RSA_TERMINAL"              (F_empty=false, mu_F_zero=true,  tangent_witness + closed_charts)
//   - "POSITIVE_MEASURE_FEASIBLE" (F_empty=false, mu_F_zero=false, tangent_witness + interior_witness)
JsonValue certify_terminal(
    const JsonValue& scene,
    int depth = 42,
    int64_t grid_override = 0,
    Rule rule = Rule::Vertex,
    int workers = 0,
    int closed_depth_override = -1);

// Independent parallel OpenMP C++20 verifier for strict-rsa-terminal/v1.
std::string verify_terminal(
    const JsonValue& scene,
    const JsonValue& term_cert,
    int workers = 0);

// Helper shared with finishing.cpp to verify if a single pose (x, y, branch, t) is strictly free
// (not even tangent to closed Minkowski obstacle union).
bool point_strictly_free_against_scene(
    const SceneData& sd,
    const BranchWorld& world_branch,
    const mpq_class& x,
    const mpq_class& y,
    const mpq_class& t,
    mpfr_t tmp);

}  // namespace strict_barrier
