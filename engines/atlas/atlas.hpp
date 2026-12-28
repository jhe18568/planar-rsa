#pragma once

// C++20/OpenMP 3D voxel-elimination 2D RSA engine
// for Arbitrary Finite Unions of Convex Primitives (Disks, Capsules, Convex Spheropolygons).
//
// Represents any compact 2D shape S = U_{a=0}^{m-1} K_a (convex, smoothly nonconvex,
// concave-waisted, interlocking, holed / genus >= 1, or disconnected multi-component):
//   - Disk:          B_r(c)
//   - Capsule:       [p0, p1] (+) B_r
//   - Spheropolygon: conv(v_0, ..., v_{k-1}) (+) B_r  (r >= 0)
//
// Core Mathematical Foundations:
//   1. Analytic area and centroid: integrate exposed circular arcs and straight
//      segments with Green's theorem and verify normalization in floating point.
//   2. Strict collision predicates for compiled binary64 rotation templates:
//      S(p, theta) strictly overlaps S(q, phi) iff exists (a, b) with PD(K_a, K_b) > 0.
//   3. Conservative 3D voxel elimination with outward displacement bounds:
//      For voxel V = [x_c +- hx] x [y_c +- hy] x [theta_c +- ht], every point of the
//      convex core C_a of component K_a = C_a (+) B_{r_a} shifts from its center-pose
//      position by at most:
//          delta_core_a(V) = hypot(hx, hy) + 2 * R_core_a * sin(ht / 2),
//      where R_core_a = max_{u in C_a} ||u|| (strictly tighter than R_max_a = R_core_a + r_a!).
//      By Hahn-Banach / triangle inequality, if ANY placed particle B and component pair
//      (a, b) satisfy PD(K_a(x_c, y_c, theta_c), K_b(B)) > upper_bound(delta_core_a(V)), then
//      EVERY pose in V strictly overlaps B, so V is eliminated conservatively!
//   4. Distribution-Preserving Greedy-Optimal Single-Axis Equal-Volume Subdivision:
//      Splits whichever of {x, y, theta} gives maximum reduction in delta_sweep (2x fan-out)
//      Persistent sheets also use affine multi-owner certificates and private
//      depth-first proofs. Only certified whole global voxels leave the sampler.
//      An empty active set is reported as "voxel_eliminated_fp64".
//
// Hard Invariants:
//   - Independent per-task SplitMix64 streams and deterministic reductions.
//   - Strict endpoint labeling:
//       * "voxel_eliminated_fp64" iff voxel_finish && surviving_voxels == 0
//         (NEVER relabeled as FLINT exact rational "SATURATED" / "STRICT_SATURATED"!)
//       * "voxel_incomplete"      iff voxel_finish && surviving_voxels > 0
//       * "rejection_stall"       iff !voxel_finish
//   - Strict separation of gross_proposals_per_sec vs accepted_moves_per_sec.
//   - Exhaustive post-run exact pairwise overlap audit (overlap_pairs == 0).

#include "detail/limits.hpp"
#include "detail/json.hpp"
#include "detail/sampling.hpp"

// Compile each union once. Reuse rotated templates for contact tests.
#include "detail/primitives.hpp"
#include "detail/union_moments.hpp"
#include "detail/union_shape.hpp"
#include "detail/shape_input.hpp"
#include "detail/rotated_template.hpp"
#include "detail/primitive_contact.hpp"
#include "detail/shape_contact.hpp"

// The cell list finds neighbors. Coverage proofs remove blocked voxels.
#include "detail/cell_list.hpp"
#include "detail/task.hpp"
#include "detail/voxel_cover.hpp"
#include "detail/voxel_grid.hpp"

// All strategies check that each arrival time is finite and advances the clock.
#include "detail/event_time.hpp"
#include "atlas_global_clock.hpp"
#include "detail/simulation.hpp"
#include "detail/commands.hpp"

// Two-species runs have separate contact and coverage tests.
#include "detail/mixture_contact.hpp"
#include "detail/mixture_cover.hpp"
#include "detail/mixture.hpp"
#include "detail/mixture_commands.hpp"
