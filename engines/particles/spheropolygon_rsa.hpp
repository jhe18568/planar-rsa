#pragma once

// Exact Smooth Spheropolygon, Unequal-Radius k-Disk Convex Hull, Curved-Flank
// Convex Arc-Spline, & Smooth Ellipse 2D RSA Engine with Exact 3D Voxel Elimination.
//
// Core Mathematical Foundations:
//   1. Exact zero-discretization Gauss-map support-function representation for ANY
//      compact convex body whose boundary consists of circular arcs (radii R_i >= 0)
//      and connecting line segments:
//        - Uniform-radius spheropolygons: K = P (+) B_r (k >= 1 vertices)
//        - Unequal-radius k-disk convex hulls: K = conv(U_i B_{r_i}(v_i)) (k >= 1)
//        - Curved-flank / bowed-edge C^1 arc-splines (arbitrary finite flank radii R_i)
//        - Exact convex polygons (R_i = 0)
//        - Exact smooth ellipses via Perram-Wertheim contact function + homothetic inner bound
//   2. Exact O(M) merged-Gauss-map translational penetration depth:
//        PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u))
//      with ZERO trig calls inside the pair loop:
//        - Exact overlap iff PD(A, B) > 0 (disjoint iff PD(A, B) <= 0).
//        - Floating-point single-owner 3D voxel elimination:
//          For voxel [x_c +- hx] x [y_c +- hy] x [theta_c +- ht], every point of
//          the probe shifts by at most delta = hypot(hx, hy) + 2*R_max*sin(ht/2).
//          By Hahn-Banach, PD(A_c, B) > delta + eps_safe implies EVERY pose in the
//          entire 3D voxel strictly overlaps placed particle B!
//   3. Exact distribution-preserving Zhang-Torquato / Ciesla 3D voxel-elimination RSA
//      finisher with anisotropic equal-volume voxel splitting, lazy killer pruning,
//      and explicit transparent reporting of surviving_voxels and residual_voxel_fraction.
//
// Scientific & Engineering Invariants:
//   - Hard cap <= 8 OpenMP worker threads everywhere.
//   - Bitwise 1T == 8T determinism via per-task SplitMix64 streams.
//   - Strict endpoint labeling:
//       * prefill-only MC -> "rejection_stall"
//       * voxel-eliminated with 0 surviving voxels -> "voxel_eliminated_fp64"
//         (NEVER conflated with FLINT exact rational "SATURATED"/"STRICT_SATURATED"!)
//       * voxel-eliminated with >0 surviving voxels -> "voxel_incomplete"
//   - Strict separation of gross_proposals_per_sec vs accepted_moves_per_sec.

#include "detail/limits.hpp"
#include "detail/json.hpp"
#include "detail/sampling.hpp"

#include "detail/arc_body.hpp"
#include "detail/shape_builders.hpp"
#include "detail/shape_input.hpp"
#include "detail/contact.hpp"

// The same simulation loop accepts native or custom geometry predicates.
#include "detail/predicates.hpp"
#include "detail/cell_list.hpp"
#include "detail/voxel.hpp"
#include "detail/simulation.hpp"
#include "detail/commands.hpp"
