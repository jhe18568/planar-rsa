#pragma once

#include "contact.hpp"

#include <algorithm>
#include <cmath>

namespace keyhole_rsa {

// ============================================================================
// Exact Analytical O(1) Conservative Keyhole Pruners
// ============================================================================

// 1. Continuous C-Arc Coaxial-Lens Keyhole Pruner (100% Conservative for ALL q >= 0, rho > 2):
//    Given fixed arc B (at offset `shift` from voxel center A) and moving arc A in ball
//    ||O_A - O_Ac|| <= h_xy, |theta_A - theta_Ac| <= ht:
//    If BOTH endpoints E_{B0}, E_{B1} of B project strictly onto moving Arc A for EVERY pose in V,
//    AND one endpoint stays strictly outside B(O_A, R-2r) while the other stays inside B(O_A, R+2r),
//    then any strictly non-overlapping pose MUST lie in the open keyhole disk B(O*, lens_rad)!
//    - At q <= 1.0: lens_rad == 0 => ZERO strictly disjoint poses exist in V => ELIMINATE!
//    - At q > 1.0: if ||O_Ac - O*|| - h_xy >= lens_rad + guard => ELIMINATE!
//    Tested in BOTH directions (B's endpoints vs Arc A, AND A's endpoints vs Arc B) and BOTH pockets.
inline bool check_lens_one_dir(
    const KeyholeShape& sh,
    Vec2 o_c,        // center of moving circle relative to fixed host frame
    Vec2 m_c,        // mouth unit vector of moving circle at center pose (in fixed host frame)
    double h_pos,    // max displacement of o around o_c
    double h_ang,    // max angular change of m around m_c
    double guard
) noexcept {
    // Fixed host has endpoints E_+ = (xm, +e1y) and E_- = (xm, -e1y).
    const Vec2 ep{sh.xm, sh.e1y};
    const Vec2 em{sh.xm, -sh.e1y};
    const Vec2 wp = ep - o_c;
    const Vec2 wm = em - o_c;
    const double dp2 = norm2(wp);
    const double dm2 = norm2(wm);
    if (!(dp2 > h_pos * h_pos && dm2 > h_pos * h_pos)) return false;
    const double dp = std::sqrt(dp2);
    const double dm = std::sqrt(dm2);

    // Certify u_+ and u_- lie on the moving arc for ALL poses in V
    const double ang_p = h_pos / std::sqrt(dp2 - h_pos * h_pos) + h_ang + guard / sh.R_phys;
    const double ang_m = h_pos / std::sqrt(dm2 - h_pos * h_pos) + h_ang + guard / sh.R_phys;
    const double dot_p = (wp.x * m_c.x + wp.y * m_c.y) / dp;
    const double dot_m = (wm.x * m_c.x + wm.y * m_c.y) / dm;
    if (!(dot_p + ang_p <= sh.cos_alpha && dot_m + ang_m <= sh.cos_alpha)) return false;

    // Case A (lower pocket): E_+ outside B(o, R-2r) AND E_- inside B(o, R+2r)
    if (dp - h_pos > sh.lens_r_minus + guard && dm + h_pos < sh.lens_r_plus - guard) {
        if (sh.lens_subcritical) return true;
        const double dist_star = std::hypot(o_c.x - sh.lens_ox, o_c.y + sh.lens_oy);
        if (dist_star - h_pos >= sh.lens_rad + guard) return true;
    }
    // Case B (upper pocket): E_- outside B(o, R-2r) AND E_+ inside B(o, R+2r)
    if (dm - h_pos > sh.lens_r_minus + guard && dp + h_pos < sh.lens_r_plus - guard) {
        if (sh.lens_subcritical) return true;
        const double dist_star = std::hypot(o_c.x - sh.lens_ox, o_c.y - sh.lens_oy);
        if (dist_star - h_pos >= sh.lens_rad + guard) return true;
    }
    return false;
}

inline bool arc_lens_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const RotatedPose& fixed_b,
    Vec2 shift,     // fixed_b_center - probe_center
    double h_xy,
    double ht,
    double guard
) noexcept {
    if (sh.closed) return false;
    // Direction 1: fixed_b is host; probe center relative to fixed_b is -shift.
    // Transform into fixed_b's local frame by R_{-theta_b}:
    const Vec2 o_in_b = rot_inv({-shift.x, -shift.y}, fixed_b.ct, fixed_b.st);
    const Vec2 m_in_b = rot_inv({probe.ct, probe.st}, fixed_b.ct, fixed_b.st);
    if (check_lens_one_dir(sh, o_in_b, m_in_b, h_xy + guard, ht, guard)) return true;

    // Direction 2: probe is host; fixed_b center in probe's local frame is R_{-theta_a}(shift).
    // As probe varies in V, R_{-theta_a}(shift - dO) varies around R_{-theta_c}(shift) by at most
    // h_xy + ||shift|| * chord_upper(ht) + guard!
    const double d_shift = norm(shift);
    const double h_rel = h_xy + d_shift * chord_upper(ht) + guard;
    const Vec2 b_in_a = rot_inv(shift, probe.ct, probe.st);
    const Vec2 mb_in_a = rot_inv({fixed_b.ct, fixed_b.st}, probe.ct, probe.st);
    if (check_lens_one_dir(sh, b_in_a, mb_in_a, h_rel, ht, guard)) return true;

    return false;
}

// 2. Square C-Frame Exact Trapezoid Slice Lemma Pruner (STRICTLY for w <= 1.0 ONLY!):
//    When w <= 1, if any component rectangle R_b of one body
//    has an open disk B(q, 0.5*s) strictly inside R_b intersecting {2.5*s} x (-3*s, 3*s)
//    in the partner's frame for EVERY pose in V, then ZERO strictly disjoint poses exist in V.
inline bool check_square_throat_one_dir(
    const KeyholeShape& sh,
    const RotatedPose& moving_in_host, // relative rotation of moving body in host frame
    Vec2 moving_origin_in_host,
    double delta_pt
) noexcept {
    if (delta_pt >= sh.throat_half_t) return false;
    const double x_lim = sh.throat_half_t - delta_pt;
    const double y_lim = sh.throat_half_h - delta_pt;
    if (!(x_lim > 0.0 && y_lim > 0.0)) return false;

    for (int i = 0; i < 5; ++i) {
        const Vec2 q0 = moving_origin_in_host + rot(sh.rects[i].trim0, moving_in_host.ct, moving_in_host.st);
        const Vec2 q1 = moving_origin_in_host + rot(sh.rects[i].trim1, moving_in_host.ct, moving_in_host.st);
        const double dx = q1.x - q0.x;
        double t = 0.5;
        if (dx != 0.0) {
            t = std::clamp((sh.throat_x - q0.x) / dx, 0.0, 1.0);
        }
        const Vec2 q{q0.x + t * dx, q0.y + t * (q1.y - q0.y)};
        if (std::abs(q.x - sh.throat_x) < x_lim && std::abs(q.y) < y_lim) {
            return true;
        }
    }
    return false;
}

inline bool square_throat_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const RotatedPose& fixed_b,
    Vec2 shift, // fixed_b_center - probe_center
    double h_xy,
    double ht,
    double delta_core,
    double guard
) noexcept {
    if (sh.w > 1.0) return false;
    // Direction 1: probe moves in fixed_b's local frame (origin = R_{-th_b}(-shift), rel rot = th_a - th_b)
    RotatedPose rel1;
    rel1.ct = probe.ct * fixed_b.ct + probe.st * fixed_b.st;
    rel1.st = probe.st * fixed_b.ct - probe.ct * fixed_b.st;
    const Vec2 orig1 = rot_inv({-shift.x, -shift.y}, fixed_b.ct, fixed_b.st);
    if (check_square_throat_one_dir(sh, rel1, orig1, delta_core + guard)) return true;

    // Direction 2: fixed_b in probe's moving frame; every point of fixed_b at distance <= d_shift + r_core_max
    // shifts by at most h_xy + (d_shift + r_core_max) * chord_upper(ht) + guard
    RotatedPose rel2;
    rel2.ct = rel1.ct;
    rel2.st = -rel1.st;
    const Vec2 orig2 = rot_inv(shift, probe.ct, probe.st);
    const double delta2 = h_xy + (norm(shift) + sh.r_core_max) * chord_upper(ht) + guard;
    if (check_square_throat_one_dir(sh, rel2, orig2, delta2)) return true;

    return false;
}

// Unified single-particle voxel elimination check (single-body + exact analytical keyhole pruner)
inline bool particle_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& probe,
    const PlacedParticle& fixed_p,
    Vec2 shift,
    double h_xy,
    double ht,
    double delta_safe,
    double guard,
    bool* out_used_analytical = nullptr
) noexcept {
    const double reach = sh.r_pair_safe + h_xy + guard;
    if (norm2(shift) > reach * reach) return false;

    if (sh.kind == ShapeKind::ContinuousCArc) {
        const double d = exact_arc_arc_dist(sh, probe, fixed_p.pose, shift);
        if (d < sh.two_r - delta_safe) {
            if (out_used_analytical) *out_used_analytical = false;
            return true;
        }
        if (arc_lens_eliminates_voxel(sh, probe, fixed_p.pose, shift, h_xy, ht, guard)) {
            if (out_used_analytical) *out_used_analytical = true;
            return true;
        }
        return false;
    } else {
        if (square_max_pd(sh, probe, fixed_p.pose, shift) > delta_safe) {
            if (out_used_analytical) *out_used_analytical = false;
            return true;
        }
        if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, probe, fixed_p.pose, shift, h_xy, ht, delta_safe, guard)) {
            if (out_used_analytical) *out_used_analytical = true;
            return true;
        }
        return false;
    }
}

} // namespace keyhole_rsa
