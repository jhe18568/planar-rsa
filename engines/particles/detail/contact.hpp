#pragma once

#include "arc_body.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sphero_rsa {

// ============================================================================
// Exact Pairwise Collision & Exact Penetration Depth (Zero Trig in Hot Loop!)
// ============================================================================

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
};

// Exact Perram-Wertheim contact function F_PW(dx, dy, c1, s1, c2, s2; a^2, b^2).
// Returns F_PW < 1 iff ellipses overlap; returns F_PW < s^2 iff homothetically scaled
// ellipses (s*a, s*b) overlap!
inline double ellipse_pw_contact(
    double dx, double dy,
    double c1, double s1,
    double c2, double s2,
    double a2, double b2
) noexcept {
    // Transform into frame of ellipse 1: r = R_{-theta1} (dx, dy)
    double rx = c1 * dx + s1 * dy;
    double ry = -s1 * dx + c1 * dy;
    double cr = c1 * c2 + s1 * s2;
    double sr = c1 * s2 - s1 * c2;

    // A = diag(a2, b2); B = R(theta_rel) diag(a2, b2) R(-theta_rel)
    double diff = a2 - b2;
    double bxx = b2 + diff * cr * cr;
    double byy = b2 + diff * sr * sr;
    double bxy = diff * cr * sr;

    // Maximize g(lam) = lam*(1-lam) * r^T [ (1-lam)*A + lam*B ]^{-1} r over lam in (0, 1)
    auto eval_g = [&](double lam, double& dg, double& d2g) -> double {
        double om = 1.0 - lam;
        double mxx = om * a2 + lam * bxx;
        double myy = om * b2 + lam * byy;
        double mxy = lam * bxy;
        double det = mxx * myy - mxy * mxy;
        double inv_det = 1.0 / det;
        double qx = (myy * rx - mxy * ry) * inv_det;
        double qy = (-mxy * rx + mxx * ry) * inv_det;
        double quad = rx * qx + ry * qy;
        double g = lam * om * quad;

        // Exact first and second derivatives for rapid Newton convergence
        double dmxx = bxx - a2;
        double dmyy = byy - b2;
        double dmxy = bxy;
        // M' q
        double pqx = dmxx * qx + dmxy * qy;
        double pqy = dmxy * qx + dmyy * qy;
        double dquad = -(qx * pqx + qy * pqy);
        dg = (1.0 - 2.0 * lam) * quad + lam * om * dquad;

        // M^{-1} (M' q)
        double rqx = (myy * pqx - mxy * pqy) * inv_det;
        double rqy = (-mxy * pqx + mxx * pqy) * inv_det;
        double d2quad = 2.0 * (pqx * rqx + pqy * rqy);
        d2g = -2.0 * quad + 2.0 * (1.0 - 2.0 * lam) * dquad + lam * om * d2quad;
        return g;
    };

    // Concave function on (0, 1): safeguarded Newton-bisection
    double lo = 1e-12, hi = 1.0 - 1e-12;
    double lam = 0.5;
    double g = 0.0, dg = 0.0, d2g = 0.0;
    for (int it = 0; it < 12; ++it) {
        g = eval_g(lam, dg, d2g);
        if (dg > 0.0) lo = lam;
        else hi = lam;
        if (std::abs(dg) < 1e-13 || (hi - lo) < 1e-13) break;
        double nxt = (d2g < -1e-20) ? (lam - dg / d2g) : 0.5 * (lo + hi);
        if (nxt <= lo || nxt >= hi) nxt = 0.5 * (lo + hi);
        lam = nxt;
    }
    return g;
}

// Exact closed-form boolean decision for identical-ellipse Perram-Wertheim contact:
//   returns true iff F_PW(dx, dy, t1, t2) < thresh (with thresh > 0).
// Algebraic identity: det((1-lam)*A + lam*B) = P0 + lam*(1-lam)*K > 0, where
//   P0 = a^2*b^2, K = (a^2 - b^2)^2 * sin^2(t2 - t1),
//   Q0 = b^2*rx1^2 + a^2*ry1^2, Q1 = b^2*rx2^2 + a^2*ry2^2.
// Thus g(lam) >= T <=> h(lam) = lam*(1-lam)*((1-lam)*A0 + lam*A1) - T*P0 >= 0
// with A0 = Q0 - T*K, A1 = Q1 - T*K. The unique local maximum of cubic h on (0,1)
// solves quadratic h'(lam) = 0 in closed form (Citardauq root, 0 cancellation).
// Falls back to safeguarded Newton inside |hmax| <= 1e-8 * scale.
inline bool ellipse_pw_lt(
    double dx, double dy,
    double c1, double s1,
    double c2, double s2,
    double a2, double b2,
    double thresh
) noexcept {
    const double rx1 = c1 * dx + s1 * dy;
    const double ry1 = -s1 * dx + c1 * dy;
    const double rx2 = c2 * dx + s2 * dy;
    const double ry2 = -s2 * dx + c2 * dy;

    const double sr = c1 * s2 - s1 * c2;
    const double dsr = (a2 - b2) * sr;
    const double P0 = a2 * b2;
    const double K = dsr * dsr;
    const double Q0 = b2 * rx1 * rx1 + a2 * ry1 * ry1;
    const double Q1 = b2 * rx2 * rx2 + a2 * ry2 * ry2;

    const double A0 = Q0 - thresh * K;
    const double A1 = Q1 - thresh * K;
    const double TP0 = thresh * P0;
    const double qmax = (Q0 > Q1) ? Q0 : Q1;
    const double guard = 1e-8 * (qmax + thresh * (P0 + K));

    // 0-sqrt, 0-div fast reject at lam = 0.5
    if (0.125 * (A0 + A1) - TP0 > guard) return false;
    // 0-sqrt, 0-div fast accept (includes A0 <= 0 && A1 <= 0)
    const double amax = (A0 > A1) ? A0 : A1;
    if (0.25 * amax - TP0 < -guard) return true;

    // Exact cubic local maximum on (0, 1)
    const double D = A1 - A0;
    const double B = A1 - 2.0 * A0;
    const double disc4 = A0 * A0 - A0 * A1 + A1 * A1;
    const double S = std::sqrt(disc4);
    const double lam = (B >= 0.0) ? ((B + S) / (3.0 * D)) : (A0 / (S - B));
    const double om = 1.0 - lam;
    const double hmax = (lam * om) * (om * A0 + lam * A1) - TP0;
    if (hmax > guard) return false;
    if (hmax < -guard) return true;

    return ellipse_pw_contact(dx, dy, c1, s1, c2, s2, a2, b2) < thresh;
}

// Cross-product binary search for active arc containing direction (vx, vy) != (0,0).
// ZERO atan2, ZERO sqrt, ZERO div.
inline int find_arc_by_dir(const ShapeDef& sh, double vx, double vy) noexcept {
    const int M = sh.M;
    const bool v_upper = (vy > 0.0) || (vy == 0.0 && vx >= 0.0);
    int lo = 0, hi = M;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        const double ux = sh.ux[mid], uy = sh.uy[mid];
        const bool u_upper = (uy > 0.0) || (uy == 0.0 && ux >= 0.0);
        const bool v_ge_u = (v_upper != u_upper) ? !v_upper : ((ux * vy - uy * vx) >= 0.0);
        if (v_ge_u) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Exact merged-Gauss-map minimum of f(u) = h_{A}(u) + h_{B}(-u) over u in S^1.
// Returns PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u)):
//   - PD > 0  <=> strict interior overlap
//   - PD <= 0 <=> disjoint (|PD| = exact Euclidean distance between bodies)
// If early_exit_thresh is finite, stops and returns <= early_exit_thresh as soon as
// ANY separating/non-eliminating direction u with f(u) <= early_exit_thresh is found!
inline double arc_body_min_support_sum(
    const ShapeDef& sh,
    double dx, double dy, // x2 - x1
    double t1, double c1, double s1,
    double t2, double c2, double s2,
    double early_exit_thresh
) noexcept {
    // Work in frame of particle 1 (at origin, angle 0):
    // Particle 2 center in frame 1: d = R_{-t1} (dx, dy)
    const double d_x = c1 * dx + s1 * dy;
    const double d_y = -s1 * dx + c1 * dy;

    // Anisotropy-gated 1-shot zero-trig/zero-sqrt/zero-div center-to-center separating axis
    // (disabled when early_exit_thresh < 0, e.g., Stage 3 exact max_pair_pd computation,
    // and gated to elongated bodies r_max > 1.25*r_in in the outer annulus).
    if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9 && sh.r_max > 1.25 * sh.r_in) {
        const double d2 = dx * dx + dy * dy;
        const double r_mid = std::max(0.0, (sh.r_in + sh.r_max) - early_exit_thresh);
        if (d2 > r_mid * r_mid && d2 > 1e-24) {
            const double d2x = c2 * dx + s2 * dy;
            const double d2y = -s2 * dx + c2 * dy;
            const int ia0 = find_arc_by_dir(sh, d_x, d_y);
            const int ib0 = find_arc_by_dir(sh, -d2x, -d2y);
            const double num = (d_x * sh.cx[ia0] + d_y * sh.cy[ia0])
                             - (d2x * sh.cx[ib0] + d2y * sh.cy[ib0]) - d2;
            const double rhs = (sh.rad[ia0] + sh.rad[ib0]) - early_exit_thresh + 1e-11 * (1.0 + sh.r_max);
            if (num <= 0.0 && (rhs <= 0.0 || (num * num >= (rhs * rhs) * d2))) {
                return early_exit_thresh;
            }
        }
    }

    // Relative rotation R_{t2 - t1}
    const double cr = c1 * c2 + s1 * s2;
    const double sr = c1 * s2 - s1 * c2;

    // Negated relative normal shift psi = (t2 - t1 + pi) mod 2*pi (no x87 fprem / libm fmod)
    double psi = t2 - t1 + PI;
    if (psi < 0.0) {
        psi += TWO_PI;
        if (psi < 0.0) psi -= TWO_PI * std::floor(psi * (1.0 / TWO_PI));
    } else if (psi >= TWO_PI) {
        psi -= TWO_PI;
        if (psi >= TWO_PI) psi -= TWO_PI * std::floor(psi * (1.0 / TWO_PI));
    }
    if (psi >= TWO_PI) psi = 0.0;

    const int M = sh.M;
    // Smallest wrapped b_ang[j] >= 0 corresponds to the first sh.ang[j] + psi >= TWO_PI.
    // Avoids allocating 5.2KB stack arrays and avoids rotating all M arcs upfront.
    int j0 = 0;
    if (psi > 0.0) {
        int lo = 0, hi = M;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sh.ang[mid] + psi < TWO_PI) lo = mid + 1;
            else hi = mid;
        }
        j0 = (lo < M) ? lo : 0;
    }
    double ba_j0 = sh.ang[j0] + psi;
    if (ba_j0 >= TWO_PI) ba_j0 -= TWO_PI;
    if (ba_j0 >= TWO_PI) ba_j0 = 0.0;

    int ib = (ba_j0 <= 1e-14) ? j0 : ((j0 == 0) ? (M - 1) : (j0 - 1));
    int kb = (ba_j0 <= 1e-14) ? 1 : 0;
    int b_idx = j0 + kb;
    if (b_idx >= M) b_idx -= M;

    int ia = 0; // active arc of A at angle 0
    int ka = 1; // next breakpoint of A is sh.ang[ka]

    double cur_ang = 0.0;
    double cur_ux = 1.0;
    double cur_uy = 0.0;
    double min_f = std::numeric_limits<double>::infinity();

    // Rotate active arc center of -B' on demand (only when ib advances)
    double cur_c2x = -d_x - (cr * sh.cx[ib] - sr * sh.cy[ib]);
    double cur_c2y = -d_y - (sr * sh.cx[ib] + cr * sh.cy[ib]);

    // Evaluate at phi = 0 first (cur_ux = 1, cur_uy = 0)
    {
        const double wx = sh.cx[ia] + cur_c2x;
        const double rho = sh.rad[ia] + sh.rad[ib];
        const double f0 = wx + rho;
        if (f0 < min_f) min_f = f0;
        if (min_f <= early_exit_thresh) return min_f;
    }

    double next_b = TWO_PI;
    if (kb < M) {
        next_b = sh.ang[b_idx] + psi;
        if (next_b >= TWO_PI) next_b -= TWO_PI;
        if (next_b >= TWO_PI) next_b = 0.0;
    }

    while (cur_ang < TWO_PI - 1e-13) {
        const double next_a = (ka <= M) ? sh.ang[ka] : TWO_PI;
        double nxt_ang;
        double nxt_ux, nxt_uy;
        bool adv_a = false, adv_b = false;

        if (next_a < next_b - 1e-13) {
            nxt_ang = next_a;
            nxt_ux = sh.ux[ka];
            nxt_uy = sh.uy[ka];
            adv_a = true;
        } else if (next_b < next_a - 1e-13) {
            nxt_ang = next_b;
            nxt_ux = -(cr * sh.ux[b_idx] - sr * sh.uy[b_idx]);
            nxt_uy = -(sr * sh.ux[b_idx] + cr * sh.uy[b_idx]);
            adv_b = true;
        } else {
            nxt_ang = next_a;
            nxt_ux = sh.ux[ka];
            nxt_uy = sh.uy[ka];
            adv_a = true;
            adv_b = (kb < M);
        }

        // Check active merged interval [cur_ang, nxt_ang] with active (ia, ib)
        const double wx = sh.cx[ia] + cur_c2x;
        const double wy = sh.cy[ia] + cur_c2y;
        const double rho = sh.rad[ia] + sh.rad[ib];

        // 1. Right endpoint value
        const double f_hi = nxt_ux * wx + nxt_uy * wy + rho;
        if (f_hi < min_f) min_f = f_hi;
        if (min_f <= early_exit_thresh) return min_f;

        // 2. Unique interior stationary minimum at u = -w / ||w|| if strictly inside cone (u_lo, u_hi)
        if (nxt_ang - cur_ang > 1e-13) {
            const double c_lo = wx * cur_uy - wy * cur_ux;
            const double c_hi = nxt_ux * wy - nxt_uy * wx;
            if (c_lo > 0.0 && c_hi > 0.0) {
                const double w2 = wx * wx + wy * wy;
                if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9) {
                    const double margin = rho - early_exit_thresh;
                    if (margin <= 0.0 || w2 >= margin * margin) {
                        const double f_int = rho - std::sqrt(w2);
                        if (f_int < min_f) min_f = f_int;
                        if (min_f <= early_exit_thresh) return min_f;
                    }
                } else {
                    const double f_int = rho - std::sqrt(w2);
                    if (f_int < min_f) min_f = f_int;
                    if (min_f <= early_exit_thresh) return min_f;
                }
            }
        }

        cur_ang = nxt_ang;
        cur_ux = nxt_ux;
        cur_uy = nxt_uy;
        if (adv_a) {
            ia = (ka < M) ? ka : 0;
            ++ka;
        }
        if (adv_b) {
            ib = b_idx;
            ++kb;
            ++b_idx;
            if (b_idx == M) b_idx = 0;
            cur_c2x = -d_x - (cr * sh.cx[ib] - sr * sh.cy[ib]);
            cur_c2y = -d_y - (sr * sh.cx[ib] + cr * sh.cy[ib]);
            if (kb < M) {
                next_b = sh.ang[b_idx] + psi;
                if (next_b >= TWO_PI) next_b -= TWO_PI;
                if (next_b >= TWO_PI) next_b = 0.0;
            } else {
                next_b = TWO_PI;
            }
        }
    }
    return min_f;
}

// Fast exact overlap test: returns true iff particles strictly overlap (PD > 0).
inline bool shapes_overlap(
    const ShapeDef& sh,
    double dx, double dy,
    double t1, double c1, double s1,
    double t2, double c2, double s2
) noexcept {
    double dist2 = dx * dx + dy * dy;
    double rmax2 = 2.0 * sh.r_max;
    if (dist2 >= rmax2 * rmax2) return false;
    double rin2 = 2.0 * sh.r_in;
    if (dist2 < rin2 * rin2) return true;

    if (sh.kind == BodyKind::Ellipse) {
        return ellipse_pw_lt(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2, 1.0);
    }
    double pd = arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, 0.0);
    return pd > 0.0;
}

// Conservative single-owner voxel elimination test:
// Returns true ONLY IF proven that EVERY pose in the voxel (with sweep bound delta)
// strictly overlaps the placed particle!
inline bool particle_eliminates_voxel(
    const ShapeDef& sh,
    double dx, double dy, // placed - voxel_center
    double t_vox, double c_vox, double s_vox,
    double t_pl, double c_pl, double s_pl,
    double delta_safe // delta_sweep + VOXEL_SAFE_EPS
) noexcept {
    double dist2 = dx * dx + dy * dy;
    // Fast bounding-circle rejection: cannot eliminate if distance >= 2*R_max - delta_safe
    double max_elim = 2.0 * sh.r_max - delta_safe;
    if (max_elim <= 0.0 || dist2 >= max_elim * max_elim) return false;

    // Fast inscribed-circle elimination: if dist < 2*R_in - delta_safe, GUARANTEED eliminated!
    double min_elim = 2.0 * sh.r_in - delta_safe;
    if (min_elim > 0.0 && dist2 < min_elim * min_elim) return true;

    if (sh.kind == BodyKind::Ellipse) {
        // Exact homothetic inner bound: (1 - delta_safe / (2 * b))^2
        double s_inner = 1.0 - delta_safe / (2.0 * sh.ell_b);
        if (s_inner <= 0.0) return false;
        return ellipse_pw_lt(dx, dy, c_vox, s_vox, c_pl, s_pl, sh.ell_a2, sh.ell_b2, s_inner * s_inner);
    }

    double pd = arc_body_min_support_sum(
        sh, dx, dy, t_vox, c_vox, s_vox, t_pl, c_pl, s_pl, delta_safe
    );
    return pd > delta_safe;
}

} // namespace sphero_rsa
