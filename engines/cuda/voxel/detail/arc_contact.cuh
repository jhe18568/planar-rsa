#pragma once

#include "shape.cuh"

namespace rsa_voxel {

// ============================================================================
// Mode A: Zero-Register-Spill On-the-Fly 2-Pointer Cyclic Gauss-Map Merge
// ============================================================================

// Fast FP64 version: ZERO per-thread double[MAX_ARCS] arrays!
// Evaluates PD(A, B) = min_{u in S^1} (h_A(u) + h_B(-u)) directly from read-only Shape2D.
VX_HD VX_NOINLINE double arc_spline_min_support_sum_fp64(
    const Shape2D& sh,
    double dx, double dy, // x2 - x1
    double t1, double c1, double s1,
    double t2, double c2, double s2,
    double early_exit_thresh,
    double exact_ceil_thresh = -1e300
) noexcept {
    if (sh.is_centered_disk) {
        const double dist = vx_sqrt(dx * dx + dy * dy);
        return 2.0 * sh.arc_rad[0] - dist;
    }

    // Transform into frame of particle 1
    const double d_x = c1 * dx + s1 * dy;
    const double d_y = -s1 * dx + c1 * dy;
    const double cr = c1 * c2 + s1 * s2;
    const double sr = c1 * s2 - s1 * c2;
    const int M = sh.n_arcs;

    // O(1) exact upper-bound early exit along center-to-center direction u0 = d / ||d||:
    // The support sum along the center axis bounds its minimum from above.
    const double d2 = d_x * d_x + d_y * d_y;
    if (d2 > 1e-24 && early_exit_thresh > -1e100) {
        auto find_arc_no_atan2 = [&](double vx, double vy) noexcept -> int {
            const bool v_up = (vy > 0.0) || (vy == 0.0 && vx >= 0.0);
            int lo = 0, hi = M;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                const double ux = sh.arc_ux[mid];
                const double uy = sh.arc_uy[mid];
                const bool u_up = (uy > 0.0) || (uy == 0.0 && ux >= 0.0);
                const bool le = (u_up != v_up) ? u_up : (ux * vy - uy * vx >= 0.0);
                if (le) lo = mid;
                else hi = mid;
            }
            return lo;
        };
        const int ia0 = find_arc_no_atan2(d_x, d_y);
        // -u0 in B's local frame is parallel to -R(t1 - t2) d
        const double vbx = -(cr * d_x + sr * d_y);
        const double vby = sr * d_x - cr * d_y;
        const int ib0 = find_arc_no_atan2(vbx, vby);
        const double dist = vx_sqrt(d2);
        const double inv_d = 1.0 / dist;
        const double u0x = d_x * inv_d;
        const double u0y = d_y * inv_d;
        const double rbx = cr * sh.arc_cx[ib0] - sr * sh.arc_cy[ib0];
        const double rby = sr * sh.arc_cx[ib0] + cr * sh.arc_cy[ib0];
        const double f_u0 = u0x * (sh.arc_cx[ia0] - rbx) + u0y * (sh.arc_cy[ia0] - rby)
                            - dist + (sh.arc_rad[ia0] + sh.arc_rad[ib0]);
        if (f_u0 < early_exit_thresh - 4.0 * sh.arc_junction_eps - 1e-12) {
            return f_u0;
        }
    }

    const double psi = vx_wrap_0_2pi(t2 - t1 + VX_PI);

    auto get_b_ang = [&](int j) noexcept -> double {
        double ba = sh.arc_ang[j] + psi;
        if (ba >= VX_TWO_PI) ba -= VX_TWO_PI;
        if (ba >= VX_TWO_PI || ba < 0.0) ba = 0.0;
        return ba;
    };

    // O(log M) binary search for cyclic wrap index j0 (first j where arc_ang[j] + psi >= 2*pi)
    int lo = 0, hi = M;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh.arc_ang[mid] + psi < VX_TWO_PI) lo = mid + 1;
        else hi = mid;
    }
    int j0 = (lo < M) ? lo : 0;
    // Guard against exact boundary tie at 2*pi
    if (j0 > 0 && get_b_ang(j0 - 1) < get_b_ang(j0)) --j0;
    if (j0 + 1 < M && get_b_ang(j0 + 1) < get_b_ang(j0)) ++j0;

    const double b_ang0 = get_b_ang(j0);
    int ib = (b_ang0 <= 1e-14) ? j0 : ((j0 == 0) ? (M - 1) : (j0 - 1));
    int kb = (b_ang0 <= 1e-14) ? 1 : 0;
    int ia = 0;
    int ka = 1;

    // On-the-fly center of active arc ib of -B' (only updated when ib changes!)
    double c2x = -d_x - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
    double c2y = -d_y - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);

    double cur_ang = 0.0;
    double cur_ux = 1.0;
    double cur_uy = 0.0;
    double min_f = 1e300;

    // Evaluate at phi = 0
    {
        const double wx = sh.arc_cx[ia] + c2x;
        const double wy = sh.arc_cy[ia] + c2y;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];
        const double f0 = cur_ux * wx + cur_uy * wy + rho;
        if (f0 < min_f) min_f = f0;
        if (min_f <= early_exit_thresh) return min_f;
    }

    int guard_iters = 0;
    const int max_iters = 2 * M + 4;
    while (cur_ang < VX_TWO_PI - 1e-13 && guard_iters++ < max_iters) {
        const double next_a = (ka <= M) ? sh.arc_ang[ka] : VX_TWO_PI;
        int idx_b = j0 + kb;
        if (idx_b >= M) idx_b -= M;
        const double next_b = (kb < M) ? get_b_ang(idx_b) : VX_TWO_PI;

        double nxt_ang = VX_TWO_PI;
        double nxt_ux = 1.0;
        double nxt_uy = 0.0;
        bool adv_a = false, adv_b = false;

        if (next_a < next_b - 1e-13) {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
        } else if (next_b < next_a - 1e-13) {
            nxt_ang = next_b;
            // On-the-fly negated rotated unit normal: -R_{t_rel} u[idx_b]
            nxt_ux = -(cr * sh.arc_ux[idx_b] - sr * sh.arc_uy[idx_b]);
            nxt_uy = -(sr * sh.arc_ux[idx_b] + cr * sh.arc_uy[idx_b]);
            adv_b = true;
        } else {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
            adv_b = (kb < M);
        }

        const double wx = sh.arc_cx[ia] + c2x;
        const double wy = sh.arc_cy[ia] + c2y;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];

        // 1. Right endpoint value
        const double f_hi = nxt_ux * wx + nxt_uy * wy + rho;
        if (f_hi < min_f) min_f = f_hi;
        if (min_f <= early_exit_thresh) return min_f;

        // 2. Interior stationary minimum at u = -w/||w|| inside cone (cur_u, nxt_u)
        if (nxt_ang - cur_ang > 1e-13) {
            const double c_lo = wx * cur_uy - wy * cur_ux;
            const double c_hi = nxt_ux * wy - nxt_uy * wx;
            if (c_lo > 0.0 && c_hi > 0.0) {
                const double w2 = wx * wx + wy * wy;
                double cut = min_f;
                if (early_exit_thresh >= 0.0 && early_exit_thresh < 1e9) {
                    const double eff_thresh = (exact_ceil_thresh > early_exit_thresh) ? exact_ceil_thresh : early_exit_thresh;
                    if (eff_thresh < cut) cut = eff_thresh;
                }
                const double margin = rho - cut;
                if (margin <= 0.0 || w2 >= margin * margin) {
                    const double f_int = rho - vx_sqrt(w2);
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
            ib = idx_b;
            ++kb;
            c2x = -d_x - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
            c2y = -d_y - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);
        }
    }
    return min_f;
}

// Single-pass exact 4-corner kill for convex ArcSpline over rectangle [cx-hx, cx+hx] x [cy-hy, cy+hy].
// Exploits that the 2M Gauss-map merge topology depends ONLY on orientation (t1, t2),
// so one merge suffices for the center and all four corners.
VX_HD VX_NOINLINE bool arc_spline_box4c_kill_fp64(
    const Shape2D& sh,
    double cx, double cy, // p - voxel_center
    double hx, double hy,
    double h_xy,
    double t1, double c1, double s1,
    double t2, double c2, double s2,
    double delta_4c
) noexcept {
    const double req = delta_4c + 1e-12;
    if (sh.is_centered_disk) {
        const double r_eff = 2.0 * sh.arc_rad[0] - req;
        if (r_eff <= 0.0) return false;
        const double ax = rsa_iv::detail::abs_d(cx) + hx;
        const double ay = rsa_iv::detail::abs_d(cy) + hy;
        return ax * ax + ay * ay < r_eff * r_eff;
    }

    const double d_cx = c1 * cx + s1 * cy;
    const double d_cy = -s1 * cx + c1 * cy;
    const double cr = c1 * c2 + s1 * s2;
    const double sr = c1 * s2 - s1 * c2;
    const int M = sh.n_arcs;

    // Check the center-axis bound for all four corners.
    const double d2 = d_cx * d_cx + d_cy * d_cy;
    if (d2 > 1e-24) {
        auto find_arc_no_atan2 = [&](double vx, double vy) noexcept -> int {
            const bool v_up = (vy > 0.0) || (vy == 0.0 && vx >= 0.0);
            int lo = 0, hi = M;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                const double ux = sh.arc_ux[mid];
                const double uy = sh.arc_uy[mid];
                const bool u_up = (uy > 0.0) || (uy == 0.0 && ux >= 0.0);
                const bool le = (u_up != v_up) ? u_up : (ux * vy - uy * vx >= 0.0);
                if (le) lo = mid;
                else hi = mid;
            }
            return lo;
        };
        const int ia0 = find_arc_no_atan2(d_cx, d_cy);
        const double vbx = -(cr * d_cx + sr * d_cy);
        const double vby = sr * d_cx - cr * d_cy;
        const int ib0 = find_arc_no_atan2(vbx, vby);
        const double dist = vx_sqrt(d2);
        const double inv_d = 1.0 / dist;
        const double u0x = d_cx * inv_d;
        const double u0y = d_cy * inv_d;
        const double rbx = cr * sh.arc_cx[ib0] - sr * sh.arc_cy[ib0];
        const double rby = sr * sh.arc_cx[ib0] + cr * sh.arc_cy[ib0];
        const double f_u0_c = u0x * (sh.arc_cx[ia0] - rbx) + u0y * (sh.arc_cy[ia0] - rby)
                              - dist + (sh.arc_rad[ia0] + sh.arc_rad[ib0]);
        // In world coordinates u0 = (cx, cy) / dist.
        const double box_rad0 = (rsa_iv::detail::abs_d(cx) * hx + rsa_iv::detail::abs_d(cy) * hy) * inv_d;
        if (f_u0_c - box_rad0 < delta_4c - 4.0 * sh.arc_junction_eps - 1e-12) {
            return false;
        }
    }

    const double psi = vx_wrap_0_2pi(t2 - t1 + VX_PI);
    auto get_b_ang = [&](int j) noexcept -> double {
        double ba = sh.arc_ang[j] + psi;
        if (ba >= VX_TWO_PI) ba -= VX_TWO_PI;
        if (ba >= VX_TWO_PI || ba < 0.0) ba = 0.0;
        return ba;
    };

    int lo = 0, hi = M;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh.arc_ang[mid] + psi < VX_TWO_PI) lo = mid + 1;
        else hi = mid;
    }
    int j0 = (lo < M) ? lo : 0;
    if (j0 > 0 && get_b_ang(j0 - 1) < get_b_ang(j0)) --j0;
    if (j0 + 1 < M && get_b_ang(j0 + 1) < get_b_ang(j0)) ++j0;

    const double b_ang0 = get_b_ang(j0);
    int ib = (b_ang0 <= 1e-14) ? j0 : ((j0 == 0) ? (M - 1) : (j0 - 1));
    int kb = (b_ang0 <= 1e-14) ? 1 : 0;
    int ia = 0;
    int ka = 1;

    double c2x = -d_cx - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
    double c2y = -d_cy - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);

    // Half-box shift vectors in A's local frame: R(-t1) * (hx, 0) and R(-t1) * (0, hy)
    const double ex_x = c1 * hx;
    const double ex_y = -s1 * hx;
    const double ey_x = s1 * hy;
    const double ey_y = c1 * hy;

    double cur_ang = 0.0;
    double cur_ux = 1.0;
    double cur_uy = 0.0;

    // Evaluate phi = 0 across all 4 corners: world normal is (c1, s1)
    {
        const double wx = sh.arc_cx[ia] + c2x;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];
        const double box_rad = rsa_iv::detail::abs_d(c1) * hx + rsa_iv::detail::abs_d(s1) * hy;
        if (!(wx + rho - box_rad > req)) return false;
    }

    int guard_iters = 0;
    const int max_iters = 2 * M + 4;
    while (cur_ang < VX_TWO_PI - 1e-13 && guard_iters++ < max_iters) {
        const double next_a = (ka <= M) ? sh.arc_ang[ka] : VX_TWO_PI;
        int idx_b = j0 + kb;
        if (idx_b >= M) idx_b -= M;
        const double next_b = (kb < M) ? get_b_ang(idx_b) : VX_TWO_PI;

        double nxt_ang = VX_TWO_PI;
        double nxt_ux = 1.0;
        double nxt_uy = 0.0;
        bool adv_a = false, adv_b = false;

        if (next_a < next_b - 1e-13) {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
        } else if (next_b < next_a - 1e-13) {
            nxt_ang = next_b;
            nxt_ux = -(cr * sh.arc_ux[idx_b] - sr * sh.arc_uy[idx_b]);
            nxt_uy = -(sr * sh.arc_ux[idx_b] + cr * sh.arc_uy[idx_b]);
            adv_b = true;
        } else {
            nxt_ang = next_a;
            nxt_ux = sh.arc_ux[ka];
            nxt_uy = sh.arc_uy[ka];
            adv_a = true;
            adv_b = (kb < M);
        }

        const double wx = sh.arc_cx[ia] + c2x;
        const double wy = sh.arc_cy[ia] + c2y;
        const double rho = sh.arc_rad[ia] + sh.arc_rad[ib];

        // 1. Right endpoint across all 4 corners
        const double u_wx = c1 * nxt_ux - s1 * nxt_uy;
        const double u_wy = s1 * nxt_ux + c1 * nxt_uy;
        const double box_rad = rsa_iv::detail::abs_d(u_wx) * hx + rsa_iv::detail::abs_d(u_wy) * hy;
        const double f_hi_min = (nxt_ux * wx + nxt_uy * wy + rho) - box_rad;
        if (!(f_hi_min > req)) return false;

        // 2. Compare the interior stationary minimum at all four corners.
        if (nxt_ang - cur_ang > 1e-13) {
            const double margin = rho - req;
            const double safe_m = margin - h_xy;
            if (safe_m <= 0.0 || (wx * wx + wy * wy) >= safe_m * safe_m) {
                const double m2 = (margin > 0.0) ? (margin * margin) : -1.0;
                for (int q = 0; q < 4; ++q) {
                    const double sgn_x = (q & 1) ? 1.0 : -1.0;
                    const double sgn_y = (q & 2) ? 1.0 : -1.0;
                    const double wqx = wx + sgn_x * ex_x + sgn_y * ey_x;
                    const double wqy = wy + sgn_x * ex_y + sgn_y * ey_y;
                    if (wqx * cur_uy - wqy * cur_ux > 0.0 && nxt_ux * wqy - nxt_uy * wqx > 0.0) {
                        if (m2 <= 0.0 || (wqx * wqx + wqy * wqy) >= m2) return false;
                    }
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
            ib = idx_b;
            ++kb;
            c2x = -d_cx - (cr * sh.arc_cx[ib] - sr * sh.arc_cy[ib]);
            c2y = -d_cy - (sr * sh.arc_cx[ib] + cr * sh.arc_cy[ib]);
        }
    }
    return true;
}

// Certified outward-rounded rsa_iv::Iv version of ArcSpline PD(A, B) > delta!
// ZERO per-thread arrays! ZERO libm calls! Runs inside FpuRoundUpGuard on CPU and on CUDA devices.
// When OnlyCertTrue is true, returns CertainTrue iff exact full evaluation would return CertainTrue,
// skipping min_hi and exiting as soon as any subcone cannot exceed delta.hi + junc_guard.
template<bool OnlyCertTrue = false>
VX_HD VX_NOINLINE TriBool arc_spline_pd_gt_iv(
    const Shape2D& sh,
    Iv dx, Iv dy,
    Iv c1, Iv s1,
    Iv c2, Iv s2,
    Iv delta
) noexcept {
    if (sh.is_centered_disk) {
        const Iv r_sum = rsa_iv::add(Iv(sh.arc_rad[0]), Iv(sh.arc_rad[0]));
        const Iv eff = rsa_iv::sub(r_sum, delta);
        if (eff.hi <= 0.0) return TriBool::CertainFalse;
        const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
        if (eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(eff.lo)).lo) return TriBool::CertainTrue;
        if (d2.lo >= rsa_iv::sqr(Iv(eff.hi)).hi) return TriBool::CertainFalse;
        return TriBool::Ambiguous;
    }

    // Fast broad-phase & inscribed-circle bounds in strict Iv
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    const Iv r_max_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_max)), delta);
    if (r_max_eff.hi <= 0.0) return TriBool::CertainFalse;
    if (d2.lo >= rsa_iv::sqr(Iv(r_max_eff.hi)).hi) return TriBool::CertainFalse;

    const Iv r_in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), delta);
    if (r_in_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(r_in_eff.lo)).lo) return TriBool::CertainTrue;

    // Transform into frame of particle 1
    const Iv d_x = rsa_iv::add(rsa_iv::mul(c1, dx), rsa_iv::mul(s1, dy));
    const Iv d_y = rsa_iv::sub(rsa_iv::mul(c1, dy), rsa_iv::mul(s1, dx));
    const Iv cr = rsa_iv::add(rsa_iv::mul(c1, c2), rsa_iv::mul(s1, s2));
    const Iv sr = rsa_iv::sub(rsa_iv::mul(c1, s2), rsa_iv::mul(s1, c2));

    // Branch-cut-free certified relative negated angle psi = theta_2 - theta_1 + pi in [0, 4*pi)
    Iv psi;
    if (cr.hi < 0.0) {
        // -cr > 0 -> atan2(-sr, -cr) in (-pi/2, pi/2), zero branch cut!
        psi = rsa_iv::atan2_iv(rsa_iv::neg(sr), rsa_iv::neg(cr));
        if (psi.lo < 0.0) psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());
    } else if (cr.lo > 0.0) {
        // cr > 0 -> atan2(sr, cr) in (-pi/2, pi/2), add pi -> (pi/2, 3*pi/2)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.lo > 0.0) {
        // sr > 0 -> atan2(sr, cr) in (0, pi), add pi -> (pi, 2*pi)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.hi < 0.0) {
        // sr < 0 -> atan2(sr, cr) in (-pi, 0), add pi -> (0, pi)!
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else {
        return TriBool::Ambiguous;
    }
    if (psi.is_nan() || psi.width() > 0.25) return TriBool::Ambiguous;

    // Normalize psi.lo into [0, 2*pi)
    while (psi.lo >= rsa_iv::constants::TWO_PI_DN) {
        psi = rsa_iv::sub(psi, rsa_iv::TWO_PI_IV());
    }
    while (psi.lo < 0.0) {
        psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());
    }

    const int M = sh.n_arcs;
    // Exact junction discontinuity guard (2 * max junction gap across both bodies)
    const double junc_guard = rsa_iv::detail::mul_ru(2.0, sh.arc_junction_eps);

    double min_lo = rsa_iv::detail::pos_inf_d();
    double min_hi = rsa_iv::detail::pos_inf_d();
    bool has_prev_u = false;
    double prev_p1 = 0.0;
    IvSinCos prev_u1{Iv(1.0), Iv(0.0)};

    // Helper: evaluate certified lower & upper bounds on min_{phi in [p0, p1]} (w . u(phi) + rho).
    // Returns false if OnlyCertTrue and this subcone already rules out CertainTrue.
    auto eval_subcone = [&](int ia, int ib, double p0, double p1,
                            bool strict_overlap, double sp0, double sp1) noexcept -> bool {
        const Iv rbx = rsa_iv::sub(rsa_iv::mul(cr, Iv(sh.arc_cx[ib])), rsa_iv::mul(sr, Iv(sh.arc_cy[ib])));
        const Iv rby = rsa_iv::add(rsa_iv::mul(sr, Iv(sh.arc_cx[ib])), rsa_iv::mul(cr, Iv(sh.arc_cy[ib])));
        const Iv wx = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cx[ia]), d_x), rbx);
        const Iv wy = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cy[ia]), d_y), rby);
        const Iv rho = rsa_iv::add(Iv(sh.arc_rad[ia]), Iv(sh.arc_rad[ib]));

        const IvSinCos u0 = (has_prev_u && p0 == prev_p1) ? prev_u1 : iv_trig::sincos_point_iv(p0);
        const IvSinCos u1 = (p1 == p0) ? u0 : iv_trig::sincos_point_iv(p1);
        has_prev_u = true;
        prev_p1 = p1;
        prev_u1 = u1;

        const Iv f0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, u0.c), rsa_iv::mul(wy, u0.s)), rho);
        const Iv f1 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, u1.c), rsa_iv::mul(wy, u1.s)), rho);
        double sub_lo = rsa_iv::detail::min_nan(f0.lo, f1.lo);

        if constexpr (OnlyCertTrue) {
            if (!(rsa_iv::detail::sub_rd(sub_lo, junc_guard) > delta.hi)) return false;
        }

        // Interior stationary minimum u* = -w/||w|| if -w might lie inside cone (u0, u1)
        const Iv c_lo = rsa_iv::sub(rsa_iv::mul(wx, u0.s), rsa_iv::mul(wy, u0.c));
        const Iv c_hi = rsa_iv::sub(rsa_iv::mul(u1.c, wy), rsa_iv::mul(u1.s, wx));
        if (c_lo.hi >= 0.0 && c_hi.hi >= 0.0) {
            const Iv f_int = rsa_iv::sub(rho, rsa_iv::hypot_iv(wx, wy));
            sub_lo = rsa_iv::detail::min_nan(sub_lo, f_int.lo);
            if constexpr (OnlyCertTrue) {
                if (!(rsa_iv::detail::sub_rd(sub_lo, junc_guard) > delta.hi)) return false;
            }
        }
        if (sub_lo < min_lo) min_lo = sub_lo;

        // Upper bound (only needed when distinguishing CertainFalse vs Ambiguous)
        if constexpr (!OnlyCertTrue) {
            if (strict_overlap && sp1 >= sp0) {
                const double pm = 0.5 * (sp0 + sp1);
                const IvSinCos um = iv_trig::sincos_point_iv(pm);
                const Iv fm = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, um.c), rsa_iv::mul(wy, um.s)), rho);
                if (fm.hi < min_hi) min_hi = fm.hi;
                // Also check endpoints of strict overlap & stationary point if strictly inside
                const IvSinCos su0 = iv_trig::sincos_point_iv(sp0);
                const IvSinCos su1 = iv_trig::sincos_point_iv(sp1);
                const Iv sf0 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, su0.c), rsa_iv::mul(wy, su0.s)), rho);
                const Iv sf1 = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, su1.c), rsa_iv::mul(wy, su1.s)), rho);
                min_hi = rsa_iv::detail::min_nan(min_hi, rsa_iv::detail::min_nan(sf0.hi, sf1.hi));
                const Iv sc_lo = rsa_iv::sub(rsa_iv::mul(wx, su0.s), rsa_iv::mul(wy, su0.c));
                const Iv sc_hi = rsa_iv::sub(rsa_iv::mul(su1.c, wy), rsa_iv::mul(su1.s, wx));
                if (sc_lo.lo > 0.0 && sc_hi.lo > 0.0) {
                    const Iv f_int = rsa_iv::sub(rho, rsa_iv::hypot_iv(wx, wy));
                    if (f_int.hi < min_hi) min_hi = f_int.hi;
                }
            }
        } else {
            (void)strict_overlap; (void)sp0; (void)sp1;
        }
        return true;
    };

    // On-the-fly 2-pointer cyclic walk with conservative overlap of breakpoint intervals!
    // Find initial cyclic pointer ib_cursor starting 1 arc before wrap so 0 is strictly covered.
    int lo = 0, hi = M;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rsa_iv::detail::add_ru(sh.arc_ang[mid], psi.hi) < rsa_iv::constants::TWO_PI_DN) lo = mid + 1;
        else hi = mid;
    }
    int ib_cursor = (lo + M - 2) % M;

    for (int ia = 0; ia < M; ++ia) {
        const double a0 = sh.arc_ang[ia];
        const double a1 = sh.arc_ang[ia + 1];

        bool found_any = false;
        int last_hit_ib = -1;
        for (int scanned = 0; scanned < M; ++scanned) {
            const int ib = (ib_cursor + scanned) % M;
            const double b_raw_lo = rsa_iv::detail::add_rd(sh.arc_ang[ib], psi.lo);
            const double b_raw_hi = rsa_iv::detail::add_ru(sh.arc_ang[ib + 1], psi.hi);
            const double b_str_lo = rsa_iv::detail::add_ru(sh.arc_ang[ib], psi.hi);
            const double b_str_hi = rsa_iv::detail::add_rd(sh.arc_ang[ib + 1], psi.lo);

            bool any_hit = false;
            // Test periodic shifts k in {0, -1, -2} (arc_ang in [0, 2pi], psi in [0, 2pi+0.25])
            for (int k = 0; k >= -2; --k) {
                const double shift_lo = (k == 0) ? 0.0 : (k == -1 ? -rsa_iv::constants::TWO_PI_UP : -2.0 * rsa_iv::constants::TWO_PI_UP);
                const double shift_hi = (k == 0) ? 0.0 : (k == -1 ? -rsa_iv::constants::TWO_PI_DN : -2.0 * rsa_iv::constants::TWO_PI_DN);
                const double blo = rsa_iv::detail::add_rd(b_raw_lo, shift_lo);
                const double bhi = rsa_iv::detail::add_ru(b_raw_hi, shift_hi);
                const double o0 = (a0 > blo) ? a0 : blo;
                const double o1 = (a1 < bhi) ? a1 : bhi;
                if (o0 <= o1) {
                    any_hit = true;
                    if constexpr (OnlyCertTrue) {
                        if (!eval_subcone(ia, ib, o0, o1, false, 0.0, -1.0)) {
                            return TriBool::Ambiguous;
                        }
                    } else {
                        const double sblo = rsa_iv::detail::add_ru(b_str_lo, shift_hi);
                        const double sbhi = rsa_iv::detail::add_rd(b_str_hi, shift_lo);
                        const double so0 = (a0 > sblo) ? a0 : sblo;
                        const double so1 = (a1 < sbhi) ? a1 : sbhi;
                        (void)eval_subcone(ia, ib, o0, o1, so0 <= so1, so0, so1);
                        if (rsa_iv::detail::add_ru(min_hi, junc_guard) <= delta.lo) {
                            return TriBool::CertainFalse;
                        }
                    }
                }
            }
            if (any_hit) {
                found_any = true;
                last_hit_ib = ib;
            } else if (found_any) {
                // Past the contiguous cyclic window of arcs overlapping [a0, a1]
                break;
            }
        }
        if (last_hit_ib >= 0) {
            ib_cursor = last_hit_ib;
        }
    }

    const double cert_lo = rsa_iv::detail::sub_rd(min_lo, junc_guard);
    if (cert_lo > delta.hi) return TriBool::CertainTrue;
    if constexpr (!OnlyCertTrue) {
        const double cert_hi = rsa_iv::detail::add_ru(min_hi, junc_guard);
        if (cert_hi <= delta.lo) return TriBool::CertainFalse;
    }
    return TriBool::Ambiguous;
}

} // namespace rsa_voxel
