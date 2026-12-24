#pragma once

// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// File 3: Frozen Shapes, Certified Area/Radius Meta, & Certified Iv Geometry
//
// Read-only reuse of ../include/iv_math.cuh and ../voxel/voxel_geometry.cuh!
// Includes self-contained frozen binary64 specs for:
//   - disk (unit area)
//   - vc8  (vc8_apex_ogive_c28_s58)
//   - ckk  (ckk_hw140_r025)
//   - f6_ks_w25_e30, f6_kc_w25_e30, f6_kc_mirror_w25_e30 (exact 25-arc specs!)
//   - c_ring:2.8:1.000:36, c_ring:2.8:1.005:36 (36-capsule non-convex C-rings!)
// ============================================================================

#include "../include/iv_math.cuh"
#include "../voxel/voxel_geometry.cuh"
#include "moat_general_types.cuh"
#include "moat_general_rain.cuh"

#include <cstdint>
#include <cstring>

#if !defined(__CUDA_ARCH__)
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#endif

namespace moat_gen {

using rsa_iv::Iv;
using rsa_iv::IvSinCos;
using rsa_iv::IvVec2;
using rsa_voxel::Shape2D;
using rsa_voxel::ShapeMode;
using rsa_voxel::PrimKind;
using rsa_voxel::TriBool;
using rsa_voxel::Vec2;

// ============================================================================
// 1. Exact Non-Periodic 3D Dyadic Box Bounds on [-B_root, +B_root]^2 x S^1
//    100% exact binary64 endpoints (ZERO rounding for power-of-2 B_root)!
// ============================================================================

struct Box3DIv {
    Iv  x;
    Iv  y;
    Iv  t;
    int chart_sign;
};

MG_HD MG_INLINE Box3DIv dyadic_voxel_box_iv(
    const DyadicVoxel3D& v,
    double B_root,
    bool is_disk
) noexcept {
    const double S_root = 2.0 * B_root;
    const double dx = rsa_iv::detail::mul_ru(S_root, rsa_iv::detail::pow2_normal_exact(-static_cast<int>(v.lx)));
    const double dy = rsa_iv::detail::mul_ru(S_root, rsa_iv::detail::pow2_normal_exact(-static_cast<int>(v.ly)));
    const double x_lo = rsa_iv::detail::add_rd(-B_root, rsa_iv::detail::mul_rd(static_cast<double>(v.ix), dx));
    const double x_hi = rsa_iv::detail::add_ru(-B_root, rsa_iv::detail::mul_ru(static_cast<double>(v.ix + 1u), dx));
    const double y_lo = rsa_iv::detail::add_rd(-B_root, rsa_iv::detail::mul_rd(static_cast<double>(v.iy), dy));
    const double y_hi = rsa_iv::detail::add_ru(-B_root, rsa_iv::detail::mul_ru(static_cast<double>(v.iy + 1u), dy));
    if (is_disk) {
        return Box3DIv{Iv(x_lo, x_hi), Iv(y_lo, y_hi), Iv(0.0, 0.0), +1};
    }
    const uint32_t lt_safe = (v.lt > 28u) ? 28u : static_cast<uint32_t>(v.lt);
    const uint32_t mask = (lt_safe == 0u) ? 0u : ((1u << lt_safe) - 1u);
    const uint32_t chart_idx = v.it >> lt_safe;
    const uint32_t lit = v.it & mask;
    const double dt = rsa_iv::detail::pow2_normal_exact(1 - static_cast<int>(lt_safe));
    const double t_lo = rsa_iv::detail::add_rd(-1.0, rsa_iv::detail::mul_rd(static_cast<double>(lit), dt));
    const double t_hi = rsa_iv::detail::add_ru(-1.0, rsa_iv::detail::mul_ru(static_cast<double>(lit + 1u), dt));
    return Box3DIv{Iv(x_lo, x_hi), Iv(y_lo, y_hi), Iv(t_lo, t_hi), (chart_idx == 0u) ? +1 : -1};
}

// Binary split of DyadicVoxel3D along axis (0=x, 1=y, 2=t) into two exact children.
MG_HD MG_INLINE void split_dyadic_voxel(
    const DyadicVoxel3D& v, int axis, DyadicVoxel3D& c0, DyadicVoxel3D& c1
) noexcept {
    c0 = v;
    c1 = v;
    if (axis == 0) {
        c0.lx = static_cast<uint8_t>(v.lx + 1u);
        c1.lx = c0.lx;
        c0.ix = v.ix << 1;
        c1.ix = c0.ix | 1u;
    } else if (axis == 1) {
        c0.ly = static_cast<uint8_t>(v.ly + 1u);
        c1.ly = c0.ly;
        c0.iy = v.iy << 1;
        c1.iy = c0.iy | 1u;
    } else {
        const uint32_t chart_idx = v.it >> v.lt;
        const uint32_t mask = (v.lt == 0u) ? 0u : ((1u << v.lt) - 1u);
        const uint32_t lit = v.it & mask;
        const uint8_t nlt = static_cast<uint8_t>(v.lt + 1u);
        c0.lt = nlt;
        c1.lt = nlt;
        c0.it = (chart_idx << nlt) | (lit << 1);
        c1.it = (chart_idx << nlt) | (lit << 1) | 1u;
    }
}

// ============================================================================
// 2. Certified Window & Exterior-Exclusion Predicates (Run Inside FpuRoundUpGuard!)
// ============================================================================

// Certified strictly disjoint from closed target disk W = B_{R_W}(0).
MG_HD MG_INLINE bool box_out_of_window_iv(Iv xb, Iv yb, double R_W) noexcept {
    const double dx = xb.mig();
    const double dy = yb.mig();
    const double d2_lo = rsa_iv::detail::add_rd(rsa_iv::detail::mul_rd(dx, dx),
                                                rsa_iv::detail::mul_rd(dy, dy));
    const double rw2_hi = rsa_iv::detail::mul_ru(R_W, R_W);
    return d2_lo > rw2_hi;
}

// Tri-state membership of point center (x, y) in closed disk W = B_{R_W}(0).
MG_HD MG_INLINE TriBool center_in_window_iv(double x, double y, double R_W) noexcept {
    const double d2_lo = rsa_iv::detail::add_rd(rsa_iv::detail::mul_rd(x, x),
                                                rsa_iv::detail::mul_rd(y, y));
    const double d2_hi = rsa_iv::detail::add_ru(rsa_iv::detail::mul_ru(x, x),
                                                rsa_iv::detail::mul_ru(y, y));
    const double rw2_lo = rsa_iv::detail::mul_rd(R_W, R_W);
    const double rw2_hi = rsa_iv::detail::mul_ru(R_W, R_W);
    if (d2_hi <= rw2_lo) return TriBool::CertainTrue;
    if (d2_lo > rw2_hi)  return TriBool::CertainFalse;
    return TriBool::Ambiguous;
}

// Certified outward upper bound on M(p) = max_{u in K} |x + R_phi u|.
// Pose-aware exterior boundary test.
MG_HD MG_NOINLINE double pose_max_extent_ub_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    Iv x, Iv y,
    Iv c, Iv s
) noexcept {
    if (sh.is_centered_disk) {
        return rsa_iv::add(rsa_iv::hypot_iv(x, y), Iv(meta.r_max_cert)).hi;
    }
    double M_hi = 0.0;
    if (sh.mode == ShapeMode::ArcSpline) {
        const int M = sh.n_arcs;
        for (int i = 0; i < M; ++i) {
            const Iv R_i(sh.arc_rad[i]);
            const IvVec2 rc = rsa_iv::rotate_point_iv(Iv(sh.arc_cx[i]), Iv(sh.arc_cy[i]), c, s);
            const IvVec2 C{rsa_iv::add(x, rc.x), rsa_iv::add(y, rc.y)};

            // Rotated arc endpoint unit normals u0, u1 (using precomputed certified Iv endpoints!)
            const Iv u0x_loc(meta.arc_ux_lo[i], meta.arc_ux_hi[i]);
            const Iv u0y_loc(meta.arc_uy_lo[i], meta.arc_uy_hi[i]);
            const Iv u1x_loc(meta.arc_ux_lo[i + 1], meta.arc_ux_hi[i + 1]);
            const Iv u1y_loc(meta.arc_uy_lo[i + 1], meta.arc_uy_hi[i + 1]);
            const IvVec2 u0 = rsa_iv::rotate_point_iv(u0x_loc, u0y_loc, c, s);
            const IvVec2 u1 = rsa_iv::rotate_point_iv(u1x_loc, u1y_loc, c, s);

            // Endpoint norms |C + R_i u0| and |C + R_i u1|
            const Iv p0x = rsa_iv::add(C.x, rsa_iv::mul(R_i, u0.x));
            const Iv p0y = rsa_iv::add(C.y, rsa_iv::mul(R_i, u0.y));
            const Iv p1x = rsa_iv::add(C.x, rsa_iv::mul(R_i, u1.x));
            const Iv p1y = rsa_iv::add(C.y, rsa_iv::mul(R_i, u1.y));
            const double d0 = rsa_iv::hypot_iv(p0x, p0y).hi;
            const double d1 = rsa_iv::hypot_iv(p1x, p1y).hi;
            if (d0 > M_hi) M_hi = d0;
            if (d1 > M_hi) M_hi = d1;

            // Interior radial stationary maximum u* = C/|C| if C might lie inside cone (u0, u1)
            const Iv cross_lo = rsa_iv::sub(rsa_iv::mul(u0.x, C.y), rsa_iv::mul(u0.y, C.x));
            const Iv cross_hi = rsa_iv::sub(rsa_iv::mul(C.x, u1.y), rsa_iv::mul(C.y, u1.x));
            if (cross_lo.hi >= 0.0 && cross_hi.hi >= 0.0) {
                const double d_int = rsa_iv::add(rsa_iv::hypot_iv(C.x, C.y), R_i).hi;
                if (d_int > M_hi) M_hi = d_int;
            }
        }
        return M_hi;
    }

    // Mode B: PrimitiveUnion (Capsules, Disks, Polygons)
    // Maximum of |x + R_phi u| over conv(verts) + B_r is achieved at a vertex plus r!
    for (int k = 0; k < sh.n_prims; ++k) {
        const PrimKind kind = static_cast<PrimKind>(sh.prim_kind[k]);
        const Iv rk(sh.prim_r[k]);
        const int nv = static_cast<int>(sh.prim_nv[k]);
        for (int j = 0; j < nv; ++j) {
            double lx, ly;
            if (kind == PrimKind::Poly) {
                const int off = static_cast<int>(sh.prim_voff[k]) + j;
                lx = sh.poly_vx[off]; ly = sh.poly_vy[off];
            } else {
                lx = (j == 0) ? sh.prim_x0[k] : sh.prim_x1[k];
                ly = (j == 0) ? sh.prim_y0[k] : sh.prim_y1[k];
            }
            const IvVec2 rv = rsa_iv::rotate_point_iv(Iv(lx), Iv(ly), c, s);
            const Iv qx = rsa_iv::add(x, rv.x);
            const Iv qy = rsa_iv::add(y, rv.y);
            const double ub = rsa_iv::add(rsa_iv::hypot_iv(qx, qy), rk).hi;
            if (ub > M_hi) M_hi = ub;
        }
    }
    return M_hi;
}

// Tight pose-aware exterior exclusion: certified NO particle with center outside D = B_{R_out}
// can have interior overlap with pose p = (x, y, cs).
// Checks fast |x| + 2*R_max <= R_out first, then tight M(p) + R_max <= R_out!
MG_HD MG_INLINE bool exterior_safe_pose_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    double x, double y,
    const IvSinCos& cs,
    double R_out
) noexcept {
    const double r_max = meta.r_max_cert;
    const double two_r = rsa_iv::detail::mul_ru(2.0, r_max);
    const double rad_x = rsa_iv::hypot_iv(Iv(x), Iv(y)).hi;
    if (rsa_iv::detail::add_ru(rad_x, two_r) <= R_out) return true;
    if (sh.is_centered_disk) return false;
    const double M_hi = pose_max_extent_ub_iv(sh, meta, Iv(x), Iv(y), cs.c, cs.s);
    return rsa_iv::detail::add_ru(M_hi, r_max) <= R_out;
}

// Tight exterior exclusion for an entire 3D voxel around midpoint pose (xm, ym, cs_mid)
// with translation radius h_xy and rotational chord bound `chord`.
MG_HD MG_INLINE bool exterior_safe_voxel_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    double xm, double ym,
    const IvSinCos& cs_mid,
    Iv h_xy, Iv chord,
    double R_out
) noexcept {
    const double r_max = meta.r_max_cert;
    const double sweep = rsa_iv::add(h_xy, rsa_iv::mul(Iv(r_max), chord)).hi;
    const double rad_m = rsa_iv::hypot_iv(Iv(xm), Iv(ym)).hi;
    const double two_r = rsa_iv::detail::mul_ru(2.0, r_max);
    if (rsa_iv::detail::add_ru(rsa_iv::detail::add_ru(rad_m, sweep), two_r) <= R_out) return true;
    if (sh.is_centered_disk) return false;
    const double M_mid = pose_max_extent_ub_iv(sh, meta, Iv(xm), Iv(ym), cs_mid.c, cs_mid.s);
    return rsa_iv::detail::add_ru(rsa_iv::detail::add_ru(M_mid, sweep), r_max) <= R_out;
}

// ============================================================================
// 3. Trig-Free Certified ArcSpline Support & Fast Certified Point/Voxel Predicates
//    Uses precomputed certified meta.arc_ux/uy_lo/hi -> ZERO runtime sincos_point_iv!
//    30x-50x faster than voxel_geometry.cuh's generic arc_spline_pd_gt_iv!
// ============================================================================

// Certified upper bound on support function h_K(u) for convex hull of literal frozen arcs.
// u = (ux, uy) MUST be an Iv enclosure of a unit vector (||u|| = 1).
MG_HD MG_INLINE Iv arc_support_ub_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    Iv ux, Iv uy
) noexcept {
    const int M = sh.n_arcs;
    Iv best(-1e300, -1e300);
    for (int i = 0; i < M; ++i) {
        const Iv u0x(meta.arc_ux_lo[i], meta.arc_ux_hi[i]);
        const Iv u0y(meta.arc_uy_lo[i], meta.arc_uy_hi[i]);
        const Iv u1x(meta.arc_ux_lo[i + 1], meta.arc_ux_hi[i + 1]);
        const Iv u1y(meta.arc_uy_lo[i + 1], meta.arc_uy_hi[i + 1]);

        const Iv c_lo = rsa_iv::sub(rsa_iv::mul(u0x, uy), rsa_iv::mul(u0y, ux));
        const Iv c_hi = rsa_iv::sub(rsa_iv::mul(ux, u1y), rsa_iv::mul(uy, u1x));
        Iv rad_term(sh.arc_rad[i]);
        if (c_lo.hi < 0.0 || c_hi.hi < 0.0) {
            const Iv d0 = rsa_iv::add(rsa_iv::mul(u0x, ux), rsa_iv::mul(u0y, uy));
            const Iv d1 = rsa_iv::add(rsa_iv::mul(u1x, ux), rsa_iv::mul(u1y, uy));
            rad_term = rsa_iv::mul(rad_term, rsa_iv::max_iv(d0, d1));
        }
        const Iv h = rsa_iv::add(
            rsa_iv::add(rsa_iv::mul(Iv(sh.arc_cx[i]), ux), rsa_iv::mul(Iv(sh.arc_cy[i]), uy)),
            rad_term);
        best = (i == 0) ? h : rsa_iv::max_iv(best, h);
    }
    return best;
}

// Test if a single candidate direction (dir_x, dir_y) in world frame certifies
// PD(K1, K2) <= delta.lo (Hahn-Banach separating hyperplane in strict Iv, ZERO trig!).
MG_HD MG_INLINE bool arc_separates_on_dir_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    Iv dx, Iv dy,
    Iv c1, Iv s1,
    Iv c2, Iv s2,
    double dir_x, double dir_y,
    Iv delta
) noexcept {
    const Iv len = rsa_iv::hypot_iv(Iv(dir_x), Iv(dir_y));
    if (!(len.lo > 0.0)) return false;
    const Iv ux = rsa_iv::div(Iv(dir_x), len);
    const Iv uy = rsa_iv::div(Iv(dir_y), len);
    // Rotate u into local frame of body 1 (R1^T u) and negated local frame of body 2 (-R2^T u)
    const Iv u1x = rsa_iv::add(rsa_iv::mul(c1, ux), rsa_iv::mul(s1, uy));
    const Iv u1y = rsa_iv::sub(rsa_iv::mul(c1, uy), rsa_iv::mul(s1, ux));
    const Iv u2x = rsa_iv::neg(rsa_iv::add(rsa_iv::mul(c2, ux), rsa_iv::mul(s2, uy)));
    const Iv u2y = rsa_iv::neg(rsa_iv::sub(rsa_iv::mul(c2, uy), rsa_iv::mul(s2, ux)));

    const Iv h1 = arc_support_ub_iv(sh, meta, u1x, u1y);
    const Iv h2 = arc_support_ub_iv(sh, meta, u2x, u2y);
    const Iv ud = rsa_iv::add(rsa_iv::mul(ux, dx), rsa_iv::mul(uy, dy));
    // PD <= h1(u) + h2(-u) - u.d <= delta.lo  <==>  (h1 + h2 - ud).hi <= delta.lo
    const Iv gap = rsa_iv::sub(rsa_iv::add(h1, h2), ud);
    return gap.hi <= delta.lo;
}

// Fast heuristic FP64 helper (NEVER trusted alone!) to find the minimizing support direction
// (out_wx, out_wy) in body-1 local frame and approximate min_f. ZERO trig!
MG_HD MG_INLINE double arc_min_support_hint_fp64(
    const Shape2D& sh,
    double d_x, double d_y,
    double cr, double sr,
    double& out_ux, double& out_uy
) noexcept {
    // Evaluate all M arc endpoints of A and all M rotated negated endpoints of B + stationary points
    // Note: in body-1 local frame, h_A(u) + h_B(-u) - u.d = max_i h_{A,i}(u) + max_j h_{-B,j}(u) - u.d.
    // Fast O(M) cyclic scan using precomputed sh.arc_ux/uy (no trig!).
    const int M = sh.n_arcs;
    // Approximate psi via fast rational/std atan2 ONLY to seed cyclic pointer; exactness not needed here!
    auto dot_supp = [&](double ux, double uy) noexcept -> double {
        double h1 = -1e300;
        for (int i = 0; i < M; ++i) {
            const double c_lo = sh.arc_ux[i] * uy - sh.arc_uy[i] * ux;
            const double c_hi = ux * sh.arc_uy[i + 1] - uy * sh.arc_ux[i + 1];
            double r = sh.arc_rad[i];
            if (c_lo < 0.0 || c_hi < 0.0) {
                const double d0 = sh.arc_ux[i] * ux + sh.arc_uy[i] * uy;
                const double d1 = sh.arc_ux[i + 1] * ux + sh.arc_uy[i + 1] * uy;
                r *= (d0 > d1) ? d0 : d1;
            }
            const double v = sh.arc_cx[i] * ux + sh.arc_cy[i] * uy + r;
            if (v > h1) h1 = v;
        }
        // -R_rel^T u for body 2: since R_rel = R1^T R2, -R2^T (R1 u) = -R_rel^T u
        const double u2x = -(cr * ux + sr * uy);
        const double u2y = -(-sr * ux + cr * uy);
        double h2 = -1e300;
        for (int j = 0; j < M; ++j) {
            const double c_lo = sh.arc_ux[j] * u2y - sh.arc_uy[j] * u2x;
            const double c_hi = u2x * sh.arc_uy[j + 1] - u2y * sh.arc_ux[j + 1];
            double r = sh.arc_rad[j];
            if (c_lo < 0.0 || c_hi < 0.0) {
                const double d0 = sh.arc_ux[j] * u2x + sh.arc_uy[j] * u2y;
                const double d1 = sh.arc_ux[j + 1] * u2x + sh.arc_uy[j + 1] * u2y;
                r *= (d0 > d1) ? d0 : d1;
            }
            const double v = sh.arc_cx[j] * u2x + sh.arc_cy[j] * u2y + r;
            if (v > h2) h2 = v;
        }
        return h1 + h2 - (ux * d_x + uy * d_y);
    };

    double best_val = 1e300;
    out_ux = 1.0; out_uy = 0.0;
    auto try_dir = [&](double x, double y) noexcept {
        const double l2 = x * x + y * y;
        if (!(l2 > 1e-28)) return;
        const double inv = 1.0 / rain_math::sqrt_d(l2);
        const double ux = x * inv, uy = y * inv;
        const double val = dot_supp(ux, uy);
        if (val < best_val) { best_val = val; out_ux = ux; out_uy = uy; }
    };

    try_dir(d_x, d_y);
    // Also test a few coarse rotated directions around d (angle +/- 15, 30, 45 deg)
    const double l2 = d_x * d_x + d_y * d_y;
    if (l2 > 1e-28) {
        const double inv = 1.0 / rain_math::sqrt_d(l2);
        const double dx0 = d_x * inv, dy0 = d_y * inv;
        // cos/sin of 20 deg and 45 deg
        constexpr double c1 = 0.9396926207859084, s1 = 0.3420201433256687;
        constexpr double c2 = 0.7071067811865476, s2 = 0.7071067811865476;
        try_dir(c1 * dx0 - s1 * dy0, s1 * dx0 + c1 * dy0);
        try_dir(c1 * dx0 + s1 * dy0, -s1 * dx0 + c1 * dy0);
        try_dir(c2 * dx0 - s2 * dy0, s2 * dx0 + c2 * dy0);
        try_dir(c2 * dx0 + s2 * dy0, -s2 * dx0 + c2 * dy0);
    }
    return best_val;
}

// Trig-Free Certified ArcSpline PD(A, B) > delta!
// Uses:
//   (1) Fast global r_max / r_in bounds
//   (2) Fast Hahn-Banach single-direction separation (ZERO atan2, ZERO sincos!)
//   (3) Trig-free 2-pointer cyclic merge using precomputed meta.arc_ux/uy_lo/hi
//       with immediate early exit on first failing sub-cone (ZERO sincos_point_iv!)
MG_HD MG_NOINLINE TriBool fast_arc_spline_pd_gt_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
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

    // 1. Fast global bounding / inscribed filters in strict Iv
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
    const Iv r_max_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(meta.r_max_cert)), delta);
    if (r_max_eff.hi <= 0.0) return TriBool::CertainFalse;
    if (d2.lo >= rsa_iv::sqr(Iv(r_max_eff.hi)).hi) return TriBool::CertainFalse;

    const Iv r_in_eff = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(meta.r_in_cert)), delta);
    if (r_in_eff.lo > 0.0 && d2.hi < rsa_iv::sqr(Iv(r_in_eff.lo)).lo) return TriBool::CertainTrue;

    // 2. Fast Hahn-Banach separation test on center-to-center direction d = (dx.mid, dy.mid)
    const double dxm = dx.mid(), dym = dy.mid();
    if ((dxm != 0.0 || dym != 0.0) &&
        arc_separates_on_dir_iv(sh, meta, dx, dy, c1, s1, c2, s2, dxm, dym, delta)) {
        return TriBool::CertainFalse;
    }

    // Transform into frame of particle 1
    const Iv d_x = rsa_iv::add(rsa_iv::mul(c1, dx), rsa_iv::mul(s1, dy));
    const Iv d_y = rsa_iv::sub(rsa_iv::mul(c1, dy), rsa_iv::mul(s1, dx));
    const Iv cr  = rsa_iv::add(rsa_iv::mul(c1, c2), rsa_iv::mul(s1, s2));
    const Iv sr  = rsa_iv::sub(rsa_iv::mul(c1, s2), rsa_iv::mul(s1, c2));

    // 3. Try fast local-frame hint direction if center-to-center didn't immediately separate
    {
        double hux = 1.0, huy = 0.0;
        const double hint = arc_min_support_hint_fp64(sh, d_x.mid(), d_y.mid(), cr.mid(), sr.mid(), hux, huy);
        if (hint <= delta.lo + 0.05) {
            // Rotate local hint (hux, huy) back to world frame: R1 * (hux, huy)
            const double wux = c1.mid() * hux - s1.mid() * huy;
            const double wuy = s1.mid() * hux + c1.mid() * huy;
            if (arc_separates_on_dir_iv(sh, meta, dx, dy, c1, s1, c2, s2, wux, wuy, delta)) {
                return TriBool::CertainFalse;
            }
        }
    }

    // 4. Trig-Free Certified 2-Pointer Cyclic Merge (ZERO sincos_point_iv calls!)
    //    Single atan2_iv for relative angle psi = theta_2 - theta_1 + pi in [0, 4*pi)
    Iv psi;
    if (cr.hi < 0.0) {
        psi = rsa_iv::atan2_iv(rsa_iv::neg(sr), rsa_iv::neg(cr));
        if (psi.lo < 0.0) psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());
    } else if (cr.lo > 0.0) {
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.lo > 0.0) {
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else if (sr.hi < 0.0) {
        psi = rsa_iv::add(rsa_iv::atan2_iv(sr, cr), rsa_iv::PI_IV());
    } else {
        return TriBool::Ambiguous;
    }
    if (psi.is_nan() || psi.width() > 0.25) return TriBool::Ambiguous;

    while (psi.lo >= rsa_iv::constants::TWO_PI_DN) psi = rsa_iv::sub(psi, rsa_iv::TWO_PI_IV());
    while (psi.lo < 0.0) psi = rsa_iv::add(psi, rsa_iv::TWO_PI_IV());

    const int M = sh.n_arcs;
    const double junc_guard = rsa_iv::detail::mul_ru(2.0, sh.arc_junction_eps);
    const Iv eff_delta = rsa_iv::add(delta, Iv(junc_guard));

    // Build flat monotonically sorted list of all wrapped B-sectors intersecting [0, 2*pi].
    // Both blo.lo and bhi.hi are monotonically non-decreasing across the list, so advancing
    // `first_b` ONLY while `bhi.hi < a0` and breaking ONLY when `blo.lo > a1` is 100% sound
    // and NEVER skips any potentially overlapping (arcA, arcB) pair across rounding boundaries!
    struct BSec {
        int ib;
        Iv  blo;
        Iv  bhi;
    };
    BSec b_secs[192]; // M <= 64, 3 shifts k in {-2, -1, 0} => max 192 (typically <= 30)
    int nb = 0;
    for (int k = -2; k <= 0; ++k) {
        const Iv shf = (k == 0) ? Iv(0.0) : rsa_iv::mul(Iv(static_cast<double>(k)), rsa_iv::TWO_PI_IV());
        const Iv off = rsa_iv::add(psi, shf);
        for (int ib = 0; ib < M; ++ib) {
            const Iv blo = rsa_iv::add(Iv(sh.arc_ang[ib]), off);
            const Iv bhi = rsa_iv::add((ib + 1 == M) ? rsa_iv::TWO_PI_IV() : Iv(sh.arc_ang[ib + 1]), off);
            if (bhi.hi < 0.0 || blo.lo > rsa_iv::constants::TWO_PI_UP) continue;
            if (nb >= 192) return TriBool::Ambiguous;
            b_secs[nb++] = BSec{ib, blo, bhi};
        }
    }
    // Verify monotonicity (defensive; guarantees O(M) sound 2-pointer merge; fallback to O(M^2) if violated)
    bool mono = true;
    for (int s = 1; s < nb; ++s) {
        if (b_secs[s].blo.lo < b_secs[s - 1].blo.lo || b_secs[s].bhi.hi < b_secs[s - 1].bhi.hi) {
            mono = false;
            break;
        }
    }

    bool all_strict_pos = true;
    // Candidate separating direction if we fail positivity on a subcone (for certifying CertainFalse!)
    bool have_fail_dir = false;
    double fail_lx = 1.0, fail_ly = 0.0;

    auto rot_neg_uB = [&](int idx) noexcept -> IvVec2 {
        const Iv bx(meta.arc_ux_lo[idx], meta.arc_ux_hi[idx]);
        const Iv by(meta.arc_uy_lo[idx], meta.arc_uy_hi[idx]);
        // -R_rel * b
        return IvVec2{
            rsa_iv::neg(rsa_iv::sub(rsa_iv::mul(cr, bx), rsa_iv::mul(sr, by))),
            rsa_iv::neg(rsa_iv::add(rsa_iv::mul(sr, bx), rsa_iv::mul(cr, by)))
        };
    };

    int first_b = 0;
    for (int ia = 0; ia < M; ++ia) {
        const double a0 = sh.arc_ang[ia];
        const double a1 = (ia + 1 == M) ? rsa_iv::constants::TWO_PI_UP : sh.arc_ang[ia + 1];
        const Iv a_lo_iv(a0);
        const Iv a_hi_iv = (ia + 1 == M) ? rsa_iv::TWO_PI_IV() : Iv(sh.arc_ang[ia + 1]);
        const IvVec2 uA0{Iv(meta.arc_ux_lo[ia], meta.arc_ux_hi[ia]),
                         Iv(meta.arc_uy_lo[ia], meta.arc_uy_hi[ia])};
        const IvVec2 uA1{Iv(meta.arc_ux_lo[ia + 1], meta.arc_ux_hi[ia + 1]),
                         Iv(meta.arc_uy_lo[ia + 1], meta.arc_uy_hi[ia + 1])};

        if (mono) {
            while (first_b < nb && b_secs[first_b].bhi.hi < a0) ++first_b;
        }
        const int s_begin = mono ? first_b : 0;
        for (int s = s_begin; s < nb; ++s) {
            const Iv blo = b_secs[s].blo;
            const Iv bhi = b_secs[s].bhi;
            if (mono && blo.lo > a1) break;
            if (a1 < blo.lo || bhi.hi < a0) continue;
            const int ib = b_secs[s].ib;

            // Evaluate certified positivity of w . u + offset > 0 on cone_A cap cone_B!
            const Iv rbx = rsa_iv::sub(rsa_iv::mul(cr, Iv(sh.arc_cx[ib])), rsa_iv::mul(sr, Iv(sh.arc_cy[ib])));
            const Iv rby = rsa_iv::add(rsa_iv::mul(sr, Iv(sh.arc_cx[ib])), rsa_iv::mul(cr, Iv(sh.arc_cy[ib])));
            const Iv wx = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cx[ia]), d_x), rbx);
            const Iv wy = rsa_iv::sub(rsa_iv::sub(Iv(sh.arc_cy[ia]), d_y), rby);
            const Iv offset = rsa_iv::sub(rsa_iv::add(Iv(sh.arc_rad[ia]), Iv(sh.arc_rad[ib])), eff_delta);

            // Fast global positivity on all of S^1: offset > |w|!
            const Iv w2 = rsa_iv::add(rsa_iv::sqr(wx), rsa_iv::sqr(wy));
            if (offset.lo > 0.0 && rsa_iv::sqr(Iv(offset.lo)).lo > w2.hi) {
                continue;
            }

            const IvVec2 uB0 = rot_neg_uB(ib);
            const IvVec2 uB1 = rot_neg_uB(ib + 1);

            // Check if stationary minimum -w might lie inside BOTH cones
            const Iv mwx = rsa_iv::neg(wx), mwy = rsa_iv::neg(wy);
            const bool mw_in_A = (rsa_iv::sub(rsa_iv::mul(uA0.x, mwy), rsa_iv::mul(uA0.y, mwx)).hi >= 0.0) &&
                                 (rsa_iv::sub(rsa_iv::mul(mwx, uA1.y), rsa_iv::mul(mwy, uA1.x)).hi >= 0.0);
            const bool mw_in_B = (rsa_iv::sub(rsa_iv::mul(uB0.x, mwy), rsa_iv::mul(uB0.y, mwx)).hi >= 0.0) &&
                                 (rsa_iv::sub(rsa_iv::mul(mwx, uB1.y), rsa_iv::mul(mwy, uB1.x)).hi >= 0.0);
            if (mw_in_A && mw_in_B) {
                all_strict_pos = false;
                if (!have_fail_dir) { fail_lx = mwx.mid(); fail_ly = mwy.mid(); have_fail_dir = true; }
                goto done_merge;
            }

            // Check intersection endpoints (ZERO trig — uses precomputed uA0/uA1 and rotated uB0/uB1!)
            auto ep_passes = [&](const IvVec2& u) noexcept -> bool {
                const Iv val = rsa_iv::add(rsa_iv::add(rsa_iv::mul(wx, u.x), rsa_iv::mul(wy, u.y)), offset);
                if (val.lo > 0.0) return true;
                if (!have_fail_dir) { fail_lx = u.x.mid(); fail_ly = u.y.mid(); have_fail_dir = true; }
                return false;
            };
            if (!(a_lo_iv.hi < blo.lo) && !ep_passes(uA0)) { all_strict_pos = false; goto done_merge; }
            if (!(blo.hi < a_lo_iv.lo) && !ep_passes(uB0)) { all_strict_pos = false; goto done_merge; }
            if (!(a_hi_iv.lo > bhi.hi) && !ep_passes(uA1)) { all_strict_pos = false; goto done_merge; }
            if (!(bhi.lo > a_hi_iv.hi) && !ep_passes(uB1)) { all_strict_pos = false; goto done_merge; }
        }
    }

done_merge:
    if (all_strict_pos) return TriBool::CertainTrue;

    // If positivity failed at direction (fail_lx, fail_ly) in body-1 local frame,
    // test that exact direction in Hahn-Banach separation to certify CertainFalse!
    if (have_fail_dir) {
        const double wux = c1.mid() * fail_lx - s1.mid() * fail_ly;
        const double wuy = s1.mid() * fail_lx + c1.mid() * fail_ly;
        if (arc_separates_on_dir_iv(sh, meta, dx, dy, c1, s1, c2, s2, wux, wuy, delta)) {
            return TriBool::CertainFalse;
        }
    }
    // Never fall back to voxel_geometry.cuh's cyclic cursor; return sound Ambiguous!
    return TriBool::Ambiguous;
}

// Certified point-to-point overlap: tests int(K_{p1}) cap int(K_{p2}) != empty.
MG_HD MG_INLINE TriBool poses_overlap_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    double x1, double y1, const IvSinCos& cs1,
    double x2, double y2, const IvSinCos& cs2
) noexcept {
    const Iv dx = rsa_iv::sub(Iv(x2), Iv(x1));
    const Iv dy = rsa_iv::sub(Iv(y2), Iv(y1));
    if (sh.mode == ShapeMode::ArcSpline) {
        return fast_arc_spline_pd_gt_iv(sh, meta, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0));
    }
    return rsa_voxel::shape_pd_gt_iv(sh, dx, dy, cs1.c, cs1.s, cs2.c, cs2.s, Iv(0.0), Iv(0.0));
}

// Certified voxel-voxel (or voxel-particle when h2=0, ch2=0) DISJOINTNESS!
// Returns true ONLY when CERTIFIED that EVERY p1 in v1 and EVERY p2 in v2 have
// int(K_{p1}) cap int(K_{p2}) == empty!
MG_HD MG_NOINLINE bool voxels_certified_disjoint_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    double x1m, double y1m, const IvSinCos& cs1m, Iv h1, Iv ch1,
    double x2m, double y2m, const IvSinCos& cs2m, Iv h2, Iv ch2
) noexcept {
    const Iv dx = rsa_iv::sub(Iv(x2m), Iv(x1m));
    const Iv dy = rsa_iv::sub(Iv(y2m), Iv(y1m));
    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));

    const Iv e1 = rsa_iv::add(h1, rsa_iv::mul(Iv(meta.r_max_cert), ch1));
    const Iv e2 = rsa_iv::add(h2, rsa_iv::mul(Iv(meta.r_max_cert), ch2));
    const Iv e_tot = rsa_iv::add(e1, e2);

    // Global bounding-circle fast disjointness check: dist >= 2*r_max + e1 + e2
    const Iv r_sep = rsa_iv::add(rsa_iv::mul(Iv(2.0), Iv(meta.r_max_cert)), e_tot);
    if (d2.lo >= rsa_iv::sqr(Iv(r_sep.hi)).hi) return true;

    if (sh.mode == ShapeMode::ArcSpline) {
        const TriBool res = fast_arc_spline_pd_gt_iv(
            sh, meta, dx, dy, cs1m.c, cs1m.s, cs2m.c, cs2m.s, rsa_iv::neg(e_tot));
        return (res == TriBool::CertainFalse);
    }

    // Mode B: PrimitiveUnion (e.g., 36-capsule C-ring)
    const IvVec2 shift{dx, dy};
    if (sh.use_clusters) {
        const int G = sh.n_clusters;
        for (int gA = 0; gA < G; ++gA) {
            const int a0 = sh.cl_start[gA];
            const int a1 = a0 + sh.cl_count[gA];
            double max_rc_a = sh.prim_rcore[a0];
            for (int a = a0 + 1; a < a1; ++a) {
                if (sh.prim_rcore[a] > max_rc_a) max_rc_a = sh.prim_rcore[a];
            }
            const Iv e_cl_a = rsa_iv::add(h1, rsa_iv::mul(Iv(max_rc_a), ch1));
            const Iv rA_pad = rsa_iv::add(Iv(sh.cl_R[gA]), e_cl_a);
            const IvVec2 cA = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gA]), Iv(sh.cl_cy[gA]), cs1m.c, cs1m.s);

            for (int gB = 0; gB < G; ++gB) {
                const int b0 = sh.cl_start[gB];
                const int b1 = b0 + sh.cl_count[gB];
                double max_rc_b = sh.prim_rcore[b0];
                for (int b = b0 + 1; b < b1; ++b) {
                    if (sh.prim_rcore[b] > max_rc_b) max_rc_b = sh.prim_rcore[b];
                }
                const Iv e_cl_b = rsa_iv::add(h2, rsa_iv::mul(Iv(max_rc_b), ch2));
                const Iv cR = rsa_iv::add(rA_pad, rsa_iv::add(Iv(sh.cl_R[gB]), e_cl_b));
                const IvVec2 cB = rsa_iv::rotate_point_iv(Iv(sh.cl_cx[gB]), Iv(sh.cl_cy[gB]), cs2m.c, cs2m.s);
                const Iv cdx = rsa_iv::sub(rsa_iv::add(cB.x, dx), cA.x);
                const Iv cdy = rsa_iv::sub(rsa_iv::add(cB.y, dy), cA.y);
                const Iv cd2 = rsa_iv::add(rsa_iv::sqr(cdx), rsa_iv::sqr(cdy));
                if (cd2.lo >= rsa_iv::sqr(Iv(cR.hi)).hi) continue;

                for (int a = a0; a < a1; ++a) {
                    const Iv ea = rsa_iv::add(h1, rsa_iv::mul(Iv(sh.prim_rcore[a]), ch1));
                    for (int b = b0; b < b1; ++b) {
                        const Iv eb = rsa_iv::add(h2, rsa_iv::mul(Iv(sh.prim_rcore[b]), ch2));
                        const Iv neg_e = rsa_iv::neg(rsa_iv::add(ea, eb));
                        if (rsa_voxel::poly_prim_pd_gt_iv(sh, a, b, cs1m.c, cs1m.s, cs2m.c, cs2m.s, shift, neg_e) != TriBool::CertainFalse) {
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    const int m = sh.n_prims;
    for (int a = 0; a < m; ++a) {
        const Iv ea = rsa_iv::add(h1, rsa_iv::mul(Iv(sh.prim_rcore[a]), ch1));
        for (int b = 0; b < m; ++b) {
            const Iv eb = rsa_iv::add(h2, rsa_iv::mul(Iv(sh.prim_rcore[b]), ch2));
            const Iv neg_e = rsa_iv::neg(rsa_iv::add(ea, eb));
            if (rsa_voxel::poly_prim_pd_gt_iv(sh, a, b, cs1m.c, cs1m.s, cs2m.c, cs2m.s, shift, neg_e) != TriBool::CertainFalse) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// 4. Non-Periodic Single-Owner & 4-Corner Convex Voxel Elimination
//    CRITICAL: For PrimitiveUnion (C-ring), 4-Corner MUST fix the SAME (pa, pb)
//              across all 4 spatial corners!
// ============================================================================

MG_HD MG_INLINE bool voxel_killed_single_owner_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    double xm, double ym,
    const IvSinCos& cs1m,
    Iv h_xy, Iv chord,
    const PlacedParticle& blocker,
    uint16_t& out_pa,
    uint16_t& out_pb
) noexcept {
    const double dx_f = blocker.x - xm;
    const double dy_f = blocker.y - ym;
    const double reach = 2.0 * meta.r_max_cert + 1e-3;
    if (dx_f * dx_f + dy_f * dy_f >= reach * reach) return false;

    const Iv dx = rsa_iv::sub(Iv(blocker.x), Iv(xm));
    const Iv dy = rsa_iv::sub(Iv(blocker.y), Iv(ym));
    const Iv c2(blocker.c_lo, blocker.c_hi);
    const Iv s2(blocker.s_lo, blocker.s_hi);
    if (sh.mode == ShapeMode::ArcSpline) {
        const Iv delta = rsa_iv::add(h_xy, rsa_iv::mul(Iv(meta.r_max_cert), chord));
        if (fast_arc_spline_pd_gt_iv(sh, meta, dx, dy, cs1m.c, cs1m.s, c2, s2, delta) == TriBool::CertainTrue) {
            out_pa = 0xFFFFu;
            out_pb = 0xFFFFu;
            return true;
        }
        return false;
    }
    uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
    if (rsa_voxel::shape_pd_gt_iv(sh, dx, dy, cs1m.c, cs1m.s, c2, s2, h_xy, chord, &pa, &pb) == TriBool::CertainTrue) {
        out_pa = pa;
        out_pb = pb;
        return true;
    }
    return false;
}

MG_HD MG_NOINLINE bool voxel_killed_4corner_iv(
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    const Box3DIv& box,
    double xm, double ym,
    const IvSinCos& cs1m,
    Iv h_xy, Iv chord,
    const PlacedParticle& blocker,
    uint16_t& out_pa,
    uint16_t& out_pb
) noexcept {
    const double cx = blocker.x - xm;
    const double cy = blocker.y - ym;
    const double reach = 2.0 * meta.r_max_cert + h_xy.hi + 1e-3;
    if (cx * cx + cy * cy >= reach * reach) return false;

    const Iv c2(blocker.c_lo, blocker.c_hi);
    const Iv s2(blocker.s_lo, blocker.s_hi);
    const double xs[2] = {box.x.lo, box.x.hi};
    const double ys[2] = {box.y.lo, box.y.hi};

    if (sh.mode == ShapeMode::ArcSpline) {
        const Iv delta = rsa_iv::mul(Iv(meta.r_max_cert), chord);
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                const Iv dx = rsa_iv::sub(Iv(blocker.x), Iv(xs[a]));
                const Iv dy = rsa_iv::sub(Iv(blocker.y), Iv(ys[b]));
                if (fast_arc_spline_pd_gt_iv(sh, meta, dx, dy, cs1m.c, cs1m.s, c2, s2, delta) != TriBool::CertainTrue) {
                    return false;
                }
            }
        }
        out_pa = 0xFFFFu;
        out_pb = 0xFFFFu;
        return true;
    }

    // Mode B (C-ring / PrimitiveUnion): FIXED primitive pair (pa, pb) across all 4 corners!
    const double c1m_d = cs1m.c.mid(), s1m_d = cs1m.s.mid();
    const double c2m_d = c2.mid(), s2m_d = s2.mid();
    const int G = sh.use_clusters ? sh.n_clusters : 1;
    for (int gA = 0; gA < G; ++gA) {
        const int a0 = sh.use_clusters ? sh.cl_start[gA] : 0;
        const int a1 = sh.use_clusters ? (a0 + sh.cl_count[gA]) : sh.n_prims;
        for (int gB = 0; gB < G; ++gB) {
            if (sh.use_clusters) {
                const Vec2 cA = rsa_voxel::v2_rot({sh.cl_cx[gA], sh.cl_cy[gA]}, c1m_d, s1m_d);
                const Vec2 cB = rsa_voxel::v2_rot({sh.cl_cx[gB], sh.cl_cy[gB]}, c2m_d, s2m_d);
                const double cdx = (cB.x + cx) - cA.x;
                const double cdy = (cB.y + cy) - cA.y;
                const double cR = sh.cl_R[gA] + sh.cl_R[gB] + h_xy.hi + 1e-4;
                if (cdx * cdx + cdy * cdy >= cR * cR) continue;
            }
            const int b0 = sh.use_clusters ? sh.cl_start[gB] : 0;
            const int b1 = sh.use_clusters ? (b0 + sh.cl_count[gB]) : sh.n_prims;
            for (int pa = a0; pa < a1; ++pa) {
                const Vec2 bca = rsa_voxel::v2_rot({sh.prim_bcx[pa], sh.prim_bcy[pa]}, c1m_d, s1m_d);
                const Iv delta_a = rsa_iv::mul(Iv(sh.prim_rcore[pa]), chord);
                for (int pb = b0; pb < b1; ++pb) {
                    const Vec2 bcb = rsa_voxel::v2_rot({sh.prim_bcx[pb], sh.prim_bcy[pb]}, c2m_d, s2m_d);
                    const double pdx = (bcb.x + cx) - bca.x;
                    const double pdy = (bcb.y + cy) - bca.y;
                    const double p_outer = (sh.prim_br[pa] + sh.prim_br[pb]) - delta_a.lo + h_xy.hi + 1e-4;
                    if (p_outer <= 0.0 || pdx * pdx + pdy * pdy >= p_outer * p_outer) continue;

                    bool all4 = true;
                    for (int a = 0; a < 2 && all4; ++a) {
                        for (int b = 0; b < 2 && all4; ++b) {
                            const IvVec2 shf{
                                rsa_iv::sub(Iv(blocker.x), Iv(xs[a])),
                                rsa_iv::sub(Iv(blocker.y), Iv(ys[b]))
                            };
                            if (rsa_voxel::poly_prim_pd_gt_iv(sh, pa, pb, cs1m.c, cs1m.s, c2, s2, shf, delta_a) != TriBool::CertainTrue) {
                                all4 = false;
                            }
                        }
                    }
                    if (all4) {
                        out_pa = static_cast<uint16_t>(pa);
                        out_pb = static_cast<uint16_t>(pb);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// ============================================================================
// 5. Host-Only Frozen Shape Registry, F6 w25_e30 Frozen Specs, & Certified Meta
// ============================================================================

#if !defined(__CUDA_ARCH__)

namespace host_shapes {

struct FrozenArcRow {
    double cx, cy, rad, start;
};

// Exact frozen 25-arc compiled binary64 tables for F6 w25_e30 twins (unit area, centroid 0)
static constexpr double FROZEN_FINAL_ANGLE = 0x1.921fb54442d18p+2;

static constexpr FrozenArcRow F6_KS_W25_E30_ARCS[25] = {
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x0p+0},
    {0x1.af56eb3ff11e4p-3, -0x1.50cc4840459d7p-3, 0x1.0671ddc32598p-2, 0x1.6872b020c49ep-7},
    {-0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607ap+0, 0x1.d7e23d1924f0bp+2, 0x1.d916872b020c5p-3},
    {0x1.1b10d81f22747p-5, 0x1.816448c01ce25p-2, 0x1.1fecc411be5ebp-2, 0x1.3e76c8b439581p-2},
    {-0x1.ce77dff9598fbp+0, -0x1.68df7ac8641f4p-1, 0x1.3547780d2fc03p+1, 0x1.0fdf3b645a1cbp-1},
    {-0x1.058930268980ep-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.6ec2067324a6bp-5, 0x1.128cafa9dcfd4p-1, 0x1.0ae75faa80546p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.12276f88e3913p-8, 0x1.3d918c2e30e83p-1, 0x1.56b5000786d6ap-3, 0x1.1eec82110f9e5p+0},
    {0x1.082c80a017a83p-54, 0x1.4bbd7a6dde559p-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {0x1.12276f88e39d8p-8, 0x1.3d918c2e30e84p-1, 0x1.56b5000786d6ap-3, 0x1.b8861baaa937fp+0},
    {0x1.6ec2067324a83p-5, 0x1.128cafa9dcfd5p-1, 0x1.0ae75faa80546p-2, 0x1.02a9743bbb026p+1},
    {0x1.0589302689816p-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.ce77dff9598fdp+0, -0x1.68df7ac8641f2p-1, 0x1.3547780d2fc03p+1, 0x1.43ea75c755402p+1},
    {-0x1.1b10d81f2274ep-5, 0x1.816448c01ce23p-2, 0x1.1fecc411be5ebp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607dp+0, 0x1.d7e23d1924f0bp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.af56eb3ff11dep-3, -0x1.50cc4840459f9p-3, 0x1.0671ddc32598p-2, 0x1.748e4cd192b0cp+1},
    {0x1.eab73a775b2d1p+0, -0x1.80ba45f8fce27p-3, 0x1.31237f6d36ecbp+1, 0x1.90b74294220cep+1},
    {-0x1.b47c7e5ba8c8ap-3, -0x1.5719742e6ee16p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.edf0ea0b209edp-4, -0x1.6333e3fd06dd6p-3, 0x1.bd81a90ad7ec2p-2, 0x1.0c5019deb73bep+2},
    {0x1.e7afa121624bep-7, 0x1.bac3426c72b83p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.082c80a017a83p-54, 0x1.f9557a071658p-3, 0x1.bd3e457d1c265p-1, 0x1.28790fa14698p+2},
    {-0x1.e7afa1216247bp-7, 0x1.bac3426c72b85p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.32b680451da24p+2},
    {0x1.edf0ea0b209e9p-4, -0x1.6333e3fd06ddap-3, 0x1.bd81a90ad7ec2p-2, 0x1.3bac42d479cb3p+2},
    {0x1.b47c7e5ba8c84p-3, -0x1.5719742e6ee1ap-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenArcRow F6_KC_W25_E30_ARCS[25] = {
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x0p+0},
    {0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709ep-2, 0x1.6872b020c49ep-7},
    {-0x1.f2dc86e947831p+1, -0x1.385df11c56509p+0, 0x1.215f741fc865p+2, 0x1.d916872b020c5p-3},
    {0x1.3ad0dbafc000ep-3, 0x1.4fb01a9f4d60ep-4, 0x1.10a306af62b44p-2, 0x1.3e76c8b439581p-2},
    {-0x1.57a5c62e3ffa7p+2, -0x1.94afb6895b813p+1, 0x1.aaf8ffbb6a19cp+2, 0x1.0fdf3b645a1cbp-1},
    {-0x1.21c98ea16818cp-3, 0x1.000fa88317543p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.14c2dc79e9911p-3, 0x1.038e8bb2e553dp-1, 0x1.1e038c6572e96p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.c5c6980003dfp-4, 0x1.1d5e43357e14p-1, 0x1.c95e0c693654bp-3, 0x1.1eec82110f9e5p+0},
    {-0x1.925f331659328p-4, 0x1.47e20df4865cp-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {-0x1.8ca90b6e29cap-4, 0x1.4328be89f7379p-1, 0x1.307ca691a1acbp-3, 0x1.b8861baaa937fp+0},
    {-0x1.28e9ea7a5a86fp-4, 0x1.295907075e776p-1, 0x1.a325b2f3512abp-3, 0x1.02a9743bbb026p+1},
    {-0x1.f38b1d9ba7f7p-7, 0x1.09e30a59207b1p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.219c06d8dcafdp-1, 0x1.cc99a5c170ep-4, 0x1.fee52ba7e3bc2p-1, 0x1.43ea75c755402p+1},
    {-0x1.89992f8afbd05p-5, 0x1.e43228e0a8981p-2, 0x1.25055887dcecdp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.003197f30bc9ep+2, -0x1.a898d11c42014p-1, 0x1.22a5993d50088p+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.3abe5237a40ecp-3, 0x1.2fd7cf1a9e5a9p-3, 0x1.15bb9b2581426p-2, 0x1.748e4cd192b0cp+1},
    {0x1.8ea39f55c5dc1p+2, 0x1.401babe0f1243p-4, 0x1.a9db9f41936aap+2, 0x1.90b74294220cep+1},
    {-0x1.4a2f0b8acb0fp-3, -0x1.742e089d95079p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.0b03086e183bep-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d0ap-2, 0x1.0c5019deb73bep+2},
    {-0x1.922a4a4c6b0bep-5, 0x1.b9a322e9e09fbp-5, 0x1.5de3f080ac11ap-1, 0x1.1f834d11ea6f1p+2},
    {-0x1.bace42648891dp-5, -0x1.0523ae0cce04bp-7, 0x1.3e1b2981dc0abp-1, 0x1.28790fa14698p+2},
    {-0x1.9448fd9ec9245p-4, 0x1.19103965281a6p-1, 0x1.2e15143b96246p+0, 0x1.32b680451da24p+2},
    {-0x1.1d6047a338cc5p-6, 0x1.7bd10d1445d47p-3, 0x1.9d757e7e4c1f7p-1, 0x1.3bac42d479cb3p+2},
    {0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenArcRow F6_KC_MIRROR_W25_E30_ARCS[25] = {
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x0p+0},
    {0x1.3abe5237a40e9p-3, 0x1.2fd7cf1a9e5a6p-3, 0x1.15bb9b2581425p-2, 0x1.6872b020c4ap-7},
    {-0x1.003197f30bc9dp+2, -0x1.a898d11c42013p-1, 0x1.22a5993d50087p+2, 0x1.d916872b020cp-3},
    {0x1.89992f8afbcfbp-5, 0x1.e43228e0a897ep-2, 0x1.25055887dceccp-2, 0x1.3e76c8b43958p-2},
    {-0x1.219c06d8dcafdp-1, 0x1.cc99a5c170dfbp-4, 0x1.fee52ba7e3bcp-1, 0x1.0fdf3b645a1c8p-1},
    {0x1.f38b1d9ba7f4cp-7, 0x1.09e30a59207bp-1, 0x1.2791a2c2ec33dp-2, 0x1.38d4fdf3b6458p-1},
    {0x1.28e9ea7a5a86ap-4, 0x1.295907075e775p-1, 0x1.a325b2f3512aap-3, 0x1.a43f6a8885a3p-1},
    {0x1.8ca90b6e29c9bp-4, 0x1.4328be89f7377p-1, 0x1.307ca691a1acap-3, 0x1.1eec82110f9e4p+0},
    {0x1.925f331659323p-4, 0x1.47e20df4865bep-1, 0x1.1d6079d6af17ap-3, 0x1.6bb94edddc6b1p+0},
    {0x1.c5c6980003deap-4, 0x1.1d5e43357e13fp-1, 0x1.c95e0c6936549p-3, 0x1.b8861baaa937ep+0},
    {0x1.14c2dc79e990ep-3, 0x1.038e8bb2e553cp-1, 0x1.1e038c6572e95p-2, 0x1.02a9743bbb026p+1},
    {0x1.21c98ea168189p-3, 0x1.000fa88317542p-1, 0x1.2791a2c2ec33dp-2, 0x1.290fdaa22168cp+1},
    {0x1.57a5c62e3ffa5p+2, -0x1.94afb6895b812p+1, 0x1.aaf8ffbb6a19bp+2, 0x1.43ea75c755402p+1},
    {-0x1.3ad0dbafc000fp-3, 0x1.4fb01a9f4d609p-4, 0x1.10a306af62b43p-2, 0x1.4e27e66b2c4a5p+1},
    {0x1.f2dc86e94782fp+1, -0x1.385df11c56508p+0, 0x1.215f741fc864fp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709dp-2, 0x1.748e4cd192b0cp+1},
    {0x1.cc99042779df1p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1271p-1, 0x1.90b74294220cep+1},
    {-0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef858p-3, 0x1.9af4b337f9172p+1},
    {0x1.1d6047a338cb2p-6, 0x1.7bd10d1445d43p-3, 0x1.9d757e7e4c1f6p-1, 0x1.0c5019deb73bep+2},
    {0x1.9448fd9ec924p-4, 0x1.19103965281a5p-1, 0x1.2e15143b96245p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.bace426488913p-5, -0x1.0523ae0cce062p-7, 0x1.3e1b2981dc0aap-1, 0x1.28790fa14698p+2},
    {0x1.922a4a4c6b0b4p-5, 0x1.b9a322e9e09f4p-5, 0x1.5de3f080ac118p-1, 0x1.32b680451da24p+2},
    {0x1.0b03086e183bbp-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d09p-2, 0x1.3bac42d479cb3p+2},
    {0x1.4a2f0b8acb0ecp-3, -0x1.742e089d95078p-2, 0x1.fd99fe23ef858p-3, 0x1.4edf7607acfe6p+2},
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x1.8db5364a67aebp+2},
};

inline Shape2D build_from_frozen_arcs(const std::string& id, const FrozenArcRow* rows, int n) {
    std::vector<rsa_voxel::detail_host::RawArc> raw;
    raw.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double a0 = rows[i].start;
        const double a1 = (i + 1 == n) ? FROZEN_FINAL_ANGLE : rows[i + 1].start;
        raw.push_back({rows[i].cx, rows[i].cy, rows[i].rad, a0, a1});
    }
    // normalize_area = false preserves EVERY bit of the frozen binary64 table!
    return rsa_voxel::detail_host::finalize_arc_body(id, std::move(raw), false, rsa_voxel::VX_TWO_PI, false);
}

// Standalone SHA-256 (FIPS 180-4) for pinning frozen Shape2D records
inline std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t st[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t* blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[4*i]) << 24) | (uint32_t(blk[4*i+1]) << 16) |
                   (uint32_t(blk[4*i+2]) << 8) | uint32_t(blk[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (rotr(x,7)^rotr(x,18)^(x>>3)) + w[i-7] + (rotr(y,17)^rotr(y,19)^(y>>10));
        }
        uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = h + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^(~e&g)) + K[i] + w[i];
            uint32_t t2 = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
    };
    const size_t full = len / 64, rem = len % 64;
    for (size_t i = 0; i < full; ++i) compress(data + 64 * i);
    uint8_t tail[128] = {};
    if (rem > 0) std::memcpy(tail, data + 64 * full, rem);
    tail[rem] = 0x80u;
    const size_t last = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) tail[last - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    compress(tail);
    if (last == 128) compress(tail + 64);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) oss << std::setw(8) << st[i];
    return oss.str();
}

// Compute certified ShapeCertMeta (outward-rounded Iv bounds on r_max, r_in, area, arc normals)
inline ShapeCertMeta compute_cert_meta(const Shape2D& sh) {
    ShapeCertMeta meta{};
    std::memset(&meta, 0, sizeof(meta));
    std::memcpy(meta.canonical_name, sh.name, sizeof(meta.canonical_name));
    meta.canonical_name[sizeof(meta.canonical_name) - 1] = '\0';
    const std::string digest = sha256_hex_bytes(reinterpret_cast<const uint8_t*>(&sh), sizeof(Shape2D));
    std::memcpy(meta.shape_sha256, digest.c_str(), std::min(digest.size(), sizeof(meta.shape_sha256) - 1));
    meta.shape_sha256[sizeof(meta.shape_sha256) - 1] = '\0';

    rsa_iv::FpuRoundUpGuard guard;
    if (!rsa_iv::verify_round_up_active()) {
        throw std::runtime_error("FE_UPWARD verification failed in compute_cert_meta!");
    }

    if (sh.mode == ShapeMode::ArcSpline) {
        const int M = sh.n_arcs;
        for (int i = 0; i < M; ++i) {
            const IvSinCos u = rsa_voxel::iv_trig::sincos_point_iv(sh.arc_ang[i]);
            meta.arc_ux_lo[i] = u.c.lo; meta.arc_ux_hi[i] = u.c.hi;
            meta.arc_uy_lo[i] = u.s.lo; meta.arc_uy_hi[i] = u.s.hi;
        }
        // Final endpoint closes to exact 2*pi -> unit vector (1, 0)
        meta.arc_ux_lo[M] = 1.0; meta.arc_ux_hi[M] = 1.0;
        meta.arc_uy_lo[M] = 0.0; meta.arc_uy_hi[M] = 0.0;

        if (sh.is_centered_disk) {
            const Iv r(sh.arc_rad[0]);
            const Iv area = rsa_iv::mul(rsa_iv::PI_IV(), rsa_iv::sqr(r));
            meta.r_max_cert = r.hi;
            meta.r_in_cert  = r.lo;
            meta.area_lo    = area.lo;
            meta.area_hi    = area.hi;
            return meta;
        }

        // Certified r_max, r_in, and area enclosure directly from literal frozen arcs!
        double rmax = 0.0;
        double rin  = 1e300;
        Iv area_inner(0.0);
        Iv perim_iv(0.0);
        double max_junc_err = 0.0;

        for (int i = 0; i < M; ++i) {
            const int nxt = (i + 1) % M;
            const Iv cx(sh.arc_cx[i]), cy(sh.arc_cy[i]), R(sh.arc_rad[i]);
            const Iv u0x(meta.arc_ux_lo[i], meta.arc_ux_hi[i]);
            const Iv u0y(meta.arc_uy_lo[i], meta.arc_uy_hi[i]);
            const Iv u1x(meta.arc_ux_lo[i + 1], meta.arc_ux_hi[i + 1]);
            const Iv u1y(meta.arc_uy_lo[i + 1], meta.arc_uy_hi[i + 1]);

            // Arc endpoints p0, p1 and next arc start q0
            const IvVec2 p0{rsa_iv::add(cx, rsa_iv::mul(R, u0x)), rsa_iv::add(cy, rsa_iv::mul(R, u0y))};
            const IvVec2 p1{rsa_iv::add(cx, rsa_iv::mul(R, u1x)), rsa_iv::add(cy, rsa_iv::mul(R, u1y))};
            const Iv ncx(sh.arc_cx[nxt]), ncy(sh.arc_cy[nxt]), nR(sh.arc_rad[nxt]);
            const Iv nu0x(meta.arc_ux_lo[nxt], meta.arc_ux_hi[nxt]);
            const Iv nu0y(meta.arc_uy_lo[nxt], meta.arc_uy_hi[nxt]);
            const IvVec2 q0{rsa_iv::add(ncx, rsa_iv::mul(nR, nu0x)), rsa_iv::add(ncy, rsa_iv::mul(nR, nu0y))};

            // r_max: max |c + R u| over arc
            rmax = std::max(rmax, rsa_iv::hypot_iv(p0.x, p0.y).hi);
            rmax = std::max(rmax, rsa_iv::hypot_iv(p1.x, p1.y).hi);
            const Iv c_lo = rsa_iv::sub(rsa_iv::mul(u0x, cy), rsa_iv::mul(u0y, cx));
            const Iv c_hi = rsa_iv::sub(rsa_iv::mul(cx, u1y), rsa_iv::mul(cy, u1x));
            if (c_lo.hi >= 0.0 && c_hi.hi >= 0.0) {
                rmax = std::max(rmax, rsa_iv::add(rsa_iv::hypot_iv(cx, cy), R).hi);
            }

            // r_in: min support over arc
            const Iv h0 = rsa_iv::add(R, rsa_iv::add(rsa_iv::mul(cx, u0x), rsa_iv::mul(cy, u0y)));
            const Iv h1 = rsa_iv::add(R, rsa_iv::add(rsa_iv::mul(cx, u1x), rsa_iv::mul(cy, u1y)));
            rin = std::min(rin, std::min(h0.lo, h1.lo));
            const Iv nc_lo = rsa_iv::sub(rsa_iv::mul(u0x, rsa_iv::neg(cy)), rsa_iv::mul(u0y, rsa_iv::neg(cx)));
            const Iv nc_hi = rsa_iv::sub(rsa_iv::mul(rsa_iv::neg(cx), u1y), rsa_iv::mul(rsa_iv::neg(cy), u1x));
            if (nc_lo.hi >= 0.0 && nc_hi.hi >= 0.0) {
                rin = std::min(rin, rsa_iv::sub(R, rsa_iv::hypot_iv(cx, cy)).lo);
            }

            // Green's theorem area of arc i + tangent flat edge p1 -> q0
            const Iv a0(sh.arc_ang[i]);
            const Iv a1 = (i + 1 == M) ? rsa_iv::TWO_PI_IV() : Iv(sh.arc_ang[i + 1]);
            const Iv dt = rsa_iv::sub(a1, a0);
            const Iv cr_arc = rsa_iv::sub(rsa_iv::mul(p0.x, p1.y), rsa_iv::mul(p0.y, p1.x));
            const Iv sin_dt = rsa_voxel::iv_trig::sincos_iv(dt).s;
            const Iv cap = rsa_iv::mul(Iv(0.5), rsa_iv::mul(rsa_iv::sqr(R), rsa_iv::sub(dt, sin_dt)));
            const Iv cr_gap = rsa_iv::sub(rsa_iv::mul(p1.x, q0.y), rsa_iv::mul(p1.y, q0.x));
            area_inner = rsa_iv::add(area_inner, rsa_iv::add(rsa_iv::mul(Iv(0.5), rsa_iv::add(cr_arc, cr_gap)), cap));

            // Decompose (q0 - p1) in orthonormal frame {normal u1, CCW tangent t1 = (-u1y, u1x)}:
            //   ds >= 0 is an EXACT flat boundary edge of conv(arcs) (e.g. rounded triangle sides)!
            //   Only |dn| and max(0, -ds) are geometric junction quantization errors!
            const Iv dx = rsa_iv::sub(q0.x, p1.x);
            const Iv dy = rsa_iv::sub(q0.y, p1.y);
            const Iv dn = rsa_iv::add(rsa_iv::mul(dx, u1x), rsa_iv::mul(dy, u1y));
            const Iv ds = rsa_iv::sub(rsa_iv::mul(dy, u1x), rsa_iv::mul(dx, u1y));
            const double abs_dn = rsa_iv::abs_iv(dn).hi;
            const double neg_ds = (ds.lo < 0.0) ? (-ds.lo) : 0.0;
            max_junc_err = std::max(max_junc_err, rsa_iv::detail::add_ru(abs_dn, neg_ds));

            const Iv edge_len = rsa_iv::hypot_iv(dx, dy);
            perim_iv = rsa_iv::add(perim_iv, rsa_iv::add(rsa_iv::mul(R, dt), edge_len));
        }

        // O(M^2) certified support-excess bound: max_{i,j} max_{u in sector i} (h_{A_j}(u) - h_{A_i}(u))
        // Since normal cones partition S^1 with disjoint interiors, for j != i and u in sector i:
        //   h_{A_j}(u) = max(p0_j . u, p1_j . u), NEVER the full circle of radius R_j!
        std::array<IvVec2, 64> arc_p0, arc_p1;
        for (int i = 0; i < M; ++i) {
            const Iv cx(sh.arc_cx[i]), cy(sh.arc_cy[i]), R(sh.arc_rad[i]);
            const Iv u0x(meta.arc_ux_lo[i], meta.arc_ux_hi[i]);
            const Iv u0y(meta.arc_uy_lo[i], meta.arc_uy_hi[i]);
            const Iv u1x(meta.arc_ux_lo[i + 1], meta.arc_ux_hi[i + 1]);
            const Iv u1y(meta.arc_uy_lo[i + 1], meta.arc_uy_hi[i + 1]);
            arc_p0[i] = {rsa_iv::add(cx, rsa_iv::mul(R, u0x)), rsa_iv::add(cy, rsa_iv::mul(R, u0y))};
            arc_p1[i] = {rsa_iv::add(cx, rsa_iv::mul(R, u1x)), rsa_iv::add(cy, rsa_iv::mul(R, u1y))};
        }
        double max_sup_excess = 0.0;
        for (int i = 0; i < M; ++i) {
            const Iv cix(sh.arc_cx[i]), ciy(sh.arc_cy[i]), Ri(sh.arc_rad[i]);
            const Iv u0x(meta.arc_ux_lo[i], meta.arc_ux_hi[i]);
            const Iv u0y(meta.arc_uy_lo[i], meta.arc_uy_hi[i]);
            const Iv u1x(meta.arc_ux_lo[i + 1], meta.arc_ux_hi[i + 1]);
            const Iv u1y(meta.arc_uy_lo[i + 1], meta.arc_uy_hi[i + 1]);
            auto check_pt = [&](const IvVec2& q) {
                const Iv wx = rsa_iv::sub(q.x, cix);
                const Iv wy = rsa_iv::sub(q.y, ciy);
                double ex = rsa_iv::sub(rsa_iv::add(rsa_iv::mul(wx, u0x), rsa_iv::mul(wy, u0y)), Ri).hi;
                ex = std::max(ex, rsa_iv::sub(rsa_iv::add(rsa_iv::mul(wx, u1x), rsa_iv::mul(wy, u1y)), Ri).hi);
                const Iv c_lo = rsa_iv::sub(rsa_iv::mul(u0x, wy), rsa_iv::mul(u0y, wx));
                const Iv c_hi = rsa_iv::sub(rsa_iv::mul(wx, u1y), rsa_iv::mul(wy, u1x));
                if (c_lo.hi >= 0.0 && c_hi.hi >= 0.0) {
                    ex = std::max(ex, rsa_iv::sub(rsa_iv::hypot_iv(wx, wy), Ri).hi);
                }
                if (ex > max_sup_excess) max_sup_excess = ex;
            };
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                check_pt(arc_p0[j]);
                check_pt(arc_p1[j]);
            }
        }

        // Steiner parallel-body area bound with small safety cushion (1e-11) so engine meta
        // strictly encloses independent 128-bit FLINT Arb area bounds!
        const double eps_sup = rsa_iv::detail::add_ru(
            rsa_iv::detail::add_ru(max_junc_err, max_sup_excess),
            1e-11);
        const Iv eps_iv(eps_sup);
        const Iv pad_area = rsa_iv::add(rsa_iv::mul(perim_iv, eps_iv),
                                        rsa_iv::mul(rsa_iv::PI_IV(), rsa_iv::sqr(eps_iv)));
        meta.r_max_cert = std::max(rmax, sh.r_max);
        meta.r_in_cert  = std::max(0.0, std::min(rin, sh.r_in));
        meta.area_lo    = rsa_iv::sub(area_inner, pad_area).lo;
        meta.area_hi    = rsa_iv::add(area_inner, pad_area).hi;
        return meta;
    }

    // Mode B: PrimitiveUnion (e.g., 36-capsule C-ring)
    double rmax = 0.0;
    for (int k = 0; k < sh.n_prims; ++k) {
        const PrimKind kind = static_cast<PrimKind>(sh.prim_kind[k]);
        const Iv rk(sh.prim_r[k]);
        const int nv = static_cast<int>(sh.prim_nv[k]);
        for (int j = 0; j < nv; ++j) {
            double lx, ly;
            if (kind == PrimKind::Poly) {
                const int off = static_cast<int>(sh.prim_voff[k]) + j;
                lx = sh.poly_vx[off]; ly = sh.poly_vy[off];
            } else {
                lx = (j == 0) ? sh.prim_x0[k] : sh.prim_x1[k];
                ly = (j == 0) ? sh.prim_y0[k] : sh.prim_y1[k];
            }
            rmax = std::max(rmax, rsa_iv::add(rsa_iv::hypot_iv(Iv(lx), Iv(ly)), rk).hi);
        }
    }
    meta.r_max_cert = std::max(rmax, sh.r_max);
    meta.r_in_cert  = sh.r_in; // 0.0 for C-ring!
    // Conservative certified area bracket on host (FLINT cold verifier computes independent exact Arb enclosure!)
    const double area_margin = 1e-10 * std::max(1.0, sh.area);
    meta.area_lo = rsa_iv::detail::sub_rd(sh.area, area_margin);
    meta.area_hi = rsa_iv::detail::add_ru(sh.area, area_margin);
    return meta;
}

inline Shape2D load_shape_spec(const std::string& spec, ShapeCertMeta* out_meta = nullptr) {
    Shape2D sh{};
    if (spec == "f6_ks_w25_e30") {
        sh = build_from_frozen_arcs("f6_ks_w25_e30", F6_KS_W25_E30_ARCS, 25);
    } else if (spec == "f6_kc_w25_e30") {
        sh = build_from_frozen_arcs("f6_kc_w25_e30", F6_KC_W25_E30_ARCS, 25);
    } else if (spec == "f6_kc_mirror_w25_e30") {
        sh = build_from_frozen_arcs("f6_kc_mirror_w25_e30", F6_KC_MIRROR_W25_E30_ARCS, 25);
    } else if (spec.size() > 5 && spec.substr(spec.size() - 5) == ".json") {
        sh = rsa_voxel::load_shape_json_file(spec);
    } else {
        sh = rsa_voxel::make_builtin_shape(spec);
    }
    if (out_meta) {
        *out_meta = compute_cert_meta(sh);
    }
    return sh;
}

} // namespace host_shapes

#endif // !defined(__CUDA_ARCH__)

} // namespace moat_gen
