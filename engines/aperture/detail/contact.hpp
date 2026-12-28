#pragma once

#include "shape.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace keyhole_rsa {

// ============================================================================
// Compact Stack-Allocated Rotated Pose & Placed Particle (Zero Heap Allocs!)
// ============================================================================

struct RotatedPose {
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
    // Continuous C-Arc rotated relative geometry:
    Vec2 e0{}; // R*(cos(th+alpha), sin(th+alpha)) = rot((xm, +e1y), ct, st)
    Vec2 e1{}; // R*(cos(th-alpha), sin(th-alpha)) = rot((xm, -e1y), ct, st)
    // Square C-Frame rotated relative centers (axes are simply u0=(ct,st), u1=(-st,ct)):
    std::array<Vec2, 5> rc{};
};

inline void build_rotated_pose(const KeyholeShape& sh, double theta, RotatedPose& out) noexcept {
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    out.theta = theta;
    out.ct = ct;
    out.st = st;
    if (sh.kind == ShapeKind::ContinuousCArc) {
        out.e0 = {sh.xm * ct - sh.e1y * st, sh.xm * st + sh.e1y * ct};
        out.e1 = {sh.xm * ct + sh.e1y * st, sh.xm * st - sh.e1y * ct};
    } else {
        for (int i = 0; i < 5; ++i) {
            out.rc[i] = rot(sh.rects[i].c, ct, st);
        }
    }
}

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    RotatedPose pose{};
};

// ============================================================================
// Exact O(1) Trig-Free Circular-Arc Euclidean Distance & Collision Kernel
// (with 80-bit long double cancellation-free fallback for borderline & small-d)
// ============================================================================

struct Vec2L {
    long double x = 0.0L;
    long double y = 0.0L;
};

inline long double dot_ld(Vec2L a, Vec2L b) noexcept { return a.x * b.x + a.y * b.y; }
inline long double norm2_ld(Vec2L a) noexcept { return a.x * a.x + a.y * a.y; }

// Cancellation-free 80-bit endpoint-to-arc squared distance:
// a_pt lies on source circle (||a_pt|| == R), s_vec is target_center - source_center,
// so point relative to target center is w = a_pt - s_vec, and
// ||w|| - R = (||s_vec||^2 - 2*(a_pt . s_vec)) / (||w|| + R) (ZERO R^2 - R^2 cancellation!).
inline long double point_to_arc_dist2_ld(
    Vec2L a_pt, Vec2L s_vec, Vec2L m_other, Vec2L e0_other, Vec2L e1_other,
    long double R, long double ca, Vec2L* out_closest = nullptr
) noexcept {
    const Vec2L d0v{(a_pt.x - e0_other.x) - s_vec.x, (a_pt.y - e0_other.y) - s_vec.y};
    const Vec2L d1v{(a_pt.x - e1_other.x) - s_vec.x, (a_pt.y - e1_other.y) - s_vec.y};
    long double best = norm2_ld(d0v);
    Vec2L best_pt = e0_other;
    const long double d1 = norm2_ld(d1v);
    if (d1 < best) {
        best = d1;
        best_pt = e1_other;
    }
    const Vec2L w{a_pt.x - s_vec.x, a_pt.y - s_vec.y};
    const long double rw = std::hypot(w.x, w.y);
    if (rw > 0.0L) {
        if (dot_ld(w, m_other) <= rw * ca) {
            const long double num = norm2_ld(s_vec) - 2.0L * dot_ld(a_pt, s_vec);
            const long double diff = num / (rw + R);
            const long double dr2 = diff * diff;
            if (dr2 < best) {
                best = dr2;
                best_pt = {(R / rw) * w.x, (R / rw) * w.y};
            }
        }
    }
    if (out_closest) *out_closest = best_pt;
    return best;
}

// 80-bit long double exact arc-arc distance (handles borderline grazing & arbitrarily small d > 0 stably)
inline long double exact_arc_arc_dist_ld(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2L sh_l,
    long double* out_pd_ld = nullptr,
    Vec2* out_pa = nullptr,
    Vec2* out_pb = nullptr
) noexcept {
    const long double R = sh.R_phys_ld;
    const long double sx = sh_l.x;
    const long double sy = sh_l.y;
    const bool is_zero = (sx == 0.0L && sy == 0.0L);
    const long double d = is_zero ? 0.0L : std::hypot(sx, sy);
    const long double d2 = d * d;

    if (sh.closed) {
        if (d <= 2.0L * R) {
            if (out_pa && out_pb) {
                if (!is_zero) {
                    const long double ux = sx / d, uy = sy / d;
                    const long double h = 0.5L * std::sqrt(std::max(0.0L, (2.0L * R - d) * (2.0L * R + d)));
                    const Vec2 p{static_cast<double>(0.5L * sx - h * uy), static_cast<double>(0.5L * sy + h * ux)};
                    *out_pa = p;
                    *out_pb = p;
                } else {
                    *out_pa = {sh.R_phys, 0.0};
                    *out_pb = {sh.R_phys, 0.0};
                }
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
        const long double dist = d - 2.0L * R;
        if (out_pa && out_pb) {
            const long double ux = sx / d, uy = sy / d;
            *out_pa = {static_cast<double>(R * ux), static_cast<double>(R * uy)};
            *out_pb = {static_cast<double>(sx - R * ux), static_cast<double>(sy - R * uy)};
        }
        if (out_pd_ld) *out_pd_ld = sh.two_r_ld - dist;
        return dist;
    }

    const long double t1 = static_cast<long double>(a.theta);
    const long double t2 = static_cast<long double>(b.theta);
    const long double ct1 = std::cos(t1), st1 = std::sin(t1);
    const long double ct2 = std::cos(t2), st2 = std::sin(t2);
    const Vec2L m1{ct1, st1};
    const Vec2L m2{ct2, st2};
    const long double ca = sh.cos_alpha_ld;
    const long double xm = sh.xm_ld;
    const long double e1y = sh.e1y_ld;
    const Vec2L a_e0{xm * ct1 - e1y * st1, xm * st1 + e1y * ct1};
    const Vec2L a_e1{xm * ct1 + e1y * st1, xm * st1 - e1y * ct1};
    const Vec2L b_e0{xm * ct2 - e1y * st2, xm * st2 + e1y * ct2};
    const Vec2L b_e1{xm * ct2 + e1y * st2, xm * st2 - e1y * ct2};

    // 1. Circle-circle intersections: concentric branch ONLY when literally sx == 0 && sy == 0!
    if (is_zero) {
        if (dot_ld(a_e0, m2) <= xm) {
            if (out_pa && out_pb) {
                *out_pa = {static_cast<double>(a_e0.x), static_cast<double>(a_e0.y)};
                *out_pb = *out_pa;
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
        if (dot_ld(b_e0, m1) <= xm) {
            if (out_pa && out_pb) {
                *out_pa = {static_cast<double>(b_e0.x), static_cast<double>(b_e0.y)};
                *out_pb = *out_pa;
            }
            if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
            return 0.0L;
        }
    } else if (d <= 2.0L * R) {
        const long double ux = sx / d, uy = sy / d;
        const long double h = 0.5L * std::sqrt(std::max(0.0L, (2.0L * R - d) * (2.0L * R + d)));
        const long double px_perp = -h * uy, py_perp = h * ux;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const long double s = static_cast<long double>(sgn);
            const Vec2L p{0.5L * sx + s * px_perp, 0.5L * sy + s * py_perp};
            const Vec2L q{-0.5L * sx + s * px_perp, -0.5L * sy + s * py_perp};
            if (dot_ld(p, m1) <= xm && dot_ld(q, m2) <= xm) {
                if (out_pa && out_pb) {
                    const Vec2 pt{static_cast<double>(p.x), static_cast<double>(p.y)};
                    *out_pa = pt;
                    *out_pb = pt;
                }
                if (out_pd_ld) *out_pd_ld = sh.two_r_ld;
                return 0.0L;
            }
        }
    }

    // 2. Four endpoint-to-arc distances (zero R^2 - R^2 cancellation!)
    long double best = std::numeric_limits<long double>::infinity();
    Vec2L best_pa = a_e0;
    Vec2L best_pb{sx + b_e0.x, sy + b_e0.y};
    auto try_ep = [&](Vec2L pa_c, Vec2L pb_c, long double cand) noexcept {
        if (cand < best) { best = cand; best_pa = pa_c; best_pb = pb_c; }
    };

    Vec2L tmp{};
    const Vec2L neg_sh{-sx, -sy};
    long double dd = point_to_arc_dist2_ld(a_e0, sh_l, m2, b_e0, b_e1, R, ca, &tmp);
    try_ep(a_e0, {sx + tmp.x, sy + tmp.y}, dd);

    dd = point_to_arc_dist2_ld(a_e1, sh_l, m2, b_e0, b_e1, R, ca, &tmp);
    try_ep(a_e1, {sx + tmp.x, sy + tmp.y}, dd);

    dd = point_to_arc_dist2_ld(b_e0, neg_sh, m1, a_e0, a_e1, R, ca, &tmp);
    try_ep(tmp, {sx + b_e0.x, sy + b_e0.y}, dd);

    dd = point_to_arc_dist2_ld(b_e1, neg_sh, m1, a_e0, a_e1, R, ca, &tmp);
    try_ep(tmp, {sx + b_e1.x, sy + b_e1.y}, dd);

    // 3. Collinear interior-interior critical points for ANY nonzero shift
    if (!is_zero) {
        const Vec2L u{sx / d, sy / d};
        const long double u_m1 = dot_ld(u, m1);
        const long double u_m2 = dot_ld(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);

        if (a_pos && b_neg) {
            const long double diff = d - 2.0L * R;
            try_ep({R * u.x, R * u.y}, {sx - R * u.x, sy - R * u.y}, diff * diff);
        }
        if (a_pos && b_pos) {
            try_ep({R * u.x, R * u.y}, {sx + R * u.x, sy + R * u.y}, d2);
        }
        if (a_neg && b_neg) {
            try_ep({-R * u.x, -R * u.y}, {sx - R * u.x, sy - R * u.y}, d2);
        }
    }

    if (out_pa && out_pb) {
        *out_pa = {static_cast<double>(best_pa.x), static_cast<double>(best_pa.y)};
        *out_pb = {static_cast<double>(best_pb.x), static_cast<double>(best_pb.y)};
    }
    const long double dist = std::sqrt(std::max(0.0L, best));
    if (out_pd_ld) *out_pd_ld = sh.two_r_ld - dist;
    return dist;
}

// Closest squared distance from point w (relative to arc center) to arc (m, e0, e1, R, cos_alpha)
inline double point_to_arc_dist2(
    Vec2 w, Vec2 m, Vec2 e0, Vec2 e1, double R, double cos_alpha, Vec2* out_closest = nullptr
) noexcept {
    const double d0 = norm2(w - e0);
    const double d1 = norm2(w - e1);
    double best = d0;
    Vec2 best_pt = e0;
    if (d1 < best) {
        best = d1;
        best_pt = e1;
    }
    const double rw2 = norm2(w);
    if (rw2 > 0.0) {
        const double rw = std::sqrt(rw2);
        if (dot(w, m) <= rw * cos_alpha) {
            const double diff = rw - R;
            const double dr2 = diff * diff;
            if (dr2 < best) {
                best = dr2;
                best_pt = (R / rw) * w;
            }
        }
    }
    if (out_closest) *out_closest = best_pt;
    return best;
}

// Exact O(1) Euclidean distance between Arc A (center (0,0), pose a) and Arc B (center shift, pose b).
// Optionally accepts exact unsubtracted long-double shift `exact_shift_ld` so borderline/small-d
// fallbacks NEVER lose sub-ULP coordinate differences from double subtraction!
inline double exact_arc_arc_dist(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    Vec2* out_pa = nullptr,
    Vec2* out_pb = nullptr,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    const double R = sh.R_phys;
    const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
    auto get_sh_l = [&]() noexcept -> Vec2L {
        return exact_shift_ld ? *exact_shift_ld
                              : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
    };

    // Route concentric, subnormal, and near-concentric displacements (< 1e-5*R) straight to 80-bit
    // long double using std::hypot — completely immune to double d^2 underflow (e.g. dx = 1e-162)!
    if (max_abs < 1e-5 * R) {
        return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
    }

    const double d2 = norm2(shift);
    const double d = std::sqrt(d2);

    if (sh.closed) {
        if (d <= 2.0 * R) {
            if (out_pa && out_pb) {
                const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
                const Vec2 p{0.5 * shift.x - (h / d) * shift.y, 0.5 * shift.y + (h / d) * shift.x};
                *out_pa = p;
                *out_pb = p;
            }
            return 0.0;
        }
        const double dist = d - 2.0 * R;
        if (std::abs(dist - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
            return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
        }
        if (out_pa && out_pb) {
            const Vec2 u = (1.0 / d) * shift;
            *out_pa = R * u;
            *out_pb = shift - R * u;
        }
        return dist;
    }

    const Vec2 m1{a.ct, a.st};
    const Vec2 m2{b.ct, b.st};
    const double ca = sh.cos_alpha;
    const double xm = sh.xm;

    // 1. Circle-circle intersections (d >= 1e-5*R > 0 guaranteed here)
    if (d <= 2.0 * R) {
        const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
        const double k = h / d;
        const Vec2 perp{-k * shift.y, k * shift.x};
        const Vec2 mid = 0.5 * shift;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q = p - shift;
            if (dot(p, m1) <= xm && dot(q, m2) <= xm) {
                if (out_pa && out_pb) { *out_pa = p; *out_pb = p; }
                return 0.0;
            }
        }
    }

    // 2. Four endpoint-to-arc distances
    double best = std::numeric_limits<double>::infinity();
    Vec2 best_pa = a.e0;
    Vec2 best_pb = shift + b.e0;

    auto try_ep = [&](Vec2 pa_cand, Vec2 pb_cand, double cand_d2) noexcept {
        if (cand_d2 < best) {
            best = cand_d2;
            best_pa = pa_cand;
            best_pb = pb_cand;
        }
    };

    Vec2 tmp{};
    double dd = point_to_arc_dist2(a.e0 - shift, m2, b.e0, b.e1, R, ca, &tmp);
    try_ep(a.e0, shift + tmp, dd);

    dd = point_to_arc_dist2(a.e1 - shift, m2, b.e0, b.e1, R, ca, &tmp);
    try_ep(a.e1, shift + tmp, dd);

    dd = point_to_arc_dist2(shift + b.e0, m1, a.e0, a.e1, R, ca, &tmp);
    try_ep(tmp, shift + b.e0, dd);

    dd = point_to_arc_dist2(shift + b.e1, m1, a.e0, a.e1, R, ca, &tmp);
    try_ep(tmp, shift + b.e1, dd);

    // 3. Collinear interior-interior critical points along line O1-O2
    {
        const Vec2 u = (1.0 / d) * shift;
        const double u_m1 = dot(u, m1);
        const double u_m2 = dot(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);

        if (a_pos && b_neg) {
            const double diff = d - 2.0 * R;
            try_ep(R * u, shift - R * u, diff * diff);
        }
        if (a_pos && b_pos) {
            try_ep(R * u, shift + R * u, d2);
        }
        if (a_neg && b_neg) {
            try_ep(-R * u, shift - R * u, d2);
        }
    }

    const double dist = std::sqrt(std::max(0.0, best));
    if (std::abs(dist - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
        return static_cast<double>(exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), nullptr, out_pa, out_pb));
    }
    if (out_pa && out_pb) {
        *out_pa = best_pa;
        *out_pb = best_pb;
    }
    return dist;
}

// Fast boolean overlap test for continuous_c_arc (outward-guarded fast-reject + 80-bit exact fallback!)
inline bool arcs_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    const double d2 = norm2(shift);
    if (d2 > sh.r_pair_safe2) return false;
    const double R = sh.R_phys;
    const double border_tol = roundoff(128.0 * sh.r_max);
    auto get_sh_l = [&]() noexcept -> Vec2L {
        return exact_shift_ld ? *exact_shift_ld
                              : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
    };

    if (sh.closed) {
        const double d_lo = std::max(0.0, 2.0 * sh.r_max - border_tol);
        if (d2 < d_lo * d_lo) return true;
        const Vec2L sh_l = get_sh_l();
        return std::hypot(sh_l.x, sh_l.y) < 2.0L * (sh.R_phys_ld + sh.r_phys_ld);
    }

    const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
    if (max_abs < 1e-5 * R) {
        return exact_arc_arc_dist_ld(sh, a, b, get_sh_l()) < sh.two_r_ld;
    }

    const double d = std::sqrt(d2);
    const Vec2 m1{a.ct, a.st};
    const Vec2 m2{b.ct, b.st};
    const double ca = sh.cos_alpha;
    const double xm = sh.xm;
    const double r_hi = sh.two_r + border_tol;
    const double r_lo = std::max(0.0, sh.two_r - border_tol);
    const double thr_hi2 = r_hi * r_hi;
    const double thr_lo2 = r_lo * r_lo;

    // 1. Circle-circle intersection (d >= 1e-5*R > 0 guaranteed here)
    if (d <= 2.0 * R) {
        const double h = 0.5 * std::sqrt(std::max(0.0, (2.0 * R - d) * (2.0 * R + d)));
        const double k = h / d;
        const Vec2 perp{-k * shift.y, k * shift.x};
        const Vec2 mid = 0.5 * shift;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q = p - shift;
            if (dot(p, m1) <= xm && dot(q, m2) <= xm) return true;
        }
    }

    // 2. Endpoints (certify clear overlap immediately; defer borderline band to 80-bit long double!)
    bool borderline = false;
    auto check_d2 = [&](double val2) noexcept -> bool {
        if (val2 < thr_lo2) return true;
        if (val2 <= thr_hi2) borderline = true;
        return false;
    };
    if (check_d2(point_to_arc_dist2(a.e0 - shift, m2, b.e0, b.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(a.e1 - shift, m2, b.e0, b.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(shift + b.e0, m1, a.e0, a.e1, R, ca))) return true;
    if (check_d2(point_to_arc_dist2(shift + b.e1, m1, a.e0, a.e1, R, ca))) return true;

    // 3. Collinear interior-interior critical points
    {
        const Vec2 u = (1.0 / d) * shift;
        const double u_m1 = dot(u, m1);
        const double u_m2 = dot(u, m2);
        const bool a_pos = (u_m1 <= ca);
        const bool a_neg = (-u_m1 <= ca);
        const bool b_pos = (u_m2 <= ca);
        const bool b_neg = (-u_m2 <= ca);
        if (a_pos && b_neg) {
            const double cd = std::abs(d - 2.0 * R);
            if (cd < r_lo) return true;
            if (cd <= r_hi) borderline = true;
        }
        if ((a_pos && b_pos) || (a_neg && b_neg)) {
            if (d < r_lo) return true;
            if (d <= r_hi) borderline = true;
        }
    }
    if (borderline) {
        return exact_arc_arc_dist_ld(sh, a, b, get_sh_l()) < sh.two_r_ld;
    }
    return false;
}

// ============================================================================
// Exact O(1) OBB SAT Penetration Depth & Collision Kernel (`square_c_frame`)
// ============================================================================

// Exact signed penetration depth of two oriented rectangles (>0 strictly overlapping,
// <=0 disjoint with -ret being a conservative lower bound on Euclidean distance).
inline double rect_rect_pd(
    Vec2 ca, double ha0, double ha1, Vec2 u0, Vec2 u1,
    Vec2 cb, double hb0, double hb1, Vec2 v0, Vec2 v1,
    double abs_c, double abs_s
) noexcept {
    const Vec2 d = cb - ca;
    const double m0 = (ha0 + hb0 * abs_c + hb1 * abs_s) - std::abs(dot(d, u0));
    const double m1 = (ha1 + hb0 * abs_s + hb1 * abs_c) - std::abs(dot(d, u1));
    const double m2 = (hb0 + ha0 * abs_c + ha1 * abs_s) - std::abs(dot(d, v0));
    const double m3 = (hb1 + ha0 * abs_s + ha1 * abs_c) - std::abs(dot(d, v1));
    return std::min(std::min(m0, m1), std::min(m2, m3));
}

inline double square_max_pd(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    double best = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const double pd = rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s);
            if (pd > best) best = pd;
        }
    }
    return best;
}

// Conservative anisotropic OBB elimination check for voxel [xc +- hx] x [yc +- hy] x [tc +- ht]:
// Along each fixed SAT unit axis n in {u0(tc), u1(tc), v0, v1}, a translation in [-hx, hx] x [-hy, hy]
// shifts the margin by at most min(hypot(hx, hy), |n.x|*hx + |n.y|*hy), and rotation by <= delta_rot.
inline bool square_aniso_eliminates_voxel(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    double hx, double hy, double h_xy,
    double delta_rot
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    const double t0 = std::min(h_xy, std::abs(u0.x) * hx + std::abs(u0.y) * hy) + delta_rot;
    const double t1 = std::min(h_xy, std::abs(u1.x) * hx + std::abs(u1.y) * hy) + delta_rot;
    const double t2 = std::min(h_xy, std::abs(v0.x) * hx + std::abs(v0.y) * hy) + delta_rot;
    const double t3 = std::min(h_xy, std::abs(v1.x) * hx + std::abs(v1.y) * hy) + delta_rot;

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const Vec2 d = cb - ca;
            const double m0 = (ra.hx + rb.hx * abs_c + rb.hy * abs_s) - std::abs(dot(d, u0));
            if (m0 <= t0) continue;
            const double m1 = (ra.hy + rb.hx * abs_s + rb.hy * abs_c) - std::abs(dot(d, u1));
            if (m1 <= t1) continue;
            const double m2 = (rb.hx + ra.hx * abs_c + ra.hy * abs_s) - std::abs(dot(d, v0));
            if (m2 <= t2) continue;
            const double m3 = (rb.hy + ra.hx * abs_s + ra.hy * abs_c) - std::abs(dot(d, v1));
            if (m3 > t3) return true;
        }
    }
    return false;
}

// Conservative anisotropic OBB certified-valid check (all 25 rectangle pairs strictly separated on all of V)
inline bool square_aniso_certified_valid(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    double hx, double hy, double h_xy,
    double delta_rot
) noexcept {
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);

    const double t0 = std::min(h_xy, std::abs(u0.x) * hx + std::abs(u0.y) * hy) + delta_rot;
    const double t1 = std::min(h_xy, std::abs(u1.x) * hx + std::abs(u1.y) * hy) + delta_rot;
    const double t2 = std::min(h_xy, std::abs(v0.x) * hx + std::abs(v0.y) * hy) + delta_rot;
    const double t3 = std::min(h_xy, std::abs(v1.x) * hx + std::abs(v1.y) * hy) + delta_rot;

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const Vec2 d = cb - ca;
            const double m0 = (ra.hx + rb.hx * abs_c + rb.hy * abs_s) - std::abs(dot(d, u0));
            if (m0 < -t0) continue;
            const double m1 = (ra.hy + rb.hx * abs_s + rb.hy * abs_c) - std::abs(dot(d, u1));
            if (m1 < -t1) continue;
            const double m2 = (rb.hx + ra.hx * abs_c + ra.hy * abs_s) - std::abs(dot(d, v0));
            if (m2 < -t2) continue;
            const double m3 = (rb.hy + ra.hx * abs_s + ra.hy * abs_c) - std::abs(dot(d, v1));
            if (m3 < -t3) continue;
            return false;
        }
    }
    return true;
}

inline bool squares_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift
) noexcept {
    if (norm2(shift) > sh.r_pair_safe2) return false;
    const Vec2 u0{a.ct, a.st};
    const Vec2 u1{-a.st, a.ct};
    const Vec2 v0{b.ct, b.st};
    const Vec2 v1{-b.st, b.ct};
    const double abs_c = std::abs(a.ct * b.ct + a.st * b.st);
    const double abs_s = std::abs(a.ct * b.st - a.st * b.ct);
    const double br_guard = roundoff(16.0 * sh.r_max);

    for (int i = 0; i < 5; ++i) {
        const auto& ra = sh.rects[i];
        const Vec2 ca = a.rc[i];
        for (int j = 0; j < 5; ++j) {
            const auto& rb = sh.rects[j];
            const Vec2 cb = shift + b.rc[j];
            const double br_sum = ra.br + rb.br + br_guard;
            if (norm2(cb - ca) > br_sum * br_sum) continue;
            if (rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s) > 0.0)
                return true;
        }
    }
    return false;
}

// Unified pair interface
inline bool shapes_strictly_overlap(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    if (sh.kind == ShapeKind::ContinuousCArc) {
        return arcs_strictly_overlap(sh, a, b, shift, exact_shift_ld);
    }
    return squares_strictly_overlap(sh, a, b, shift);
}

inline double shapes_max_pd(
    const KeyholeShape& sh,
    const RotatedPose& a,
    const RotatedPose& b,
    Vec2 shift,
    const Vec2L* exact_shift_ld = nullptr
) noexcept {
    if (sh.kind == ShapeKind::ContinuousCArc) {
        const double max_abs = std::max(std::abs(shift.x), std::abs(shift.y));
        auto get_sh_l = [&]() noexcept -> Vec2L {
            return exact_shift_ld ? *exact_shift_ld
                                  : Vec2L{static_cast<long double>(shift.x), static_cast<long double>(shift.y)};
        };
        if (max_abs < 1e-5 * sh.R_phys) {
            long double pd_ld = 0.0L;
            (void)exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), &pd_ld);
            return static_cast<double>(pd_ld);
        }
        const double d = exact_arc_arc_dist(sh, a, b, shift, nullptr, nullptr, exact_shift_ld);
        if (std::abs(d - sh.two_r) <= roundoff(128.0 * sh.r_max)) {
            long double pd_ld = 0.0L;
            (void)exact_arc_arc_dist_ld(sh, a, b, get_sh_l(), &pd_ld);
            return static_cast<double>(pd_ld);
        }
        return sh.two_r - d;
    }
    return square_max_pd(sh, a, b, shift);
}

inline bool is_exact_critical_threshold(const KeyholeShape& sh) noexcept {
    return (sh.kind == ShapeKind::ContinuousCArc && !sh.closed && sh.q == 1.0) ||
           (sh.kind == ShapeKind::SquareCFrame && sh.w == 1.0);
}

} // namespace keyhole_rsa
