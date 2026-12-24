#pragma once

// ============================================================================
// Continuous Polar Fourier Collision & Conservative 3D Voxel Exclusion
//
// Represents a smooth star-shaped planar particle directly by its finite real
// polar Fourier series (no polygon discretization):
//
//   r(phi) = a0 + sum_{k=1}^K (a_k cos(k phi) + b_k sin(k phi)),  phi in [0, 2 pi)
//
// Natural domain of applicability:
//   - Strictly star-shaped Jordan domains: r(phi) > 0 everywhere on [0, 2 pi),
//     certified globally by outward-rounded interval branch-and-bound.
//   - Polar origin stays at (0, 0) so the finite degree-K trigonometric
//     polynomial is exact under area scaling (unit area A = pi*(a0^2 + 0.5*sum(a_k^2+b_k^2))).
//
// Soundness guarantees:
//   - Pure C++20 STL (zero Boost, GMP, OpenMP, CUDA, or Python dependencies).
//   - Outward-rounded IEEE-754 binary64 interval arithmetic (compile with
//     -fno-fast-math -ffp-contract=off).
//   - Pairwise collision returns a 3-valued verdict:
//       Overlap   : certified interior intersection with explicit witness
//       Disjoint  : certified empty interior intersection across all [0, 2 pi)
//       Undecided : exact tangency or sub-tolerance near-tangency with certified
//                   enclosure [f_lo, f_hi] (never fakes a point-sampling verdict).
//   - Conservative 3D voxel exclusion tests whether a single placed particle
//     provably blocks every pose (x2, y2, theta2) in a 3D cell Ix x Iy x Itheta.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_fourier {

inline constexpr double kPi = std::numbers::pi_v<double>;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kHalfPi = 0.5 * kPi;
inline constexpr double kEps = std::numeric_limits<double>::epsilon();
inline constexpr double kMinNorm = std::numeric_limits<double>::min();

// Exact binary64 bracketing intervals for transcendental constants:
// 0x1.921fb54442d18p+1 < pi < 0x1.921fb54442d19p+1 (1 ULP apart).
inline constexpr double kPiLo = 0x1.921fb54442d18p+1;
inline constexpr double kPiHi = 0x1.921fb54442d19p+1;
inline constexpr double kHalfPiLo = 0x1.921fb54442d18p+0;
inline constexpr double kHalfPiHi = 0x1.921fb54442d19p+0;
inline constexpr double kTwoPiLo = 0x1.921fb54442d18p+2;
inline constexpr double kTwoPiHi = 0x1.921fb54442d19p+2;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Pose2D {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
};

struct PolarMode {
    int k = 1;
    double a = 0.0; // cos(k phi)
    double b = 0.0; // sin(k phi)
};

// ---------------------------------------------------------------------------
// Outward-Rounded IEEE-754 Binary64 Interval Arithmetic (no FPU mode flips)
// ---------------------------------------------------------------------------

struct Iv {
    double lo = 0.0;
    double hi = 0.0;

    constexpr Iv() noexcept = default;
    constexpr explicit Iv(double v) noexcept : lo(v), hi(v) {}
    constexpr Iv(double l, double h) noexcept : lo(l), hi(h) {}

    constexpr double mid() const noexcept { return 0.5 * (lo + hi); }
    constexpr double half_width() const noexcept { return 0.5 * (hi - lo); }
    constexpr double width() const noexcept { return hi - lo; }
    constexpr bool contains_zero() const noexcept { return lo <= 0.0 && hi >= 0.0; }
};

inline constexpr Iv kPiIv{kPiLo, kPiHi};
inline constexpr Iv kHalfPiIv{kHalfPiLo, kHalfPiHi};
inline constexpr Iv kTwoPiIv{kTwoPiLo, kTwoPiHi};

namespace iv {

// Conservative outward rounding around an IEEE-754 RN result.
// Elementary ops (+,-,*,/,sqrt) have <= 0.5 ulp error; mult=2 gives 4x safety.
// Libm trig (sin,cos,atan2) has <= 1 ulp in glibc (<= 2 ulp worst case); mult=8 gives 4x-8x safety.
inline double down(double v, double mult = 2.0) noexcept {
    return v - (mult * kEps * std::abs(v) + 4.0 * kMinNorm);
}

inline double up(double v, double mult = 2.0) noexcept {
    return v + (mult * kEps * std::abs(v) + 4.0 * kMinNorm);
}

inline Iv point_outward(double v, double mult = 2.0) noexcept {
    return {down(v, mult), up(v, mult)};
}

inline Iv neg(Iv a) noexcept { return {-a.hi, -a.lo}; }

inline Iv add(Iv a, Iv b) noexcept {
    return {down(a.lo + b.lo), up(a.hi + b.hi)};
}

inline Iv sub(Iv a, Iv b) noexcept {
    return {down(a.lo - b.hi), up(a.hi - b.lo)};
}

inline Iv mul(Iv a, Iv b) noexcept {
    const double p1 = a.lo * b.lo;
    const double p2 = a.lo * b.hi;
    const double p3 = a.hi * b.lo;
    const double p4 = a.hi * b.hi;
    return {down(std::min({p1, p2, p3, p4})), up(std::max({p1, p2, p3, p4}))};
}

inline Iv scale(Iv a, double c) noexcept {
    if (c >= 0.0) return {down(a.lo * c), up(a.hi * c)};
    return {down(a.hi * c), up(a.lo * c)};
}

inline Iv sqr(Iv a) noexcept {
    if (a.lo <= 0.0 && a.hi >= 0.0) {
        const double m = std::max(-a.lo, a.hi);
        return {0.0, up(m * m)};
    }
    const double p1 = a.lo * a.lo;
    const double p2 = a.hi * a.hi;
    return {std::max(0.0, down(std::min(p1, p2))), up(std::max(p1, p2))};
}

inline Iv sqrt_iv(Iv a) noexcept {
    const double l = (a.lo <= 0.0) ? 0.0 : std::max(0.0, down(std::sqrt(a.lo)));
    const double h = (a.hi <= 0.0) ? 0.0 : up(std::sqrt(a.hi));
    return {l, h};
}

// Requires !b.contains_zero()
inline Iv div(Iv a, Iv b) noexcept {
    const double p1 = a.lo / b.lo;
    const double p2 = a.lo / b.hi;
    const double p3 = a.hi / b.lo;
    const double p4 = a.hi / b.hi;
    return {down(std::min({p1, p2, p3, p4})), up(std::max({p1, p2, p3, p4}))};
}

inline Iv intersect(Iv a, Iv b) noexcept {
    const double l = std::max(a.lo, b.lo);
    const double h = std::min(a.hi, b.hi);
    if (l <= h) return {l, h};
    // Empty intersection should never happen for sound enclosures; fall back conservatively to union
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}

inline Iv hull(Iv a, Iv b) noexcept {
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}

// Conservative reduction of [a.lo, a.hi] by integer multiple of 2*pi into [0, 4*pi)
// accounting for exact binary64 bracketing of 2*pi and rejecting non-finite / huge inputs.
inline bool reduce_to_2pi(Iv a, double& t0, double& t1) noexcept {
    if (!std::isfinite(a.lo) || !std::isfinite(a.hi) || !(a.lo <= a.hi)) return false;
    if (!(a.hi - a.lo < kTwoPiLo)) return false;
    const double n = std::floor(a.lo / kTwoPi);
    if (!std::isfinite(n) || std::abs(n) > 1e7) return false;
    // Exact interval subtraction: a - n * [kTwoPiLo, kTwoPiHi]
    const Iv n_twopi = scale(kTwoPiIv, n);
    const Iv red = sub(a, n_twopi);
    t0 = red.lo;
    t1 = red.hi;
    if (t1 - t0 >= kTwoPiLo) return false;
    if (t0 < 0.0) {
        const Iv shifted = add(Iv(t0, t1), kTwoPiIv);
        t0 = shifted.lo;
        t1 = shifted.hi;
    }
    if (t0 < 0.0 || t1 - t0 >= kTwoPiLo) return false;
    return true;
}

inline bool overlaps_iv(double a0, double a1, Iv target) noexcept {
    return a0 <= target.hi && target.lo <= a1;
}

inline Iv cos_iv(Iv a) noexcept {
    double t0 = 0.0, t1 = 0.0;
    if (!reduce_to_2pi(a, t0, t1)) return {-1.0, 1.0};
    double c0 = std::cos(t0);
    double c1 = std::cos(t1);
    double lo = std::max(-1.0, down(std::min(c0, c1), 8.0));
    double hi = std::min(1.0, up(std::max(c0, c1), 8.0));
    // Maxima of cos at 2*m*pi (exact interval overlap for m = 0, 1, 2)
    for (int m = 0; m <= 2; ++m) {
        if (overlaps_iv(t0, t1, scale(kTwoPiIv, static_cast<double>(m)))) hi = 1.0;
    }
    // Minima of cos at (2*m+1)*pi (exact interval overlap for m = 0, 1)
    for (int m = 0; m <= 1; ++m) {
        if (overlaps_iv(t0, t1, scale(kPiIv, static_cast<double>(2 * m + 1)))) lo = -1.0;
    }
    return {lo, hi};
}

inline Iv sin_iv(Iv a) noexcept {
    double t0 = 0.0, t1 = 0.0;
    if (!reduce_to_2pi(a, t0, t1)) return {-1.0, 1.0};
    double s0 = std::sin(t0);
    double s1 = std::sin(t1);
    double lo = std::max(-1.0, down(std::min(s0, s1), 8.0));
    double hi = std::min(1.0, up(std::max(s0, s1), 8.0));
    // Maxima of sin at (4*m + 1) * pi/2
    for (int m = 0; m <= 1; ++m) {
        if (overlaps_iv(t0, t1, scale(kHalfPiIv, static_cast<double>(4 * m + 1)))) hi = 1.0;
    }
    // Minima of sin at (4*m + 3) * pi/2
    for (int m = 0; m <= 1; ++m) {
        if (overlaps_iv(t0, t1, scale(kHalfPiIv, static_cast<double>(4 * m + 3)))) lo = -1.0;
    }
    return {lo, hi};
}

// Exact outward-rounded atan2 over a rectangle x * y NOT containing (0, 0).
// Returns a continuous angle interval (shifted to [pi/2, 3*pi/2] when straddling the negative x-axis).
inline Iv atan2_iv(Iv y, Iv x) noexcept {
    const bool shift_neg_x = (x.hi < 0.0 && y.lo <= 0.0 && y.hi >= 0.0);
    const std::array<Vec2, 4> corners = {
        Vec2{x.lo, y.lo}, Vec2{x.hi, y.lo}, Vec2{x.hi, y.hi}, Vec2{x.lo, y.hi}
    };
    double amin = std::numeric_limits<double>::infinity();
    double amax = -std::numeric_limits<double>::infinity();
    for (const auto& c : corners) {
        double a = 0.0;
        if (shift_neg_x) {
            a = (c.y == 0.0) ? kPi : std::atan2(c.y, c.x);
            if (a < 0.0) a += kTwoPi;
        } else {
            a = std::atan2(c.y, c.x);
        }
        amin = std::min(amin, a);
        amax = std::max(amax, a);
    }
    return {down(amin, 8.0), up(amax, 8.0)};
}

} // namespace iv

// ---------------------------------------------------------------------------
// Continuous Polar Fourier Shape
// ---------------------------------------------------------------------------

enum class ConvexityStatus {
    StrictlyConvex,
    StrictlyNonconvex,
    BoundaryOrFlat,
};

struct PolarFourierShape {
    std::string id;
    double a0 = 1.0;
    std::vector<PolarMode> modes; // sorted by k >= 1, nonzero amplitudes
    int max_k = 0;

    double raw_area = kPi;
    double area = 1.0;
    double scale_factor = 1.0;
    Vec2 centroid{}; // Exact area centroid in polar-origin local frame (0,0 when symmetry_order >= 2)

    // Certified global radial bounds on [0, 2*pi)
    Iv r_min_iv{};
    Iv r_max_iv{};

    // Exact analytic L_inf derivative bounds: ||r^(m)||_inf <= Lm
    double L1 = 0.0;
    double L2 = 0.0;
    double L3 = 0.0;

    // Exact algebraic rotational symmetry order: 0 = continuous disk, else gcd of active k
    int symmetry_order = 0;
    ConvexityStatus convexity = ConvexityStatus::StrictlyConvex;
    Iv kappa_num_min_iv{};

    double r_min_lo() const noexcept { return r_min_iv.lo; }
    double r_max_hi() const noexcept { return r_max_iv.hi; }
    double theta_period() const noexcept {
        return (symmetry_order <= 1) ? kTwoPi : (kTwoPi / static_cast<double>(symmetry_order));
    }

    // Fast scalar evaluation of r(phi), r'(phi), r''(phi)
    double eval_r(double phi) const noexcept {
        double r = a0;
        for (const auto& m : modes) {
            const double ang = m.k * phi;
            r += m.a * std::cos(ang) + m.b * std::sin(ang);
        }
        return r;
    }

    void eval_r_dr_d2r(double phi, double& r, double& dr, double& d2r) const noexcept {
        r = a0;
        dr = 0.0;
        d2r = 0.0;
        for (const auto& m : modes) {
            const double ang = m.k * phi;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double fk = static_cast<double>(m.k);
            const double term = m.a * c + m.b * s;
            r += term;
            dr += fk * (-m.a * s + m.b * c);
            d2r -= (fk * fk) * term;
        }
    }

    Vec2 boundary_point(double phi) const noexcept {
        const double r = eval_r(phi);
        return {r * std::cos(phi), r * std::sin(phi)};
    }

    Vec2 world_boundary_point(const Pose2D& q, double local_phi) const noexcept {
        const double r = eval_r(local_phi);
        const double ang = local_phi + q.theta;
        return {q.x + r * std::cos(ang), q.y + r * std::sin(ang)};
    }

    // Direct interval evaluation of r(I)
    Iv eval_r_direct_iv(Iv phi) const noexcept {
        Iv res(a0, a0);
        for (const auto& m : modes) {
            const Iv ka = iv::scale(phi, static_cast<double>(m.k));
            const Iv c = iv::cos_iv(ka);
            const Iv s = iv::sin_iv(ka);
            if (m.a != 0.0) res = iv::add(res, iv::scale(c, m.a));
            if (m.b != 0.0) res = iv::add(res, iv::scale(s, m.b));
        }
        return res;
    }

    // Direct interval evaluation of r'(I)
    Iv eval_dr_direct_iv(Iv phi) const noexcept {
        Iv res(0.0, 0.0);
        for (const auto& m : modes) {
            const double fk = static_cast<double>(m.k);
            const Iv ka = iv::scale(phi, fk);
            const Iv c = iv::cos_iv(ka);
            const Iv s = iv::sin_iv(ka);
            if (m.a != 0.0) res = iv::add(res, iv::scale(s, -fk * m.a));
            if (m.b != 0.0) res = iv::add(res, iv::scale(c, fk * m.b));
        }
        return res;
    }

    // Direct interval evaluation of r''(I)
    Iv eval_d2r_direct_iv(Iv phi) const noexcept {
        Iv res(0.0, 0.0);
        for (const auto& m : modes) {
            const double fk = static_cast<double>(m.k);
            const double fk2 = fk * fk;
            const Iv ka = iv::scale(phi, fk);
            const Iv c = iv::cos_iv(ka);
            const Iv s = iv::sin_iv(ka);
            if (m.a != 0.0) res = iv::add(res, iv::scale(c, -fk2 * m.a));
            if (m.b != 0.0) res = iv::add(res, iv::scale(s, -fk2 * m.b));
        }
        return res;
    }

    // Centered-form (mean-value) interval evaluation of r(I), intersected with direct & global bounds
    Iv eval_r_iv(Iv phi) const noexcept {
        const Iv r_dir = eval_r_direct_iv(phi);
        if (modes.empty()) return r_dir;
        const double pm = phi.mid();
        const Iv r_m = eval_r_direct_iv(Iv(pm, pm));
        const Iv dphi = iv::sub(phi, Iv(pm, pm));
        const Iv dr_dir = eval_dr_direct_iv(phi);
        const Iv dr_bnd = iv::intersect(dr_dir, Iv(-L1, L1));
        const Iv r_ctr = iv::add(r_m, iv::mul(dphi, dr_bnd));
        Iv out = iv::intersect(r_dir, r_ctr);
        if (r_min_iv.hi > 0.0 && r_max_iv.hi > 0.0) {
            out = iv::intersect(out, Iv(r_min_iv.lo, r_max_iv.hi));
        }
        return out;
    }

    Iv eval_dr_iv(Iv phi) const noexcept {
        const Iv dr_dir = eval_dr_direct_iv(phi);
        if (modes.empty()) return dr_dir;
        const double pm = phi.mid();
        const Iv dr_m = eval_dr_direct_iv(Iv(pm, pm));
        const Iv dphi = iv::sub(phi, Iv(pm, pm));
        const Iv d2r_bnd = iv::intersect(eval_d2r_direct_iv(phi), Iv(-L2, L2));
        const Iv dr_ctr = iv::add(dr_m, iv::mul(dphi, d2r_bnd));
        return iv::intersect(iv::intersect(dr_dir, dr_ctr), Iv(-L1, L1));
    }

    // Rigorous point-in-interior test in LOCAL frame: returns enclosure of r(atan2(y,x)) - hypot(x,y)
    Iv local_signed_margin_iv(Iv x, Iv y) const noexcept {
        const Iv d2 = iv::add(iv::sqr(x), iv::sqr(y));
        const Iv d = iv::sqrt_iv(d2);
        if (x.contains_zero() && y.contains_zero()) {
            return iv::sub(Iv(r_min_iv.lo, r_max_iv.hi), d);
        }
        const Iv ang = iv::atan2_iv(y, x);
        const Iv r = eval_r_iv(ang);
        return iv::sub(r, d);
    }
};

namespace detail {

inline int gcd_int(int a, int b) noexcept {
    a = std::abs(a);
    b = std::abs(b);
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Certified 1D global extremum on [0, 2*pi) via interval branch-and-bound.
// Evaluates Fn(Iv) -> Iv enclosure. Finds global min and/or max to target width.
template <class EvalFn>
inline Iv certified_global_min_periodic(EvalFn&& eval_fn, int init_bins, double tol = 1e-11, int max_iters = 4096) {
    struct Node {
        Iv dom;
        Iv val;
        bool operator<(const Node& o) const noexcept { return val.lo > o.val.lo; } // min-heap by val.lo
    };
    std::priority_queue<Node> pq;
    double best_hi = std::numeric_limits<double>::infinity();
    const double h = kTwoPiHi / static_cast<double>(init_bins);
    for (int i = 0; i < init_bins; ++i) {
        const double a = i * h;
        const double b = (i + 1 == init_bins) ? kTwoPiHi : (i + 1) * h;
        const Iv dom(a, b);
        const Iv v = eval_fn(dom);
        const double m = dom.mid();
        const Iv vm = eval_fn(Iv(m, m));
        best_hi = std::min(best_hi, vm.hi);
        pq.push({dom, v});
    }
    double global_lo = -std::numeric_limits<double>::infinity();
    for (int it = 0; it < max_iters && !pq.empty(); ++it) {
        const Node cur = pq.top();
        pq.pop();
        global_lo = cur.val.lo;
        if (best_hi - global_lo <= tol || cur.dom.width() <= 1e-13) {
            return {global_lo, best_hi};
        }
        const double m = cur.dom.mid();
        for (const Iv child : {Iv(cur.dom.lo, m), Iv(m, cur.dom.hi)}) {
            const Iv cv = eval_fn(child);
            if (cv.lo <= best_hi) {
                const double cm = child.mid();
                best_hi = std::min(best_hi, eval_fn(Iv(cm, cm)).hi);
                pq.push({child, cv});
            }
        }
    }
    if (!pq.empty()) global_lo = pq.top().val.lo;
    return {global_lo, best_hi};
}

} // namespace detail

inline PolarFourierShape make_polar_fourier_shape(
    const std::string& id,
    double a0,
    const std::vector<PolarMode>& raw_modes,
    bool normalize_area = true
) {
    if (!std::isfinite(a0) || !(a0 > 0.0)) {
        throw std::invalid_argument("PolarFourierShape requires finite a0 > 0");
    }
    std::vector<PolarMode> merged;
    for (const auto& m : raw_modes) {
        if (m.k < 1) throw std::invalid_argument("PolarFourierShape mode order k must be >= 1");
        if (!std::isfinite(m.a) || !std::isfinite(m.b)) {
            throw std::invalid_argument("PolarFourierShape mode coefficients must be finite");
        }
        auto it = std::find_if(merged.begin(), merged.end(), [&](const PolarMode& x) { return x.k == m.k; });
        if (it != merged.end()) {
            it->a += m.a;
            it->b += m.b;
        } else {
            merged.push_back(m);
        }
    }
    merged.erase(
        std::remove_if(merged.begin(), merged.end(), [](const PolarMode& m) { return m.a == 0.0 && m.b == 0.0; }),
        merged.end());
    std::sort(merged.begin(), merged.end(), [](const PolarMode& x, const PolarMode& y) { return x.k < y.k; });

    double raw_sum = 0.0;
    for (const auto& m : merged) raw_sum += m.a * m.a + m.b * m.b;
    const double raw_area = kPi * (a0 * a0 + 0.5 * raw_sum);
    if (!std::isfinite(raw_area) || !(raw_area > 0.0)) {
        throw std::invalid_argument("PolarFourierShape area is not positive");
    }

    PolarFourierShape sh;
    sh.id = id.empty() ? "polar_fourier" : id;
    sh.raw_area = raw_area;
    sh.scale_factor = normalize_area ? (1.0 / std::sqrt(raw_area)) : 1.0;
    sh.a0 = a0 * sh.scale_factor;
    sh.modes.reserve(merged.size());
    sh.symmetry_order = 0;
    for (const auto& m : merged) {
        PolarMode nm{m.k, m.a * sh.scale_factor, m.b * sh.scale_factor};
        sh.modes.push_back(nm);
        sh.max_k = std::max(sh.max_k, nm.k);
        sh.symmetry_order = detail::gcd_int(sh.symmetry_order, nm.k);
        const double amp = iv::up(std::hypot(nm.a, nm.b), 4.0);
        const double fk = static_cast<double>(nm.k);
        sh.L1 = iv::up(sh.L1 + iv::up(fk * amp));
        sh.L2 = iv::up(sh.L2 + iv::up(fk * fk * amp));
        sh.L3 = iv::up(sh.L3 + iv::up(fk * fk * fk * amp));
    }
    sh.area = normalize_area ? 1.0 : raw_area;
    // Exact area centroid in polar-origin frame via exact (3*max_k + 4)-point trigonometric quadrature
    if (sh.symmetry_order == 1) {
        const int nq = std::max(16, 3 * sh.max_k + 4);
        double sx = 0.0, sy = 0.0;
        const double dq = kTwoPi / static_cast<double>(nq);
        for (int j = 0; j < nq; ++j) {
            const double phi = j * dq;
            const double rv = sh.eval_r(phi);
            const double r3 = rv * rv * rv;
            sx += r3 * std::cos(phi);
            sy += r3 * std::sin(phi);
        }
        const double fac = (kTwoPi / static_cast<double>(nq)) / (3.0 * sh.area);
        sh.centroid = {sx * fac, sy * fac};
    }

    if (sh.modes.empty()) {
        sh.r_min_iv = iv::point_outward(sh.a0);
        sh.r_max_iv = sh.r_min_iv;
        sh.convexity = ConvexityStatus::StrictlyConvex;
        sh.kappa_num_min_iv = iv::sqr(sh.r_min_iv);
        return sh;
    }

    const int init_bins = std::max(16, 4 * sh.max_k + 8);
    sh.r_min_iv = detail::certified_global_min_periodic(
        [&](Iv dom) { return sh.eval_r_iv(dom); }, init_bins, 1e-11, 4096);
    const Iv neg_rmax = detail::certified_global_min_periodic(
        [&](Iv dom) { return iv::neg(sh.eval_r_iv(dom)); }, init_bins, 1e-11, 4096);
    sh.r_max_iv = iv::neg(neg_rmax);

    if (!(sh.r_min_iv.lo > 0.0)) {
        throw std::invalid_argument(
            "PolarFourierShape '" + sh.id + "' is not certified strictly positive (r_min in [" +
            std::to_string(sh.r_min_iv.lo) + ", " + std::to_string(sh.r_min_iv.hi) + "])");
    }

    // Certify global convexity via signed curvature numerator: r^2 + 2 (r')^2 - r * r''
    sh.kappa_num_min_iv = detail::certified_global_min_periodic(
        [&](Iv dom) {
            const Iv r = sh.eval_r_iv(dom);
            const Iv dr = sh.eval_dr_iv(dom);
            const Iv d2r = iv::intersect(sh.eval_d2r_direct_iv(dom), Iv(-sh.L2, sh.L2));
            return iv::sub(iv::add(iv::sqr(r), iv::scale(iv::sqr(dr), 2.0)), iv::mul(r, d2r));
        },
        init_bins, 1e-10, 4096);
    if (sh.kappa_num_min_iv.lo > 0.0) {
        sh.convexity = ConvexityStatus::StrictlyConvex;
    } else if (sh.kappa_num_min_iv.hi < 0.0) {
        sh.convexity = ConvexityStatus::StrictlyNonconvex;
    } else {
        sh.convexity = ConvexityStatus::BoundaryOrFlat;
    }
    return sh;
}

// ---------------------------------------------------------------------------
// Pairwise Continuous Collision Verdict & Certified Refinement
// ---------------------------------------------------------------------------

enum class Verdict {
    Disjoint,
    Overlap,
    Undecided,
};

enum class CollisionStage {
    BoundingDiskDisjoint,
    InnerDiskOverlap,
    CenterContainmentOverlap,
    CenterRayOverlap,
    CertifiedWitnessOverlap,
    BranchAndBoundDisjoint,
    BranchAndBoundOverlap,
    UndecidedToleranceOrBudget,
};

struct CollisionOptions {
    double eps_angle = 1e-12;
    double eps_func = 1e-13;
    int max_iters = 4096;
    bool enable_fast_witness = true;
};

struct CollisionResult {
    Verdict verdict = Verdict::Undecided;
    CollisionStage stage = CollisionStage::UndecidedToleranceOrBudget;
    Iv max_f_enclosure{};     // Certified enclosure of max_{phi} f_{1->2}(phi) when B&B ran
    double witness_phi = 0.0; // Local angle on P1 (when overlap/best candidate)
    Vec2 witness_world{};     // Witness point in world coordinates (when overlap)
    int interval_evals = 0;
    int subdivisions = 0;
};

namespace detail {

struct LocalPairFrame {
    const PolarFourierShape* s1 = nullptr;
    const PolarFourierShape* s2 = nullptr;
    Pose2D q1{};
    Iv c2x{};
    Iv c2y{};
    Iv dtheta{};
    double c2x_mid = 0.0;
    double c2y_mid = 0.0;
    double dtheta_mid = 0.0;
    double c1_cos = 1.0;
    double c1_sin = 0.0;

    Vec2 local_to_world(Vec2 p) const noexcept {
        return {q1.x + c1_cos * p.x - c1_sin * p.y, q1.y + c1_sin * p.x + c1_cos * p.y};
    }

    // Rigorous point-interval evaluation of f_{1->2}(phi) = r2(atan2(y1-c2y, x1-c2x) - dtheta) - ||gamma1(phi) - c2||
    // Returns false if origin falls inside (dx, dy) (meaning gamma1(phi) hits c2 -> inside P2!).
    bool eval_point_f_df(double phi, Iv& f_out, Iv& df_out, bool& inside_inner_disk) const noexcept {
        inside_inner_disk = false;
        const Iv ph(phi, phi);
        const Iv r1 = s1->eval_r_direct_iv(ph);
        const Iv dr1 = s1->eval_dr_direct_iv(ph);
        const Iv c = iv::cos_iv(ph);
        const Iv s = iv::sin_iv(ph);
        const Iv gx = iv::mul(r1, c);
        const Iv gy = iv::mul(r1, s);
        const Iv dx = iv::sub(gx, c2x);
        const Iv dy = iv::sub(gy, c2y);
        const Iv d2 = iv::add(iv::sqr(dx), iv::sqr(dy));
        const Iv d = iv::sqrt_iv(d2);
        if (d.hi < s2->r_min_lo()) {
            inside_inner_disk = true;
            f_out = iv::sub(Iv(s2->r_min_lo(), s2->r_max_hi()), d);
            df_out = Iv(0.0, 0.0);
            return true;
        }
        if (dx.contains_zero() && dy.contains_zero()) return false;
        const Iv psi2 = iv::sub(iv::atan2_iv(dy, dx), dtheta);
        const Iv r2 = s2->eval_r_iv(psi2);
        f_out = iv::sub(r2, d);

        // Derivative f'(phi) = r2'(psi2) * psi2'(phi) - d'(phi)
        const Iv gpx = iv::sub(iv::mul(dr1, c), iv::mul(r1, s));
        const Iv gpy = iv::add(iv::mul(dr1, s), iv::mul(r1, c));
        const Iv d_prime = iv::div(iv::add(iv::mul(dx, gpx), iv::mul(dy, gpy)), d);
        const Iv psi_prime = iv::div(iv::sub(iv::mul(dx, gpy), iv::mul(dy, gpx)), d2);
        const Iv dr2 = s2->eval_dr_iv(psi2);
        df_out = iv::sub(iv::mul(dr2, psi_prime), d_prime);
        return true;
    }

    // Rigorous interval evaluation of f_{1->2}(I) and f'_{1->2}(I) using mean-value form!
    enum class BoxState {
        PrunedOutsideOuterDisk,
        CertifiedInsideInnerDisk,
        ContainsOriginCenter2,
        Evaluated,
    };

    BoxState eval_interval(Iv dom, Iv& f_out, Iv& df_out) const noexcept {
        const double pm = dom.mid();
        const Iv ph_m(pm, pm);
        const Iv dphi = iv::sub(dom, ph_m);

        // Tight mean-value enclosure of gamma1(I)
        const Iv r1_I = s1->eval_r_iv(dom);
        const Iv dr1_I = s1->eval_dr_iv(dom);
        const Iv c_I = iv::cos_iv(dom);
        const Iv s_I = iv::sin_iv(dom);

        const Iv gpx_I = iv::sub(iv::mul(dr1_I, c_I), iv::mul(r1_I, s_I));
        const Iv gpy_I = iv::add(iv::mul(dr1_I, s_I), iv::mul(r1_I, c_I));

        const Iv r1_m = s1->eval_r_direct_iv(ph_m);
        const Iv c_m = iv::cos_iv(ph_m);
        const Iv s_m = iv::sin_iv(ph_m);
        const Iv gx_m = iv::mul(r1_m, c_m);
        const Iv gy_m = iv::mul(r1_m, s_m);

        const Iv gx_I = iv::intersect(iv::mul(r1_I, c_I), iv::add(gx_m, iv::mul(dphi, gpx_I)));
        const Iv gy_I = iv::intersect(iv::mul(r1_I, s_I), iv::add(gy_m, iv::mul(dphi, gpy_I)));

        const Iv dx = iv::sub(gx_I, c2x);
        const Iv dy = iv::sub(gy_I, c2y);
        const Iv d2 = iv::add(iv::sqr(dx), iv::sqr(dy));
        const Iv d = iv::sqrt_iv(d2);

        if (d.lo >= s2->r_max_hi()) return BoxState::PrunedOutsideOuterDisk;
        if (d.hi < s2->r_min_lo()) {
            f_out = iv::sub(Iv(s2->r_min_lo(), s2->r_max_hi()), d);
            return BoxState::CertifiedInsideInnerDisk;
        }
        if ((dx.contains_zero() && dy.contains_zero()) || d.lo <= 0.0) {
            return BoxState::ContainsOriginCenter2;
        }

        const Iv psi2 = iv::sub(iv::atan2_iv(dy, dx), dtheta);
        const Iv r2_I = s2->eval_r_iv(psi2);
        const Iv f_dir = iv::sub(r2_I, d);

        // Derivative enclosure on I for mean-value tightening & monotonicity pruning
        const Iv d_prime = iv::div(iv::add(iv::mul(dx, gpx_I), iv::mul(dy, gpy_I)), d);
        const Iv psi_prime = iv::div(iv::sub(iv::mul(dx, gpy_I), iv::mul(dy, gpx_I)), d2);
        const Iv dr2_I = s2->eval_dr_iv(psi2);
        df_out = iv::sub(iv::mul(dr2_I, psi_prime), d_prime);

        // Mean-value form around midpoint pm
        Iv f_m{}, df_m{};
        bool mid_inner = false;
        if (eval_point_f_df(pm, f_m, df_m, mid_inner)) {
            if (mid_inner || f_m.lo > 0.0) {
                f_out = f_m;
                return BoxState::CertifiedInsideInnerDisk;
            }
            const Iv f_mv = iv::add(f_m, iv::mul(dphi, df_out));
            f_out = iv::intersect(f_dir, f_mv);
        } else {
            f_out = f_dir;
        }
        return BoxState::Evaluated;
    }

    // Fast scalar f_{1->2}(phi) for heuristic witness search ONLY (never trusted without interval certification!)
    double eval_scalar_f(double phi) const noexcept {
        const double r1 = s1->eval_r(phi);
        const double dx = r1 * std::cos(phi) - c2x_mid;
        const double dy = r1 * std::sin(phi) - c2y_mid;
        const double d = std::hypot(dx, dy);
        if (d <= 1e-15) return s2->r_min_lo();
        return s2->eval_r(std::atan2(dy, dx) - dtheta_mid) - d;
    }
};

inline LocalPairFrame make_local_frame(
    const PolarFourierShape& s1,
    const Pose2D& q1,
    const PolarFourierShape& s2,
    const Pose2D& q2
) noexcept {
    LocalPairFrame f;
    f.s1 = &s1;
    f.s2 = &s2;
    f.q1 = q1;
    const Iv c1 = iv::cos_iv(Iv(q1.theta, q1.theta));
    const Iv s1_iv = iv::sin_iv(Iv(q1.theta, q1.theta));
    const Iv ddx = iv::sub(Iv(q2.x, q2.x), Iv(q1.x, q1.x));
    const Iv ddy = iv::sub(Iv(q2.y, q2.y), Iv(q1.y, q1.y));
    f.c2x = iv::add(iv::mul(c1, ddx), iv::mul(s1_iv, ddy));
    f.c2y = iv::sub(iv::mul(c1, ddy), iv::mul(s1_iv, ddx));
    f.dtheta = iv::sub(Iv(q2.theta, q2.theta), Iv(q1.theta, q1.theta));
    f.c2x_mid = f.c2x.mid();
    f.c2y_mid = f.c2y.mid();
    f.dtheta_mid = f.dtheta.mid();
    f.c1_cos = std::cos(q1.theta);
    f.c1_sin = std::sin(q1.theta);
    return f;
}

} // namespace detail

inline CollisionResult collide_polar_fourier(
    const PolarFourierShape& s1,
    const Pose2D& q1,
    const PolarFourierShape& s2,
    const Pose2D& q2,
    const CollisionOptions& opt = {}
) {
    if (!std::isfinite(q1.x) || !std::isfinite(q1.y) || !std::isfinite(q1.theta) ||
        !std::isfinite(q2.x) || !std::isfinite(q2.y) || !std::isfinite(q2.theta)) {
        throw std::invalid_argument("collide_polar_fourier requires finite poses");
    }
    CollisionResult res;
    const auto fr = detail::make_local_frame(s1, q1, s2, q2);

    const Iv D2 = iv::add(iv::sqr(fr.c2x), iv::sqr(fr.c2y));
    const Iv D = iv::sqrt_iv(D2);

    // Stage 0: O(1) exact bounding-disk & inner-disk screening
    const double sum_rmax_hi = iv::up(s1.r_max_hi() + s2.r_max_hi());
    if (D.lo >= sum_rmax_hi) {
        res.verdict = Verdict::Disjoint;
        res.stage = CollisionStage::BoundingDiskDisjoint;
        res.max_f_enclosure = Iv(iv::down(s1.r_min_lo() + s2.r_min_lo() - D.hi), iv::up(sum_rmax_hi - D.lo));
        return res;
    }
    const double sum_rmin_lo = iv::down(s1.r_min_lo() + s2.r_min_lo());
    if (D.hi < sum_rmin_lo) {
        res.verdict = Verdict::Overlap;
        res.stage = CollisionStage::InnerDiskOverlap;
        const double t = (D.hi > 0.0) ? std::clamp(s1.r_min_lo() / sum_rmin_lo, 0.0, 1.0) : 0.5;
        res.witness_world = {q1.x + t * (q2.x - q1.x), q1.y + t * (q2.y - q1.y)};
        res.max_f_enclosure = Iv(iv::down(sum_rmin_lo - D.hi), iv::up(sum_rmax_hi - D.lo));
        return res;
    }

    // Stage 1: Center containment & center-to-center ray overlap (all certified by interval arithmetic).
    // If (c2x, c2y) contains (0,0) AFTER InnerDiskOverlap failed (D.hi >= sum_rmin_lo), coordinate
    // interval uncertainty exceeds r_min1 + r_min2 -> cannot certify overlap, return Undecided!
    if (fr.c2x.contains_zero() && fr.c2y.contains_zero()) {
        res.verdict = Verdict::Undecided;
        res.stage = CollisionStage::UndecidedToleranceOrBudget;
        res.max_f_enclosure = Iv(iv::down(sum_rmin_lo - D.hi), iv::up(sum_rmax_hi - D.lo));
        return res;
    }

    const Iv alpha_iv = iv::atan2_iv(fr.c2y, fr.c2x);
    const Iv r1_alpha = s1.eval_r_iv(alpha_iv);
    // Check c2 in int(P1)
    if (iv::sub(r1_alpha, D).lo > 0.0) {
        res.verdict = Verdict::Overlap;
        res.stage = CollisionStage::CenterContainmentOverlap;
        res.witness_phi = alpha_iv.mid();
        res.witness_world = {q2.x, q2.y};
        return res;
    }
    // Check c1 in int(P2) using exact bracketing interval kPiIv for pi
    const Iv beta2_iv = iv::sub(iv::add(alpha_iv, kPiIv), fr.dtheta);
    const Iv r2_beta = s2.eval_r_iv(beta2_iv);
    if (iv::sub(r2_beta, D).lo > 0.0) {
        res.verdict = Verdict::Overlap;
        res.stage = CollisionStage::CenterContainmentOverlap;
        res.witness_phi = alpha_iv.mid();
        res.witness_world = {q1.x, q1.y};
        return res;
    }
    // Check ray overlap: r1(alpha) + r2(alpha + pi - dtheta) > D
    const Iv ray_margin = iv::sub(iv::add(r1_alpha, r2_beta), D);
    if (ray_margin.lo > 0.0) {
        res.verdict = Verdict::Overlap;
        res.stage = CollisionStage::CenterRayOverlap;
        res.witness_phi = alpha_iv.mid();
        const double t = 0.5 * (r1_alpha.mid() + std::max(0.0, D.mid() - r2_beta.mid()));
        const double ca = std::cos(alpha_iv.mid());
        const double sa = std::sin(alpha_iv.mid());
        res.witness_world = fr.local_to_world({t * ca, t * sa});
        res.max_f_enclosure = ray_margin;
        return res;
    }

    // Determine exact active angular sector [phi_lo, phi_hi] on P1 that can possibly reach B(c2, R_max2).
    // If D.lo > R_max2.hi, any point p on ray phi inside B(c2, R_max2) satisfies |phi - alpha| <= asin(R_max2/D).
    // Default covers [0, kTwoPiHi] which strictly encloses [0, 2*pi].
    double phi_lo = 0.0;
    double phi_hi = kTwoPiHi;
    if (D.lo > s2.r_max_hi()) {
        const double ratio = iv::up(s2.r_max_hi() / D.lo);
        if (ratio < 1.0) {
            const double half_span = iv::up(std::asin(ratio), 8.0);
            if (2.0 * half_span < kTwoPiLo - 1e-6) {
                phi_lo = iv::down(alpha_iv.lo - half_span);
                phi_hi = iv::up(alpha_iv.hi + half_span);
            }
        }
    }

    // Optional fast heuristic witness search (ONLY used to propose candidate angles; EVERY overlap MUST
    // still pass rigorous interval certification eval_point_f_df!).
    const int k_max = std::max({1, s1.max_k, s2.max_k});
    if (opt.enable_fast_witness) {
        const int n_probe = std::max(12, 4 * k_max);
        double best_s = -std::numeric_limits<double>::infinity();
        double best_p = 0.5 * (phi_lo + phi_hi);
        const double step = (phi_hi - phi_lo) / static_cast<double>(n_probe);
        for (int i = 0; i <= n_probe; ++i) {
            const double p = phi_lo + i * step;
            const double v = fr.eval_scalar_f(p);
            if (v > best_s) {
                best_s = v;
                best_p = p;
            }
        }
        // Quick golden-section polish around best scalar probe if near positive
        if (best_s > -0.15 * std::max(s1.r_max_hi(), s2.r_max_hi())) {
            double a = std::max(phi_lo, best_p - step);
            double b = std::min(phi_hi, best_p + step);
            constexpr double invphi = 0.6180339887498949;
            double c = b - invphi * (b - a);
            double d = a + invphi * (b - a);
            double fc = fr.eval_scalar_f(c);
            double fd = fr.eval_scalar_f(d);
            for (int it = 0; it < 20; ++it) {
                if (fc < fd) {
                    a = c; c = d; fc = fd;
                    d = a + invphi * (b - a);
                    fd = fr.eval_scalar_f(d);
                } else {
                    b = d; d = c; fd = fc;
                    c = b - invphi * (b - a);
                    fc = fr.eval_scalar_f(c);
                }
            }
            const double cand = 0.5 * (a + b);
            Iv fm{}, dfm{};
            bool inner = false;
            ++res.interval_evals;
            if (fr.eval_point_f_df(cand, fm, dfm, inner) && (inner || fm.lo > 0.0)) {
                res.verdict = Verdict::Overlap;
                res.stage = CollisionStage::CertifiedWitnessOverlap;
                res.witness_phi = cand;
                res.witness_world = fr.local_to_world(s1.boundary_point(cand));
                res.max_f_enclosure = fm;
                return res;
            }
        }
    }

    // Stage 2: Certified 1D Interval Branch-and-Bound over [phi_lo, phi_hi]
    // Zero chance of missing high-frequency crossings!
    struct BoxNode {
        Iv dom;
        Iv f_iv;
        bool operator<(const BoxNode& o) const noexcept { return f_iv.hi < o.f_iv.hi; } // max-heap by f_iv.hi
    };

    std::priority_queue<BoxNode> pq;
    double best_f_lo = -std::numeric_limits<double>::infinity();
    double max_pruned_hi = -std::numeric_limits<double>::infinity();
    double best_phi = 0.5 * (phi_lo + phi_hi);

    auto process_box = [&](Iv dom) -> bool {
        // Returns true if certified overlap was found (sets res)
        Iv f_iv{}, df_iv{};
        ++res.interval_evals;
        const auto st = fr.eval_interval(dom, f_iv, df_iv);
        if (st == detail::LocalPairFrame::BoxState::PrunedOutsideOuterDisk) {
            max_pruned_hi = std::max(max_pruned_hi, 0.0 - kMinNorm);
            return false;
        }
        if (st == detail::LocalPairFrame::BoxState::CertifiedInsideInnerDisk) {
            res.verdict = Verdict::Overlap;
            res.stage = CollisionStage::BranchAndBoundOverlap;
            res.witness_phi = dom.mid();
            res.witness_world = fr.local_to_world(s1.boundary_point(dom.mid()));
            res.max_f_enclosure = f_iv;
            return true;
        }
        if (st == detail::LocalPairFrame::BoxState::ContainsOriginCenter2) {
            // Must bisect until either d.hi < r_min2 (certified overlap) or avoids c2
            pq.push({dom, Iv(-s2.r_max_hi(), s2.r_max_hi())});
            return false;
        }

        // Evaluated cleanly
        if (f_iv.lo > 0.0) {
            res.verdict = Verdict::Overlap;
            res.stage = CollisionStage::BranchAndBoundOverlap;
            res.witness_phi = dom.mid();
            res.witness_world = fr.local_to_world(s1.boundary_point(dom.mid()));
            res.max_f_enclosure = f_iv;
            return true;
        }
        if (f_iv.hi < 0.0) {
            max_pruned_hi = std::max(max_pruned_hi, f_iv.hi);
            return false;
        }

        // Strict monotonicity pruning on I: if 0 not in f'(I), max on I is strictly at an endpoint!
        if (!df_iv.contains_zero()) {
            const double ep[2] = {dom.lo, dom.hi};
            double end_hi = -std::numeric_limits<double>::infinity();
            bool both_eval = true;
            for (double p : ep) {
                Iv fe{}, dfe{};
                bool inner = false;
                ++res.interval_evals;
                if (!fr.eval_point_f_df(p, fe, dfe, inner)) {
                    both_eval = false;
                    break;
                }
                if (inner || fe.lo > 0.0) {
                    res.verdict = Verdict::Overlap;
                    res.stage = CollisionStage::BranchAndBoundOverlap;
                    res.witness_phi = p;
                    res.witness_world = fr.local_to_world(s1.boundary_point(p));
                    res.max_f_enclosure = fe;
                    return true;
                }
                if (fe.lo > best_f_lo) {
                    best_f_lo = fe.lo;
                    best_phi = p;
                }
                end_hi = std::max(end_hi, fe.hi);
            }
            if (both_eval && end_hi < 0.0) {
                max_pruned_hi = std::max(max_pruned_hi, end_hi);
                return false;
            }
            if (both_eval) {
                // Narrow enclosure to endpoint upper bound
                f_iv.hi = std::min(f_iv.hi, end_hi);
            }
        }

        // Update best lower bound from midpoint
        {
            Iv fm{}, dfm{};
            bool inner = false;
            ++res.interval_evals;
            if (fr.eval_point_f_df(dom.mid(), fm, dfm, inner)) {
                if (inner || fm.lo > 0.0) {
                    res.verdict = Verdict::Overlap;
                    res.stage = CollisionStage::BranchAndBoundOverlap;
                    res.witness_phi = dom.mid();
                    res.witness_world = fr.local_to_world(s1.boundary_point(dom.mid()));
                    res.max_f_enclosure = fm;
                    return true;
                }
                if (fm.lo > best_f_lo) {
                    best_f_lo = fm.lo;
                    best_phi = dom.mid();
                }
            }
        }

        pq.push({dom, f_iv});
        return false;
    };

    const int init_bins = std::max(8, 2 * k_max + 4);
    const double h = (phi_hi - phi_lo) / static_cast<double>(init_bins);
    for (int i = 0; i < init_bins; ++i) {
        const double a = phi_lo + i * h;
        const double b = (i + 1 == init_bins) ? phi_hi : (phi_lo + (i + 1) * h);
        if (process_box(Iv(a, b))) return res;
    }

    for (int it = 0; it < opt.max_iters && !pq.empty(); ++it) {
        const BoxNode cur = pq.top();
        pq.pop();
        if (cur.f_iv.hi < 0.0) {
            max_pruned_hi = std::max(max_pruned_hi, cur.f_iv.hi);
            continue;
        }
        if (cur.dom.width() <= opt.eps_angle ||
            (best_f_lo <= 0.0 && cur.f_iv.hi >= 0.0 && (cur.f_iv.hi - best_f_lo) <= opt.eps_func)) {
            res.verdict = Verdict::Undecided;
            res.stage = CollisionStage::UndecidedToleranceOrBudget;
            res.witness_phi = best_phi;
            res.witness_world = fr.local_to_world(s1.boundary_point(best_phi));
            res.max_f_enclosure = Iv(best_f_lo, cur.f_iv.hi);
            return res;
        }
        ++res.subdivisions;
        const double m = cur.dom.mid();
        if (process_box(Iv(cur.dom.lo, m))) return res;
        if (process_box(Iv(m, cur.dom.hi))) return res;
    }

    if (pq.empty()) {
        res.verdict = Verdict::Disjoint;
        res.stage = CollisionStage::BranchAndBoundDisjoint;
        res.witness_phi = best_phi;
        res.max_f_enclosure = Iv(best_f_lo, max_pruned_hi);
        return res;
    }

    res.verdict = Verdict::Undecided;
    res.stage = CollisionStage::UndecidedToleranceOrBudget;
    res.witness_phi = best_phi;
    res.witness_world = fr.local_to_world(s1.boundary_point(best_phi));
    res.max_f_enclosure = Iv(best_f_lo, pq.top().f_iv.hi);
    return res;
}

// ---------------------------------------------------------------------------
// Conservative Single-Owner 3D Voxel Exclusion from the Same Polar Fourier Interface
// ---------------------------------------------------------------------------

enum class VoxelCertKind {
    None,
    InnerDisk,
    CenterInPlaced,
    PlacedInCandidate,
    PlacedWitnessInCandidate,
    CandidateWitnessInPlaced,
};

struct VoxelExclusionResult {
    bool blocked = false; // true => 100% mathematically certified that EVERY pose in Ix x Iy x Itheta overlaps P1(q1)
    VoxelCertKind cert = VoxelCertKind::None;
    Vec2 witness_world{};
    double witness_phi2 = 0.0; // candidate local angle witness (for CandidateWitnessInPlaced)
    double witness_r2 = 0.0;   // candidate local radius witness strictly inside int(P2)
    double min_margin_lo = 0.0; // certified positive lower bound on penetration margin when blocked == true
};

// Tests whether a single placed particle P1(q1) provably blocks EVERY candidate pose
// q2 = (x2, y2, theta2) in the 3D box x2_iv x y2_iv x t2_iv.
inline VoxelExclusionResult voxel_blocked_polar_fourier(
    const PolarFourierShape& s1,
    const Pose2D& q1,
    const PolarFourierShape& s2,
    Iv x2_iv,
    Iv y2_iv,
    Iv t2_iv
) {
    if (!std::isfinite(q1.x) || !std::isfinite(q1.y) || !std::isfinite(q1.theta) ||
        !std::isfinite(x2_iv.lo) || !std::isfinite(x2_iv.hi) || !(x2_iv.lo <= x2_iv.hi) ||
        !std::isfinite(y2_iv.lo) || !std::isfinite(y2_iv.hi) || !(y2_iv.lo <= y2_iv.hi) ||
        !std::isfinite(t2_iv.lo) || !std::isfinite(t2_iv.hi) || !(t2_iv.lo <= t2_iv.hi)) {
        throw std::invalid_argument("voxel_blocked_polar_fourier requires finite pose and valid intervals");
    }
    VoxelExclusionResult out;

    // Transform candidate box into P1's local frame (exact rotated bounding box of the 4 corners)
    const Iv c1 = iv::cos_iv(Iv(q1.theta, q1.theta));
    const Iv s1_iv = iv::sin_iv(Iv(q1.theta, q1.theta));
    const double xs[2] = {x2_iv.lo, x2_iv.hi};
    const double ys[2] = {y2_iv.lo, y2_iv.hi};
    Iv lx(std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity());
    Iv ly(std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity());
    for (double x : xs) {
        for (double y : ys) {
            const Iv ddx = iv::sub(Iv(x, x), Iv(q1.x, q1.x));
            const Iv ddy = iv::sub(Iv(y, y), Iv(q1.y, q1.y));
            const Iv rx = iv::add(iv::mul(c1, ddx), iv::mul(s1_iv, ddy));
            const Iv ry = iv::sub(iv::mul(c1, ddy), iv::mul(s1_iv, ddx));
            lx = iv::hull(lx, rx);
            ly = iv::hull(ly, ry);
        }
    }
    const Iv lt = iv::sub(t2_iv, Iv(q1.theta, q1.theta));

    // Distance interval from (0,0) to (lx, ly)
    const Iv d2 = iv::add(iv::sqr(lx), iv::sqr(ly));
    const Iv d = iv::sqrt_iv(d2);

    // Quick outer-disk early exit: if even the closest point of the voxel is outside R_max1 + R_max2
    if (d.lo >= iv::up(s1.r_max_hi() + s2.r_max_hi())) {
        return out;
    }

    // Certificate 0: O(1) Inner-disk certificate (angle-independent!)
    const double sum_rmin_lo = iv::down(s1.r_min_lo() + s2.r_min_lo());
    if (d.hi < sum_rmin_lo) {
        out.blocked = true;
        out.cert = VoxelCertKind::InnerDisk;
        out.min_margin_lo = iv::down(sum_rmin_lo - d.hi);
        out.witness_world = {q1.x, q1.y};
        return out;
    }

    // Certificate 1: Candidate center c2 in int(P1) for ALL (x2, y2) in box
    {
        const Iv m1 = s1.local_signed_margin_iv(lx, ly);
        if (m1.lo > 0.0) {
            out.blocked = true;
            out.cert = VoxelCertKind::CenterInPlaced;
            out.min_margin_lo = m1.lo;
            out.witness_world = {x2_iv.mid(), y2_iv.mid()};
            return out;
        }
    }

    // Certificate 2: Placed center c1 in int(P2(q2)) for ALL q2 in box
    if (!(lx.contains_zero() && ly.contains_zero())) {
        const Iv psi2 = iv::sub(iv::atan2_iv(iv::neg(ly), iv::neg(lx)), lt);
        const Iv m2 = iv::sub(s2.eval_r_iv(psi2), d);
        if (m2.lo > 0.0) {
            out.blocked = true;
            out.cert = VoxelCertKind::PlacedInCandidate;
            out.min_margin_lo = m2.lo;
            out.witness_world = {q1.x, q1.y};
            return out;
        }
    }

    // Helper: test whether a FIXED point p in P1 (certified strictly inside int(P1)!)
    // lies strictly inside int(P2(q2)) for ALL q2 in V = (lx, ly, lt).
    const double c1_m = std::cos(q1.theta);
    const double s1_m = std::sin(q1.theta);
    auto to_world = [&](Vec2 p) -> Vec2 {
        return {q1.x + c1_m * p.x - s1_m * p.y, q1.y + s1_m * p.x + c1_m * p.y};
    };

    auto safe_interior_p1 = [&](double phi, double frac = 1.0) -> Vec2 {
        const double r_lo = std::max(0.0, s1.eval_r_direct_iv(Iv(phi, phi)).lo);
        // Pull inward by 16 ulps so p is certified strictly inside int(P1)
        const double r_in = std::max(0.0, iv::down(r_lo * std::clamp(frac, 0.0, 1.0), 16.0));
        return {r_in * std::cos(phi), r_in * std::sin(phi)};
    };

    auto test_fixed_p1_witness = [&](Vec2 p_local) -> bool {
        // Soundness guard: certify p_local itself lies strictly inside int(P1)
        if (!(s1.local_signed_margin_iv(Iv(p_local.x, p_local.x), Iv(p_local.y, p_local.y)).lo > 0.0)) {
            return false;
        }
        const Iv vx = iv::sub(Iv(p_local.x, p_local.x), lx);
        const Iv vy = iv::sub(Iv(p_local.y, p_local.y), ly);
        const Iv dp = iv::sqrt_iv(iv::add(iv::sqr(vx), iv::sqr(vy)));
        if (dp.hi < s2.r_min_lo()) {
            out.blocked = true;
            out.cert = VoxelCertKind::PlacedWitnessInCandidate;
            out.min_margin_lo = iv::down(s2.r_min_lo() - dp.hi);
            out.witness_world = to_world(p_local);
            return true;
        }
        if (vx.contains_zero() && vy.contains_zero()) return false;
        const Iv psi2 = iv::sub(iv::atan2_iv(vy, vx), lt);
        const Iv margin = iv::sub(s2.eval_r_iv(psi2), dp);
        if (margin.lo > 0.0) {
            out.blocked = true;
            out.cert = VoxelCertKind::PlacedWitnessInCandidate;
            out.min_margin_lo = margin.lo;
            out.witness_world = to_world(p_local);
            return true;
        }
        return false;
    };

    // Helper: test whether a FIXED local angle phi2 strictly inside int(P2) stays inside int(P1) for ALL q2 in V.
    auto test_moving_p2_witness = [&](double phi2, double frac = 1.0) -> bool {
        const Iv ph2(phi2, phi2);
        const double r2_lo = std::max(0.0, s2.eval_r_direct_iv(ph2).lo);
        const double r2_in = std::max(0.0, iv::down(r2_lo * std::clamp(frac, 0.0, 1.0), 16.0));
        if (!(r2_in < r2_lo)) return false;
        const Iv r2_iv(r2_in, r2_in);
        const Iv ang = iv::add(lt, ph2);
        const Iv wx = iv::add(lx, iv::mul(r2_iv, iv::cos_iv(ang)));
        const Iv wy = iv::add(ly, iv::mul(r2_iv, iv::sin_iv(ang)));
        const Iv margin = s1.local_signed_margin_iv(wx, wy);
        if (margin.lo > 0.0) {
            out.blocked = true;
            out.cert = VoxelCertKind::CandidateWitnessInPlaced;
            out.min_margin_lo = margin.lo;
            out.witness_world = to_world({wx.mid(), wy.mid()});
            out.witness_phi2 = phi2;
            out.witness_r2 = r2_in;
            return true;
        }
        return false;
    };

    // Certificate 3a (fast path): try ray witness on P1 toward voxel center, and dual ray witness on P2 toward c1
    const double lxm = lx.mid();
    const double lym = ly.mid();
    const double ltm = lt.mid();
    const double alpha_m = std::atan2(lym, lxm);
    {
        const Vec2 p_ray = safe_interior_p1(alpha_m, 1.0);
        if (test_fixed_p1_witness(p_ray)) return out;
        // Also test projection of c2_mid onto star segment [0, p_ray] (stays strictly in int(P1)!)
        const double p2_norm = p_ray.x * p_ray.x + p_ray.y * p_ray.y;
        if (p2_norm > 0.0) {
            const double tproj = std::clamp((lxm * p_ray.x + lym * p_ray.y) / p2_norm, 0.0, 1.0);
            if (tproj < 0.999 && test_fixed_p1_witness(safe_interior_p1(alpha_m, tproj))) return out;
        }
        if (test_moving_p2_witness(alpha_m + kPi - ltm, 1.0)) return out;
    }

    // Certificate 3b: fast scalar deepest-penetration witness search at voxel midpoint,
    // followed by 100% rigorous interval certification over the full 3D voxel!
    // (Never sets out.blocked unless test_fixed_p1_witness / test_moving_p2_witness proves it.)
    const int k_max = std::max({1, s1.max_k, s2.max_k});
    const int n_probe = std::max(12, 4 * k_max);
    const double dm = std::hypot(lxm, lym);
    constexpr double invphi = 0.6180339887498949;

    // 3b-i: Maximize penetration of dP1 into P2(q2_mid)
    double cand1 = alpha_m;
    double best1 = -std::numeric_limits<double>::infinity();
    bool have_w1 = false;
    Vec2 w1_local{};
    {
        double lo1 = 0.0, hi1 = kTwoPi;
        if (dm > s2.r_max_hi() * 1.0001) {
            const double hs = std::asin(std::min(1.0, s2.r_max_hi() / dm)) + 1e-3;
            if (2.0 * hs < kTwoPi - 1e-3) {
                lo1 = alpha_m - hs;
                hi1 = alpha_m + hs;
            }
        }
        auto eval_f12 = [&](double phi1) noexcept -> double {
            const double r1 = s1.eval_r(phi1);
            const double vx = r1 * std::cos(phi1) - lxm;
            const double vy = r1 * std::sin(phi1) - lym;
            const double dist = std::hypot(vx, vy);
            if (dist <= 0.0) return s2.r_min_lo();
            return s2.eval_r(std::atan2(vy, vx) - ltm) - dist;
        };
        const double step = (hi1 - lo1) / static_cast<double>(n_probe);
        for (int i = 0; i <= n_probe; ++i) {
            const double p = lo1 + i * step;
            const double v = eval_f12(p);
            if (v > best1) { best1 = v; cand1 = p; }
        }
        if (best1 > -0.10 * s2.r_max_hi()) {
            double a = std::max(lo1, cand1 - step);
            double b = std::min(hi1, cand1 + step);
            double c = b - invphi * (b - a);
            double d_pt = a + invphi * (b - a);
            double fc = eval_f12(c), fd = eval_f12(d_pt);
            for (int it = 0; it < 14; ++it) {
                if (fc < fd) { a = c; c = d_pt; fc = fd; d_pt = a + invphi * (b - a); fd = eval_f12(d_pt); }
                else { b = d_pt; d_pt = c; fd = fc; c = b - invphi * (b - a); fc = eval_f12(c); }
            }
            cand1 = 0.5 * (a + b);
            best1 = eval_f12(cand1);
        }
        if (best1 > 0.0) {
            w1_local = safe_interior_p1(cand1, 1.0);
            have_w1 = true;
            if (test_fixed_p1_witness(w1_local)) return out;
            const double w1_n2 = w1_local.x * w1_local.x + w1_local.y * w1_local.y;
            if (w1_n2 > 0.0) {
                const double tproj = std::clamp((lxm * w1_local.x + lym * w1_local.y) / w1_n2, 0.0, 1.0);
                if (tproj < 0.999 && test_fixed_p1_witness(safe_interior_p1(cand1, tproj))) return out;
                const double tmid = 0.5 * (1.0 + tproj);
                if (tmid < 0.999 && test_fixed_p1_witness(safe_interior_p1(cand1, tmid))) return out;
            }
            const double r1c = s1.eval_r(cand1);
            if (r1c > 0.0) {
                const double f_in = std::clamp(1.0 - 0.5 * best1 / r1c, 0.05, 0.999);
                if (test_fixed_p1_witness(safe_interior_p1(cand1, f_in))) return out;
            }
        }
    }

    // 3b-ii: Symmetrically maximize penetration of dP2(q2_mid) into P1
    {
        const double beta_m = alpha_m + kPi - ltm;
        double lo2 = 0.0, hi2 = kTwoPi;
        if (dm > s1.r_max_hi() * 1.0001) {
            const double hs = std::asin(std::min(1.0, s1.r_max_hi() / dm)) + 1e-3;
            if (2.0 * hs < kTwoPi - 1e-3) {
                lo2 = beta_m - hs;
                hi2 = beta_m + hs;
            }
        }
        auto eval_f21 = [&](double phi2) noexcept -> double {
            const double r2 = s2.eval_r(phi2);
            const double ang = ltm + phi2;
            const double wx = lxm + r2 * std::cos(ang);
            const double wy = lym + r2 * std::sin(ang);
            const double dist = std::hypot(wx, wy);
            if (dist <= 0.0) return s1.r_min_lo();
            return s1.eval_r(std::atan2(wy, wx)) - dist;
        };
        double cand2 = beta_m;
        double best2 = -std::numeric_limits<double>::infinity();
        const double step = (hi2 - lo2) / static_cast<double>(n_probe);
        for (int i = 0; i <= n_probe; ++i) {
            const double p = lo2 + i * step;
            const double v = eval_f21(p);
            if (v > best2) { best2 = v; cand2 = p; }
        }
        if (best2 > -0.10 * s1.r_max_hi()) {
            double a = std::max(lo2, cand2 - step);
            double b = std::min(hi2, cand2 + step);
            double c = b - invphi * (b - a);
            double d_pt = a + invphi * (b - a);
            double fc = eval_f21(c), fd = eval_f21(d_pt);
            for (int it = 0; it < 14; ++it) {
                if (fc < fd) { a = c; c = d_pt; fc = fd; d_pt = a + invphi * (b - a); fd = eval_f21(d_pt); }
                else { b = d_pt; d_pt = c; fd = fc; c = b - invphi * (b - a); fc = eval_f21(c); }
            }
            cand2 = 0.5 * (a + b);
            best2 = eval_f21(cand2);
        }
        if (best2 > 0.0) {
            if (test_moving_p2_witness(cand2, 1.0)) return out;
            const double r2c = s2.eval_r(cand2);
            if (r2c > 0.0) {
                const double f_in = std::clamp(1.0 - 0.5 * best2 / r2c, 0.05, 0.999);
                if (test_moving_p2_witness(cand2, f_in)) return out;
            }
            // Try midpoint between deepest P1 and P2 penetration witnesses as a fixed interior witness in P1
            if (have_w1) {
                const double ang2 = ltm + cand2;
                const Vec2 w2_in_p1{lxm + r2c * std::cos(ang2), lym + r2c * std::sin(ang2)};
                const Vec2 w_mid{0.5 * (w1_local.x + w2_in_p1.x), 0.5 * (w1_local.y + w2_in_p1.y)};
                if (test_fixed_p1_witness(w_mid)) return out;
            }
        }
    }

    return out;
}

// Convenience wrapper matching a symmetric pose ball around q2:
//   |x - q2.x| <= delta_xy, |y - q2.y| <= delta_xy, |theta - q2.theta| <= delta_theta
// (Note: the axis-aligned xy square strictly contains the Euclidean disk of radius delta_xy.)
inline VoxelExclusionResult pose_ball_blocked_polar_fourier(
    const PolarFourierShape& s1,
    const Pose2D& q1,
    const PolarFourierShape& s2,
    const Pose2D& q2,
    double delta_xy,
    double delta_theta
) {
    if (delta_xy < 0.0 || delta_theta < 0.0) {
        throw std::invalid_argument("pose_ball_blocked_polar_fourier requires nonnegative deltas");
    }
    const Iv ix(iv::down(q2.x - delta_xy), iv::up(q2.x + delta_xy));
    const Iv iy(iv::down(q2.y - delta_xy), iv::up(q2.y + delta_xy));
    const Iv it(iv::down(q2.theta - delta_theta), iv::up(q2.theta + delta_theta));
    return voxel_blocked_polar_fourier(s1, q1, s2, ix, iy, it);
}

} // namespace rsa_fourier
