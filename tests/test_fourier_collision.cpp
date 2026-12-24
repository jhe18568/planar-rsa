// Comprehensive verification & benchmark suite for:
//   1. Native C++ continuous polar Fourier collision (include/rsa_fourier_collision.hpp)
//      across 4th-harmonic convex/concave, mixed asymmetric, and high-frequency shapes,
//      independently cross-checked against 256-bit MPFR arbitrary-precision arithmetic.
//   2. Hard stress cases: near-tangency (down to 1e-11 + exact tangency), containment /
//      center-on-boundary, narrow concave interlocking pockets, and high-frequency aliasing traps.
//   3. Conservative 3D voxel exclusion soundness & comparison on the reference/fourier-179 8192-pose grid.
//   4. Geometry preprocessing upgrades in include/rsa_input.hpp: optimal star-center piece count
//      (4/12/28 for f4 N=32/64/128), bit-exact C4/C2 symmetry folding (and refusal to fold
//      asymmetric or irrational-angle shapes), and single-pair vs full-box timing comparison.
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -march=native -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I. tests/test_fourier_collision.cpp -lmpfr -lgmp -o build/test_fourier_collision
//   ./build/test_fourier_collision

#include "include/rsa_atlas.hpp"
#include "include/rsa_fourier_collision.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"

#include <mpfr.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::cerr << "FAIL (expected throw): " << msg << "\n";
    std::exit(1);
}

// ============================================================================
// Independent 256-bit MPFR Reference Oracle (~77 decimal digits)
// ============================================================================

struct MpfrVal {
    mpfr_t v;
    explicit MpfrVal(mpfr_prec_t prec = 256) { mpfr_init2(v, prec); }
    MpfrVal(double x, mpfr_prec_t prec = 256) {
        mpfr_init2(v, prec);
        mpfr_set_d(v, x, MPFR_RNDN);
    }
    ~MpfrVal() { mpfr_clear(v); }
    MpfrVal(const MpfrVal&) = delete;
    MpfrVal& operator=(const MpfrVal&) = delete;
    double to_d() const { return mpfr_get_d(v, MPFR_RNDN); }
};

void mpfr_eval_r(mpfr_t out, const rsa_fourier::PolarFourierShape& sh, const mpfr_t phi) {
    mpfr_set_d(out, sh.a0, MPFR_RNDN);
    MpfrVal ang, c, s, term;
    for (const auto& m : sh.modes) {
        mpfr_mul_si(ang.v, phi, m.k, MPFR_RNDN);
        mpfr_sin_cos(s.v, c.v, ang.v, MPFR_RNDN);
        if (m.a != 0.0) {
            mpfr_mul_d(term.v, c.v, m.a, MPFR_RNDN);
            mpfr_add(out, out, term.v, MPFR_RNDN);
        }
        if (m.b != 0.0) {
            mpfr_mul_d(term.v, s.v, m.b, MPFR_RNDN);
            mpfr_add(out, out, term.v, MPFR_RNDN);
        }
    }
}

// Evaluate f_{1->2}(phi) in 256-bit MPFR for a fixed world pair (q1, q2)
void mpfr_eval_f12(
    mpfr_t out,
    const rsa_fourier::PolarFourierShape& s1,
    const rsa_fourier::Pose2D& q1,
    const rsa_fourier::PolarFourierShape& s2,
    const rsa_fourier::Pose2D& q2,
    const mpfr_t phi
) {
    MpfrVal r1, cp, sp, ang1, wx, wy, dx, dy, d2, d, psi, r2;
    mpfr_eval_r(r1.v, s1, phi);
    mpfr_add_d(ang1.v, phi, q1.theta, MPFR_RNDN);
    mpfr_sin_cos(sp.v, cp.v, ang1.v, MPFR_RNDN);
    mpfr_mul(wx.v, r1.v, cp.v, MPFR_RNDN);
    mpfr_add_d(wx.v, wx.v, q1.x, MPFR_RNDN);
    mpfr_mul(wy.v, r1.v, sp.v, MPFR_RNDN);
    mpfr_add_d(wy.v, wy.v, q1.y, MPFR_RNDN);

    mpfr_sub_d(dx.v, wx.v, q2.x, MPFR_RNDN);
    mpfr_sub_d(dy.v, wy.v, q2.y, MPFR_RNDN);
    mpfr_mul(d2.v, dx.v, dx.v, MPFR_RNDN);
    MpfrVal dy2;
    mpfr_mul(dy2.v, dy.v, dy.v, MPFR_RNDN);
    mpfr_add(d2.v, d2.v, dy2.v, MPFR_RNDN);
    mpfr_sqrt(d.v, d2.v, MPFR_RNDN);

    if (mpfr_cmp_d(d.v, 1e-60) <= 0) {
        mpfr_set_d(out, s2.r_min_lo(), MPFR_RNDN);
        return;
    }
    mpfr_atan2(psi.v, dy.v, dx.v, MPFR_RNDN);
    mpfr_sub_d(psi.v, psi.v, q2.theta, MPFR_RNDN);
    mpfr_eval_r(r2.v, s2, psi.v);
    mpfr_sub(out, r2.v, d.v, MPFR_RNDN);
}

// Verify a world point (wx, wy) strictly inside a shape in 256-bit MPFR (returns signed margin r - d)
double mpfr_point_margin(
    const rsa_fourier::PolarFourierShape& sh,
    const rsa_fourier::Pose2D& q,
    rsa_fourier::Vec2 w
) {
    MpfrVal dx(w.x), dy(w.y), d2, dy2, d, psi, r, out;
    mpfr_sub_d(dx.v, dx.v, q.x, MPFR_RNDN);
    mpfr_sub_d(dy.v, dy.v, q.y, MPFR_RNDN);
    mpfr_mul(d2.v, dx.v, dx.v, MPFR_RNDN);
    mpfr_mul(dy2.v, dy.v, dy.v, MPFR_RNDN);
    mpfr_add(d2.v, d2.v, dy2.v, MPFR_RNDN);
    mpfr_sqrt(d.v, d2.v, MPFR_RNDN);
    if (mpfr_cmp_d(d.v, 1e-60) <= 0) return sh.r_min_lo();
    mpfr_atan2(psi.v, dy.v, dx.v, MPFR_RNDN);
    mpfr_sub_d(psi.v, psi.v, q.theta, MPFR_RNDN);
    mpfr_eval_r(r.v, sh, psi.v);
    mpfr_sub(out.v, r.v, d.v, MPFR_RNDN);
    return out.to_d();
}

// High-precision global max of f_{1->2}(phi) over [0, 2*pi) in 256-bit MPFR (independent oracle)
double mpfr_global_max_f12(
    const rsa_fourier::PolarFourierShape& s1,
    const rsa_fourier::Pose2D& q1,
    const rsa_fourier::PolarFourierShape& s2,
    const rsa_fourier::Pose2D& q2,
    int n_scan = 2048
) {
    MpfrVal two_pi, phi, val, best_val(-1e300);
    mpfr_const_pi(two_pi.v, MPFR_RNDN);
    mpfr_mul_ui(two_pi.v, two_pi.v, 2, MPFR_RNDN);

    std::vector<double> vals(static_cast<size_t>(n_scan));
    MpfrVal step;
    mpfr_div_si(step.v, two_pi.v, n_scan, MPFR_RNDN);
    for (int i = 0; i < n_scan; ++i) {
        mpfr_mul_si(phi.v, step.v, i, MPFR_RNDN);
        mpfr_eval_f12(val.v, s1, q1, s2, q2, phi.v);
        vals[static_cast<size_t>(i)] = val.to_d();
        if (mpfr_cmp(val.v, best_val.v) > 0) mpfr_set(best_val.v, val.v, MPFR_RNDN);
    }

    // Refine every local peak via 90-step 256-bit golden-section search (~1e-19 angular precision)
    MpfrVal invphi, a, b, c, d, fc, fd, w, tmp;
    mpfr_sqrt_ui(invphi.v, 5, MPFR_RNDN);
    mpfr_sub_ui(invphi.v, invphi.v, 1, MPFR_RNDN);
    mpfr_div_ui(invphi.v, invphi.v, 2, MPFR_RNDN);

    for (int i = 0; i < n_scan; ++i) {
        const double prev = vals[static_cast<size_t>((i + n_scan - 1) % n_scan)];
        const double cur = vals[static_cast<size_t>(i)];
        const double next = vals[static_cast<size_t>((i + 1) % n_scan)];
        if (cur >= prev && cur >= next) {
            mpfr_mul_si(a.v, step.v, i - 1, MPFR_RNDN);
            mpfr_mul_si(b.v, step.v, i + 1, MPFR_RNDN);
            mpfr_sub(w.v, b.v, a.v, MPFR_RNDN);
            mpfr_mul(tmp.v, invphi.v, w.v, MPFR_RNDN);
            mpfr_sub(c.v, b.v, tmp.v, MPFR_RNDN);
            mpfr_add(d.v, a.v, tmp.v, MPFR_RNDN);
            mpfr_eval_f12(fc.v, s1, q1, s2, q2, c.v);
            mpfr_eval_f12(fd.v, s1, q1, s2, q2, d.v);
            for (int it = 0; it < 90; ++it) {
                if (mpfr_cmp(fc.v, fd.v) < 0) {
                    mpfr_set(a.v, c.v, MPFR_RNDN);
                    mpfr_set(c.v, d.v, MPFR_RNDN);
                    mpfr_set(fc.v, fd.v, MPFR_RNDN);
                    mpfr_sub(w.v, b.v, a.v, MPFR_RNDN);
                    mpfr_mul(tmp.v, invphi.v, w.v, MPFR_RNDN);
                    mpfr_add(d.v, a.v, tmp.v, MPFR_RNDN);
                    mpfr_eval_f12(fd.v, s1, q1, s2, q2, d.v);
                } else {
                    mpfr_set(b.v, d.v, MPFR_RNDN);
                    mpfr_set(d.v, c.v, MPFR_RNDN);
                    mpfr_set(fd.v, fc.v, MPFR_RNDN);
                    mpfr_sub(w.v, b.v, a.v, MPFR_RNDN);
                    mpfr_mul(tmp.v, invphi.v, w.v, MPFR_RNDN);
                    mpfr_sub(c.v, b.v, tmp.v, MPFR_RNDN);
                    mpfr_eval_f12(fc.v, s1, q1, s2, q2, c.v);
                }
            }
            if (mpfr_cmp(fc.v, best_val.v) > 0) mpfr_set(best_val.v, fc.v, MPFR_RNDN);
            if (mpfr_cmp(fd.v, best_val.v) > 0) mpfr_set(best_val.v, fd.v, MPFR_RNDN);
        }
    }
    return best_val.to_d();
}

// Independent 256-bit MPFR kissing distance D_kiss along bearing alpha for fixed (t1, t2)
double mpfr_find_kiss_distance(
    const rsa_fourier::PolarFourierShape& s1,
    double t1,
    const rsa_fourier::PolarFourierShape& s2,
    double t2,
    double alpha,
    int n_scan = 2048
) {
    double lo = std::max(0.0, s1.r_min_lo() + s2.r_min_lo() - 0.05);
    double hi = s1.r_max_hi() + s2.r_max_hi() + 0.05;
    const double ca = std::cos(alpha), sa = std::sin(alpha);
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        const rsa_fourier::Pose2D q1{0.0, 0.0, t1};
        const rsa_fourier::Pose2D q2{mid * ca, mid * sa, t2};
        const double fmax = mpfr_global_max_f12(s1, q1, s2, q2, n_scan);
        const double m_c1 = mpfr_point_margin(s2, q2, {0.0, 0.0});
        const double m_c2 = mpfr_point_margin(s1, q1, {q2.x, q2.y});
        if (fmax > 0.0 || m_c1 > 0.0 || m_c2 > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// ============================================================================
// Test Suites
// ============================================================================

void test_domain_and_convexity() {
    using namespace rsa_fourier;

    const auto f4_cvx = make_polar_fourier_shape("f4_cvx", 1.0, {{4, 0.04, 0.0}});
    check(f4_cvx.convexity == ConvexityStatus::StrictlyConvex, "f4 c=0.04 strictly convex");
    check(f4_cvx.symmetry_order == 4, "f4 c=0.04 symmetry order 4");
    check(std::abs(f4_cvx.area - 1.0) < 1e-14, "unit area");

    const auto f4_conc = make_polar_fourier_shape("f4_conc", 1.0, {{4, 0.09, 0.0}});
    check(f4_conc.convexity == ConvexityStatus::StrictlyNonconvex, "f4 c=0.09 strictly nonconvex");
    check(f4_conc.symmetry_order == 4, "f4 c=0.09 symmetry order 4");

    const auto f2_crit = make_polar_fourier_shape("f2_crit", 1.0, {{2, 0.2, 0.0}});
    check(f2_crit.convexity == ConvexityStatus::BoundaryOrFlat, "f2 c=0.2 boundary convexity");
    check(f2_crit.symmetry_order == 2, "f2 symmetry order 2");

    const auto mixed = make_polar_fourier_shape(
        "mixed", 1.0, {{2, 0.12, -0.04}, {3, 0.05, 0.06}, {5, -0.04, 0.03}, {8, 0.03, 0.0}});
    check(mixed.convexity == ConvexityStatus::StrictlyNonconvex, "mixed harmonic nonconvex");
    check(mixed.symmetry_order == 1, "mixed harmonic asymmetric (gcd=1)");

    // Reject non-positive polar curves (including hidden multi-harmonic troughs!)
    check_throws([] { (void)make_polar_fourier_shape("neg1", 1.0, {{4, 1.0001, 0.0}}); }, "r <= 0 rejected");
    check_throws([] { (void)make_polar_fourier_shape("neg2", 1.0, {{3, 0.6, 0.0}, {7, 0.5, 0.0}}); },
                 "hidden multi-mode negative trough rejected");
    std::cout << "[OK] PolarFourierShape domain validation, exact area, and global convexity certification\n";
}

void test_near_tangency_against_mpfr() {
    using namespace rsa_fourier;

    const auto f4_cvx = make_polar_fourier_shape("f4_cvx", 1.0, {{4, 0.04, 0.0}});
    const auto f4_conc = make_polar_fourier_shape("f4_conc", 1.0, {{4, 0.09, 0.0}});
    const auto mixed = make_polar_fourier_shape(
        "mixed", 1.0, {{2, 0.10, -0.03}, {3, 0.05, 0.04}, {5, -0.03, 0.02}});

    struct Case {
        const PolarFourierShape* sh;
        double t1, t2, alpha;
        std::string label;
    };
    const std::vector<Case> cases = {
        {&f4_cvx,  0.0,  0.37, 0.21, "f4_convex_rotated"},
        {&f4_conc, 0.0,  0.0,  0.0,  "f4_concave_tip_to_tip"},
        {&f4_conc, 0.0,  kPi / 4.0, 0.0, "f4_concave_tip_in_notch"},
        {&f4_conc, 0.13, 0.61, 0.44, "f4_concave_oblique_grazing"},
        {&mixed,   0.25, 1.17, 0.83, "mixed_harmonic_oblique"},
    };

    const std::array<double, 5> deltas = {1e-3, 1e-5, 1e-7, 1e-9, 1e-11};
    int checked_pairs = 0;

    for (const auto& tc : cases) {
        const double d_kiss = mpfr_find_kiss_distance(*tc.sh, tc.t1, *tc.sh, tc.t2, tc.alpha);
        const double ca = std::cos(tc.alpha), sa = std::sin(tc.alpha);
        const Pose2D q1{0.0, 0.0, tc.t1};

        for (double delta : deltas) {
            // Overlap side: D = d_kiss - delta
            {
                const Pose2D q2{(d_kiss - delta) * ca, (d_kiss - delta) * sa, tc.t2};
                const auto r = collide_polar_fourier(*tc.sh, q1, *tc.sh, q2);
                const auto r_bnb = collide_polar_fourier(*tc.sh, q1, *tc.sh, q2, {.enable_fast_witness = false});
                check(r.verdict == Verdict::Overlap && r_bnb.verdict == Verdict::Overlap,
                      tc.label + " overlap at -delta=" + std::to_string(delta));
                // Verify MPFR agrees strictly on witness OR global max
                const double m_mpfr = mpfr_global_max_f12(*tc.sh, q1, *tc.sh, q2);
                check(m_mpfr > 0.0, tc.label + " MPFR confirms overlap at -" + std::to_string(delta));
                ++checked_pairs;
            }
            // Disjoint side: D = d_kiss + delta
            {
                const Pose2D q2{(d_kiss + delta) * ca, (d_kiss + delta) * sa, tc.t2};
                const auto r = collide_polar_fourier(*tc.sh, q1, *tc.sh, q2);
                check(r.verdict == Verdict::Disjoint,
                      tc.label + " disjoint at +delta=" + std::to_string(delta));
                const double m_mpfr = mpfr_global_max_f12(*tc.sh, q1, *tc.sh, q2);
                check(m_mpfr < 0.0, tc.label + " MPFR confirms disjoint at +" + std::to_string(delta));
                ++checked_pairs;
            }
        }
        // Exact kiss distance (binary64 rounded): MUST NEVER contradict 256-bit MPFR!
        {
            const Pose2D q2{d_kiss * ca, d_kiss * sa, tc.t2};
            const auto r = collide_polar_fourier(*tc.sh, q1, *tc.sh, q2);
            const double m_mpfr = mpfr_global_max_f12(*tc.sh, q1, *tc.sh, q2);
            if (r.verdict == Verdict::Overlap) check(m_mpfr > 0.0, tc.label + " exact-kiss overlap sound");
            if (r.verdict == Verdict::Disjoint) check(m_mpfr < 0.0, tc.label + " exact-kiss disjoint sound");
            // When |m_mpfr| < 1e-13, expect Undecided (honest report, never fakes exactness)
            if (std::abs(m_mpfr) < 1e-14) {
                check(r.verdict == Verdict::Undecided, tc.label + " exact tangency reports Undecided honestly");
            }
            ++checked_pairs;
        }
    }
    std::cout << "[OK] near-tangency stress test (down to 1e-11 + exact tangency, "
              << checked_pairs << " cases verified against 256-bit MPFR)\n";
}

void test_containment_and_center_on_boundary() {
    using namespace rsa_fourier;

    const auto big = make_polar_fourier_shape("big", 2.0, {{4, 0.18, 0.0}}, false);
    const auto small = make_polar_fourier_shape("small", 0.35, {{3, 0.05, 0.02}}, false);

    // 1. Concentric identical & concentric unequal (boundary curves NEVER intersect!)
    check(collide_polar_fourier(big, {0, 0, 0}, big, {0, 0, 0.7}).verdict == Verdict::Overlap, "concentric same");
    check(collide_polar_fourier(big, {0, 0, 0}, small, {0, 0, 0.5}).verdict == Verdict::Overlap, "small inside big");
    check(collide_polar_fourier(small, {0, 0, 0.5}, big, {0, 0, 0}).verdict == Verdict::Overlap, "big around small");

    // 2. Off-center containment: small strictly inside big, center of big OUTSIDE small
    check(collide_polar_fourier(big, {0, 0, 0}, small, {0.9, 0.2, 0.3}).verdict == Verdict::Overlap,
          "off-center small inside big");
    check(collide_polar_fourier(small, {0.9, 0.2, 0.3}, big, {0, 0, 0}).verdict == Verdict::Overlap,
          "off-center big contains small");

    // 3. Center c2 placed EXACTLY on boundary partial P1 (atan2(0,0) singularity test!)
    const auto f4 = make_polar_fourier_shape("f4", 1.0, {{4, 0.09, 0.0}});
    for (double phi : {0.0, 0.31, kPi / 4.0, 1.93, 4.17}) {
        const Vec2 bp = f4.boundary_point(phi);
        const auto r = collide_polar_fourier(f4, {0, 0, 0}, f4, {bp.x, bp.y, 0.42});
        check(r.verdict == Verdict::Overlap, "center c2 on boundary of P1 certifies Overlap without singularity");
    }
    std::cout << "[OK] containment (concentric, off-center, swapped) and c2-on-boundary singularity tests\n";
}

void test_high_frequency_and_narrow_pockets() {
    using namespace rsa_fourier;

    // High-frequency 12- and 16-lobe star where coarse 32-pt or 64-pt sampling misses narrow lobe tips!
    const auto hf = make_polar_fourier_shape("hf16", 1.0, {{12, 0.06, 0.0}, {16, 0.04, -0.02}});
    check(hf.convexity == ConvexityStatus::StrictlyNonconvex, "hf16 nonconvex");

    // Find exact kiss distance at an interlocking angle
    const double alpha = 0.17, t1 = 0.0, t2 = 0.23;
    const double d_kiss = mpfr_find_kiss_distance(hf, t1, hf, t2, alpha, 4096);
    const Pose2D q1{0.0, 0.0, t1};
    for (double delta : {1e-5, 1e-7, 1e-9}) {
        const Pose2D q_ov{(d_kiss - delta) * std::cos(alpha), (d_kiss - delta) * std::sin(alpha), t2};
        const Pose2D q_dj{(d_kiss + delta) * std::cos(alpha), (d_kiss + delta) * std::sin(alpha), t2};
        const auto r_ov = collide_polar_fourier(hf, q1, hf, q_ov, {.enable_fast_witness = false});
        const auto r_dj = collide_polar_fourier(hf, q1, hf, q_dj);
        check(r_ov.verdict == Verdict::Overlap, "hf16 pure B&B catches narrow overlap at -" + std::to_string(delta));
        check(r_dj.verdict == Verdict::Disjoint, "hf16 certifies narrow disjoint at +" + std::to_string(delta));
    }

    // Randomized 200 hard near-boundary poses for asymmetric mixed harmonic verified against 256-bit MPFR
    const auto asym = make_polar_fourier_shape(
        "asym", 1.0, {{2, 0.14, -0.03}, {3, 0.04, -0.08}, {5, 0.06, 0.02}, {7, -0.02, 0.04}});
    std::mt19937_64 rng(20261224ULL);
    std::uniform_real_distribution<double> u_ang(0.0, kTwoPi);
    std::uniform_real_distribution<double> u_rad(0.95 * asym.r_min_lo() * 2.0, 1.02 * asym.r_max_hi() * 2.0);
    int n_ov = 0, n_dj = 0, n_und = 0;
    for (int i = 0; i < 200; ++i) {
        const Pose2D a{0.0, 0.0, u_ang(rng)};
        const double ang = u_ang(rng);
        const double dist = u_rad(rng);
        const Pose2D b{dist * std::cos(ang), dist * std::sin(ang), u_ang(rng)};
        const auto res = collide_polar_fourier(asym, a, asym, b);
        const double mp = mpfr_global_max_f12(asym, a, asym, b, 1024);
        const double mc1 = mpfr_point_margin(asym, b, {a.x, a.y});
        const double mc2 = mpfr_point_margin(asym, a, {b.x, b.y});
        const bool mpfr_ov = (mp > 0.0 || mc1 > 0.0 || mc2 > 0.0);
        if (res.verdict == Verdict::Overlap) {
            check(mpfr_ov, "random asym overlap matches MPFR");
            ++n_ov;
        } else if (res.verdict == Verdict::Disjoint) {
            check(!mpfr_ov, "random asym disjoint matches MPFR");
            ++n_dj;
        } else {
            check(std::abs(mp) < 1e-10, "random asym undecided only near tangency");
            ++n_und;
        }
    }
    std::cout << "[OK] high-frequency K=16 interlocking + 200 random mixed-harmonic poses vs 256-bit MPFR "
              << "(ov=" << n_ov << ", dj=" << n_dj << ", und=" << n_und << ", 0 unsound)\n";
}

void test_voxel_exclusion_and_reference_grid() {
    const auto f4 = rsa_fourier::make_polar_fourier_shape("f4_cont", 1.0, {{4, 0.09, 0.0}});
    const auto g32 = rsa_input::from_polar_fourier("f4_32", 1.0, {{4, 0.09, 0.0}}, 32, rsa_input::CurveTarget::Polygon);
    const auto g64 = rsa_input::from_polar_fourier("f4_64", 1.0, {{4, 0.09, 0.0}}, 64, rsa_input::CurveTarget::Polygon);

    const auto sh32 = rsa_input::to_atlas_shape(g32);
    const auto sh64 = rsa_input::to_atlas_shape(g64);

    // Exact 8192-pose grid from reference/fourier-179/check.sh
    constexpr double delta_safe = 0.06;
    const double delta_theta = delta_safe / f4.r_max_hi();
    int cont_ov = 0, cont_dj = 0, cont_und = 0;
    int poly32_diff = 0, poly64_diff = 0;
    int cont_elim = 0, atlas32_elim = 0;
    int cert_checks = 0;

    nonconvex_rsa::RotatedTemplate tpl1_32, tpl1_64;
    nonconvex_rsa::build_rotated_template(sh32, 1.0, 0.0, tpl1_32);
    nonconvex_rsa::build_rotated_template(sh64, 1.0, 0.0, tpl1_64);
    std::vector<double> ds32(sh32.prims.size(), delta_safe);
    std::vector<double> cl32(sh32.clusters.size(), delta_safe);

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-1.0, 1.0);

    const auto t0 = std::chrono::steady_clock::now();
    for (int j = 0; j < 16; ++j) {
        const double d = rsa_fourier::kHalfPi * (j + 0.227) / 16.0;
        const double cd = std::cos(d), sd = std::sin(d);
        for (int k = 0; k < 16; ++k) {
            const double t2 = rsa_fourier::kHalfPi * (k + 0.382) / 16.0;
            nonconvex_rsa::PlacedParticle p2_32, p2_64;
            p2_32.theta = t2; p2_32.ct = std::cos(t2); p2_32.st = std::sin(t2);
            nonconvex_rsa::build_rotated_template(sh32, p2_32.ct, p2_32.st, p2_32.rot_tpl);
            p2_64.theta = t2; p2_64.ct = p2_32.ct; p2_64.st = p2_32.st;
            nonconvex_rsa::build_rotated_template(sh64, p2_64.ct, p2_64.st, p2_64.rot_tpl);

            for (int l = 0; l < 32; ++l) {
                const double r = 0.83 + 0.014 * l;
                const rsa_fourier::Pose2D q1{0.0, 0.0, 0.0};
                const rsa_fourier::Pose2D q2{r * cd, r * sd, t2};

                const auto rc = rsa_fourier::collide_polar_fourier(f4, q1, f4, q2);
                if (rc.verdict == rsa_fourier::Verdict::Overlap) ++cont_ov;
                else if (rc.verdict == rsa_fourier::Verdict::Disjoint) ++cont_dj;
                else ++cont_und;

                p2_32.x = q2.x; p2_32.y = q2.y;
                p2_64.x = q2.x; p2_64.y = q2.y;
                const nonconvex_rsa::PoseShift shf32{{q2.x, q2.y}, {0.0, 0.0}, &p2_32};
                const nonconvex_rsa::PoseShift shf64{{q2.x, q2.y}, {0.0, 0.0}, &p2_64};
                const bool ov32 = nonconvex_rsa::shapes_overlap(sh32, tpl1_32, p2_32, shf32);
                const bool ov64 = nonconvex_rsa::shapes_overlap(sh64, tpl1_64, p2_64, shf64);

                if ((rc.verdict == rsa_fourier::Verdict::Overlap) != ov32) ++poly32_diff;
                if ((rc.verdict == rsa_fourier::Verdict::Overlap) != ov64) ++poly64_diff;

                if (nonconvex_rsa::particle_eliminates_voxel(
                        sh32, tpl1_32, p2_32, shf32, ds32.data(),
                        sh32.use_clusters ? cl32.data() : nullptr, -1.0)) {
                    ++atlas32_elim;
                }
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_8192 = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Test conservative voxel exclusion on the same 8192 poses (and audit soundness on 8 corners + 8 random poses per blocked cell!)
    const auto tv0 = std::chrono::steady_clock::now();
    for (int j = 0; j < 16; ++j) {
        const double d = rsa_fourier::kHalfPi * (j + 0.227) / 16.0;
        const double cd = std::cos(d), sd = std::sin(d);
        for (int k = 0; k < 16; ++k) {
            const double t2 = rsa_fourier::kHalfPi * (k + 0.382) / 16.0;
            for (int l = 0; l < 32; ++l) {
                const double r = 0.83 + 0.014 * l;
                const rsa_fourier::Pose2D q1{0.0, 0.0, 0.0};
                const rsa_fourier::Pose2D q2{r * cd, r * sd, t2};
                // Half-widths matching an equivalent L_inf voxel box inscribed in delta_safe pose perturbation
                const auto vx = rsa_fourier::pose_ball_blocked_polar_fourier(
                    f4, q1, f4, q2, delta_safe * 0.5, delta_theta * 0.5);
                if (vx.blocked) {
                    ++cont_elim;
                    // Audit EVERY 16th blocked cell exhaustively at all 8 corners + 8 interior points!
                    if ((cont_elim & 15) == 0) {
                        const double hx = delta_safe * 0.5, ht = delta_theta * 0.5;
                        for (int c = 0; c < 8; ++c) {
                            const rsa_fourier::Pose2D corner{
                                q2.x + ((c & 1) ? hx : -hx),
                                q2.y + ((c & 2) ? hx : -hx),
                                q2.theta + ((c & 4) ? ht : -ht),
                            };
                            check(rsa_fourier::collide_polar_fourier(f4, q1, f4, corner).verdict == rsa_fourier::Verdict::Overlap,
                                  "certified-blocked voxel corner MUST overlap!");
                            ++cert_checks;
                        }
                        for (int s = 0; s < 8; ++s) {
                            const rsa_fourier::Pose2D samp{q2.x + u(rng) * hx, q2.y + u(rng) * hx, q2.theta + u(rng) * ht};
                            check(rsa_fourier::collide_polar_fourier(f4, q1, f4, samp).verdict == rsa_fourier::Verdict::Overlap,
                                  "certified-blocked voxel interior sample MUST overlap!");
                            ++cert_checks;
                        }
                    }
                }
            }
        }
    }
    const auto tv1 = std::chrono::steady_clock::now();
    const double ms_vox = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

    check(cont_und == 0, "all 8192 grid poses cleanly decided by continuous Fourier");
    check(poly64_diff <= poly32_diff, "64-gon converges closer to continuous Fourier than 32-gon");
    check(atlas32_elim == 4772, "Atlas 4-piece matches reference/fourier-179 eliminations_4 == 4772");
    check(cont_elim > 4500, "continuous Fourier conservative voxel exclusion eliminates strong majority of deep cells");

    std::cout << "[OK] 8192-pose reference grid: cont_ov=" << cont_ov << " cont_dj=" << cont_dj
              << " (vs 32-gon diffs=" << poly32_diff << ", vs 64-gon diffs=" << poly64_diff << ")\n"
              << "     conservative voxel exclusion: cont_elim=" << cont_elim
              << " (atlas4_elim=" << atlas32_elim << ", " << cert_checks << " corner/interior audits: 0 false exclusions)\n"
              << "     grid time (cont+atlas): " << ms_8192 << " ms, voxel exclusion 8192 cells: " << ms_vox << " ms\n";
}

void test_preprocessing_optimization_and_benchmarks() {
    using namespace rsa_input;

    // 1. Optimal piece count & verified C4 symmetry for f4 concave N=32, 64, 128
    const auto f4_32 = from_polar_fourier("f4_32", 1.0, {{4, 0.09, 0.0}}, 32, CurveTarget::Polygon);
    const auto f4_64 = from_polar_fourier("f4_64", 1.0, {{4, 0.09, 0.0}}, 64, CurveTarget::Polygon);
    const auto f4_128 = from_polar_fourier("f4_128", 1.0, {{4, 0.09, 0.0}}, 128, CurveTarget::Polygon);
    check(f4_32.primitives.size() == 4 && f4_32.verified_dyadic_symmetry == 4, "f4 N=32 -> 4 pieces, exact C4");
    check(f4_64.primitives.size() == 12 && f4_64.verified_dyadic_symmetry == 4, "f4 N=64 -> 12 pieces, exact C4");
    check(f4_128.primitives.size() == 28 && f4_128.verified_dyadic_symmetry == 4, "f4 N=128 -> 28 pieces, exact C4");

    const auto sh32_full = to_atlas_shape(f4_32);
    const auto sh32_fold = to_atlas_shape_folded(f4_32);
    check(std::abs(sh32_full.theta_period - nonconvex_rsa::TWO_PI) < 1e-12, "default Atlas keeps full 2pi");
    check(std::abs(sh32_fold.theta_period - nonconvex_rsa::HALF_PI) < 1e-12, "folded Atlas gets exact pi/2");

    // 2. Convex N=256 with C4 symmetry folds cleanly via symmetric radial split!
    const auto f4_cvx256 = from_polar_fourier("f4_cvx256", 1.0, {{4, 0.04, 0.0}}, 256, CurveTarget::Polygon);
    check(f4_cvx256.is_convex && f4_cvx256.verified_dyadic_symmetry == 4, "f4 convex 256 has exact C4");
    const auto sh256_fold = to_atlas_shape_folded(f4_cvx256);
    check(std::abs(sh256_fold.theta_period - nonconvex_rsa::HALF_PI) < 1e-12, "convex 256-gon folds to pi/2 in Atlas");

    // 3. Asymmetric & irrational-angle (C3) shapes MUST NOT fold dyadic symmetry in Atlas!
    const auto asym = from_polar_fourier("asym", 1.0, {{4, 0.09, 0.0}, {3, 0.02, 0.0}}, 32, CurveTarget::Polygon);
    check(asym.verified_dyadic_symmetry == 1 && asym.verified_continuous_symmetry == 1, "asym symmetry == 1");
    check(std::abs(to_atlas_shape_folded(asym).theta_period - nonconvex_rsa::TWO_PI) < 1e-12, "asym not folded");

    const auto c3 = from_polar_fourier("c3", 1.0, {{3, 0.14, 0.0}}, 36, CurveTarget::Polygon);
    check(c3.verified_continuous_symmetry == 3 && c3.verified_dyadic_symmetry == 1,
          "C3 polygon honest: continuous=3, dyadic=1 (irrational 120 deg not bit-exact in binary64)");
    check(std::abs(to_atlas_shape_folded(c3).theta_period - nonconvex_rsa::TWO_PI) < 1e-12, "C3 not falsely folded");

    // 4. Single-pair microbenchmark: continuous Fourier vs Atlas 4-piece vs Atlas 32-piece fan
    const auto f4_cont = rsa_fourier::make_polar_fourier_shape("f4_cont", 1.0, {{4, 0.09, 0.0}});
    // Build 32-triangle fan for the exact same polygon
    std::vector<Primitive> fan32;
    for (const auto& pr : f4_32.primitives) {
        for (size_t i = 1; i + 1 < pr.vertices.size(); ++i) {
            fan32.push_back(Primitive::poly({pr.vertices[0], pr.vertices[i], pr.vertices[i + 1]}, 0.0));
        }
    }
    check(fan32.size() == 32, "fan has 32 triangles");
    const auto sh32_fan = to_atlas_shape(from_primitives("f4_fan32", fan32));

    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> u_ang(0.0, kTwoPi);
    std::uniform_real_distribution<double> u_near(0.85, 1.30);
    std::uniform_real_distribution<double> u_box(0.0, 4.0);
    constexpr int N_BENCH = 4000;
    std::vector<rsa_fourier::Pose2D> near_q(N_BENCH), box_q(N_BENCH);
    for (int i = 0; i < N_BENCH; ++i) {
        const double a = u_ang(rng);
        const double r = u_near(rng);
        near_q[static_cast<size_t>(i)] = {r * std::cos(a), r * std::sin(a), u_ang(rng)};
        box_q[static_cast<size_t>(i)] = {u_box(rng) - 2.0, u_box(rng) - 2.0, u_ang(rng)};
    }

    auto bench_pair = [&](const std::vector<rsa_fourier::Pose2D>& qs, const std::string& tag) {
        volatile int sink = 0;
        const rsa_fourier::Pose2D origin{0.0, 0.0, 0.0};
        nonconvex_rsa::RotatedTemplate p1_4, p1_32;
        nonconvex_rsa::build_rotated_template(sh32_full, 1.0, 0.0, p1_4);
        nonconvex_rsa::build_rotated_template(sh32_fan, 1.0, 0.0, p1_32);

        auto t0 = std::chrono::steady_clock::now();
        int c_ov = 0;
        for (const auto& q : qs) {
            if (rsa_fourier::collide_polar_fourier(f4_cont, origin, f4_cont, q).verdict == rsa_fourier::Verdict::Overlap) ++c_ov;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns_cont = std::chrono::duration<double, std::nano>(t1 - t0).count() / N_BENCH;

        t0 = std::chrono::steady_clock::now();
        int a4_ov = 0;
        nonconvex_rsa::PlacedParticle p2;
        for (const auto& q : qs) {
            p2.x = q.x; p2.y = q.y; p2.theta = q.theta; p2.ct = std::cos(q.theta); p2.st = std::sin(q.theta);
            nonconvex_rsa::build_rotated_template(sh32_full, p2.ct, p2.st, p2.rot_tpl);
            const nonconvex_rsa::PoseShift shf{{q.x, q.y}, {0.0, 0.0}, &p2};
            if (nonconvex_rsa::shapes_overlap(sh32_full, p1_4, p2, shf)) ++a4_ov;
        }
        t1 = std::chrono::steady_clock::now();
        double ns_a4 = std::chrono::duration<double, std::nano>(t1 - t0).count() / N_BENCH;

        t0 = std::chrono::steady_clock::now();
        int a32_ov = 0;
        for (const auto& q : qs) {
            p2.x = q.x; p2.y = q.y; p2.theta = q.theta; p2.ct = std::cos(q.theta); p2.st = std::sin(q.theta);
            nonconvex_rsa::build_rotated_template(sh32_fan, p2.ct, p2.st, p2.rot_tpl);
            const nonconvex_rsa::PoseShift shf{{q.x, q.y}, {0.0, 0.0}, &p2};
            if (nonconvex_rsa::shapes_overlap(sh32_fan, p1_32, p2, shf)) ++a32_ov;
        }
        t1 = std::chrono::steady_clock::now();
        double ns_a32 = std::chrono::duration<double, std::nano>(t1 - t0).count() / N_BENCH;
        sink = c_ov + a4_ov + a32_ov;
        (void)sink;
        std::cout << std::fixed << std::setprecision(1)
                  << "  [pair-bench " << tag << "] cont_fourier=" << ns_cont << " ns/pair (ov=" << c_ov
                  << ") | atlas_4piece=" << ns_a4 << " ns/pair (ov=" << a4_ov
                  << ") | atlas_32fan=" << ns_a32 << " ns/pair (ov=" << a32_ov << ")\n";
    };

    bench_pair(box_q, "broad_L4_mix");
    bench_pair(near_q, "hard_annulus");

    // 5. Full-box Atlas throughput comparison (L=12, 4 seeds) showing auto-preprocessing speedup
    auto run_boxes = [&](const nonconvex_rsa::UnionShape& sh, const std::string& label) {
        const auto t0 = std::chrono::steady_clock::now();
        int tot_acc = 0;
        for (uint64_t seed = 101; seed <= 104; ++seed) {
            nonconvex_rsa::SimTask t;
            t.label = label; t.shape_id = sh.id; t.L = 12.0; t.seed = seed;
            t.tau_prefill = 32.0; t.voxel_finish = true; t.verify_overlap = true;
            const auto r = nonconvex_rsa::run_single_task(sh, t);
            check(r.endpoint_status == "voxel_eliminated_fp64" && r.overlap_pairs == 0, label + " saturated");
            tot_acc += r.final_accepted;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "  [full-box 4x L=12] " << label << ": " << ms << " ms ("
                  << (4000.0 / ms) << " boxes/s, avg_acc=" << (tot_acc / 4.0) << ")\n";
        return ms;
    };
    const double ms_fan = run_boxes(sh32_fan, "fan32_full2pi");
    const double ms_opt = run_boxes(sh32_full, "auto4_full2pi");
    const double ms_sym = run_boxes(sh32_fold, "auto4_fold_pi2");
    check(ms_opt < ms_fan * 0.15, "auto 4-piece decomposition >= 6x faster than 32-fan even on small L=12");
    check(ms_sym < ms_opt * 0.6, "verified C4 symmetry folding gives further speedup");
    std::cout << "[OK] preprocessing optimization & single-pair vs full-box benchmarks complete\n";
}

} // namespace

int main() {
    test_domain_and_convexity();
    test_near_tangency_against_mpfr();
    test_containment_and_center_on_boundary();
    test_high_frequency_and_narrow_pockets();
    test_voxel_exclusion_and_reference_grid();
    test_preprocessing_optimization_and_benchmarks();
    std::cout << "ALL FOURIER COLLISION & PREPROCESSING TESTS PASSED (" << g_pass << " assertions)\n";
    return 0;
}
