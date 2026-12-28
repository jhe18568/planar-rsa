// Comprehensive Full-Box Continuous Polar Fourier RSA Acceptance & Adversarial Test Suite
//
// Verifies:
//   1. Strict manual theta_period canonical validation across C++ & JSON entries
//      (polar_fourier, ellipse, polygon/arc_spline, unions): accepts only omitted default,
//      exact TWO_PI, or canonical TWO_PI/m for a proven symmetry divisor m; explicitly rejects
//      approximate values (e.g. 0.78539816339749), adjacent floats, broken symmetry, and <=0/NaN/Inf.
//   2. Diverse & adversarial valid continuous polar Fourier families (convex, nonconvex,
//      narrow pockets, high-frequency, odd, mixed phase-shifted asymmetric, near-symmetric
//      5e-10 perturbation, pure disk, and 6 randomly generated valid shapes) run to complete
//      full-box saturation through the single reusable C++ Monte Carlo + voxel engine.
//   3. Cross-entry bit-for-bit parity (direct == rsa_input == batch JSON == CLI), 1T == 4T
//      OpenMP determinism, inspect-shapes, and test-pairs (near-contact f8 gap & tangency Undecided).
//   4. Full-lifecycle independent 256-bit MPFR outward-rounded interval audit (Stage 1 prefill
//      AND real Stage 2 late-stage trials through box saturation, PLUS 100% of deleted voxels
//      and exact 3D space-partition volume conservation, protocol counts, and physical clocks)
//      on 8th-harmonic f8 and asymmetric mixed-mode nonconvex shapes.
//   5. Strict Undecided non-fabrication (Stages 1/2/3 + voxel) & explicit unsupported-backend rejections.
//
// Compile & run from repository root:
//   g++ -std=c++20 -fopenmp -O3 -march=native -Wall -Wextra -fno-fast-math -ffp-contract=off -I. tests/test_continuous_rsa.cpp -lmpfr -lgmp -o build/test_continuous_rsa
//   ./build/test_continuous_rsa

#include "include/rsa_atlas.hpp"
#include "include/rsa_fourier_collision.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"

#include <mpfr.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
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
// Independent 256-bit MPFR Outward-Rounded Interval Engine (MPFR_RNDD / MPFR_RNDU)
// Zero code shared with rsa_fourier::iv!
// ============================================================================
struct MpfrIv {
    static constexpr mpfr_prec_t P = 256;
    mpfr_t lo, hi;

    MpfrIv() {
        mpfr_init2(lo, P);
        mpfr_init2(hi, P);
        mpfr_set_zero(lo, 1);
        mpfr_set_zero(hi, 1);
    }
    explicit MpfrIv(double v) {
        mpfr_init2(lo, P);
        mpfr_init2(hi, P);
        mpfr_set_d(lo, v, MPFR_RNDD);
        mpfr_set_d(hi, v, MPFR_RNDU);
    }
    MpfrIv(double a, double b) {
        mpfr_init2(lo, P);
        mpfr_init2(hi, P);
        mpfr_set_d(lo, a, MPFR_RNDD);
        mpfr_set_d(hi, b, MPFR_RNDU);
    }
    MpfrIv(const MpfrIv& o) {
        mpfr_init2(lo, P);
        mpfr_init2(hi, P);
        mpfr_set(lo, o.lo, MPFR_RNDD);
        mpfr_set(hi, o.hi, MPFR_RNDU);
    }
    MpfrIv& operator=(const MpfrIv& o) {
        if (this != &o) {
            mpfr_set(lo, o.lo, MPFR_RNDD);
            mpfr_set(hi, o.hi, MPFR_RNDU);
        }
        return *this;
    }
    ~MpfrIv() {
        mpfr_clear(lo);
        mpfr_clear(hi);
    }

    double lo_d() const { return mpfr_get_d(lo, MPFR_RNDD); }
    double hi_d() const { return mpfr_get_d(hi, MPFR_RNDU); }
    bool contains_zero() const { return mpfr_sgn(lo) <= 0 && mpfr_sgn(hi) >= 0; }
    bool strict_pos() const { return mpfr_sgn(lo) > 0; }
    bool strict_neg() const { return mpfr_sgn(hi) < 0; }

    double width_d() const {
        mpfr_t w;
        mpfr_init2(w, P);
        mpfr_sub(w, hi, lo, MPFR_RNDU);
        const double d = mpfr_get_d(w, MPFR_RNDU);
        mpfr_clear(w);
        return d;
    }
};

const MpfrIv& mpfr_pi_iv() {
    static const MpfrIv kPi = [] {
        MpfrIv r;
        mpfr_const_pi(r.lo, MPFR_RNDD);
        mpfr_const_pi(r.hi, MPFR_RNDU);
        return r;
    }();
    return kPi;
}

const MpfrIv& mpfr_two_pi_iv() {
    static const MpfrIv kTwoPi = [] {
        MpfrIv r;
        mpfr_mul_ui(r.lo, mpfr_pi_iv().lo, 2, MPFR_RNDD);
        mpfr_mul_ui(r.hi, mpfr_pi_iv().hi, 2, MPFR_RNDU);
        return r;
    }();
    return kTwoPi;
}

MpfrIv m_add(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_add(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_add(r.hi, a.hi, b.hi, MPFR_RNDU);
    return r;
}

MpfrIv m_sub(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_sub(r.lo, a.lo, b.hi, MPFR_RNDD);
    mpfr_sub(r.hi, a.hi, b.lo, MPFR_RNDU);
    return r;
}

MpfrIv m_scale(const MpfrIv& a, double c) {
    MpfrIv r;
    if (c >= 0.0) {
        mpfr_mul_d(r.lo, a.lo, c, MPFR_RNDD);
        mpfr_mul_d(r.hi, a.hi, c, MPFR_RNDU);
    } else {
        mpfr_mul_d(r.lo, a.hi, c, MPFR_RNDD);
        mpfr_mul_d(r.hi, a.lo, c, MPFR_RNDU);
    }
    return r;
}

MpfrIv m_scale_si(const MpfrIv& a, long k) {
    MpfrIv r;
    if (k >= 0) {
        mpfr_mul_si(r.lo, a.lo, k, MPFR_RNDD);
        mpfr_mul_si(r.hi, a.hi, k, MPFR_RNDU);
    } else {
        mpfr_mul_si(r.lo, a.hi, k, MPFR_RNDD);
        mpfr_mul_si(r.hi, a.lo, k, MPFR_RNDU);
    }
    return r;
}

MpfrIv m_mul(const MpfrIv& a, const MpfrIv& b) {
    mpfr_t p0, p1, p2, p3, q0, q1, q2, q3;
    mpfr_inits2(MpfrIv::P, p0, p1, p2, p3, q0, q1, q2, q3, static_cast<mpfr_ptr>(nullptr));
    mpfr_mul(p0, a.lo, b.lo, MPFR_RNDD); mpfr_mul(q0, a.lo, b.lo, MPFR_RNDU);
    mpfr_mul(p1, a.lo, b.hi, MPFR_RNDD); mpfr_mul(q1, a.lo, b.hi, MPFR_RNDU);
    mpfr_mul(p2, a.hi, b.lo, MPFR_RNDD); mpfr_mul(q2, a.hi, b.lo, MPFR_RNDU);
    mpfr_mul(p3, a.hi, b.hi, MPFR_RNDD); mpfr_mul(q3, a.hi, b.hi, MPFR_RNDU);
    MpfrIv r;
    mpfr_min(p0, p0, p1, MPFR_RNDD); mpfr_min(p2, p2, p3, MPFR_RNDD); mpfr_min(r.lo, p0, p2, MPFR_RNDD);
    mpfr_max(q0, q0, q1, MPFR_RNDU); mpfr_max(q2, q2, q3, MPFR_RNDU); mpfr_max(r.hi, q0, q2, MPFR_RNDU);
    mpfr_clears(p0, p1, p2, p3, q0, q1, q2, q3, static_cast<mpfr_ptr>(nullptr));
    return r;
}

MpfrIv m_sqr(const MpfrIv& a) {
    mpfr_t a2d, b2d, a2u, b2u;
    mpfr_inits2(MpfrIv::P, a2d, b2d, a2u, b2u, static_cast<mpfr_ptr>(nullptr));
    mpfr_mul(a2d, a.lo, a.lo, MPFR_RNDD);
    mpfr_mul(b2d, a.hi, a.hi, MPFR_RNDD);
    mpfr_mul(a2u, a.lo, a.lo, MPFR_RNDU);
    mpfr_mul(b2u, a.hi, a.hi, MPFR_RNDU);
    MpfrIv r;
    if (a.contains_zero()) {
        mpfr_set_zero(r.lo, 1);
        mpfr_max(r.hi, a2u, b2u, MPFR_RNDU);
    } else {
        mpfr_min(r.lo, a2d, b2d, MPFR_RNDD);
        mpfr_max(r.hi, a2u, b2u, MPFR_RNDU);
    }
    mpfr_clears(a2d, b2d, a2u, b2u, static_cast<mpfr_ptr>(nullptr));
    return r;
}

MpfrIv m_sqrt(const MpfrIv& a) {
    MpfrIv r;
    if (mpfr_sgn(a.lo) <= 0) mpfr_set_zero(r.lo, 1);
    else mpfr_sqrt(r.lo, a.lo, MPFR_RNDD);
    if (mpfr_sgn(a.hi) <= 0) mpfr_set_zero(r.hi, 1);
    else mpfr_sqrt(r.hi, a.hi, MPFR_RNDU);
    return r;
}

MpfrIv m_hypot(const MpfrIv& x, const MpfrIv& y) {
    return m_sqrt(m_add(m_sqr(x), m_sqr(y)));
}

MpfrIv m_intersect(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_max(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_min(r.hi, a.hi, b.hi, MPFR_RNDU);
    if (mpfr_cmp(r.lo, r.hi) > 0) return a; // conservative fallback if disjoint
    return r;
}

MpfrIv m_hull(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_min(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_max(r.hi, a.hi, b.hi, MPFR_RNDU);
    return r;
}

// Rigorous 256-bit MPFR interval cos(I) without angle reduction pitfalls
MpfrIv m_cos(const MpfrIv& a) {
    mpfr_t w;
    mpfr_init2(w, MpfrIv::P);
    mpfr_sub(w, a.hi, a.lo, MPFR_RNDU);
    const bool full = (mpfr_cmp(w, mpfr_two_pi_iv().lo) >= 0);
    mpfr_clear(w);
    if (full) return MpfrIv(-1.0, 1.0);

    mpfr_t c1d, c1u, c2d, c2u, ex_lo, ex_hi;
    mpfr_inits2(MpfrIv::P, c1d, c1u, c2d, c2u, ex_lo, ex_hi, static_cast<mpfr_ptr>(nullptr));
    mpfr_cos(c1d, a.lo, MPFR_RNDD); mpfr_cos(c1u, a.lo, MPFR_RNDU);
    mpfr_cos(c2d, a.hi, MPFR_RNDD); mpfr_cos(c2u, a.hi, MPFR_RNDU);
    MpfrIv r;
    mpfr_min(r.lo, c1d, c2d, MPFR_RNDD);
    mpfr_max(r.hi, c1u, c2u, MPFR_RNDU);

    // Check every integer multiple n*pi overlapping [a.lo, a.hi]
    const double pi_approx = 3.141592653589793;
    const long long n_min = static_cast<long long>(std::floor(a.lo_d() / pi_approx)) - 1;
    const long long n_max = static_cast<long long>(std::ceil(a.hi_d() / pi_approx)) + 1;
    const auto& pi = mpfr_pi_iv();
    for (long long n = n_min; n <= n_max; ++n) {
        if (n >= 0) {
            mpfr_mul_si(ex_lo, pi.lo, n, MPFR_RNDD);
            mpfr_mul_si(ex_hi, pi.hi, n, MPFR_RNDU);
        } else {
            mpfr_mul_si(ex_lo, pi.hi, n, MPFR_RNDD);
            mpfr_mul_si(ex_hi, pi.lo, n, MPFR_RNDU);
        }
        if (mpfr_cmp(ex_hi, a.lo) >= 0 && mpfr_cmp(ex_lo, a.hi) <= 0) {
            if ((n & 1LL) == 0) mpfr_set_si(r.hi, 1, MPFR_RNDU);
            else mpfr_set_si(r.lo, -1, MPFR_RNDD);
        }
    }
    mpfr_clears(c1d, c1u, c2d, c2u, ex_lo, ex_hi, static_cast<mpfr_ptr>(nullptr));
    return r;
}

// Rigorous 256-bit MPFR interval sin(I)
MpfrIv m_sin(const MpfrIv& a) {
    mpfr_t w;
    mpfr_init2(w, MpfrIv::P);
    mpfr_sub(w, a.hi, a.lo, MPFR_RNDU);
    const bool full = (mpfr_cmp(w, mpfr_two_pi_iv().lo) >= 0);
    mpfr_clear(w);
    if (full) return MpfrIv(-1.0, 1.0);

    mpfr_t s1d, s1u, s2d, s2u, ex_lo, ex_hi, hpi_lo, hpi_hi;
    mpfr_inits2(MpfrIv::P, s1d, s1u, s2d, s2u, ex_lo, ex_hi, hpi_lo, hpi_hi, static_cast<mpfr_ptr>(nullptr));
    mpfr_sin(s1d, a.lo, MPFR_RNDD); mpfr_sin(s1u, a.lo, MPFR_RNDU);
    mpfr_sin(s2d, a.hi, MPFR_RNDD); mpfr_sin(s2u, a.hi, MPFR_RNDU);
    MpfrIv r;
    mpfr_min(r.lo, s1d, s2d, MPFR_RNDD);
    mpfr_max(r.hi, s1u, s2u, MPFR_RNDU);

    const auto& pi = mpfr_pi_iv();
    mpfr_div_ui(hpi_lo, pi.lo, 2, MPFR_RNDD);
    mpfr_div_ui(hpi_hi, pi.hi, 2, MPFR_RNDU);
    const double pi_approx = 3.141592653589793;
    const long long n_min = static_cast<long long>(std::floor(a.lo_d() / pi_approx - 0.5)) - 1;
    const long long n_max = static_cast<long long>(std::ceil(a.hi_d() / pi_approx - 0.5)) + 1;
    for (long long n = n_min; n <= n_max; ++n) {
        const long long m = 2 * n + 1; // (n + 0.5)*pi = m * (pi/2)
        if (m >= 0) {
            mpfr_mul_si(ex_lo, hpi_lo, m, MPFR_RNDD);
            mpfr_mul_si(ex_hi, hpi_hi, m, MPFR_RNDU);
        } else {
            mpfr_mul_si(ex_lo, hpi_hi, m, MPFR_RNDD);
            mpfr_mul_si(ex_hi, hpi_lo, m, MPFR_RNDU);
        }
        if (mpfr_cmp(ex_hi, a.lo) >= 0 && mpfr_cmp(ex_lo, a.hi) <= 0) {
            if ((n & 1LL) == 0) mpfr_set_si(r.hi, 1, MPFR_RNDU);
            else mpfr_set_si(r.lo, -1, MPFR_RNDD);
        }
    }
    mpfr_clears(s1d, s1u, s2d, s2u, ex_lo, ex_hi, hpi_lo, hpi_hi, static_cast<mpfr_ptr>(nullptr));
    return r;
}

// Rigorous 256-bit MPFR atan2(Y, X) over a box not containing (0, 0). Returns false if origin in box.
bool m_atan2(const MpfrIv& y, const MpfrIv& x, MpfrIv& out) {
    if (x.contains_zero() && y.contains_zero()) return false;
    const bool shift_neg_x = (mpfr_sgn(x.hi) < 0 && y.contains_zero());
    mpfr_t tmp_d, tmp_u, nx, ny;
    mpfr_inits2(MpfrIv::P, tmp_d, tmp_u, nx, ny, static_cast<mpfr_ptr>(nullptr));
    const mpfr_t* xs[2] = {&x.lo, &x.hi};
    const mpfr_t* ys[2] = {&y.lo, &y.hi};
    bool first = true;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            if (shift_neg_x) {
                mpfr_neg(nx, *xs[ix], MPFR_RNDN);
                mpfr_neg(ny, *ys[iy], MPFR_RNDN);
                mpfr_atan2(tmp_d, ny, nx, MPFR_RNDD);
                mpfr_atan2(tmp_u, ny, nx, MPFR_RNDU);
                mpfr_add(tmp_d, tmp_d, mpfr_pi_iv().lo, MPFR_RNDD);
                mpfr_add(tmp_u, tmp_u, mpfr_pi_iv().hi, MPFR_RNDU);
            } else {
                mpfr_atan2(tmp_d, *ys[iy], *xs[ix], MPFR_RNDD);
                mpfr_atan2(tmp_u, *ys[iy], *xs[ix], MPFR_RNDU);
            }
            if (first) {
                mpfr_set(out.lo, tmp_d, MPFR_RNDD);
                mpfr_set(out.hi, tmp_u, MPFR_RNDU);
                first = false;
            } else {
                mpfr_min(out.lo, out.lo, tmp_d, MPFR_RNDD);
                mpfr_max(out.hi, out.hi, tmp_u, MPFR_RNDU);
            }
        }
    }
    mpfr_clears(tmp_d, tmp_u, nx, ny, static_cast<mpfr_ptr>(nullptr));
    return true;
}

struct MpfrPolarOracle {
    const rsa_fourier::PolarFourierShape& sh;
    double r_min_lo = 0.0;
    double r_max_hi = 0.0;
    double L1_hi = 0.0;

    explicit MpfrPolarOracle(const rsa_fourier::PolarFourierShape& s) : sh(s) {
        // Independently compute upward-rounded L1 bound in 256-bit MPFR
        MpfrIv l1(0.0);
        for (const auto& m : sh.modes) {
            const MpfrIv amp = m_hypot(MpfrIv(m.a), MpfrIv(m.b));
            l1 = m_add(l1, m_scale_si(amp, m.k));
        }
        L1_hi = l1.hi_d();

        // Independently certify tight global [r_min_lo, r_max_hi] via adaptive 256-bit MPFR subdivision!
        const int n_bins = std::max(64, 16 * std::max(1, sh.max_k));
        MpfrIv step;
        mpfr_div_ui(step.lo, mpfr_two_pi_iv().lo, static_cast<unsigned long>(n_bins), MPFR_RNDD);
        mpfr_div_ui(step.hi, mpfr_two_pi_iv().hi, static_cast<unsigned long>(n_bins), MPFR_RNDU);
        std::vector<MpfrIv> segs;
        segs.reserve(static_cast<size_t>(n_bins));
        for (int i = 0; i < n_bins; ++i) {
            MpfrIv dom;
            mpfr_mul_ui(dom.lo, step.lo, static_cast<unsigned long>(i), MPFR_RNDD);
            if (i + 1 == n_bins) mpfr_set(dom.hi, mpfr_two_pi_iv().hi, MPFR_RNDU);
            else mpfr_mul_ui(dom.hi, step.hi, static_cast<unsigned long>(i + 1), MPFR_RNDU);
            segs.push_back(dom);
        }
        r_min_lo = 0.0;
        r_max_hi = 1e300;
        for (int pass = 0; pass < 6; ++pass) {
            double best_min_hi = std::numeric_limits<double>::infinity();
            double best_max_lo = -std::numeric_limits<double>::infinity();
            double cur_min_lo = std::numeric_limits<double>::infinity();
            double cur_max_hi = -std::numeric_limits<double>::infinity();
            std::vector<std::pair<MpfrIv, MpfrIv>> vals;
            vals.reserve(segs.size());
            for (const auto& dom : segs) {
                const MpfrIv rv = eval_r_raw(dom);
                MpfrIv mid;
                mpfr_add(mid.lo, dom.lo, dom.hi, MPFR_RNDN);
                mpfr_div_ui(mid.lo, mid.lo, 2, MPFR_RNDN);
                mpfr_set(mid.hi, mid.lo, MPFR_RNDN);
                const MpfrIv rm = eval_r_direct(mid);
                best_min_hi = std::min(best_min_hi, rm.hi_d());
                best_max_lo = std::max(best_max_lo, rm.lo_d());
                cur_min_lo = std::min(cur_min_lo, rv.lo_d());
                cur_max_hi = std::max(cur_max_hi, rv.hi_d());
                vals.emplace_back(dom, rv);
            }
            r_min_lo = cur_min_lo;
            r_max_hi = cur_max_hi;
            std::vector<MpfrIv> next;
            for (const auto& [dom, rv] : vals) {
                if (rv.lo_d() <= best_min_hi || rv.hi_d() >= best_max_lo) {
                    MpfrIv mid;
                    mpfr_add(mid.lo, dom.lo, dom.hi, MPFR_RNDN);
                    mpfr_div_ui(mid.lo, mid.lo, 2, MPFR_RNDN);
                    mpfr_set(mid.hi, mid.lo, MPFR_RNDN);
                    MpfrIv l, r;
                    mpfr_set(l.lo, dom.lo, MPFR_RNDD); mpfr_set(l.hi, mid.hi, MPFR_RNDU);
                    mpfr_set(r.lo, mid.lo, MPFR_RNDD); mpfr_set(r.hi, dom.hi, MPFR_RNDU);
                    next.push_back(l);
                    next.push_back(r);
                }
            }
            if (next.empty()) break;
            segs.swap(next);
        }
    }

    MpfrIv eval_r_direct(const MpfrIv& phi) const {
        MpfrIv res(sh.a0);
        for (const auto& m : sh.modes) {
            const MpfrIv ka = m_scale_si(phi, m.k);
            if (m.a != 0.0) res = m_add(res, m_scale(m_cos(ka), m.a));
            if (m.b != 0.0) res = m_add(res, m_scale(m_sin(ka), m.b));
        }
        return res;
    }

    MpfrIv eval_dr_direct(const MpfrIv& phi) const {
        MpfrIv res(0.0);
        for (const auto& m : sh.modes) {
            const double fk = static_cast<double>(m.k);
            const MpfrIv ka = m_scale_si(phi, m.k);
            if (m.a != 0.0) res = m_add(res, m_scale(m_sin(ka), -fk * m.a));
            if (m.b != 0.0) res = m_add(res, m_scale(m_cos(ka), fk * m.b));
        }
        return res;
    }

    MpfrIv eval_r_raw(const MpfrIv& phi) const {
        const MpfrIv dir = eval_r_direct(phi);
        if (sh.modes.empty() || phi.width_d() == 0.0) return dir;
        MpfrIv mid;
        mpfr_add(mid.lo, phi.lo, phi.hi, MPFR_RNDN);
        mpfr_div_ui(mid.lo, mid.lo, 2, MPFR_RNDN);
        mpfr_set(mid.hi, mid.lo, MPFR_RNDN);
        const MpfrIv rm = eval_r_direct(mid);
        const MpfrIv dr = m_intersect(eval_dr_direct(phi), MpfrIv(-L1_hi, L1_hi));
        const MpfrIv ctr = m_add(rm, m_mul(m_sub(phi, mid), dr));
        return m_intersect(dir, ctr);
    }

    MpfrIv eval_r(const MpfrIv& phi) const {
        MpfrIv out = eval_r_raw(phi);
        if (r_min_lo > 0.0 && r_max_hi < 1e290) {
            out = m_intersect(out, MpfrIv(r_min_lo, r_max_hi));
        }
        return out;
    }

    // Rigorous point-or-box inside int(P) check in local frame: r(atan2(y,x)) - hypot(x,y) > 0
    bool local_box_strictly_inside(const MpfrIv& lx, const MpfrIv& ly) const {
        const MpfrIv d = m_hypot(lx, ly);
        if (d.hi_d() < r_min_lo) return true;
        MpfrIv ang;
        if (!m_atan2(ly, lx, ang)) return false;
        const MpfrIv margin = m_sub(eval_r(ang), d);
        return margin.strict_pos();
    }

    // Rigorous 3-valued pair collision proof in 256-bit MPFR (Overlap / Disjoint / Undecided)
    sphero_rsa::PairVerdict prove_pair(
        double dx_d, double dy_d, double t1_d, double t2_d, int max_iters = 4096
    ) const {
        const double dist_fast = std::hypot(dx_d, dy_d);
        if (dist_fast >= 2.0 * r_max_hi + 1e-9) return sphero_rsa::PairVerdict::Disjoint;
        if (dist_fast < 2.0 * r_min_lo - 1e-9) return sphero_rsa::PairVerdict::Overlap;

        const MpfrIv dx(dx_d), dy(dy_d), t1(t1_d), t2(t2_d);
        const MpfrIv c1 = m_cos(t1), s1 = m_sin(t1);
        const MpfrIv c2x = m_add(m_mul(c1, dx), m_mul(s1, dy));
        const MpfrIv c2y = m_sub(m_mul(c1, dy), m_mul(s1, dx));
        const MpfrIv dth = m_sub(t2, t1);
        const MpfrIv D = m_hypot(c2x, c2y);

        if (D.lo_d() >= 2.0 * r_max_hi) return sphero_rsa::PairVerdict::Disjoint;
        if (D.hi_d() < 2.0 * r_min_lo) return sphero_rsa::PairVerdict::Overlap;
        if (c2x.contains_zero() && c2y.contains_zero()) return sphero_rsa::PairVerdict::Undecided;

        MpfrIv alpha;
        if (!m_atan2(c2y, c2x, alpha)) return sphero_rsa::PairVerdict::Undecided;
        const MpfrIv r1a = eval_r(alpha);
        if (m_sub(r1a, D).strict_pos()) return sphero_rsa::PairVerdict::Overlap;
        const MpfrIv beta = m_sub(m_add(alpha, mpfr_pi_iv()), dth);
        const MpfrIv r2b = eval_r(beta);
        if (m_sub(r2b, D).strict_pos()) return sphero_rsa::PairVerdict::Overlap;
        if (m_sub(m_add(r1a, r2b), D).strict_pos()) return sphero_rsa::PairVerdict::Overlap;

        // Helper: rigorous 256-bit MPFR evaluation of f(phi_iv) = r2(atan2(p1-c2)-dth) - |p1-c2|
        auto eval_f = [&](const MpfrIv& phi_iv, MpfrIv& f_out) -> int {
            // returns: -1 = pruned outside outer disk, +1 = certified inside inner disk, 0 = evaluated, 2 = contains c2
            const MpfrIv r1 = eval_r(phi_iv);
            const MpfrIv vx = m_sub(m_mul(r1, m_cos(phi_iv)), c2x);
            const MpfrIv vy = m_sub(m_mul(r1, m_sin(phi_iv)), c2y);
            const MpfrIv d = m_hypot(vx, vy);
            if (d.lo_d() >= r_max_hi) return -1;
            if (d.hi_d() < r_min_lo) return +1;
            MpfrIv psi;
            if (!m_atan2(vy, vx, psi)) return 2;
            f_out = m_sub(eval_r(m_sub(psi, dth)), d);
            return 0;
        };

        // Determine active angular sector [phi_lo, phi_hi]
        double phi_lo = 0.0, phi_hi = mpfr_two_pi_iv().hi_d();
        if (D.lo_d() > r_max_hi * 1.0001) {
            const double ratio = std::min(1.0, (r_max_hi / D.lo_d()) * (1.0 + 1e-12));
            if (ratio < 1.0) {
                const double hs = std::asin(ratio) + 1e-9;
                if (2.0 * hs < 6.283) {
                    phi_lo = alpha.lo_d() - hs;
                    phi_hi = alpha.hi_d() + hs;
                }
            }
        }

        // Fast scalar candidate probe (MUST be certified by 256-bit MPFR eval_f to return Overlap!)
        {
            const double c1m = std::cos(t1_d), s1m = std::sin(t1_d);
            const double c2xm = c1m * dx_d + s1m * dy_d;
            const double c2ym = c1m * dy_d - s1m * dx_d;
            const double dthm = t2_d - t1_d;
            auto f_sc = [&](double p) {
                const double r1 = sh.eval_r(p);
                const double vx = r1 * std::cos(p) - c2xm;
                const double vy = r1 * std::sin(p) - c2ym;
                const double dd = std::hypot(vx, vy);
                if (dd <= 0.0) return r_min_lo;
                return sh.eval_r(std::atan2(vy, vx) - dthm) - dd;
            };
            const int n_pr = std::max(16, 4 * std::max(1, sh.max_k));
            const double step = (phi_hi - phi_lo) / n_pr;
            double bp = 0.5 * (phi_lo + phi_hi), bs = -1e9;
            for (int i = 0; i <= n_pr; ++i) {
                const double p = phi_lo + i * step;
                const double v = f_sc(p);
                if (v > bs) { bs = v; bp = p; }
            }
            if (bs > -0.05 * r_max_hi) {
                double a = std::max(phi_lo, bp - step), b = std::min(phi_hi, bp + step);
                constexpr double invphi = 0.6180339887498949;
                double c = b - invphi * (b - a), d = a + invphi * (b - a);
                double fc = f_sc(c), fd = f_sc(d);
                for (int it = 0; it < 20; ++it) {
                    if (fc < fd) { a = c; c = d; fc = fd; d = a + invphi * (b - a); fd = f_sc(d); }
                    else { b = d; d = c; fd = fc; c = b - invphi * (b - a); fc = f_sc(c); }
                }
                MpfrIv fm;
                const int st = eval_f(MpfrIv(0.5 * (a + b)), fm);
                if (st == +1 || (st == 0 && fm.strict_pos())) return sphero_rsa::PairVerdict::Overlap;
            }
        }

        // Rigorous 256-bit MPFR 1D Branch-and-Bound
        struct Node {
            double hi_key;
            MpfrIv dom;
            bool operator<(const Node& o) const noexcept { return hi_key < o.hi_key; }
        };
        std::priority_queue<Node> pq;
        auto push_dom = [&](const MpfrIv& dom) -> int {
            MpfrIv fv;
            const int st = eval_f(dom, fv);
            if (st == -1) return 0;
            if (st == +1) return 1;
            if (st == 2) { pq.push({r_max_hi, dom}); return 0; }
            if (fv.strict_pos()) return 1;
            if (fv.strict_neg()) return 0;
            // Check midpoint for fast certified overlap
            MpfrIv mid;
            mpfr_add(mid.lo, dom.lo, dom.hi, MPFR_RNDN);
            mpfr_div_ui(mid.lo, mid.lo, 2, MPFR_RNDN);
            mpfr_set(mid.hi, mid.lo, MPFR_RNDN);
            MpfrIv fm;
            const int sm = eval_f(mid, fm);
            if (sm == +1 || (sm == 0 && fm.strict_pos())) return 1;
            pq.push({fv.hi_d(), dom});
            return 0;
        };

        const int init_bins = std::max(12, 3 * std::max(1, sh.max_k));
        MpfrIv lo_m(phi_lo), hi_m(phi_hi), span = m_sub(hi_m, lo_m), h_m;
        mpfr_div_ui(h_m.lo, span.lo, static_cast<unsigned long>(init_bins), MPFR_RNDD);
        mpfr_div_ui(h_m.hi, span.hi, static_cast<unsigned long>(init_bins), MPFR_RNDU);
        for (int i = 0; i < init_bins; ++i) {
            MpfrIv seg;
            mpfr_mul_ui(seg.lo, h_m.lo, static_cast<unsigned long>(i), MPFR_RNDD);
            mpfr_add(seg.lo, lo_m.lo, seg.lo, MPFR_RNDD);
            if (i + 1 == init_bins) {
                mpfr_set(seg.hi, hi_m.hi, MPFR_RNDU);
            } else {
                mpfr_mul_ui(seg.hi, h_m.hi, static_cast<unsigned long>(i + 1), MPFR_RNDU);
                mpfr_add(seg.hi, lo_m.hi, seg.hi, MPFR_RNDU);
            }
            if (push_dom(seg) == 1) return sphero_rsa::PairVerdict::Overlap;
        }

        for (int it = 0; it < max_iters && !pq.empty(); ++it) {
            const Node cur = pq.top();
            pq.pop();
            if (cur.dom.width_d() <= 1e-24) return sphero_rsa::PairVerdict::Undecided;
            MpfrIv mid;
            mpfr_add(mid.lo, cur.dom.lo, cur.dom.hi, MPFR_RNDN);
            mpfr_div_ui(mid.lo, mid.lo, 2, MPFR_RNDN);
            mpfr_set(mid.hi, mid.lo, MPFR_RNDN);
            MpfrIv left, right;
            mpfr_set(left.lo, cur.dom.lo, MPFR_RNDD); mpfr_set(left.hi, mid.hi, MPFR_RNDU);
            mpfr_set(right.lo, mid.lo, MPFR_RNDD); mpfr_set(right.hi, cur.dom.hi, MPFR_RNDU);
            if (push_dom(left) == 1) return sphero_rsa::PairVerdict::Overlap;
            if (push_dom(right) == 1) return sphero_rsa::PairVerdict::Overlap;
        }
        return pq.empty() ? sphero_rsa::PairVerdict::Disjoint : sphero_rsa::PairVerdict::Undecided;
    }

    // Independent 256-bit MPFR rigorous proof of a deleted voxel certificate!
    // Proves that EVERY real pose in [xc +- (hx+eps_xy)] x [yc +- (hy+eps_xy)] x [tc +- (ht+eps_t)]
    // strictly overlaps placed particle `p` (at unwrapped relative position (ki.dx_p, ki.dy_p, p.theta)).
    bool prove_deleted_voxel(
        double p_theta,
        double tc,
        double hx, double hy, double ht,
        const sphero_rsa::VoxelKillInfo& ki,
        double eps_xy,
        double eps_t
    ) const {
        // Exact voxel box in voxel-centered coordinates (with FP sampling rounding margin)
        const MpfrIv x2(-(hx + eps_xy), hx + eps_xy);
        const MpfrIv y2(-(hy + eps_xy), hy + eps_xy);
        const MpfrIv t2(tc - ht - eps_t, tc + ht + eps_t);
        const MpfrIv px(ki.dx_p), py(ki.dy_p), pt(p_theta);
        const MpfrIv cp = m_cos(pt), sp = m_sin(pt);

        auto to_p_local = [&](const MpfrIv& wx, const MpfrIv& wy, MpfrIv& lx, MpfrIv& ly) {
            const MpfrIv ddx = m_sub(wx, px);
            const MpfrIv ddy = m_sub(wy, py);
            lx = m_add(m_mul(cp, ddx), m_mul(sp, ddy));
            ly = m_sub(m_mul(cp, ddy), m_mul(sp, ddx));
        };

        // Exact rotated bounding box of the 4 xy corners in P's local frame (tighter than interval corners)
        auto box_to_p_local = [&](const MpfrIv& bx, const MpfrIv& by, MpfrIv& lx, MpfrIv& ly) {
            const double xs[2] = {bx.lo_d(), bx.hi_d()};
            const double ys[2] = {by.lo_d(), by.hi_d()};
            bool first = true;
            for (double xv : xs) {
                for (double yv : ys) {
                    MpfrIv rx, ry;
                    to_p_local(MpfrIv(xv), MpfrIv(yv), rx, ry);
                    if (first) { lx = rx; ly = ry; first = false; }
                    else { lx = m_hull(lx, rx); ly = m_hull(ly, ry); }
                }
            }
        };

        if (ki.cert_kind == 1) {
            // InnerDisk (including full-column inscribed-disk elimination!)
            const MpfrIv d = m_hypot(m_sub(x2, px), m_sub(y2, py));
            return d.hi_d() < 2.0 * r_min_lo;
        }
        if (ki.cert_kind == 2) {
            // CenterInPlaced: every candidate center (x2, y2) lies strictly in int(P(p))
            MpfrIv lx, ly;
            box_to_p_local(x2, y2, lx, ly);
            return local_box_strictly_inside(lx, ly);
        }
        if (ki.cert_kind == 3) {
            // PlacedInCandidate: p's center (px, py) lies strictly in int(P(q2)) for all q2 in V
            const MpfrIv vx = m_sub(px, x2);
            const MpfrIv vy = m_sub(py, y2);
            const MpfrIv d = m_hypot(vx, vy);
            if (d.hi_d() < r_min_lo) return true;
            MpfrIv ang;
            if (!m_atan2(vy, vx, ang)) return false;
            return m_sub(eval_r(m_sub(ang, t2)), d).strict_pos();
        }
        if (ki.cert_kind == 4) {
            // PlacedWitnessInCandidate: fixed point w = (w_x, w_y) in int(P(p)) AND in int(P(q2)) for all q2 in V
            const MpfrIv wx(ki.w_x), wy(ki.w_y);
            MpfrIv wlx, wly;
            to_p_local(wx, wy, wlx, wly);
            if (!local_box_strictly_inside(wlx, wly)) return false;
            const MpfrIv vx = m_sub(wx, x2);
            const MpfrIv vy = m_sub(wy, y2);
            const MpfrIv d = m_hypot(vx, vy);
            if (d.hi_d() < r_min_lo) return true;
            MpfrIv ang;
            if (!m_atan2(vy, vx, ang)) return false;
            return m_sub(eval_r(m_sub(ang, t2)), d).strict_pos();
        }
        if (ki.cert_kind == 5) {
            // CandidateWitnessInPlaced: local (w_phi2, w_r2) strictly inside int(P2) maps into int(P(p)) for all q2 in V
            if (!(ki.w_r2 >= 0.0)) return false;
            const MpfrIv r2_bound = eval_r(MpfrIv(ki.w_phi2));
            if (!(ki.w_r2 < r2_bound.lo_d())) return false;
            // Transform into P's local frame cleanly (tight corner hull for (x2, y2), interval trig for t2 - pt + phi2)
            MpfrIv lx0, ly0;
            box_to_p_local(x2, y2, lx0, ly0);
            const MpfrIv rel_ang = m_add(m_sub(t2, pt), MpfrIv(ki.w_phi2));
            const MpfrIv wx_l = m_add(lx0, m_scale(m_cos(rel_ang), ki.w_r2));
            const MpfrIv wy_l = m_add(ly0, m_scale(m_sin(rel_ang), ki.w_r2));
            return local_box_strictly_inside(wx_l, wy_l);
        }
        return false;
    }
};

// ============================================================================
// 1. Strict Manual theta_period Validation (C++ & JSON Positive/Negative Cases)
// ============================================================================
void test_manual_theta_period_validation(const std::filesystem::path& tmp) {
    using namespace rsa_input;
    constexpr double k2Pi = sphero_rsa::TWO_PI;
    constexpr double kPi = sphero_rsa::PI;
    constexpr double kHalfPi = sphero_rsa::HALF_PI;
    constexpr double kPi4 = k2Pi / 8.0;
    constexpr double k2Pi3 = k2Pi / 3.0;

    // 1a. Continuous PolarFourier C++ positive & negative checks
    const auto g_f8 = from_polar_fourier_continuous("f8", 1.0, {{8, 0.06, 0.0}}, true);
    const auto g_f3 = from_polar_fourier_continuous("f3", 1.0, {{3, 0.14, 0.0}}, true);
    const auto g_near = from_polar_fourier_continuous("near5e10", 1.0, {{8, 0.01, 0.0}, {3, 5e-10, 0.0}}, true);
    const auto g_disk = from_polar_fourier_continuous("disk_pf", 1.0, {}, true);

    // Defaults (omitted): proven exact algebraic period
    check(to_particles_fourier_geom(g_f8).theta_period() == kPi4, "f8 default period == exact TWO_PI/8");
    check(to_particles_fourier_geom(g_f3).theta_period() == k2Pi3, "f3 default period == exact TWO_PI/3");
    check(to_particles_fourier_geom(g_near).theta_period() == k2Pi, "broken symmetry default == exact TWO_PI");
    check(to_particles_fourier_geom(g_disk).theta_period() == k2Pi, "disk default == exact TWO_PI");

    // Exact full angle & legal exact subgroups of f8 (1, 2, 4, 8)
    check(to_particles_fourier_geom(g_f8, k2Pi).theta_period() == k2Pi, "f8 accepts exact TWO_PI");
    check(to_particles_fourier_geom(g_f8, kPi).theta_period() == kPi, "f8 accepts exact subgroup PI");
    check(to_particles_fourier_geom(g_f8, kHalfPi).theta_period() == kHalfPi, "f8 accepts exact subgroup HALF_PI");
    check(to_particles_fourier_geom(g_f8, kPi4).theta_period() == kPi4, "f8 accepts exact subgroup TWO_PI/8");
    check(to_particles_fourier_geom(g_f3, k2Pi).theta_period() == k2Pi, "f3 accepts exact TWO_PI");
    check(to_particles_fourier_geom(g_f3, k2Pi3).theta_period() == k2Pi3, "f3 accepts exact TWO_PI/3");
    check(to_particles_fourier_geom(g_near, k2Pi).theta_period() == k2Pi, "broken symmetry accepts exact TWO_PI");
    check(to_particles_fourier_geom(g_disk, k2Pi / 12.0).theta_period() == k2Pi / 12.0, "disk accepts exact TWO_PI/12");

    // Exact reproducer + adjacent floats + invalid subgroups + broken symmetry + non-positive/NaN/Inf MUST THROW!
    const std::vector<std::pair<std::string, double>> bad_f8 = {
        {"reproducer_0.78539816339749", 0.78539816339749},
        {"nextafter_pi4_down", std::nextafter(kPi4, 0.0)},
        {"nextafter_pi4_up", std::nextafter(kPi4, 1.0)},
        {"nextafter_2pi_down", std::nextafter(k2Pi, 0.0)},
        {"nextafter_2pi_up", std::nextafter(k2Pi, 7.0)},
        {"nextafter_pi_down", std::nextafter(kPi, 0.0)},
        {"nextafter_halfpi_up", std::nextafter(kHalfPi, 2.0)},
        {"non_divisor_c3", k2Pi3},
        {"non_divisor_c6", k2Pi / 6.0},
        {"non_divisor_c16", k2Pi / 16.0},
        {"zero", 0.0},
        {"neg_one", -1.0},
        {"neg_2pi", -k2Pi},
        {"gt_2pi", 7.0},
        {"nan", std::numeric_limits<double>::quiet_NaN()},
        {"pos_inf", std::numeric_limits<double>::infinity()},
        {"neg_inf", -std::numeric_limits<double>::infinity()},
    };
    for (const auto& [tag, val] : bad_f8) {
        check_throws([&] { (void)to_particles_fourier_geom(g_f8, val); }, "f8 C++ rejects " + tag);
    }
    for (double val : {kPi4, kHalfPi, kPi, k2Pi3, std::nextafter(k2Pi, 0.0), 0.0, -1.0}) {
        check_throws([&] { (void)to_particles_fourier_geom(g_near, val); }, "near5e10 C++ rejects invalid fold");
    }

    // 1b. Ellipse & ArcBody C++ manual theta_period positive/negative checks
    check(sphero_rsa::build_ellipse_shape("e_def", 1.85).theta_period == kPi, "ellipse default == PI");
    check(sphero_rsa::build_ellipse_shape("e_2pi", 1.85, k2Pi).theta_period == k2Pi, "ellipse exact TWO_PI");
    check(sphero_rsa::build_ellipse_shape("e_pi", 1.85, kPi).theta_period == kPi, "ellipse exact PI");
    for (double val : {0.0, -1.0, kHalfPi, std::nextafter(kPi, 0.0), std::nextafter(kPi, 4.0),
                       std::nextafter(k2Pi, 0.0), std::numeric_limits<double>::quiet_NaN()}) {
        check_throws([&] { (void)sphero_rsa::build_ellipse_shape("e_bad", 1.85, val); },
                     "ellipse rejects invalid manual theta_period");
    }
    const auto g_sq = from_polygon("sq", {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}});
    check(to_particles_shape(g_sq, k2Pi).theta_period == k2Pi, "square exact TWO_PI");
    check(to_particles_shape(g_sq, kHalfPi).theta_period == kHalfPi, "square exact HALF_PI");
    check(to_particles_shape(g_sq, kPi).theta_period == kPi, "square exact PI");
    for (double val : {0.0, -1.0, std::nextafter(kHalfPi, 0.0), std::nextafter(kHalfPi, 2.0),
                       std::nextafter(k2Pi, 0.0), k2Pi3, std::numeric_limits<double>::quiet_NaN()}) {
        check_throws([&] { (void)to_particles_shape(g_sq, val); }, "square ArcBody rejects invalid theta_period");
    }

    // 1c. JSON CLI (./build/particles inspect-shapes) positive & negative verification!
    auto run_inspect = [&](const std::string& shape_json, const std::string& tag, bool expect_ok, double expected_period = 0.0) {
        const auto in_p = (tmp / ("tp_" + tag + "_in.json")).string();
        const auto out_p = (tmp / ("tp_" + tag + "_out.json")).string();
        write_text_file(in_p, "{\"shapes\":[" + shape_json + "]}");
        const int rc = std::system(("./build/particles inspect-shapes " + in_p + " " + out_p + " >/dev/null 2>&1").c_str());
        if (expect_ok) {
            check(rc == 0, "JSON inspect accepted " + tag);
            const auto doc = sphero_rsa::parse_json_file(out_p);
            const double got = doc.at("shapes").as_array().at(0).at("theta_period").as_double();
            check(got == expected_period, "JSON inspect canonical theta_period exact for " + tag);
        } else {
            check(rc != 0, "JSON inspect REJECTED " + tag);
        }
    };

    // Exact reproducer from prompt -> MUST BE REJECTED!
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":0.78539816339749}",
        "f8_reproducer_approx", false);
    // Exact canonical decimal values -> ACCEPTED!
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":0.7853981633974483}",
        "f8_exact_pi4", true, kPi4);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":1.5707963267948966}",
        "f8_exact_halfpi", true, kHalfPi);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":3.141592653589793}",
        "f8_exact_pi", true, kPi);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":6.283185307179586}",
        "f8_exact_2pi", true, k2Pi);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true}",
        "f8_omitted", true, kPi4);
    // Adjacent floats, <=0, >2pi, non-divisors, broken symmetry, ellipse <=0 -> ALL REJECTED!
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":0.7853981633974482}",
        "f8_adj_down", false);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":0.7853981633974484}",
        "f8_adj_up", false);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":6.283185307179585}",
        "f8_2pi_adj_down", false);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":2.0943951023931953}",
        "f8_nondiv_c3", false);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":0}",
        "f8_zero", false);
    run_inspect(
        "{\"id\":\"f8\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.06,0.0]],\"normalize_area\":true,\"theta_period\":-1.0}",
        "f8_neg", false);
    run_inspect(
        "{\"id\":\"ns\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.01,0.0],[3,5e-10,0.0]],\"normalize_area\":true,\"theta_period\":1.5707963267948966}",
        "ns_broken_halfpi", false);
    run_inspect(
        "{\"id\":\"ns\",\"kind\":\"polar_fourier\",\"a0\":1.0,\"modes\":[[8,0.01,0.0],[3,5e-10,0.0]],\"normalize_area\":true,\"theta_period\":6.283185307179586}",
        "ns_exact_2pi", true, k2Pi);
    run_inspect(
        "{\"id\":\"e\",\"kind\":\"ellipse\",\"ar\":1.85,\"theta_period\":0.0}",
        "ell_zero", false);
    run_inspect(
        "{\"id\":\"e\",\"kind\":\"ellipse\",\"ar\":1.85,\"theta_period\":-1.0}",
        "ell_neg", false);
    run_inspect(
        "{\"id\":\"e\",\"kind\":\"ellipse\",\"ar\":1.85,\"theta_period\":3.1415926535897927}",
        "ell_pi_adj", false);
    run_inspect(
        "{\"id\":\"e\",\"kind\":\"ellipse\",\"ar\":1.85,\"theta_period\":3.141592653589793}",
        "ell_pi_exact", true, kPi);

    std::cout << "[OK] manual theta_period canonical validation across C++ & JSON (reproducer, subgroups, adjacent floats, broken symmetry, <=0/NaN/Inf)\n";
}

// ============================================================================
// 2. Full-Lifecycle Independent 256-Bit MPFR Audit (Prefill + Real Late Stage
//    Through Box Saturation + 100% Deleted Voxels + Protocol Counts & Clocks!)
// ============================================================================
struct RecordedTrial {
    bool is_stage2 = false;
    uint64_t idx = 0;
    int level = -1;
    uint64_t active_count = 0;
    uint64_t voxel_idx = 0;
    double vxc = 0.0, vyc = 0.0, vtc = 0.0;
    double hx = 0.0, hy = 0.0, ht = 0.0;
    double x = 0.0, y = 0.0, th = 0.0;
    sphero_rsa::PairVerdict solver_verdict = sphero_rsa::PairVerdict::Disjoint;
    int killer_pid = -1;
    int accepted_pid = -1;
};

struct RecordedDeletedVoxel {
    int level = 0;
    uint8_t phase = 0; // 0=col, 1=init, 2=phaseA_acc, 3=phaseA_rej, 4=phaseB_par, 5=phaseB_child
    double xc = 0.0, yc = 0.0, tc = 0.0;
    double hx = 0.0, hy = 0.0, ht = 0.0;
    int killer_pid = -1;
    int accepted_at_kill = 0;
    sphero_rsa::VoxelKillInfo ki{};
};

struct FullLifecycleRecorder {
    std::vector<RecordedTrial> trials;
    std::vector<RecordedDeletedVoxel> deleted_voxels;

    void on_stage1_trial(
        uint64_t prop_idx, double x, double y, double th,
        sphero_rsa::PairVerdict v, int killer, int acc_pid
    ) {
        RecordedTrial t;
        t.is_stage2 = false;
        t.idx = prop_idx;
        t.x = x; t.y = y; t.th = th;
        t.solver_verdict = v;
        t.killer_pid = killer;
        t.accepted_pid = acc_pid;
        trials.push_back(t);
    }

    void on_stage2_trial(
        uint64_t vox_prop_idx, int level, uint64_t active_count, uint64_t voxel_idx,
        double vxc, double vyc, double vtc, double hx, double hy, double ht,
        double x, double y, double th,
        sphero_rsa::PairVerdict v, int killer, int acc_pid
    ) {
        RecordedTrial t;
        t.is_stage2 = true;
        t.idx = vox_prop_idx;
        t.level = level;
        t.active_count = active_count;
        t.voxel_idx = voxel_idx;
        t.vxc = vxc; t.vyc = vyc; t.vtc = vtc;
        t.hx = hx; t.hy = hy; t.ht = ht;
        t.x = x; t.y = y; t.th = th;
        t.solver_verdict = v;
        t.killer_pid = killer;
        t.accepted_pid = acc_pid;
        trials.push_back(t);
    }

    void on_stage2_voxel_deleted(
        int level, uint8_t phase,
        double xc, double yc, double tc,
        double hx, double hy, double ht,
        int killer_pid, int accepted_at_kill,
        const sphero_rsa::VoxelKillInfo& ki
    ) {
        deleted_voxels.push_back({level, phase, xc, yc, tc, hx, hy, ht, killer_pid, accepted_at_kill, ki});
    }
};

void test_full_lifecycle_independent_audit() {
    using namespace rsa_input;

    struct AuditSpec {
        std::string name;
        std::vector<FourierMode> modes;
        double L;
        uint64_t seed;
        double tau_prefill;
    };
    const std::vector<AuditSpec> specs = {
        {"f8_full_lifecycle", {{8, 0.06, 0.0}}, 8.0, 2026, 16.0},
        {"mixed_asym_full_lifecycle", {{2, 0.10, -0.03}, {3, 0.05, 0.04}, {5, -0.03, 0.02}}, 7.0, 2027, 16.0},
    };

    std::cout << "=== 1. Full-Lifecycle Independent 256-bit MPFR Proposal + Deleted-Voxel Audit ===\n";
    for (const auto& sp : specs) {
        const auto g = from_polar_fourier_continuous(sp.name, 1.0, sp.modes, true);
        const auto fg = to_particles_fourier_geom(g);
        const MpfrPolarOracle oracle(fg.shape);

        sphero_rsa::SimTask task;
        task.label = sp.name;
        task.shape_id = sp.name;
        task.L = sp.L;
        task.seed = sp.seed;
        task.tau_prefill = sp.tau_prefill;
        task.tau_milestones = {0.001, 0.002, 1.0, 4.0, 8.0, 16.0, 20.0, 32.0, 100.0, 1000.0, 1e6};
        task.voxel_finish = true;
        task.verify_overlap = true;
        task.dump_poses = true;

        // Run the ACTUAL production engine with zero-modification recording observer
        FullLifecycleRecorder rec;
        const auto res = sphero_rsa::run_rsa_engine(fg, task, rec);
        check(res.endpoint_status == "voxel_eliminated_fp64" &&
              res.surviving_voxels == 0 && res.overlap_pairs == 0 &&
              res.undecided_trials == 0 && res.undecided_pairs == 0,
              sp.name + " reached clean saturation");

        const double L = sp.L;
        const double area_box = L * L;
        const double half_L = 0.5 * L;
        const double theta_per = fg.theta_period();
        const double tot_vol = area_box * theta_per;
        auto min_img = [&](double d) {
            if (d > half_L) d -= L;
            else if (d < -half_L) d += L;
            return d;
        };
        auto min_ang = [&](double d) {
            if (d > 0.5 * theta_per) d -= theta_per;
            else if (d < -0.5 * theta_per) d += theta_per;
            return d;
        };

        // ---- Part A: Replay EVERY recorded trial (Stage 1 + Stage 2 until box end) in 256-bit MPFR ----
        std::vector<sphero_rsa::PlacedParticle> indep_placed;
        uint64_t s1_trials = 0, s2_trials = 0;
        int s1_acc = 0, s2_acc = 0;
        uint64_t trial_divergences = 0, trial_undecided = 0, annular_mpfr_checks = 0;
        int64_t first_div_idx = -1;
        double tau_eff = sp.tau_prefill;
        std::vector<std::pair<double, double>> indep_tau_curve;
        sphero_rsa::Rng64 gap_rng(task.seed ^ 0x5A5A5A5AA5A5A5A5ULL);
        long double rank = 0;
        std::vector<long double> accepted_ranks;

        for (size_t k = 0; k < rec.trials.size(); ++k) {
            const auto& tr = rec.trials[k];
            if (!tr.is_stage2) {
                ++s1_trials;
                ++rank;
            } else {
                ++s2_trials;
                // Verify active-voxel containment of the generated pose (x, y, th)
                check(tr.active_count > 0 && tr.voxel_idx < tr.active_count,
                      sp.name + " valid active voxel index");
                const double dx_v = std::abs(min_img(tr.x - tr.vxc));
                const double dy_v = std::abs(min_img(tr.y - tr.vyc));
                const double dt_v = std::abs(min_ang(tr.th - tr.vtc));
                const double fp_tol = 64.0 * std::numeric_limits<double>::epsilon() * (L + theta_per + 1.0);
                check(dx_v <= tr.hx + fp_tol && dy_v <= tr.hy + fp_tol && dt_v <= tr.ht + fp_tol,
                      sp.name + " Stage 2 pose genuinely inside selected active voxel");
                // Reconstruct raw trial ranks from the recorded cell widths,
                // independently of the production clock and split schedule.
                const double f_act = static_cast<double>(tr.active_count) *
                                     ((2.0 * tr.hx) * (2.0 * tr.hy) * (2.0 * tr.ht)) / tot_vol;
                check(f_act > 0.0 && f_act <= 1.0 + 1e-11, sp.name + " valid active volume fraction");
                tau_eff += 1.0 / (area_box * f_act);
                long double gap = 1;
                if (f_act < 1) {
                    const long double u = ((gap_rng.next_u64() >> 11) + 1) * 0x1p-53L;
                    gap += std::floor(std::log(u) / std::log1p(-static_cast<long double>(f_act)));
                }
                rank += gap;
            }

            // Independent 256-bit MPFR collision re-judgment against independently maintained packing
            sphero_rsa::PairVerdict mpfr_v = sphero_rsa::PairVerdict::Disjoint;
            bool saw_und = false;
            // Fast path: if solver reported a killer, test that killer first in 256-bit MPFR
            if (tr.killer_pid >= 0 && tr.killer_pid < static_cast<int>(indep_placed.size())) {
                const auto& pk = indep_placed[static_cast<size_t>(tr.killer_pid)];
                const double dx = min_img(pk.x - tr.x);
                const double dy = min_img(pk.y - tr.y);
                const double d = std::hypot(dx, dy);
                if (d >= 2.0 * oracle.r_min_lo - 1e-9 && d <= 2.0 * oracle.r_max_hi + 1e-9) ++annular_mpfr_checks;
                const auto pv = oracle.prove_pair(dx, dy, tr.th, pk.theta);
                if (pv == sphero_rsa::PairVerdict::Overlap) {
                    mpfr_v = sphero_rsa::PairVerdict::Overlap;
                } else if (pv == sphero_rsa::PairVerdict::Undecided) {
                    saw_und = true;
                }
            }
            if (mpfr_v != sphero_rsa::PairVerdict::Overlap) {
                for (int pid = 0; pid < static_cast<int>(indep_placed.size()); ++pid) {
                    if (pid == tr.killer_pid) continue;
                    const auto& p = indep_placed[static_cast<size_t>(pid)];
                    const double dx = min_img(p.x - tr.x);
                    const double dy = min_img(p.y - tr.y);
                    const double d = std::hypot(dx, dy);
                    if (d >= 2.0 * oracle.r_max_hi + 1e-9) continue;
                    if (d >= 2.0 * oracle.r_min_lo - 1e-9) ++annular_mpfr_checks;
                    const auto pv = oracle.prove_pair(dx, dy, tr.th, p.theta);
                    if (pv == sphero_rsa::PairVerdict::Overlap) {
                        mpfr_v = sphero_rsa::PairVerdict::Overlap;
                        break;
                    }
                    if (pv == sphero_rsa::PairVerdict::Undecided) saw_und = true;
                }
            }
            if (mpfr_v != sphero_rsa::PairVerdict::Overlap && saw_und) {
                mpfr_v = sphero_rsa::PairVerdict::Undecided;
                ++trial_undecided;
            }
            if (mpfr_v != tr.solver_verdict) {
                ++trial_divergences;
                if (first_div_idx < 0) first_div_idx = static_cast<int64_t>(k);
            }

            if (mpfr_v == sphero_rsa::PairVerdict::Disjoint) {
                const int pid = static_cast<int>(indep_placed.size());
                check(pid == tr.accepted_pid, sp.name + " acceptance order matches exactly");
                indep_placed.push_back({tr.x, tr.y, tr.th, std::cos(tr.th), std::sin(tr.th)});
                accepted_ranks.push_back(rank);
                if (!tr.is_stage2) ++s1_acc;
                else ++s2_acc;
            } else {
                check(tr.accepted_pid == -1, sp.name + " rejected trial not accepted");
            }

        }
        for (double tm : task.tau_milestones) {
            auto n = std::upper_bound(accepted_ranks.begin(), accepted_ranks.end(),
                                      std::llround(tm * area_box)) - accepted_ranks.begin();
            indep_tau_curve.emplace_back(tm, n / area_box);
        }

        // Verify protocol counts, acceptance order, bit-identical poses, and tau milestones!
        check(trial_divergences == 0 && first_div_idx == -1,
              sp.name + " ZERO trial divergences across Stage 1 + Stage 2 (first_div=" + std::to_string(first_div_idx) + ")");
        check(trial_undecided == 0, sp.name + " ZERO undecided trials in 256-bit MPFR replay");
        check(s1_trials == res.prefill_proposals && s1_acc == res.prefill_accepted,
              sp.name + " Stage 1 proposal & acceptance counts exact");
        check(s2_trials == res.voxel_proposals && s2_trials > 0 && s2_acc == res.voxel_inserted && s2_acc > 0,
              sp.name + " Stage 2 real late-stage trials & late insertions verified (>0)");
        check(s1_acc + s2_acc == res.final_accepted && indep_placed.size() == res.poses.size(),
              sp.name + " total accepted count matches");
        for (size_t i = 0; i < indep_placed.size(); ++i) {
            check(indep_placed[i].x == res.poses[i].x &&
                  indep_placed[i].y == res.poses[i].y &&
                  indep_placed[i].theta == res.poses[i].theta,
                  sp.name + " full-lifecycle pose bit-identical at index " + std::to_string(i));
        }
        check(indep_tau_curve.size() == res.tau_curve.size(), sp.name + " tau_curve length matches");
        for (size_t i = 0; i < indep_tau_curve.size(); ++i) {
            check(indep_tau_curve[i].first == res.tau_curve[i].first &&
                  indep_tau_curve[i].second == res.tau_curve[i].second,
                  sp.name + " tau_curve milestone bit-identical");
        }

        // ---- Part B: Independently certify 100% of ALL deleted voxels + volume conservation in 256-bit MPFR! ----
        double sum_del_vol = 0.0;
        uint64_t del_proven = 0, del_unproven = 0;
        std::array<uint64_t, 6> by_phase{};
        std::array<uint64_t, 6> by_cert{};
        for (const auto& dv : rec.deleted_voxels) {
            const double vol = (2.0 * dv.hx) * (2.0 * dv.hy) * (2.0 * dv.ht);
            sum_del_vol += vol;
            if (dv.phase < 6) ++by_phase[dv.phase];
            if (dv.ki.cert_kind < 6) ++by_cert[dv.ki.cert_kind];

            // Causality: killer must have arrived BEFORE this voxel was deleted!
            check(dv.killer_pid >= 0 && dv.killer_pid < dv.accepted_at_kill &&
                  dv.killer_pid < static_cast<int>(indep_placed.size()),
                  sp.name + " deleted voxel killer causality");
            const auto& kp = indep_placed[static_cast<size_t>(dv.killer_pid)];
            // Verify recorded periodic offset matches a true torus image of kp relative to (dv.xc, dv.yc)
            const double dx_raw = kp.x - dv.xc;
            const double dy_raw = kp.y - dv.yc;
            const double sx = std::round((dv.ki.dx_p - dx_raw) / L);
            const double sy = std::round((dv.ki.dy_p - dy_raw) / L);
            check(std::abs((dx_raw + sx * L) - dv.ki.dx_p) < 1e-11 &&
                  std::abs((dy_raw + sy * L) - dv.ki.dy_p) < 1e-11,
                  sp.name + " deleted voxel periodic image offset exact");

            // Independent 256-bit MPFR directed-rounding interval proof over [xc +- (hx+eps_xy)] x [yc +- (hy+eps_xy)] x [tc +- (ht+eps_t)]
            const double eps_xy = 32.0 * std::numeric_limits<double>::epsilon() * (L + 1.0);
            const double eps_t = 32.0 * std::numeric_limits<double>::epsilon() * (theta_per + 1.0);
            if (oracle.prove_deleted_voxel(kp.theta, dv.tc, dv.hx, dv.hy, dv.ht, dv.ki, eps_xy, eps_t)) {
                ++del_proven;
            } else {
                ++del_unproven;
            }
        }
        const double vol_rel_err = std::abs(sum_del_vol - tot_vol) / tot_vol;
        check(vol_rel_err < 1e-11,
              sp.name + " deleted voxels partition 100% of 3D space (vol_rel_err=" + std::to_string(vol_rel_err) + ")");
        check(del_unproven == 0 && del_proven == rec.deleted_voxels.size(),
              sp.name + " 100% of deleted voxels independently proven blocked in 256-bit MPFR (unproven=" +
              std::to_string(del_unproven) + ")");

        std::cout << "  " << sp.name << " (L=" << L << ", seed=" << sp.seed << ", period="
                  << std::fixed << std::setprecision(4) << theta_per << "):\n"
                  << "    trials: prefill=" << s1_trials << " (acc=" << s1_acc << "), late_stage=" << s2_trials
                  << " (acc=" << s2_acc << "), final=" << res.final_accepted
                  << " (cov=" << std::setprecision(5) << res.final_coverage << ")\n"
                  << "    replay: annular_mpfr=" << annular_mpfr_checks
                  << ", trial_divergences=" << trial_divergences
                  << ", trial_undecided=" << trial_undecided
                  << ", tau_eff=" << std::scientific << std::setprecision(3) << tau_eff << "\n"
                  << "    deleted_voxels: total=" << rec.deleted_voxels.size()
                  << " (proven=" << del_proven << ", unproven=" << del_unproven
                  << ", vol_partition_err=" << vol_rel_err << ")\n"
                  << "      by_phase[col/init/A_acc/A_rej/B_par/B_ch]="
                  << by_phase[0] << "/" << by_phase[1] << "/" << by_phase[2] << "/"
                  << by_phase[3] << "/" << by_phase[4] << "/" << by_phase[5] << "\n"
                  << "      by_cert[inner/c2in1/c1in2/w1/w2]="
                  << by_cert[1] << "/" << by_cert[2] << "/" << by_cert[3] << "/"
                  << by_cert[4] << "/" << by_cert[5] << "\n";
    }
}

// ============================================================================
// 3. Diverse & Adversarial Continuous Families + Random Valid Families
// ============================================================================
void audit_packing_mpfr(
    const rsa_fourier::PolarFourierShape& sh,
    const std::vector<sphero_rsa::PlacedParticle>& poses,
    double L,
    const std::string& label
) {
    const MpfrPolarOracle oracle(sh);
    const double half_L = 0.5 * L;
    auto min_img = [&](double d) {
        if (d > half_L) d -= L;
        else if (d < -half_L) d += L;
        return d;
    };
    const int n = static_cast<int>(poses.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double dx = min_img(poses[j].x - poses[i].x);
            const double dy = min_img(poses[j].y - poses[i].y);
            if (dx * dx + dy * dy >= (2.0 * oracle.r_max_hi + 1e-9) * (2.0 * oracle.r_max_hi + 1e-9)) continue;
            const auto v = oracle.prove_pair(dx, dy, poses[i].theta, poses[j].theta);
            check(v == sphero_rsa::PairVerdict::Disjoint,
                  label + ": 256-bit MPFR interval audit non-disjoint pair (" +
                  std::to_string(i) + "," + std::to_string(j) + ")");
        }
    }
}

void test_diverse_and_random_full_box() {
    using namespace rsa_input;

    struct CaseSpec {
        std::string name;
        std::vector<FourierMode> modes;
        int expected_sym;
        double L;
        uint64_t seed;
        std::optional<double> explicit_period;
    };

    const std::vector<CaseSpec> cases = {
        {"f8_regression",    {{8, 0.06, 0.0}}, 8, 8.0, 42, std::nullopt},
        {"f8_full_2pi",      {{8, 0.06, 0.0}}, 8, 8.0, 43, sphero_rsa::TWO_PI},
        {"f4_convex",        {{4, 0.04, 0.0}}, 4, 8.0, 44, std::nullopt},
        {"f4_concave",       {{4, 0.09, 0.0}}, 4, 8.0, 45, std::nullopt},
        {"f4_concave_2pi",   {{4, 0.09, 0.0}}, 4, 8.0, 46, sphero_rsa::TWO_PI},
        {"f4_narrow_pocket", {{4, 0.22, 0.0}}, 4, 8.0, 47, std::nullopt},
        {"f2_peanut",        {{2, 0.35, 0.0}}, 2, 8.0, 48, std::nullopt},
        {"f3_odd",           {{3, 0.14, 0.0}}, 3, 8.0, 49, std::nullopt},
        {"mixed_phase_asym", {{2, 0.10, -0.03}, {3, 0.05, 0.04}, {5, -0.03, 0.02}}, 1, 8.0, 50, std::nullopt},
        {"near_sym_5e10",    {{8, 0.01, 0.0}, {3, 5e-10, 0.0}}, 1, 8.0, 51, std::nullopt},
        {"high_k14_mixed",   {{14, 0.03, 0.0}, {7, 0.0, 0.015}}, 7, 8.0, 52, std::nullopt},
        {"pure_disk",        {}, 0, 8.0, 53, std::nullopt},
    };

    std::cout << "=== 2. Diverse & Adversarial Continuous Full-Box RSA ===\n";
    for (const auto& c : cases) {
        const auto g = from_polar_fourier_continuous(c.name, 1.0, c.modes, true);
        check(g.verified_continuous_symmetry == c.expected_sym, c.name + " symmetry order");
        const auto fg = to_particles_fourier_geom(g, c.explicit_period);
        const double exp_per = c.explicit_period.has_value()
            ? *c.explicit_period
            : ((c.expected_sym <= 1) ? sphero_rsa::TWO_PI : (sphero_rsa::TWO_PI / c.expected_sym));
        check(fg.theta_period() == exp_per, c.name + " canonical exact theta_period");

        sphero_rsa::SimTask t;
        t.label = c.name; t.shape_id = c.name; t.L = c.L; t.seed = c.seed;
        t.tau_prefill = 32.0; t.voxel_finish = true; t.verify_overlap = true; t.dump_poses = true;
        const auto res = sphero_rsa::run_rsa_engine(fg, t);
        check(res.endpoint_status == "voxel_eliminated_fp64", c.name + " saturated");
        check(res.surviving_voxels == 0 && res.overlap_pairs == 0 &&
              res.undecided_trials == 0 && res.undecided_pairs == 0,
              c.name + " zero surviving / overlap / undecided");
        check(res.final_coverage > 0.35 && res.final_coverage < 0.75, c.name + " physical coverage range");
        audit_packing_mpfr(fg.shape, res.poses, c.L, c.name);
        std::cout << "  " << std::left << std::setw(18) << c.name
                  << " sym=" << c.expected_sym
                  << " per=" << std::fixed << std::setprecision(4) << fg.theta_period()
                  << " acc=" << std::setw(3) << res.final_accepted
                  << " cov=" << std::setprecision(5) << res.final_coverage
                  << " und=" << res.undecided_trials << "/" << res.undecided_pairs
                  << " wall=" << std::setprecision(3) << res.total_wall_s << "s\n";
    }

    std::cout << "=== 3. Random Valid Positive Continuous Polar Fourier Families ===\n";
    std::mt19937_64 gen(20261224ULL);
    for (int idx = 0; idx < 6; ++idx) {
        std::vector<FourierMode> rmodes;
        const int n_modes = 2 + (idx % 3);
        const double amp_budget = 0.28;
        for (int m = 0; m < n_modes; ++m) {
            const int k = 1 + static_cast<int>((gen() % 9));
            const double amp = amp_budget * (0.25 + 0.55 * ((gen() % 1000) / 1000.0)) / n_modes;
            const double ph = sphero_rsa::TWO_PI * ((gen() % 10000) / 10000.0);
            rmodes.push_back({k, amp * std::cos(ph), amp * std::sin(ph)});
        }
        const std::string name = "rand_fourier_" + std::to_string(idx);
        const auto g = from_polar_fourier_continuous(name, 1.0, rmodes, true);
        const auto fg = to_particles_fourier_geom(g);

        sphero_rsa::SimTask t;
        t.label = name; t.shape_id = name; t.L = 7.0; t.seed = 900 + idx;
        t.tau_prefill = 32.0; t.voxel_finish = true; t.verify_overlap = true; t.dump_poses = true;
        const auto res = sphero_rsa::run_rsa_engine(fg, t);
        check(res.endpoint_status == "voxel_eliminated_fp64" &&
              res.surviving_voxels == 0 && res.overlap_pairs == 0 &&
              res.undecided_trials == 0 && res.undecided_pairs == 0,
              name + " saturated cleanly");
        audit_packing_mpfr(fg.shape, res.poses, t.L, name);
        std::cout << "  " << std::left << std::setw(18) << name
                  << " modes=" << fg.shape.modes.size()
                  << " sym=" << fg.shape.symmetry_order
                  << " acc=" << std::setw(3) << res.final_accepted
                  << " cov=" << std::fixed << std::setprecision(5) << res.final_coverage
                  << " wall=" << std::setprecision(3) << res.total_wall_s << "s\n";
    }
}

// ============================================================================
// 4. 4-Way Cross-Entry Parity + CLI inspect/test-pairs + 1T == 4T Determinism
// ============================================================================
void test_cross_entry_parity_and_cli(const std::filesystem::path& tmp) {
    using namespace rsa_input;
    const double L = 8.0;
    const uint64_t seed = 1337;

    const auto sh_dir = rsa_fourier::make_polar_fourier_shape("f8_parity", 1.0, {{8, 0.06, 0.0}}, true);
    const auto fg_dir = make_polar_fourier_rsa_geom(sh_dir);
    const auto g_in = from_polar_fourier_continuous("f8_parity", 1.0, {{8, 0.06, 0.0}}, true);

    sphero_rsa::SimTask t;
    t.label = "f8_parity"; t.shape_id = "f8_parity"; t.L = L; t.seed = seed;
    t.tau_prefill = 32.0; t.voxel_finish = true; t.verify_overlap = true; t.dump_poses = true;

    const auto r_dir = sphero_rsa::run_rsa_engine(fg_dir, t);
    const auto r_inp = run_particles_task(g_in, t);

    const auto cfg_path = (tmp / "f8_cont_batch.json").string();
    const auto out_path = (tmp / "f8_cont_out.json").string();
    write_text_file(cfg_path, to_batch_json(g_in, JsonTarget::Particles, L, {seed}, 32.0, true, false));
    check(cmd_particles_run_batch(cfg_path, out_path, 1) == 0, "cmd_particles_run_batch f8_cont");
    const auto j_out = sphero_rsa::parse_json_file(out_path);
    const auto& j_run = j_out.at("runs").as_array().at(0);

    const auto cli_out = (tmp / "f8_cont_cli_out.json").string();
    const int rc = std::system(("./build/particles run-batch " + cfg_path + " " + cli_out + " --workers 1 >/dev/null").c_str());
    check(rc == 0, "./build/particles run-batch continuous polar_fourier");
    const auto j_cli = sphero_rsa::parse_json_file(cli_out);
    const auto& jc_run = j_cli.at("runs").as_array().at(0);

    check(r_dir.endpoint_status == "voxel_eliminated_fp64" && r_dir.overlap_pairs == 0 &&
          r_dir.undecided_trials == 0 && r_dir.undecided_pairs == 0, "f8 parity saturated");
    check(r_dir.final_accepted == r_inp.final_accepted &&
          r_dir.final_accepted == static_cast<int>(j_run.at("final_accepted").as_int64()) &&
          r_dir.final_accepted == static_cast<int>(jc_run.at("final_accepted").as_int64()),
          "4-way continuous f8 accepted count identical");
    for (size_t i = 0; i < r_dir.poses.size(); ++i) {
        check(r_dir.poses[i].x == r_inp.poses[i].x &&
              r_dir.poses[i].y == r_inp.poses[i].y &&
              r_dir.poses[i].theta == r_inp.poses[i].theta,
              "direct vs rsa_input continuous poses bit-identical");
        const auto& jp = jc_run.at("poses").as_array().at(i).as_array();
        check(std::abs(r_dir.poses[i].x - jp[0].as_double()) < 1e-15 &&
              std::abs(r_dir.poses[i].y - jp[1].as_double()) < 1e-15 &&
              std::abs(r_dir.poses[i].theta - jp[2].as_double()) < 1e-15,
              "direct vs CLI continuous poses identical");
    }

    // 1T == 4T bitwise determinism on 4-seed batch
    const auto mcfg = (tmp / "f8_multi.json").string();
    const auto m1 = (tmp / "f8_m1.json").string();
    const auto m4 = (tmp / "f8_m4.json").string();
    write_text_file(mcfg, to_batch_json(g_in, JsonTarget::Particles, 7.0, {10, 11, 12, 13}, 32.0, true, false));
    check(cmd_particles_run_batch(mcfg, m1, 1) == 0 && cmd_particles_run_batch(mcfg, m4, 4) == 0,
          "1T and 4T continuous batch run");
    const auto jm1_doc = sphero_rsa::parse_json_file(m1);
    const auto jm4_doc = sphero_rsa::parse_json_file(m4);
    const auto& jm1 = jm1_doc.at("runs").as_array();
    const auto& jm4 = jm4_doc.at("runs").as_array();
    for (size_t k = 0; k < 4; ++k) {
        check(jm1[k].at("final_accepted").as_int64() == jm4[k].at("final_accepted").as_int64(),
              "1T == 4T continuous accepted identical");
        for (size_t i = 0; i < jm1[k].at("poses").as_array().size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                check(jm1[k].at("poses").as_array()[i].as_array()[c].as_double() ==
                      jm4[k].at("poses").as_array()[i].as_array()[c].as_double(),
                      "1T == 4T continuous poses bit-identical");
            }
        }
    }

    // CLI inspect-shapes & test-pairs on near-contact f8 critical pair + exact tangency
    const double d_tip = 2.0 * sh_dir.eval_r(0.0);
    const auto pair_in = (tmp / "f8_pairs_in.json").string();
    const auto pair_out = (tmp / "f8_pairs_out.json").string();
    const auto insp_out = (tmp / "f8_inspect_out.json").string();
    {
        std::ostringstream os;
        os << std::setprecision(17)
           << "{\"shapes\":[" << to_shape_json(g_in, JsonTarget::Particles) << "],"
           << "\"pairs\":["
           << "{\"shape_id\":\"f8_parity\",\"x1\":0,\"y1\":0,\"t1\":0,\"x2\":" << (d_tip + 1e-4) << ",\"y2\":0,\"t2\":0},"
           << "{\"shape_id\":\"f8_parity\",\"x1\":0,\"y1\":0,\"t1\":0,\"x2\":" << (d_tip - 1e-7) << ",\"y2\":0,\"t2\":0},"
           << "{\"shape_id\":\"f8_parity\",\"x1\":0,\"y1\":0,\"t1\":0,\"x2\":" << d_tip << ",\"y2\":0,\"t2\":0}"
           << "]}";
        write_text_file(pair_in, os.str());
    }
    check(std::system(("./build/particles inspect-shapes " + pair_in + " " + insp_out + " >/dev/null").c_str()) == 0,
          "CLI inspect-shapes polar_fourier");
    check(std::system(("./build/particles test-pairs " + pair_in + " " + pair_out + " >/dev/null").c_str()) == 0,
          "CLI test-pairs polar_fourier");
    const auto j_insp_doc = sphero_rsa::parse_json_file(insp_out);
    const auto& j_insp = j_insp_doc.at("shapes").as_array().at(0);
    check(j_insp.at("kind").as_string() == "polar_fourier" &&
          j_insp.at("symmetry_order").as_int64() == 8 &&
          std::abs(j_insp.at("area").as_double() - 1.0) < 1e-14,
          "CLI inspect-shapes reports continuous polar_fourier metadata");
    const auto j_pair_doc = sphero_rsa::parse_json_file(pair_out);
    const auto& j_pr = j_pair_doc.at("results").as_array();
    check(j_pr[0].at("verdict").as_string() == "Disjoint" && !j_pr[0].at("overlap").as_bool() && !j_pr[0].at("undecided").as_bool(),
          "near-contact f8 d=dc+1e-4 is Disjoint in continuous CLI");
    check(j_pr[1].at("verdict").as_string() == "Overlap" && j_pr[1].at("overlap").as_bool() && !j_pr[1].at("undecided").as_bool(),
          "f8 d=dc-1e-7 is Overlap in continuous CLI");
    check(j_pr[2].at("verdict").as_string() == "Undecided" && j_pr[2].at("undecided").as_bool(),
          "f8 exact tangency d=dc is honestly Undecided in continuous CLI");

    std::cout << "[OK] 4-way continuous parity + 1T==4T determinism + CLI inspect/test-pairs (near-contact f8 gap verified)\n";
}

// ============================================================================
// 5. Strict Undecided Non-Fabrication & Unsupported Backend Rejection Tests
// ============================================================================
struct InjectUndecidedGeom {
    rsa_input::PolarFourierRsaGeom base;
    int inject_from_call = 0;
    bool inject_audit_undecided = false;
    mutable int calls = 0;

    double r_max() const noexcept { return base.r_max(); }
    double r_in() const noexcept { return base.r_in(); }
    double theta_period() const noexcept { return base.theta_period(); }
    bool is_centered_disk() const noexcept { return base.is_centered_disk(); }

    sphero_rsa::PairVerdict collide_pair(
        double dx, double dy, double t1, double c1, double s1, double t2, double c2, double s2
    ) const {
        ++calls;
        if (inject_from_call > 0 && calls >= inject_from_call) {
            return sphero_rsa::PairVerdict::Undecided;
        }
        return base.collide_pair(dx, dy, t1, c1, s1, t2, c2, s2);
    }

    bool voxel_killed_by_particle(
        double dx, double dy, double vc_t, double vc_ct, double vc_st,
        double p_t, double p_ct, double p_st,
        double hx, double hy, double ht, double delta_safe
    ) const {
        return base.voxel_killed_by_particle(dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe);
    }

    sphero_rsa::PairAuditResult audit_pair(
        double dx, double dy, double t1, double c1, double s1, double t2, double c2, double s2
    ) const {
        if (inject_audit_undecided) return {sphero_rsa::PairVerdict::Undecided, 0.0};
        return base.audit_pair(dx, dy, t1, c1, s1, t2, c2, s2);
    }
};

void test_undecided_honesty_and_backend_rejections() {
    using namespace rsa_input;

    const auto g_f4 = from_polar_fourier_continuous("f4_und", 1.0, {{4, 0.09, 0.0}}, true);
    const auto fg = to_particles_fourier_geom(g_f4);

    // Stage 1 Undecided
    {
        InjectUndecidedGeom ug{fg, 5, false, 0};
        sphero_rsa::SimTask t;
        t.label = "und_s1"; t.shape_id = "f4_und"; t.L = 7.0; t.seed = 101;
        t.tau_prefill = 16.0; t.voxel_finish = true; t.verify_overlap = true;
        const auto res = sphero_rsa::run_rsa_engine(ug, t);
        check(res.endpoint_status == "undecided_geometry" && res.undecided_trials == 1,
              "Stage 1 Undecided aborts with undecided_geometry");
    }
    // Stage 2 Phase A Undecided
    {
        InjectUndecidedGeom probe{fg, 0, false, 0};
        sphero_rsa::SimTask t;
        t.label = "und_s2"; t.shape_id = "f4_und"; t.L = 7.0; t.seed = 102;
        t.tau_prefill = 4.0; t.voxel_finish = false; t.verify_overlap = false;
        (void)sphero_rsa::run_rsa_engine(probe, t);
        const int s1_calls = probe.calls;

        InjectUndecidedGeom ug2{fg, s1_calls + 3, false, 0};
        t.voxel_finish = true; t.verify_overlap = true;
        const auto res = sphero_rsa::run_rsa_engine(ug2, t);
        check(res.endpoint_status == "undecided_geometry" && res.undecided_trials == 1,
              "Stage 2 Phase A Undecided aborts cleanly with undecided_geometry");
    }
    // Stage 3 Audit Undecided
    {
        InjectUndecidedGeom ug3{fg, 0, true, 0};
        sphero_rsa::SimTask t;
        t.label = "und_s3"; t.shape_id = "f4_und"; t.L = 7.0; t.seed = 103;
        t.tau_prefill = 16.0; t.voxel_finish = true; t.verify_overlap = true;
        const auto res = sphero_rsa::run_rsa_engine(ug3, t);
        check(res.undecided_pairs > 0 && res.endpoint_status == "undecided_geometry",
              "Stage 3 Undecided downgrades status to undecided_geometry");
    }
    // Exact tangency & borderline voxel
    {
        const double d_tip = 2.0 * fg.shape.eval_r(0.0);
        check(fg.collide_pair(d_tip, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0) == sphero_rsa::PairVerdict::Undecided,
              "exact tangency returns PairVerdict::Undecided");
        check(!fg.voxel_killed_by_particle(d_tip, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1e-3, 1e-3, 1e-3, 2e-3),
              "borderline/tangency voxel is NEVER falsely deleted");
    }

    // Unsupported backends refuse silent polygonization
    check(g_f4.fits_particles_cpu() && !g_f4.fits_atlas_cpu() && !g_f4.fits_voxel_cuda(),
          "continuous PolarFourier capability flags honest");
    check_throws([&] { (void)to_particles_shape(g_f4); }, "to_particles_shape refuses silent polygonization");
    check_throws([&] { (void)to_atlas_shape(g_f4); }, "to_atlas_shape refuses silent polygonization");
    check_throws([&] { (void)to_shape_json(g_f4, JsonTarget::Atlas); }, "Atlas JSON refuses continuous PolarFourier");
    check_throws([&] { (void)to_shape_json(g_f4, JsonTarget::VoxelStrict); }, "VoxelStrict JSON refuses continuous PolarFourier");

    std::cout << "[OK] strict Undecided non-fabrication (Stages 1/2/3 + voxel) & explicit unsupported-backend rejections\n";
}

} // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "planar_rsa_continuous_test";
    std::filesystem::create_directories(tmp);
    try {
        test_manual_theta_period_validation(tmp);
        test_full_lifecycle_independent_audit();
        test_diverse_and_random_full_box();
        test_cross_entry_parity_and_cli(tmp);
        test_undecided_honesty_and_backend_rejections();
    } catch (...) {
        std::filesystem::remove_all(tmp);
        throw;
    }
    std::filesystem::remove_all(tmp);
    std::cout << "ALL CONTINUOUS POLAR FOURIER FULL-BOX RSA TESTS PASSED (" << g_pass << " assertions)\n";
    return 0;
}
