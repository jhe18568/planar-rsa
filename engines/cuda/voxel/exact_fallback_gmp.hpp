#pragma once

// ============================================================================
// GPU-STRICT-2D: Host Exact Rational (Boost.Multiprecision cpp_rational) +
//                256-Bit Directed-Rounding MPFR Interval Fallback,
//                Exact Dyadic Partition Verifier, & Binary *.rsa_cert I/O
//
// Pure C++20 host header (ZERO Python!).
// Links: -lgmp -lmpfr
//
// Completely independent of IEEE-754 FP64 hardware rounding modes (FE_UPWARD):
//   - Mode B (Disk / Capsule / Poly) pose rotations & Minkowski difference
//     hulls are evaluated in 100% EXACT arbitrary-precision cpp_rational!
//   - Mode A (curved ArcSpline) & deep residual Farkas/sweep certificates use
//     256-bit MPFR outward-rounded intervals (MPFR_RNDD / MPFR_RNDU).
// ============================================================================

#include "voxel_geometry.cuh"
#include "../orchestrator/multi_gpu.hpp"

#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mpfr.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_exact {

using Dyad = boost::multiprecision::cpp_rational;
using rsa_voxel::CertHeader;
using rsa_voxel::CertLeaf;
using rsa_voxel::CertPose;
using rsa_voxel::PrimKind;
using rsa_voxel::Shape2D;
using rsa_voxel::ShapeMode;
using rsa_voxel::WitnessKind;

static constexpr mpfr_prec_t MPFR_CERT_PREC = 256;

// ============================================================================
// 1. Exact Rational (cpp_rational) Half-Angle Geometry & Minkowski Hull
// ============================================================================

struct QVec2 {
    Dyad x;
    Dyad y;
};

inline QVec2 q_add(const QVec2& a, const QVec2& b) { return {a.x + b.x, a.y + b.y}; }
inline QVec2 q_sub(const QVec2& a, const QVec2& b) { return {a.x - b.x, a.y - b.y}; }
inline Dyad q_dot(const QVec2& a, const QVec2& b) { return a.x * b.x + a.y * b.y; }
inline Dyad q_cross(const QVec2& a, const QVec2& b) { return a.x * b.y - a.y * b.x; }

// Exact rational rotation (cos, sin) from half-angle t in [-1, 1] and chart_sign in {+1, -1}:
//   cos = chart_sign * (1 - t^2) / (1 + t^2)
//   sin = chart_sign * (2 * t)   / (1 + t^2)
// Satisfies cos^2 + sin^2 == 1 EXACTLY in Q!
inline std::pair<Dyad, Dyad> exact_half_angle_sincos_q(const Dyad& t, int chart_sign) {
    const Dyad t2 = t * t;
    const Dyad den = Dyad(1) + t2;
    Dyad c = (Dyad(1) - t2) / den;
    Dyad s = (Dyad(2) * t) / den;
    if (chart_sign < 0) {
        c = -c;
        s = -s;
    }
    return {c, s};
}

inline QVec2 q_rot(double lx, double ly, const Dyad& c, const Dyad& s) {
    const Dyad x(lx);
    const Dyad y(ly);
    return {c * x - s * y, s * x + c * y};
}

inline std::vector<QVec2> exact_minkowski_diff_hull_q(
    const std::vector<QVec2>& va,
    const std::vector<QVec2>& vb,
    const QVec2& shift_b
) {
    std::vector<QVec2> pts;
    pts.reserve(va.size() * vb.size());
    for (const auto& a : va) {
        for (const auto& b : vb) {
            pts.push_back({a.x - (b.x + shift_b.x), a.y - (b.y + shift_b.y)});
        }
    }
    std::sort(pts.begin(), pts.end(), [](const QVec2& p, const QVec2& q) {
        return p.x < q.x || (p.x == q.x && p.y < q.y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const QVec2& p, const QVec2& q) {
        return p.x == q.x && p.y == q.y;
    }), pts.end());

    std::vector<QVec2> hull;
    hull.reserve(pts.size() + 1);
    auto push_pt = [&](const QVec2& p, size_t floor_sz) {
        while (hull.size() >= floor_sz + 2) {
            const QVec2 e = q_sub(hull.back(), hull[hull.size() - 2]);
            const QVec2 f = q_sub(p, hull.back());
            if (q_cross(e, f) > 0) break;
            hull.pop_back();
        }
        hull.push_back(p);
    };
    for (const auto& p : pts) push_pt(p, 0);
    const size_t pivot = hull.size() - 1;
    for (auto it = pts.rbegin() + 1; it != pts.rend(); ++it) push_pt(*it, pivot);
    if (hull.size() > 1) hull.pop_back();
    return hull;
}

// 100% EXACT rational predicate: PD(K_a, K_b + shift_b) > delta_q!
// Zero floating-point error, zero sqrt needed!
inline bool exact_core_pd_gt_q(
    const std::vector<QVec2>& va,
    const std::vector<QVec2>& vb,
    const QVec2& shift_b,
    const Dyad& ra,
    const Dyad& rb,
    const Dyad& delta_q
) {
    const Dyad r = ra + rb - delta_q;
    const Dyad rr = r * r;
    if (va.size() == 1 && vb.size() == 1) {
        if (r <= 0) return false;
        const QVec2 d = q_sub(va[0], q_add(vb[0], shift_b));
        return q_dot(d, d) < rr;
    }
    const auto hull = exact_minkowski_diff_hull_q(va, vb, shift_b);
    if (hull.size() == 1) {
        return r > 0 && q_dot(hull[0], hull[0]) < rr;
    }
    bool inside = (hull.size() > 2);
    for (size_t i = 0; i < hull.size(); ++i) {
        const QVec2& p = hull[i];
        const QVec2& q = hull[(i + 1) % hull.size()];
        const QVec2 e = q_sub(q, p);
        const Dyad ee = q_dot(e, e);
        // Signed distance * ||e|| from 0 to CCW edge p->q (positive if 0 is strictly left of p->q):
        // cross(e, -p) = -e.x * p.y + e.y * p.x
        const Dyad side = e.y * p.x - e.x * p.y;
        if (r <= 0) {
            // Need 0 strictly inside hull at distance > -r = |r| from every edge
            if (side <= 0 || side * side <= rr * ee) return false;
        } else {
            if (side < 0) inside = false;
            const Dyad proj = -q_dot(e, p);
            if (proj <= 0) {
                if (q_dot(p, p) < rr) return true;
            } else if (proj >= ee) {
                if (q_dot(q, q) < rr) return true;
            } else {
                if (side * side < rr * ee) return true;
            }
        }
    }
    return inside;
}

inline std::vector<QVec2> prim_rotated_verts_q(const Shape2D& sh, int p_idx, const Dyad& c, const Dyad& s) {
    const PrimKind k = static_cast<PrimKind>(sh.prim_kind[p_idx]);
    std::vector<QVec2> out;
    if (k == PrimKind::Disk) {
        out.push_back(q_rot(sh.prim_x0[p_idx], sh.prim_y0[p_idx], c, s));
    } else if (k == PrimKind::Capsule) {
        out.push_back(q_rot(sh.prim_x0[p_idx], sh.prim_y0[p_idx], c, s));
        out.push_back(q_rot(sh.prim_x1[p_idx], sh.prim_y1[p_idx], c, s));
    } else {
        const int nv = static_cast<int>(sh.prim_nv[p_idx]);
        const int off = static_cast<int>(sh.prim_voff[p_idx]);
        out.reserve(static_cast<size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            out.push_back(q_rot(sh.poly_vx[off + i], sh.poly_vy[off + i], c, s));
        }
    }
    return out;
}

inline bool exact_prim_pair_pd_gt_q(
    const Shape2D& sh, int pa, int pb,
    const Dyad& x1, const Dyad& y1, const Dyad& t1, int cs1,
    const Dyad& x2, const Dyad& y2, const Dyad& t2, int cs2,
    int sx, int sy, double L,
    const Dyad& delta_q
) {
    const auto [c1, s1] = exact_half_angle_sincos_q(t1, cs1);
    const auto [c2, s2] = exact_half_angle_sincos_q(t2, cs2);
    const QVec2 shift{x2 - x1 + Dyad(sx) * Dyad(L), y2 - y1 + Dyad(sy) * Dyad(L)};
    const auto va = prim_rotated_verts_q(sh, pa, c1, s1);
    const auto vb = prim_rotated_verts_q(sh, pb, c2, s2);
    return exact_core_pd_gt_q(va, vb, shift, Dyad(sh.prim_r[pa]), Dyad(sh.prim_r[pb]), delta_q);
}

// ============================================================================
// 2. 256-Bit Outward-Rounded MPFR Interval Arithmetic (MpfrIv)
//    Completely independent of IEEE-754 FP64 & CPU FPU rounding mode!
// ============================================================================

struct MpfrIv {
    mpfr_t lo;
    mpfr_t hi;

    MpfrIv() {
        mpfr_init2(lo, MPFR_CERT_PREC);
        mpfr_init2(hi, MPFR_CERT_PREC);
        mpfr_set_zero(lo, 0);
        mpfr_set_zero(hi, 0);
    }
    explicit MpfrIv(double v) {
        mpfr_init2(lo, MPFR_CERT_PREC);
        mpfr_init2(hi, MPFR_CERT_PREC);
        mpfr_set_d(lo, v, MPFR_RNDD);
        mpfr_set_d(hi, v, MPFR_RNDU);
    }
    MpfrIv(double l, double h) {
        mpfr_init2(lo, MPFR_CERT_PREC);
        mpfr_init2(hi, MPFR_CERT_PREC);
        mpfr_set_d(lo, l, MPFR_RNDD);
        mpfr_set_d(hi, h, MPFR_RNDU);
    }
    MpfrIv(const MpfrIv& o) {
        mpfr_init2(lo, MPFR_CERT_PREC);
        mpfr_init2(hi, MPFR_CERT_PREC);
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

    static MpfrIv pi() {
        MpfrIv r;
        mpfr_const_pi(r.lo, MPFR_RNDD);
        mpfr_const_pi(r.hi, MPFR_RNDU);
        return r;
    }
    static MpfrIv two_pi() {
        MpfrIv r = pi();
        mpfr_mul_2ui(r.lo, r.lo, 1, MPFR_RNDD);
        mpfr_mul_2ui(r.hi, r.hi, 1, MPFR_RNDU);
        return r;
    }
    static MpfrIv from_dyad(const Dyad& q) {
        // Exact rational p/q -> 256-bit outward MPFR interval via string/mpq
        MpfrIv r;
        mpq_t mq;
        mpq_init(mq);
        const std::string num_s = boost::multiprecision::numerator(q).str();
        const std::string den_s = boost::multiprecision::denominator(q).str();
        mpz_set_str(mpq_numref(mq), num_s.c_str(), 10);
        mpz_set_str(mpq_denref(mq), den_s.c_str(), 10);
        mpq_canonicalize(mq);
        mpfr_set_q(r.lo, mq, MPFR_RNDD);
        mpfr_set_q(r.hi, mq, MPFR_RNDU);
        mpq_clear(mq);
        return r;
    }
    bool contains_zero() const { return mpfr_sgn(lo) <= 0 && mpfr_sgn(hi) >= 0; }
    bool gt_zero() const { return mpfr_sgn(lo) > 0; }
    bool le_zero() const { return mpfr_sgn(hi) <= 0; }
    double lo_d() const { return mpfr_get_d(lo, MPFR_RNDD); }
    double hi_d() const { return mpfr_get_d(hi, MPFR_RNDU); }
    double mid_d() const {
        mpfr_t m;
        mpfr_init2(m, MPFR_CERT_PREC);
        mpfr_add(m, lo, hi, MPFR_RNDN);
        mpfr_mul_2si(m, m, -1, MPFR_RNDN);
        const double d = mpfr_get_d(m, MPFR_RNDN);
        mpfr_clear(m);
        return d;
    }
};

inline MpfrIv m_neg(const MpfrIv& a) {
    MpfrIv r;
    mpfr_neg(r.lo, a.hi, MPFR_RNDD);
    mpfr_neg(r.hi, a.lo, MPFR_RNDU);
    return r;
}

inline MpfrIv m_add(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_add(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_add(r.hi, a.hi, b.hi, MPFR_RNDU);
    return r;
}

inline MpfrIv m_sub(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_sub(r.lo, a.lo, b.hi, MPFR_RNDD);
    mpfr_sub(r.hi, a.hi, b.lo, MPFR_RNDU);
    return r;
}

inline MpfrIv m_mul(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_t p[4], q[4];
    for (int i = 0; i < 4; ++i) { mpfr_init2(p[i], MPFR_CERT_PREC); mpfr_init2(q[i], MPFR_CERT_PREC); }
    mpfr_mul(p[0], a.lo, b.lo, MPFR_RNDD); mpfr_mul(q[0], a.lo, b.lo, MPFR_RNDU);
    mpfr_mul(p[1], a.lo, b.hi, MPFR_RNDD); mpfr_mul(q[1], a.lo, b.hi, MPFR_RNDU);
    mpfr_mul(p[2], a.hi, b.lo, MPFR_RNDD); mpfr_mul(q[2], a.hi, b.lo, MPFR_RNDU);
    mpfr_mul(p[3], a.hi, b.hi, MPFR_RNDD); mpfr_mul(q[3], a.hi, b.hi, MPFR_RNDU);
    mpfr_set(r.lo, p[0], MPFR_RNDD);
    mpfr_set(r.hi, q[0], MPFR_RNDU);
    for (int i = 1; i < 4; ++i) {
        if (mpfr_cmp(p[i], r.lo) < 0) mpfr_set(r.lo, p[i], MPFR_RNDD);
        if (mpfr_cmp(q[i], r.hi) > 0) mpfr_set(r.hi, q[i], MPFR_RNDU);
    }
    for (int i = 0; i < 4; ++i) { mpfr_clear(p[i]); mpfr_clear(q[i]); }
    return r;
}

inline MpfrIv m_div(const MpfrIv& a, const MpfrIv& b) {
    if (b.contains_zero()) throw std::runtime_error("MpfrIv division by interval containing 0");
    MpfrIv inv_b;
    mpfr_ui_div(inv_b.lo, 1UL, b.hi, MPFR_RNDD);
    mpfr_ui_div(inv_b.hi, 1UL, b.lo, MPFR_RNDU);
    return m_mul(a, inv_b);
}

inline MpfrIv m_sqr(const MpfrIv& a) {
    MpfrIv r;
    if (mpfr_sgn(a.lo) >= 0) {
        mpfr_mul(r.lo, a.lo, a.lo, MPFR_RNDD);
        mpfr_mul(r.hi, a.hi, a.hi, MPFR_RNDU);
    } else if (mpfr_sgn(a.hi) <= 0) {
        mpfr_mul(r.lo, a.hi, a.hi, MPFR_RNDD);
        mpfr_mul(r.hi, a.lo, a.lo, MPFR_RNDU);
    } else {
        mpfr_set_zero(r.lo, 0);
        mpfr_t a1, a2;
        mpfr_init2(a1, MPFR_CERT_PREC);
        mpfr_init2(a2, MPFR_CERT_PREC);
        mpfr_mul(a1, a.lo, a.lo, MPFR_RNDU);
        mpfr_mul(a2, a.hi, a.hi, MPFR_RNDU);
        mpfr_max(r.hi, a1, a2, MPFR_RNDU);
        mpfr_clear(a1);
        mpfr_clear(a2);
    }
    return r;
}

inline MpfrIv m_sqrt(const MpfrIv& a) {
    MpfrIv r;
    if (mpfr_sgn(a.lo) <= 0) mpfr_set_zero(r.lo, 0);
    else mpfr_sqrt(r.lo, a.lo, MPFR_RNDD);
    if (mpfr_sgn(a.hi) <= 0) mpfr_set_zero(r.hi, 0);
    else mpfr_sqrt(r.hi, a.hi, MPFR_RNDU);
    return r;
}

inline MpfrIv m_abs(const MpfrIv& a) {
    if (mpfr_sgn(a.lo) >= 0) return a;
    if (mpfr_sgn(a.hi) <= 0) return m_neg(a);
    MpfrIv r;
    mpfr_set_zero(r.lo, 0);
    mpfr_t nlo;
    mpfr_init2(nlo, MPFR_CERT_PREC);
    mpfr_neg(nlo, a.lo, MPFR_RNDU);
    mpfr_max(r.hi, nlo, a.hi, MPFR_RNDU);
    mpfr_clear(nlo);
    return r;
}

inline MpfrIv m_hypot(const MpfrIv& x, const MpfrIv& y) {
    return m_sqrt(m_add(m_sqr(x), m_sqr(y)));
}

inline MpfrIv m_min(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_min(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_min(r.hi, a.hi, b.hi, MPFR_RNDU);
    return r;
}

inline MpfrIv m_max(const MpfrIv& a, const MpfrIv& b) {
    MpfrIv r;
    mpfr_max(r.lo, a.lo, b.lo, MPFR_RNDD);
    mpfr_max(r.hi, a.hi, b.hi, MPFR_RNDU);
    return r;
}

inline std::pair<MpfrIv, MpfrIv> m_half_angle_sincos(const MpfrIv& t, int chart_sign) {
    // Exact monotonic evaluation on t subset [-1, 1]:
    //   cos = (1 - u^2)/(1 + u^2) decreasing in u = |t|
    //   sin = 2t/(1 + t^2) increasing in t on [-1, 1]
    auto cos_pt = [](const mpfr_t& u) -> MpfrIv {
        MpfrIv ui;
        mpfr_set(ui.lo, u, MPFR_RNDD);
        mpfr_set(ui.hi, u, MPFR_RNDU);
        const MpfrIv u2 = m_sqr(ui);
        return m_div(m_sub(MpfrIv(1.0), u2), m_add(MpfrIv(1.0), u2));
    };
    auto sin_pt = [](const mpfr_t& v) -> MpfrIv {
        MpfrIv vi;
        mpfr_set(vi.lo, v, MPFR_RNDD);
        mpfr_set(vi.hi, v, MPFR_RNDU);
        return m_div(m_mul(MpfrIv(2.0), vi), m_add(MpfrIv(1.0), m_sqr(vi)));
    };
    const MpfrIv u = m_abs(t);
    const MpfrIv c_hi_iv = cos_pt(u.lo);
    const MpfrIv c_lo_iv = cos_pt(u.hi);
    MpfrIv c;
    mpfr_set(c.lo, c_lo_iv.lo, MPFR_RNDD);
    mpfr_set(c.hi, c_hi_iv.hi, MPFR_RNDU);

    const MpfrIv s_lo_iv = sin_pt(t.lo);
    const MpfrIv s_hi_iv = sin_pt(t.hi);
    MpfrIv s;
    mpfr_set(s.lo, s_lo_iv.lo, MPFR_RNDD);
    mpfr_set(s.hi, s_hi_iv.hi, MPFR_RNDU);

    if (chart_sign < 0) {
        c = m_neg(c);
        s = m_neg(s);
    }
    return {c, s};
}

inline std::pair<MpfrIv, MpfrIv> m_sincos_point(const mpfr_t& phi) {
    MpfrIv c, s;
    mpfr_cos(c.lo, phi, MPFR_RNDD);
    mpfr_cos(c.hi, phi, MPFR_RNDU);
    mpfr_sin(s.lo, phi, MPFR_RNDD);
    mpfr_sin(s.hi, phi, MPFR_RNDU);
    return {c, s};
}

inline MpfrIv m_atan2(const MpfrIv& y, const MpfrIv& x) {
    // Handles all strict half-planes with 256-bit directed rounding
    MpfrIv r;
    if (mpfr_sgn(x.lo) > 0) {
        // x > 0: atan2(y, x) = atan(y/x), increasing in y
        const MpfrIv q = m_div(y, x);
        mpfr_atan(r.lo, q.lo, MPFR_RNDD);
        mpfr_atan(r.hi, q.hi, MPFR_RNDU);
        return r;
    }
    if (mpfr_sgn(y.lo) > 0) {
        // y > 0: atan2(y, x) = pi/2 - atan(x/y)
        const MpfrIv q = m_div(x, y);
        MpfrIv at;
        mpfr_atan(at.lo, q.lo, MPFR_RNDD);
        mpfr_atan(at.hi, q.hi, MPFR_RNDU);
        MpfrIv hp = MpfrIv::pi();
        mpfr_mul_2si(hp.lo, hp.lo, -1, MPFR_RNDD);
        mpfr_mul_2si(hp.hi, hp.hi, -1, MPFR_RNDU);
        return m_sub(hp, at);
    }
    if (mpfr_sgn(y.hi) < 0) {
        // y < 0: atan2(y, x) = -pi/2 + atan(x/(-y))
        const MpfrIv q = m_div(x, m_neg(y));
        MpfrIv at;
        mpfr_atan(at.lo, q.lo, MPFR_RNDD);
        mpfr_atan(at.hi, q.hi, MPFR_RNDU);
        MpfrIv nhp = m_neg(MpfrIv::pi());
        mpfr_mul_2si(nhp.lo, nhp.lo, -1, MPFR_RNDD);
        mpfr_mul_2si(nhp.hi, nhp.hi, -1, MPFR_RNDU);
        return m_add(nhp, at);
    }
    // Crosses branch cut
    MpfrIv p = MpfrIv::pi();
    mpfr_neg(r.lo, p.hi, MPFR_RNDD);
    mpfr_set(r.hi, p.hi, MPFR_RNDU);
    return r;
}

// 256-bit MPFR certified ArcSpline PD(A, B) > delta!
// Returns +1 (CertainTrue), 0 (CertainFalse), -1 (Ambiguous).
inline int exact_arc_spline_pd_gt_mpfr(
    const Shape2D& sh,
    const MpfrIv& dx, const MpfrIv& dy,
    const MpfrIv& c1, const MpfrIv& s1,
    const MpfrIv& c2, const MpfrIv& s2,
    const MpfrIv& delta
) {
    if (sh.is_centered_disk) {
        const MpfrIv eff = m_sub(m_mul(MpfrIv(2.0), MpfrIv(sh.arc_rad[0])), delta);
        if (eff.le_zero()) return 0;
        const MpfrIv d2 = m_add(m_sqr(dx), m_sqr(dy));
        MpfrIv lo_eff;
        mpfr_set(lo_eff.lo, eff.lo, MPFR_RNDD);
        mpfr_set(lo_eff.hi, eff.lo, MPFR_RNDU);
        if (mpfr_sgn(eff.lo) > 0 && mpfr_cmp(d2.hi, m_sqr(lo_eff).lo) < 0) return +1;
        MpfrIv hi_eff;
        mpfr_set(hi_eff.lo, eff.hi, MPFR_RNDD);
        mpfr_set(hi_eff.hi, eff.hi, MPFR_RNDU);
        if (mpfr_cmp(d2.lo, m_sqr(hi_eff).hi) >= 0) return 0;
        return -1;
    }

    const MpfrIv d_x = m_add(m_mul(c1, dx), m_mul(s1, dy));
    const MpfrIv d_y = m_sub(m_mul(c1, dy), m_mul(s1, dx));
    const MpfrIv cr = m_add(m_mul(c1, c2), m_mul(s1, s2));
    const MpfrIv sr = m_sub(m_mul(c1, s2), m_mul(s1, c2));

    MpfrIv psi;
    if (mpfr_sgn(cr.hi) < 0) {
        psi = m_atan2(m_neg(sr), m_neg(cr));
        if (mpfr_sgn(psi.lo) < 0) psi = m_add(psi, MpfrIv::two_pi());
    } else if (mpfr_sgn(cr.lo) > 0 || mpfr_sgn(sr.lo) > 0 || mpfr_sgn(sr.hi) < 0) {
        psi = m_add(m_atan2(sr, cr), MpfrIv::pi());
    } else {
        return -1;
    }
    const MpfrIv two_pi = MpfrIv::two_pi();
    while (mpfr_cmp(psi.lo, two_pi.lo) >= 0) psi = m_sub(psi, two_pi);
    while (mpfr_sgn(psi.lo) < 0) psi = m_add(psi, two_pi);

    const int M = sh.n_arcs;
    const MpfrIv junc_g = m_mul(MpfrIv(2.0), MpfrIv(sh.arc_junction_eps));
    mpfr_t min_lo, min_hi;
    mpfr_init2(min_lo, MPFR_CERT_PREC);
    mpfr_init2(min_hi, MPFR_CERT_PREC);
    mpfr_set_inf(min_lo, +1);
    mpfr_set_inf(min_hi, +1);

    for (int ia = 0; ia < M; ++ia) {
        const MpfrIv a0(sh.arc_ang[ia]), a1(sh.arc_ang[ia + 1]);
        for (int ib = 0; ib < M; ++ib) {
            const MpfrIv b0 = m_add(MpfrIv(sh.arc_ang[ib]), psi);
            const MpfrIv b1 = m_add(MpfrIv(sh.arc_ang[ib + 1]), psi);
            for (int k = 0; k >= -2; --k) {
                const MpfrIv sh_k = m_mul(MpfrIv(static_cast<double>(k)), two_pi);
                const MpfrIv blo = m_add(b0, sh_k);
                const MpfrIv bhi = m_add(b1, sh_k);
                mpfr_t o0, o1;
                mpfr_init2(o0, MPFR_CERT_PREC);
                mpfr_init2(o1, MPFR_CERT_PREC);
                mpfr_max(o0, a0.lo, blo.lo, MPFR_RNDD);
                mpfr_min(o1, a1.hi, bhi.hi, MPFR_RNDU);
                if (mpfr_cmp(o0, o1) <= 0) {
                    const MpfrIv rbx = m_sub(m_mul(cr, MpfrIv(sh.arc_cx[ib])), m_mul(sr, MpfrIv(sh.arc_cy[ib])));
                    const MpfrIv rby = m_add(m_mul(sr, MpfrIv(sh.arc_cx[ib])), m_mul(cr, MpfrIv(sh.arc_cy[ib])));
                    const MpfrIv wx = m_sub(m_sub(MpfrIv(sh.arc_cx[ia]), d_x), rbx);
                    const MpfrIv wy = m_sub(m_sub(MpfrIv(sh.arc_cy[ia]), d_y), rby);
                    const MpfrIv rho = m_add(MpfrIv(sh.arc_rad[ia]), MpfrIv(sh.arc_rad[ib]));

                    const auto [u0c, u0s] = m_sincos_point(o0);
                    const auto [u1c, u1s] = m_sincos_point(o1);
                    const MpfrIv f0 = m_add(m_add(m_mul(wx, u0c), m_mul(wy, u0s)), rho);
                    const MpfrIv f1 = m_add(m_add(m_mul(wx, u1c), m_mul(wy, u1s)), rho);
                    mpfr_min(min_lo, min_lo, f0.lo, MPFR_RNDD);
                    mpfr_min(min_lo, min_lo, f1.lo, MPFR_RNDD);

                    const MpfrIv clo = m_sub(m_mul(wx, u0s), m_mul(wy, u0c));
                    const MpfrIv chi = m_sub(m_mul(u1c, wy), m_mul(u1s, wx));
                    if (mpfr_sgn(clo.hi) >= 0 && mpfr_sgn(chi.hi) >= 0) {
                        const MpfrIv fint = m_sub(rho, m_hypot(wx, wy));
                        mpfr_min(min_lo, min_lo, fint.lo, MPFR_RNDD);
                    }

                    // Strict interior upper bound
                    mpfr_t so0, so1;
                    mpfr_init2(so0, MPFR_CERT_PREC);
                    mpfr_init2(so1, MPFR_CERT_PREC);
                    mpfr_max(so0, a0.hi, blo.hi, MPFR_RNDU);
                    mpfr_min(so1, a1.lo, bhi.lo, MPFR_RNDD);
                    if (mpfr_cmp(so0, so1) <= 0) {
                        mpfr_t om;
                        mpfr_init2(om, MPFR_CERT_PREC);
                        mpfr_add(om, so0, so1, MPFR_RNDN);
                        mpfr_mul_2si(om, om, -1, MPFR_RNDN);
                        const auto [umc, ums] = m_sincos_point(om);
                        const MpfrIv fm = m_add(m_add(m_mul(wx, umc), m_mul(wy, ums)), rho);
                        mpfr_min(min_hi, min_hi, fm.hi, MPFR_RNDU);
                        const auto [su0c, su0s] = m_sincos_point(so0);
                        const auto [su1c, su1s] = m_sincos_point(so1);
                        const MpfrIv sf0 = m_add(m_add(m_mul(wx, su0c), m_mul(wy, su0s)), rho);
                        const MpfrIv sf1 = m_add(m_add(m_mul(wx, su1c), m_mul(wy, su1s)), rho);
                        mpfr_min(min_hi, min_hi, sf0.hi, MPFR_RNDU);
                        mpfr_min(min_hi, min_hi, sf1.hi, MPFR_RNDU);
                        const MpfrIv sclo = m_sub(m_mul(wx, su0s), m_mul(wy, su0c));
                        const MpfrIv schi = m_sub(m_mul(su1c, wy), m_mul(su1s, wx));
                        if (mpfr_sgn(sclo.lo) > 0 && mpfr_sgn(schi.lo) > 0) {
                            const MpfrIv fint = m_sub(rho, m_hypot(wx, wy));
                            mpfr_min(min_hi, min_hi, fint.hi, MPFR_RNDU);
                        }
                        mpfr_clear(om);
                    }
                    mpfr_clear(so0);
                    mpfr_clear(so1);
                }
                mpfr_clear(o0);
                mpfr_clear(o1);
            }
        }
    }

    mpfr_t cert_lo, cert_hi;
    mpfr_init2(cert_lo, MPFR_CERT_PREC);
    mpfr_init2(cert_hi, MPFR_CERT_PREC);
    mpfr_sub(cert_lo, min_lo, junc_g.hi, MPFR_RNDD);
    mpfr_add(cert_hi, min_hi, junc_g.hi, MPFR_RNDU);
    int verdict = -1;
    if (mpfr_cmp(cert_lo, delta.hi) > 0) verdict = +1;
    else if (mpfr_cmp(cert_hi, delta.lo) <= 0) verdict = 0;
    mpfr_clear(cert_lo);
    mpfr_clear(cert_hi);
    mpfr_clear(min_lo);
    mpfr_clear(min_hi);
    return verdict;
}

// Exact whole-shape overlap check for two half-angle CertPoses at periodic shift (sx, sy)
// Returns: +1 (strictly overlapping), 0 (strictly disjoint / touching), -1 (ambiguous ArcSpline).
inline int exact_poses_overlap_strict(
    const Shape2D& sh,
    const CertPose& a, const CertPose& b,
    int sx, int sy, double L
) {
    if (sh.mode == ShapeMode::PrimitiveUnion) {
        const auto [c1, s1] = exact_half_angle_sincos_q(Dyad(a.t), a.chart_sign);
        const auto [c2, s2] = exact_half_angle_sincos_q(Dyad(b.t), b.chart_sign);
        const QVec2 shift{Dyad(b.x) - Dyad(a.x) + Dyad(sx) * Dyad(L),
                          Dyad(b.y) - Dyad(a.y) + Dyad(sy) * Dyad(L)};
        for (int pa = 0; pa < sh.n_prims; ++pa) {
            const auto va = prim_rotated_verts_q(sh, pa, c1, s1);
            for (int pb = 0; pb < sh.n_prims; ++pb) {
                const auto vb = prim_rotated_verts_q(sh, pb, c2, s2);
                if (exact_core_pd_gt_q(va, vb, shift, Dyad(sh.prim_r[pa]), Dyad(sh.prim_r[pb]), Dyad(0))) {
                    return +1;
                }
            }
        }
        return 0;
    }

    if (sh.is_centered_disk) {
        const Dyad dx = Dyad(b.x) - Dyad(a.x) + Dyad(sx) * Dyad(L);
        const Dyad dy = Dyad(b.y) - Dyad(a.y) + Dyad(sy) * Dyad(L);
        const Dyad r2 = Dyad(2) * Dyad(sh.arc_rad[0]);
        return (dx * dx + dy * dy < r2 * r2) ? +1 : 0;
    }

    const MpfrIv dx = m_add(m_sub(MpfrIv(b.x), MpfrIv(a.x)), m_mul(MpfrIv(static_cast<double>(sx)), MpfrIv(L)));
    const MpfrIv dy = m_add(m_sub(MpfrIv(b.y), MpfrIv(a.y)), m_mul(MpfrIv(static_cast<double>(sy)), MpfrIv(L)));
    const auto [c1, s1] = m_half_angle_sincos(MpfrIv(a.t), a.chart_sign);
    const auto [c2, s2] = m_half_angle_sincos(MpfrIv(b.t), b.chart_sign);
    return exact_arc_spline_pd_gt_mpfr(sh, dx, dy, c1, s1, c2, s2, MpfrIv(0.0));
}

// ============================================================================
// 3. Exact 256-Bit MPFR / Rational Leaf Verification (Single-Owner, 4-Corner, Farkas)
// ============================================================================

struct DyadicBoxQ {
    Dyad x_lo, x_hi, x_mid, hx;
    Dyad y_lo, y_hi, y_mid, hy;
    Dyad t_lo, t_hi, t_mid, ht;
    int chart_sign;
};

inline DyadicBoxQ exact_dyadic_box_q(
    uint32_t ix, uint32_t iy, uint32_t it,
    uint8_t lx, uint8_t ly, uint8_t lt,
    double L, bool is_disk
) {
    DyadicBoxQ b{};
    const Dyad Lq(L);
    const Dyad sx = Dyad(1) / Dyad(uint64_t{1} << lx);
    const Dyad sy = Dyad(1) / Dyad(uint64_t{1} << ly);
    b.x_lo = Lq * Dyad(ix) * sx;
    b.x_hi = Lq * Dyad(ix + 1u) * sx;
    b.x_mid = (b.x_lo + b.x_hi) / Dyad(2);
    b.hx = (b.x_hi - b.x_lo) / Dyad(2);

    b.y_lo = Lq * Dyad(iy) * sy;
    b.y_hi = Lq * Dyad(iy + 1u) * sy;
    b.y_mid = (b.y_lo + b.y_hi) / Dyad(2);
    b.hy = (b.y_hi - b.y_lo) / Dyad(2);

    if (is_disk) {
        b.t_lo = Dyad(0); b.t_hi = Dyad(0); b.t_mid = Dyad(0); b.ht = Dyad(0);
        b.chart_sign = +1;
    } else {
        const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
        const uint32_t chart_idx = it >> lt;
        const uint32_t lit = it & mask;
        const Dyad st = Dyad(2) / Dyad(uint64_t{1} << lt);
        b.t_lo = Dyad(-1) + Dyad(lit) * st;
        b.t_hi = Dyad(-1) + Dyad(lit + 1u) * st;
        b.t_mid = (b.t_lo + b.t_hi) / Dyad(2);
        b.ht = (b.t_hi - b.t_lo) / Dyad(2);
        b.chart_sign = (chart_idx == 0u) ? +1 : -1;
    }
    return b;
}

// Exact upper bound in MPFR 256-bit on 2*sin(|theta(t)-theta(tm)|/2) = 2*|t-tm|/sqrt((1+t^2)(1+tm^2))
inline MpfrIv exact_rot_chord_mpfr(const DyadicBoxQ& b) {
    if (b.ht == 0) return MpfrIv(0.0);
    Dyad tmin = (b.t_lo <= 0 && b.t_hi >= 0) ? Dyad(0) : (b.t_lo > 0 ? b.t_lo : -b.t_hi);
    const MpfrIv rad = MpfrIv::from_dyad(b.ht);
    const MpfrIv den_sq = m_mul(
        m_add(MpfrIv(1.0), m_sqr(MpfrIv::from_dyad(tmin))),
        m_add(MpfrIv(1.0), m_sqr(MpfrIv::from_dyad(b.t_mid)))
    );
    return m_div(m_mul(MpfrIv(2.0), rad), m_sqrt(den_sq));
}

// Exact rational/MPFR verification of a SingleOwner leaf witness!
inline bool verify_single_owner_exact_mpfr(
    const Shape2D& sh, const CertLeaf& lf, const CertPose& p, double L
) {
    const DyadicBoxQ box = exact_dyadic_box_q(lf.ix, lf.iy, lf.it, lf.lx, lf.ly, lf.lt, L, sh.is_centered_disk != 0);
    const MpfrIv hxy = m_hypot(MpfrIv::from_dyad(box.hx), MpfrIv::from_dyad(box.hy));
    const MpfrIv chord = exact_rot_chord_mpfr(box);

    // Check inscribed-circle kill first if pa == 0xFFFF and r_in > 0
    if (lf.pa[0] == 0xFFFFu && sh.r_in > 0.0) {
        const MpfrIv dx = m_add(m_sub(MpfrIv(p.x), MpfrIv::from_dyad(box.x_mid)),
                                m_mul(MpfrIv(static_cast<double>(lf.sx[0])), MpfrIv(L)));
        const MpfrIv dy = m_add(m_sub(MpfrIv(p.y), MpfrIv::from_dyad(box.y_mid)),
                                m_mul(MpfrIv(static_cast<double>(lf.sy[0])), MpfrIv(L)));
        const MpfrIv d2 = m_add(m_sqr(dx), m_sqr(dy));
        const MpfrIv in_eff = m_sub(m_mul(MpfrIv(2.0), MpfrIv(sh.r_in)), hxy);
        if (mpfr_sgn(in_eff.lo) > 0) {
            MpfrIv lo_iv;
            mpfr_set(lo_iv.lo, in_eff.lo, MPFR_RNDD);
            mpfr_set(lo_iv.hi, in_eff.lo, MPFR_RNDU);
            if (mpfr_cmp(d2.hi, m_sqr(lo_iv).lo) < 0) return true;
        }
    }

    if (sh.mode == ShapeMode::ArcSpline) {
        const MpfrIv dx = m_add(m_sub(MpfrIv(p.x), MpfrIv::from_dyad(box.x_mid)),
                                m_mul(MpfrIv(static_cast<double>(lf.sx[0])), MpfrIv(L)));
        const MpfrIv dy = m_add(m_sub(MpfrIv(p.y), MpfrIv::from_dyad(box.y_mid)),
                                m_mul(MpfrIv(static_cast<double>(lf.sy[0])), MpfrIv(L)));
        const auto [c1, s1] = m_half_angle_sincos(MpfrIv::from_dyad(box.t_mid), box.chart_sign);
        const auto [c2, s2] = m_half_angle_sincos(MpfrIv(p.t), p.chart_sign);
        const MpfrIv delta = m_add(hxy, m_mul(MpfrIv(sh.r_max), chord));
        return exact_arc_spline_pd_gt_mpfr(sh, dx, dy, c1, s1, c2, s2, delta) == +1;
    }

    // Mode B: exact rational core PD > delta_upper_q!
    const int pa = static_cast<int>(lf.pa[0]);
    const int pb = static_cast<int>(lf.pb[0]);
    if (pa < 0 || pa >= sh.n_prims || pb < 0 || pb >= sh.n_prims) return false;
    const MpfrIv delta = m_add(hxy, m_mul(MpfrIv(sh.prim_rcore[pa]), chord));
    // Convert upper bound of delta safely to exact binary64 dyadic >= delta.hi
    const double delta_up = mpfr_get_d(delta.hi, MPFR_RNDU);
    if (!std::isfinite(delta_up)) return false;
    return exact_prim_pair_pd_gt_q(sh, pa, pb,
                                   box.x_mid, box.y_mid, box.t_mid, box.chart_sign,
                                   Dyad(p.x), Dyad(p.y), Dyad(p.t), p.chart_sign,
                                   lf.sx[0], lf.sy[0], L, Dyad(delta_up));
}

// Exact rational/MPFR verification of a FourCornerConvex leaf witness!
inline bool verify_four_corner_exact_mpfr(
    const Shape2D& sh, const CertLeaf& lf, const CertPose& p, double L
) {
    const DyadicBoxQ box = exact_dyadic_box_q(lf.ix, lf.iy, lf.it, lf.lx, lf.ly, lf.lt, L, sh.is_centered_disk != 0);
    const MpfrIv chord = exact_rot_chord_mpfr(box);
    const Dyad xs[2] = {box.x_lo, box.x_hi};
    const Dyad ys[2] = {box.y_lo, box.y_hi};

    if (sh.mode == ShapeMode::ArcSpline) {
        const auto [c1, s1] = m_half_angle_sincos(MpfrIv::from_dyad(box.t_mid), box.chart_sign);
        const auto [c2, s2] = m_half_angle_sincos(MpfrIv(p.t), p.chart_sign);
        const MpfrIv delta = m_mul(MpfrIv(sh.r_max), chord);
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                const MpfrIv dx = m_add(m_sub(MpfrIv(p.x), MpfrIv::from_dyad(xs[ix])),
                                        m_mul(MpfrIv(static_cast<double>(lf.sx[0])), MpfrIv(L)));
                const MpfrIv dy = m_add(m_sub(MpfrIv(p.y), MpfrIv::from_dyad(ys[iy])),
                                        m_mul(MpfrIv(static_cast<double>(lf.sy[0])), MpfrIv(L)));
                if (exact_arc_spline_pd_gt_mpfr(sh, dx, dy, c1, s1, c2, s2, delta) != +1) return false;
            }
        }
        return true;
    }

    const int pa = static_cast<int>(lf.pa[0]);
    const int pb = static_cast<int>(lf.pb[0]);
    if (pa < 0 || pa >= sh.n_prims || pb < 0 || pb >= sh.n_prims) return false;
    const MpfrIv delta = m_mul(MpfrIv(sh.prim_rcore[pa]), chord);
    const double delta_up = mpfr_get_d(delta.hi, MPFR_RNDU);
    if (!std::isfinite(delta_up)) return false;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            if (!exact_prim_pair_pd_gt_q(sh, pa, pb,
                                         xs[ix], ys[iy], box.t_mid, box.chart_sign,
                                         Dyad(p.x), Dyad(p.y), Dyad(p.t), p.chart_sign,
                                         lf.sx[0], lf.sy[0], L, Dyad(delta_up))) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// 4. Exact O(N log N) Dyadic Partition / Coverage Verifier
//    Proves BOTH: (a) 100% pairwise interior disjointness & exact coverage
//    of [0, 2^30)^3 per chart, AND (b) exact cpp_rational volume sum == n_charts!
// ============================================================================

struct ScaledDyadicBox {
    uint32_t lo[3];
    uint32_t hi[3];
};

inline bool verify_recursive_dyadic_partition(
    std::vector<ScaledDyadicBox>& boxes,
    size_t start,
    size_t end,
    const uint32_t rlo[3],
    const uint32_t rhi[3],
    bool is_disk
) {
    if (start >= end) return false; // Uncovered gap!
    if (end - start == 1) {
        const auto& b = boxes[start];
        const int dims = is_disk ? 2 : 3;
        for (int a = 0; a < dims; ++a) {
            if (b.lo[a] != rlo[a] || b.hi[a] != rhi[a]) return false;
        }
        return true;
    }

    const int dims = is_disk ? 2 : 3;
    for (int a = 0; a < dims; ++a) {
        if (rhi[a] - rlo[a] < 2u) continue;
        const uint32_t mid = rlo[a] + ((rhi[a] - rlo[a]) >> 1);
        bool clean = true;
        for (size_t i = start; i < end; ++i) {
            if (boxes[i].lo[a] < mid && boxes[i].hi[a] > mid) {
                clean = false;
                break;
            }
        }
        if (clean) {
            auto it = std::partition(boxes.begin() + static_cast<std::ptrdiff_t>(start),
                                     boxes.begin() + static_cast<std::ptrdiff_t>(end),
                                     [a, mid](const ScaledDyadicBox& b) { return b.hi[a] <= mid; });
            const size_t split = static_cast<size_t>(it - boxes.begin());
            if (split == start || split == end) continue; // degenerate one-sided split
            uint32_t l_hi[3] = {rhi[0], rhi[1], rhi[2]};
            uint32_t r_lo[3] = {rlo[0], rlo[1], rlo[2]};
            l_hi[a] = mid;
            r_lo[a] = mid;
            return verify_recursive_dyadic_partition(boxes, start, split, rlo, l_hi, is_disk) &&
                   verify_recursive_dyadic_partition(boxes, split, end, r_lo, rhi, is_disk);
        }
    }
    return false;
}

inline bool verify_exact_dyadic_partition(
    const std::vector<CertLeaf>& leaves,
    uint32_t n_charts,
    bool is_disk,
    std::string& err_out
) {
    if (leaves.empty()) {
        err_out = "Zero leaves in certificate";
        return false;
    }
    if (n_charts != 1u && n_charts != 2u) {
        err_out = "Invalid n_charts";
        return false;
    }
    if (is_disk && n_charts != 1u) {
        err_out = "Disk certificate must have n_charts == 1";
        return false;
    }

    static constexpr uint32_t GRID_BITS = 30u;
    static constexpr uint32_t GRID_FULL = 1u << GRID_BITS;

    std::vector<std::vector<ScaledDyadicBox>> by_chart(n_charts);
    Dyad total_vol(0);

    for (size_t i = 0; i < leaves.size(); ++i) {
        const auto& lf = leaves[i];
        if (lf.lx > GRID_BITS || lf.ly > GRID_BITS || lf.lt > GRID_BITS) {
            err_out = "Leaf dyadic level exceeds 30 at index " + std::to_string(i);
            return false;
        }
        const uint32_t nx = 1u << lf.lx;
        const uint32_t ny = 1u << lf.ly;
        const uint32_t nt = 1u << lf.lt;
        if (lf.ix >= nx || lf.iy >= ny) {
            err_out = "Leaf spatial index out of bounds at index " + std::to_string(i);
            return false;
        }
        uint32_t cidx = 0u;
        uint32_t lit = 0u;
        if (is_disk) {
            if (lf.lt != 0u || lf.it != 0u) {
                err_out = "Disk leaf has nonzero angular level/index";
                return false;
            }
        } else {
            cidx = lf.it >> lf.lt;
            lit = lf.it & (nt - 1u);
            if (cidx >= n_charts) {
                err_out = "Leaf chart index out of bounds at index " + std::to_string(i);
                return false;
            }
        }
        ScaledDyadicBox sb{};
        sb.lo[0] = lf.ix << (GRID_BITS - lf.lx);
        sb.hi[0] = (lf.ix + 1u) << (GRID_BITS - lf.lx);
        sb.lo[1] = lf.iy << (GRID_BITS - lf.ly);
        sb.hi[1] = (lf.iy + 1u) << (GRID_BITS - lf.ly);
        sb.lo[2] = is_disk ? 0u : (lit << (GRID_BITS - lf.lt));
        sb.hi[2] = is_disk ? GRID_FULL : ((lit + 1u) << (GRID_BITS - lf.lt));
        by_chart[cidx].push_back(sb);

        const uint32_t shift_tot = static_cast<uint32_t>(lf.lx) + static_cast<uint32_t>(lf.ly) +
                                   (is_disk ? 0u : static_cast<uint32_t>(lf.lt));
        boost::multiprecision::cpp_int denom = boost::multiprecision::cpp_int(1) << shift_tot;
        total_vol += Dyad(1, denom);
    }

    if (total_vol != Dyad(n_charts)) {
        err_out = "Exact rational dyadic volume sum != n_charts (got " + total_vol.str() +
                  ", expected " + std::to_string(n_charts) + ")";
        return false;
    }

    const uint32_t root_lo[3] = {0u, 0u, 0u};
    const uint32_t root_hi[3] = {GRID_FULL, GRID_FULL, GRID_FULL};
    for (uint32_t c = 0; c < n_charts; ++c) {
        if (!verify_recursive_dyadic_partition(by_chart[c], 0, by_chart[c].size(), root_lo, root_hi, is_disk)) {
            err_out = "Exact recursive dyadic partition failed on chart " + std::to_string(c);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 5. Compact Binary *.rsa_cert Serialization & Deserialization (with SHA-256)
// ============================================================================

struct CompactSinglePayload {
    uint32_t pid;
    int8_t sx;
    int8_t sy;
    uint8_t sub_kind;
    uint8_t pad;
    uint16_t pa;
    uint16_t pb;
};
static_assert(sizeof(CompactSinglePayload) == 12);

struct CompactFarkasPayload {
    double weight[4];
    uint32_t pid[4];
    uint16_t pa[4];
    uint16_t pb[4];
    uint8_t k;
    uint8_t sub_kind;
    uint8_t owner_mode[4];
    uint8_t cut_idx[4];
    int8_t sx[4];
    int8_t sy[4];
    uint8_t pad[6];
};
static_assert(sizeof(CompactFarkasPayload) == 88);

struct CompactLeafHeader {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t witness_kind;
};
static_assert(sizeof(CompactLeafHeader) == 16);

inline bool is_farkas_payload_leaf(const CertLeaf& lf) noexcept {
    const WitnessKind wk = static_cast<WitnessKind>(lf.witness_kind);
    return (wk == WitnessKind::MultiBodyFarkas) ||
           (wk == WitnessKind::ExactRationalFallback && lf.sub_kind == 2u);
}

inline std::vector<uint8_t> serialize_rsa_cert(
    const CertHeader& hdr,
    const Shape2D& sh,
    const std::vector<CertPose>& poses,
    const std::vector<CertLeaf>& leaves
) {
    std::vector<uint8_t> buf;
    buf.reserve(sizeof(CertHeader) + sizeof(Shape2D) + poses.size() * sizeof(CertPose) + leaves.size() * 32 + 32);

    auto append_raw = [&](const void* ptr, size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        buf.insert(buf.end(), p, p + n);
    };

    append_raw(&hdr, sizeof(CertHeader));
    append_raw(&sh, sizeof(Shape2D));
    if (!poses.empty()) {
        append_raw(poses.data(), poses.size() * sizeof(CertPose));
    }
    for (const auto& lf : leaves) {
        CompactLeafHeader lh{lf.ix, lf.iy, lf.it, lf.lx, lf.ly, lf.lt, lf.witness_kind};
        // Encode sub_kind==2 distinction cleanly in top bit of witness_kind for ExactRationalFallback!
        const bool is_fk = is_farkas_payload_leaf(lf);
        if (is_fk && static_cast<WitnessKind>(lf.witness_kind) == WitnessKind::ExactRationalFallback) {
            lh.witness_kind |= 0x80u;
        }
        append_raw(&lh, sizeof(CompactLeafHeader));
        if (is_fk) {
            CompactFarkasPayload fp{};
            fp.k = lf.k;
            fp.sub_kind = lf.sub_kind;
            for (int i = 0; i < 4; ++i) {
                fp.owner_mode[i] = lf.owner_mode[i];
                fp.cut_idx[i] = lf.cut_idx[i];
                fp.sx[i] = lf.sx[i];
                fp.sy[i] = lf.sy[i];
                fp.pa[i] = lf.pa[i];
                fp.pb[i] = lf.pb[i];
                fp.pid[i] = lf.pid[i];
                fp.weight[i] = lf.weight[i];
            }
            append_raw(&fp, sizeof(CompactFarkasPayload));
        } else {
            CompactSinglePayload sp{lf.pid[0], lf.sx[0], lf.sy[0], lf.sub_kind, 0u, lf.pa[0], lf.pb[0]};
            append_raw(&sp, sizeof(CompactSinglePayload));
        }
    }

    // 32-byte FIPS 180-4 SHA-256 footer
    rsa_devices::Sha256 sha;
    sha.update(buf.data(), buf.size());
    const auto dig = sha.digest();
    append_raw(dig.data(), dig.size());
    return buf;
}

inline bool write_rsa_cert_file(
    const std::string& path,
    const CertHeader& hdr,
    const Shape2D& sh,
    const std::vector<CertPose>& poses,
    const std::vector<CertLeaf>& leaves,
    std::string* out_sha256_hex = nullptr,
    size_t* out_bytes = nullptr
) {
    const auto bytes = serialize_rsa_cert(hdr, sh, poses, leaves);
    static std::atomic<uint64_t> sequence{0};
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string tmp = path + "." + std::to_string(nonce) + "." +
                            std::to_string(sequence.fetch_add(1)) + ".tmp";
    std::string sha;
    if (!rsa_devices::atomic_commit_file(tmp, path, bytes.data(), bytes.size(), sha)) return false;
    if (out_sha256_hex) *out_sha256_hex = sha;
    if (out_bytes) *out_bytes = bytes.size();
    return true;
}

inline bool read_rsa_cert_bytes(
    const std::vector<uint8_t>& data,
    CertHeader& hdr,
    Shape2D& sh,
    std::vector<CertPose>& poses,
    std::vector<CertLeaf>& leaves,
    std::string& err_out
) {
    if (data.size() < sizeof(CertHeader) + sizeof(Shape2D) + 32) {
        err_out = "Certificate file truncated (smaller than header + shape + SHA-256)";
        return false;
    }
    // 1. Verify SHA-256 footer
    const size_t body_len = data.size() - 32;
    rsa_devices::Sha256 sha;
    sha.update(data.data(), body_len);
    const auto dig = sha.digest();
    if (std::memcmp(dig.data(), data.data() + body_len, 32) != 0) {
        err_out = "Certificate SHA-256 footer mismatch (corrupted or tampered file)";
        return false;
    }

    size_t off = 0;
    auto read_raw = [&](void* dst, size_t n) -> bool {
        if (n > body_len - off) return false;
        std::memcpy(dst, data.data() + off, n);
        off += n;
        return true;
    };

    if (!read_raw(&hdr, sizeof(CertHeader))) { err_out = "Header read failed"; return false; }
    if (std::memcmp(hdr.magic, "RSACERT2", 8) != 0) { err_out = "Invalid certificate magic"; return false; }
    if (hdr.version != 1u) { err_out = "Unsupported certificate version"; return false; }
    if (hdr.shape_bytes != sizeof(Shape2D)) { err_out = "Shape2D struct size mismatch"; return false; }
    if (!read_raw(&sh, sizeof(Shape2D))) { err_out = "Shape2D read failed"; return false; }

    if (hdr.n_placed > (body_len - off) / sizeof(CertPose)) {
        err_out = "Poses table truncated";
        return false;
    }
    poses.resize(hdr.n_placed);
    if (hdr.n_placed > 0 && !read_raw(poses.data(), poses.size() * sizeof(CertPose))) {
        err_out = "Poses table truncated";
        return false;
    }

    leaves.clear();
    if (hdr.n_leaves > (body_len - off) / (sizeof(CompactLeafHeader) + sizeof(CompactSinglePayload))) {
        err_out = "Leaves table truncated";
        return false;
    }
    leaves.reserve(static_cast<size_t>(hdr.n_leaves));
    for (uint64_t i = 0; i < hdr.n_leaves; ++i) {
        CompactLeafHeader lh{};
        if (!read_raw(&lh, sizeof(CompactLeafHeader))) {
            err_out = "Leaf header truncated at leaf " + std::to_string(i);
            return false;
        }
        const bool is_exact_fk = (lh.witness_kind & 0x80u) != 0u;
        const uint8_t raw_kind = lh.witness_kind & 0x7Fu;
        CertLeaf lf{};
        lf.ix = lh.ix; lf.iy = lh.iy; lf.it = lh.it;
        lf.lx = lh.lx; lf.ly = lh.ly; lf.lt = lh.lt;
        lf.witness_kind = raw_kind;

        if (raw_kind == static_cast<uint8_t>(WitnessKind::MultiBodyFarkas) || is_exact_fk) {
            CompactFarkasPayload fp{};
            if (!read_raw(&fp, sizeof(CompactFarkasPayload))) {
                err_out = "Farkas leaf payload truncated at leaf " + std::to_string(i);
                return false;
            }
            lf.k = fp.k;
            lf.sub_kind = fp.sub_kind;
            for (int j = 0; j < 4; ++j) {
                lf.owner_mode[j] = fp.owner_mode[j];
                lf.cut_idx[j] = fp.cut_idx[j];
                lf.sx[j] = fp.sx[j];
                lf.sy[j] = fp.sy[j];
                lf.pa[j] = fp.pa[j];
                lf.pb[j] = fp.pb[j];
                lf.pid[j] = fp.pid[j];
                lf.weight[j] = fp.weight[j];
            }
        } else {
            CompactSinglePayload sp{};
            if (!read_raw(&sp, sizeof(CompactSinglePayload))) {
                err_out = "Single-owner leaf payload truncated at leaf " + std::to_string(i);
                return false;
            }
            lf.k = 1u;
            lf.sub_kind = sp.sub_kind;
            lf.pid[0] = sp.pid;
            lf.sx[0] = sp.sx;
            lf.sy[0] = sp.sy;
            lf.pa[0] = sp.pa;
            lf.pb[0] = sp.pb;
        }
        leaves.push_back(lf);
    }
    if (off != body_len) {
        err_out = "Trailing unread bytes in certificate";
        return false;
    }
    return true;
}

inline bool read_rsa_cert_file(
    const std::string& path,
    CertHeader& hdr,
    Shape2D& sh,
    std::vector<CertPose>& poses,
    std::vector<CertLeaf>& leaves,
    std::string& err_out,
    std::string* file_sha256 = nullptr
) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        err_out = "Certificate is missing or is not a regular file: " + path;
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { err_out = "Cannot open certificate file: " + path; return false; }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) { err_out = "Empty certificate file: " + path; return false; }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err_out = "Failed reading certificate file: " + path;
        return false;
    }
    if (!read_rsa_cert_bytes(buf, hdr, sh, poses, leaves, err_out)) return false;
    if (file_sha256) *file_sha256 = rsa_devices::Sha256::hash_bytes(buf.data(), buf.size());
    return true;
}

} // namespace rsa_exact
