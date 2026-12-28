#pragma once

#include "rotated_template.hpp"

#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nonconvex_rsa {

// ============================================================================
// Exact Pairwise Collision & Penetration Depth Between Two Rotated Primitives
// Placed B is shifted relative to Probe A by (dx, dy) = min_img(B.pos, A.pos).
// ============================================================================

[[gnu::always_inline]] inline double support_val(const Vec2* v, int nv, Vec2 u) noexcept {
#if defined(__AVX2__)
    if (nv >= 8) {
        const __m256d vu = _mm256_set_pd(u.y, u.x, u.y, u.x);
        const double* p = &v[0].x;
        __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(p), vu);
        __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(p + 4), vu);
        __m256d vmax = _mm256_hadd_pd(p0, p1);
        int i = 4;
        for (; i + 4 <= nv; i += 4) {
            __m256d q0 = _mm256_mul_pd(_mm256_loadu_pd(p + 2 * i), vu);
            __m256d q1 = _mm256_mul_pd(_mm256_loadu_pd(p + 2 * i + 4), vu);
            vmax = _mm256_max_pd(vmax, _mm256_hadd_pd(q0, q1));
        }
        __m128d lo = _mm256_castpd256_pd128(vmax);
        __m128d hi = _mm256_extractf128_pd(vmax, 1);
        __m128d m2 = _mm_max_pd(lo, hi);
        __m128d m1 = _mm_max_sd(m2, _mm_unpackhi_pd(m2, m2));
        double best = _mm_cvtsd_f64(m1);
        for (; i < nv; ++i) {
            double val = v[i].x * u.x + v[i].y * u.y;
            if (val > best) best = val;
        }
        return best;
    }
#endif
    double best = v[0].x * u.x + v[0].y * u.y;
    for (int i = 1; i < nv; ++i) {
        double val = v[i].x * u.x + v[i].y * u.y;
        if (val > best) best = val;
    }
    return best;
}

inline Vec2 support_pt(const Vec2* v, int nv, Vec2 u) noexcept {
    double best = v[0].x * u.x + v[0].y * u.y;
    int bi = 0;
    for (int i = 1; i < nv; ++i) {
        double val = v[i].x * u.x + v[i].y * u.y;
        if (val > best) {
            best = val;
            bi = i;
        }
    }
    return v[bi];
}

// The fallback operates on exact dyadic values of all represented inputs.
using Dyad = boost::multiprecision::cpp_rational;
struct ExactPoint { Dyad x, y; };
// Keep the original coordinates until an ambiguous predicate needs the exact
// displacement. Adding a tiny origin to a tangent pair can change its sign.
struct PoseShift : Vec2 {
    Vec2 origin{};
    const PlacedParticle* placed = nullptr;
    double box = 0;
};

inline ExactPoint exact_shift(const PoseShift& s) {
    if (!s.placed) return {s.x, s.y};
    auto axis = [&](double a, double b, double approx) -> Dyad {
        Dyad d = Dyad(b) - a;
        if (s.box > 0) {
            // Simulation coordinates lie in [0,L] and image indices fit an int.
            // Within half a box the selected integer is therefore unambiguous.
            long double plain = static_cast<long double>(b) - a;
            auto image = std::llround((static_cast<long double>(approx) - plain) / s.box);
            d += Dyad(image) * s.box;
        }
        return d;
    };
    return {axis(s.origin.x, s.placed->x, s.x), axis(s.origin.y, s.placed->y, s.y)};
}
inline ExactPoint operator-(const ExactPoint& a, const ExactPoint& b) {
    return {a.x-b.x,a.y-b.y};
}
inline Dyad exact_dot(const ExactPoint& a, const ExactPoint& b) {
    return a.x*b.x + a.y*b.y;
}

[[gnu::noinline]] inline bool exact_disk_gt(Vec2 a, Vec2 b, const PoseShift& shift, double ra, double rb,
                                             double delta) {
    const ExactPoint t = exact_shift(shift);
    const Dyad x = t.x + b.x - a.x, y = t.y + b.y - a.y;
    const Dyad r = Dyad(ra) + rb - delta;
    return r > 0 && x*x + y*y < r*r;
}

// Squared-distance error is bounded by O(eps*S^2), including cancellation in
// (b+shift)-a. Shapes that reach this filter satisfy |shift| <= 2*r_max.
inline bool disk_gt(Vec2 a, Vec2 b, const PoseShift& shift, double ra, double rb, double delta,
                    double squared_guard) {
    const Vec2 d = (b + shift) - a;
    const double r = (ra + rb) - delta;
    if (r < 0) return false; // (ra+rb) correctly rounded, delta representable
    const double gap = r*r - norm2(d);
    if (std::abs(gap) > squared_guard) return gap > 0;
    return exact_disk_gt(a,b,shift,ra,rb,delta);
}

inline std::vector<ExactPoint> exact_difference_hull(const Vec2* va,int na,const Vec2* vb,int nb,
                                                     const PoseShift& shift) {
    const ExactPoint t = exact_shift(shift);
    std::vector<ExactPoint> a(na), b(nb);
    for (int i=0;i<na;++i) a[i] = {va[i].x,va[i].y};
    for (int i=0;i<nb;++i) b[i] = {t.x+vb[i].x,t.y+vb[i].y};
    // Convex hull removes repeated/collinear vertices and also handles a core
    // that loses its last bit of thickness in a rounded template rotation.
    std::vector<ExactPoint> points;
    for (const auto& x:a) for (const auto& y:b) points.push_back(x-y);
    std::sort(points.begin(), points.end(), [](const auto& x,const auto& y) {
        return x.x < y.x || (x.x == y.x && x.y < y.y);
    });
    points.erase(std::unique(points.begin(),points.end(),[](const auto& x,const auto& y) {
        return x.x==y.x && x.y==y.y;
    }),points.end());
    std::vector<ExactPoint> hull;
    auto append = [&](const ExactPoint& x, size_t floor) {
        while (hull.size() >= floor + 2) {
            const auto e=hull.back()-hull[hull.size()-2], f=x-hull.back();
            if (e.x*f.y > e.y*f.x) break;
            hull.pop_back();
        }
        hull.push_back(x);
    };
    for (const auto& x:points) append(x,0);
    const size_t pivot=hull.size()-1;
    for (auto i=points.rbegin()+1;i!=points.rend();++i) append(*i,pivot);
    if (hull.size()>1) hull.pop_back();
    return hull;
}

[[gnu::noinline]] inline bool exact_core_gt(const Vec2* va, int na, const Vec2* vb, int nb,
                                            const PoseShift& shift, double ra, double rb, double delta) {
    if (na == 1 && nb == 1) return exact_disk_gt(*va,*vb,shift,ra,rb,delta);
    const auto hull=exact_difference_hull(va,na,vb,nb,shift);
    const Dyad r=Dyad(ra)+rb-delta, rr=r*r;
    if (hull.size()==1) return r>0 && exact_dot(hull[0],hull[0])<rr;
    bool inside=hull.size()>2;
    for (size_t i=0;i<hull.size();++i) {
        const auto& p=hull[i];
        const auto& q=hull[(i+1)%hull.size()];
        const auto e=q-p;
        const Dyad ee=exact_dot(e,e), side=e.y*p.x-e.x*p.y;
        if (r<=0) {
            if (side<=0 || side*side<=rr*ee) return false;
        } else {
            if (side<0) inside=false;
            const Dyad proj=-exact_dot(e,p);
            if (proj<=0 ? exact_dot(p,p)<rr :
                proj>=ee ? exact_dot(q,q)<rr : side*side<rr*ee) return true;
        }
    }
    return inside;
}

// A supporting line can pass within roundoff of the origin even if the
// nearest point of its finite edge is far away (acute tips or parallel cores).
// Resolve the inside flag and closest edge before rounding the metric value.
[[gnu::noinline]] inline double exact_metric_pd(const Vec2* va,int na,const Vec2* vb,int nb,
                                                 const PoseShift& shift,double ra,double rb) {
    const auto hull=exact_difference_hull(va,na,vb,nb,shift);
    Dyad d2=exact_dot(hull[0],hull[0]);
    bool inside=hull.size()>2;
    for (size_t i=0;hull.size()>1 && i<hull.size();++i) {
        const auto& p=hull[i];
        const auto& q=hull[(i+1)%hull.size()];
        const auto e=q-p;
        const Dyad side=e.y*p.x-e.x*p.y, ee=exact_dot(e,e), t=-exact_dot(e,p);
        if (side<0) inside=false;
        const Dyad edge_distance=t<=0 ? exact_dot(p,p) :
                                 t>=ee ? exact_dot(q,q) : Dyad(side*side/ee);
        d2=std::min(d2,edge_distance);
    }
    const Dyad rad=Dyad(ra)+rb;
    const long double sum=rad.convert_to<long double>()+std::sqrt(d2.convert_to<long double>());
    if (inside || sum==0) return static_cast<double>(sum);
    const Dyad gap=rad*rad-d2;
    return static_cast<double>(gap.convert_to<long double>()/sum);
}

// Signed depth of the parallelogram formed by the Minkowski difference of
// two crossing segments. Its four facets have the two segment normals.
inline double cap_core_depth(Vec2 a, Vec2 ea, Vec2 b, Vec2 eb, double inv_a,double inv_b) {
    const Vec2 d=b-a;
    auto margin=[](Vec2 e, Vec2 v, Vec2 f, double inv_len) {
        const double h=cross(e,v), k=cross(e,f);
        return std::min(-std::min(h,h+k),std::max(h,h+k))*inv_len;
    };
    return std::min(margin(ea,d,eb,inv_a),margin(eb,{-d.x,-d.y},ea,inv_b));
}

inline bool cap_narrow_gt(const RotCapsule& a, const RotCapsule& b, bool a_disk, bool b_disk,
                          double ra, double rb, const PoseShift& shift, double delta, double guard) {
    const double thr=ra+rb-delta;
    if (thr < -guard && (a_disk || b_disk)) return false;
    const Vec2 b0=b.v0+shift, b1=b.v1+shift;
    double d2=std::numeric_limits<double>::infinity();
    auto fallback=[&] {
        const Vec2 av[]={a.v0,a.v1}, bv[]={b.v0,b.v1};
        return exact_core_gt(av,a_disk?1:2,bv,b_disk?1:2,shift,ra,rb,delta);
    };
    if ((!a_disk && !(a.inv_ee>0.0 && std::isfinite(a.inv_ee))) ||
        (!b_disk && !(b.inv_ee>0.0 && std::isfinite(b.inv_ee)))) return fallback();
    if (a_disk) d2=dist2_point_segment_pre(a.v0-shift,b.v0,b.e,b.inv_ee);
    else if (b_disk) d2=dist2_point_segment_pre(b0,a.v0,a.e,a.inv_ee);
    else {
        // First use the cheap separating box; then endpoint-distance witnesses.
        const double outer=std::max(0.0,thr)+guard;
        if (std::max(a.v0.x,a.v1.x)+outer<std::min(b0.x,b1.x) ||
            std::max(b0.x,b1.x)+outer<std::min(a.v0.x,a.v1.x) ||
            std::max(a.v0.y,a.v1.y)+outer<std::min(b0.y,b1.y) ||
            std::max(b0.y,b1.y)+outer<std::min(a.v0.y,a.v1.y)) return false;
        if (thr>guard) {
            const double inner=(thr-guard)*(thr-guard);
            d2=dist2_point_segment_pre(a.v0-shift,b.v0,b.e,b.inv_ee);
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(a.v1-shift,b.v0,b.e,b.inv_ee));
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(b0,a.v0,a.e,a.inv_ee));
            if (d2<inner) return true;
            d2=std::min(d2,dist2_point_segment_pre(b1,a.v0,a.e,a.inv_ee));
            if (d2<inner) return true;
        }
        double core=cap_core_depth(a.v0,a.e,b0,b.e,a.inv_len,b.inv_len);
        if (!std::isfinite(core)) return fallback();
        if (core>guard && core+thr>guard) return true;
        if (core>=-guard || thr<=guard) {
            if (core+thr < -guard) return false;
            return fallback();
        }
    }
    if (thr>guard && d2<(thr-guard)*(thr-guard)) return true;
    if (d2>(std::max(0.0,thr)+guard)*(std::max(0.0,thr)+guard)) return false;
    return fallback();
}

inline bool cap_gt(const RotCapsule& a, const RotCapsule& b, bool a_disk, bool b_disk,
                   double ra, double rb, double bra, double brb, const PoseShift& shift, double delta,
                   double guard, double squared_guard) {
    const double center_distance2 = norm2((b.bc + shift) - a.bc);
    const double outer = bra + brb - delta;
    if (outer <= 0 || center_distance2 >= outer * outer) return false;
    // Each segment midpoint contains a disk of the rounding radius. Reuse
    // the broad-phase distance for this sufficient strict-overlap witness.
    const double inner = (ra + rb - delta) - guard;
    if (inner > 0 && center_distance2 < inner * inner) return true;
    if (a_disk && b_disk) return disk_gt(a.v0,b.v0,shift,ra,rb,delta,squared_guard);
    return cap_narrow_gt(a,b,a_disk,b_disk,ra,rb,shift,delta,guard);
}

// Exact translational PD(A, B + shift_b) for general convex Polygon/Capsule cores + radii.
// Positive iff strict overlap, <= 0 iff disjoint. (Used for audit, test-pairs, and rare fallback.)
inline double poly_poly_exact_pd(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    Vec2 shift_b, double guard
) noexcept {
    const double rsum = a.r + b.r;
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    double d2_bc = norm2(dbc);
    double r_bc = a.br + b.br;
    if (d2_bc >= r_bc * r_bc) {
        return r_bc - std::sqrt(d2_bc); // <= 0
    }

    double min_core_pd = 1e300;
    const int na_n = (a.kind == PrimKind::Capsule) ? 2 : static_cast<int>(a.nv);
    for (int i = 0; i < na_n; ++i) {
        Vec2 u = na[i];
        double hA = (a.kind == PrimKind::Poly) ? dot(va[i], u) : support_val(va, a.nv, u);
        double hB_neg = support_val(vb, b.nv, {-u.x, -u.y}) - dot(shift_b, u);
        double pd_u = hA + hB_neg;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }
    const int nb_n = (b.kind == PrimKind::Capsule) ? 2 : static_cast<int>(b.nv);
    for (int i = 0; i < nb_n; ++i) {
        Vec2 m = nb[i];
        double hB = ((b.kind == PrimKind::Poly) ? dot(vb[i], m) : support_val(vb, b.nv, m)) + dot(shift_b, m);
        double hA_neg = support_val(va, a.nv, {-m.x, -m.y});
        double pd_u = hA_neg + hB;
        if (pd_u < min_core_pd) min_core_pd = pd_u;
    }

    if (std::abs(min_core_pd)<=guard) return std::numeric_limits<double>::quiet_NaN();
    if (min_core_pd >= 0.0) {
        return min_core_pd + rsum;
    }
    if (rsum <= 0.0) {
        return min_core_pd;
    }

    double best_d2 = 1e300;
    const int ea_cnt = (a.kind == PrimKind::Capsule) ? 1 : static_cast<int>(a.nv);
    const int eb_cnt = (b.kind == PrimKind::Capsule) ? 1 : static_cast<int>(b.nv);
    for (int i = 0; i < static_cast<int>(a.nv); ++i) {
        Vec2 pa = va[i] - shift_b;
        for (int j = 0; j < eb_cnt; ++j) {
            int j2 = (j + 1 == static_cast<int>(b.nv)) ? 0 : (j + 1);
            double d2 = dist2_point_segment(pa, vb[j], vb[j2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    for (int j = 0; j < static_cast<int>(b.nv); ++j) {
        Vec2 pb = vb[j] + shift_b;
        for (int i = 0; i < ea_cnt; ++i) {
            int i2 = (i + 1 == static_cast<int>(a.nv)) ? 0 : (i + 1);
            double d2 = dist2_point_segment(pb, va[i], va[i2]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    return rsum - std::sqrt(best_d2);
}

// Narrow-phase exact boolean predicate: PD(A, B + shift_b) > delta_safe
// Caller has already verified bounding/inscribed circles and computed (dbc, d2).
[[gnu::noinline]] inline bool poly_poly_pd_gt_narrow(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, Vec2 dbc, double d2,
    double delta_safe, double guard
) noexcept {
    const double rsum = a.r + b.r;
    const double need_core_pd = delta_safe - rsum;

    auto fallback = [&]() {
        return exact_core_gt(va,a.nv,vb,b.nv,shift_b,a.r,b.r,delta_safe);
    };

    // Step 1: Fast centroid-to-centroid separating axis reject for medium/large polygons
    // (skip for small triangles/quads where direct SAT is faster than sqrt+div!)
    if (static_cast<int>(a.nv) + static_cast<int>(b.nv) >= 12 && d2 > 1e-24) {
        if (need_core_pd == 0.0) {
            // Unnormalized u = dbc (exact sign invariance, ZERO sqrt/div!)
            const double hA = support_val(va, a.nv, dbc);
            const double hB_neg = support_val(vb, b.nv, {-dbc.x, -dbc.y}) - dot(shift_b, dbc);
            if (hA + hB_neg < -guard*(std::abs(dbc.x)+std::abs(dbc.y))) return false;
        } else {
            const double inv_d = 1.0 / std::sqrt(d2);
            const Vec2 u{dbc.x * inv_d, dbc.y * inv_d};
            const double hA = support_val(va, a.nv, u);
            const double hB_neg = support_val(vb, b.nv, {-u.x, -u.y}) - dot(shift_b, u);
            if (hA + hB_neg < need_core_pd-guard) return false;
        }
    }

    if (need_core_pd >= 0.0) {
        // Case A: Cores MUST intersect with min_core_pd > need_core_pd >= 0.
        // Every edge normal gives an exact upper bound pd_u >= min_core_pd -> immediate early exit!
        const int na_v = static_cast<int>(a.nv);
        const int nb_v = static_cast<int>(b.nv);
        if (a.kind == PrimKind::Poly && b.kind == PrimKind::Poly && na_v >= 8 && nb_v >= 8) {
            // O(Na + Nb) Rotating Calipers over A's edge normals
            int j = 0;
            {
                Vec2 u0 = na[0];
                Vec2 nu0{-u0.x, -u0.y};
                double best = dot(vb[0], nu0);
                for (int k = 1; k < nb_v; ++k) {
                    double val = dot(vb[k], nu0);
                    if (val > best) { best = val; j = k; }
                }
                const double margin = dot(va[0], u0) + best - dot(shift_b, u0) - need_core_pd;
                if (margin < -guard) return false;
                if (margin <= guard) return fallback();
            }
            for (int i = 1; i < na_v; ++i) {
                Vec2 u = na[i];
                Vec2 nu{-u.x, -u.y};
                double cur = dot(vb[j], nu);
                int steps = 0;
                while (steps < nb_v) {
                    int jn = (j + 1 == nb_v) ? 0 : (j + 1);
                    double nxt = dot(vb[jn], nu);
                    if (nxt >= cur) { cur = nxt; j = jn; ++steps; }
                    else break;
                }
                if (steps == 0) {
                    while (steps < nb_v) {
                        int jp = (j == 0) ? (nb_v - 1) : (j - 1);
                        double prv = dot(vb[jp], nu);
                        if (prv > cur) { cur = prv; j = jp; ++steps; }
                        else break;
                    }
                }
                double margin = dot(va[i], u) + cur - dot(shift_b, u) - need_core_pd;
                if (margin <= guard) {
                    // On a nearly flat chain a rounded neighbor comparison can
                    // stop early. Only an upper support bound can reject.
                    margin=dot(va[i],u)+support_val(vb,nb_v,nu)-dot(shift_b,u)-need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }

            // O(Na + Nb) Rotating Calipers over B's edge normals
            int ia = 0;
            {
                Vec2 m0 = nb[0];
                Vec2 nm0{-m0.x, -m0.y};
                double best = dot(va[0], nm0);
                for (int k = 1; k < na_v; ++k) {
                    double val = dot(va[k], nm0);
                    if (val > best) { best = val; ia = k; }
                }
                const double margin = best + dot(vb[0], m0) + dot(shift_b, m0) - need_core_pd;
                if (margin < -guard) return false;
                if (margin <= guard) return fallback();
            }
            for (int i = 1; i < nb_v; ++i) {
                Vec2 m = nb[i];
                Vec2 nm{-m.x, -m.y};
                double cur = dot(va[ia], nm);
                int steps = 0;
                while (steps < na_v) {
                    int ian = (ia + 1 == na_v) ? 0 : (ia + 1);
                    double nxt = dot(va[ian], nm);
                    if (nxt >= cur) { cur = nxt; ia = ian; ++steps; }
                    else break;
                }
                if (steps == 0) {
                    while (steps < na_v) {
                        int iap = (ia == 0) ? (na_v - 1) : (ia - 1);
                        double prv = dot(va[iap], nm);
                        if (prv > cur) { cur = prv; ia = iap; ++steps; }
                        else break;
                    }
                }
                double margin = cur + dot(vb[i], m) + dot(shift_b, m) - need_core_pd;
                if (margin <= guard) {
                    margin=support_val(va,na_v,nm)+dot(vb[i],m)+dot(shift_b,m)-need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            return true;
        } else {
            // Small polygons (nv < 8) or Capsule-Poly: direct SAT with immediate early exit
            const bool a_is_poly = (a.kind == PrimKind::Poly);
            const int na_n = (a.kind == PrimKind::Capsule) ? 2 : na_v;
            if (a_is_poly) {
                for (int i = 0; i < na_n; ++i) {
                    Vec2 u = na[i];
                    double hA = dot(va[i], u);
                    double hB_neg = support_val(vb, nb_v, {-u.x, -u.y}) - dot(shift_b, u);
                    const double margin = hA + hB_neg - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            } else {
                for (int i = 0; i < na_n; ++i) {
                    Vec2 u = na[i];
                    double hA = support_val(va, na_v, u);
                    double hB_neg = support_val(vb, nb_v, {-u.x, -u.y}) - dot(shift_b, u);
                    const double margin = hA + hB_neg - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            const bool b_is_poly = (b.kind == PrimKind::Poly);
            const int nb_n = (b.kind == PrimKind::Capsule) ? 2 : nb_v;
            if (b_is_poly) {
                for (int i = 0; i < nb_n; ++i) {
                    Vec2 m = nb[i];
                    double hB = dot(vb[i], m) + dot(shift_b, m);
                    double hA_neg = support_val(va, na_v, {-m.x, -m.y});
                    const double margin = hA_neg + hB - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            } else {
                for (int i = 0; i < nb_n; ++i) {
                    Vec2 m = nb[i];
                    double hB = support_val(vb, nb_v, m) + dot(shift_b, m);
                    double hA_neg = support_val(va, na_v, {-m.x, -m.y});
                    const double margin = hA_neg + hB - need_core_pd;
                    if (margin < -guard) return false;
                    if (margin <= guard) return fallback();
                }
            }
            return true;
        }
    } else {
        // Case B: thr = rsum - delta_safe > 0.
        // PD > delta_safe iff dist2(core_A, core_B + shift_b) < thr^2 (including intersection dist2 == 0).
        // Exact 2D GJK Distance on Minkowski difference M = core_A - (core_B + shift_b).
        const double thr = -need_core_pd;
        const double upper = thr + guard, lower = std::max(0.0, thr - guard);
        const int na_v = static_cast<int>(a.nv);
        const int nb_v = static_cast<int>(b.nv);

        auto gjk_supp = [&](Vec2 dir) noexcept -> Vec2 {
            Vec2 pa = support_pt(va, na_v, dir);
            Vec2 pb = support_pt(vb, nb_v, {-dir.x, -dir.y});
            return {pa.x - pb.x - shift_b.x, pa.y - pb.y - shift_b.y};
        };

        Vec2 init_dir = (d2 > 1e-24) ? dbc : Vec2{1.0, 0.0};
        Vec2 s0 = gjk_supp(init_dir);
        Vec2 s1{};
        Vec2 v = s0;
        int n_simp = 1;

        for (int iter = 0; iter < 24; ++iter) {
            const double v2 = norm2(v);
            if (v2 < lower*lower) return true; // Exact upper bound: dist2(0, M) <= v2 < thr2

            Vec2 w = gjk_supp({-v.x, -v.y});
            const double wv = dot(w, v);
            // Exact dual lower bound: dist(0, M) >= wv / ||v||
            if (wv > 0.0 && wv * wv > upper*upper*v2) return false;

            if (v2 - wv <= 1e-13 * v2) return fallback();

            if (n_simp == 1) {
                Vec2 e = w - s0;
                double ee = norm2(e);
                if (ee <= 1e-28) return fallback();
                double t = -dot(s0, e) / ee;
                if (t <= 0.0) {
                    v = s0;
                    n_simp = 1;
                } else if (t >= 1.0) {
                    s0 = w;
                    v = w;
                    n_simp = 1;
                } else {
                    s1 = w;
                    v = s0 + t * e;
                    n_simp = 2;
                }
            } else {
                // Simplex triangle (s0, s1, w): check if origin lies inside/on triangle
                double cr = cross(s1 - s0, w - s0);
                if (std::abs(cr) > 1e-26) {
                    Vec2 t0 = s0, t1 = s1, t2 = w;
                    if (cr < 0.0) std::swap(t0, t1);
                    auto inside_edge = [&](Vec2 p, Vec2 q) {
                        // A positive determinant by more than the coordinate error
                        // times the input magnitudes certifies the simplex witness.
                        Vec2 e=q-p;
                        return cross(e,{-p.x,-p.y}) >
                            guard*(std::abs(e.x)+std::abs(e.y)+std::abs(p.x)+std::abs(p.y));
                    };
                    if (inside_edge(t0,t1) && inside_edge(t1,t2) && inside_edge(t2,t0))
                        return true;
                }
                // Origin outside triangle -> closest point lies on edge [s0, w] or [s1, w]
                if (norm2(w-s0)<=1e-28 || norm2(w-s1)<=1e-28) return fallback();
                auto proj_edge = [](Vec2 p0, Vec2 p1, Vec2& out_v, double& out_t) noexcept -> double {
                    Vec2 e = p1 - p0;
                    double ee = norm2(e);
                    double t = -dot(p0, e) / ee;
                    if (t <= 0.0) { out_t = 0.0; out_v = p0; return norm2(p0); }
                    if (t >= 1.0) { out_t = 1.0; out_v = p1; return norm2(p1); }
                    out_t = t;
                    out_v = p0 + t * e;
                    return norm2(out_v);
                };
                Vec2 vA, vB;
                double tA, tB;
                double d2A = proj_edge(s0, w, vA, tA);
                double d2B = proj_edge(s1, w, vB, tB);
                if (d2A <= d2B) {
                    v = vA;
                    if (tA <= 0.0) { n_simp = 1; }
                    else if (tA >= 1.0) { s0 = w; n_simp = 1; }
                    else { s1 = w; n_simp = 2; }
                } else {
                    v = vB;
                    if (tB <= 0.0) { s0 = s1; n_simp = 1; }
                    else if (tB >= 1.0) { s0 = w; n_simp = 1; }
                    else { s0 = s1; s1 = w; n_simp = 2; }
                }
            }
        }
        return fallback();
    }
}

inline double disk_poly_exact_pd(
    Vec2 p_disk, double r_disk,
    const RotPrimMeta& poly, const Vec2* vp, const Vec2* np,
    Vec2 poly_shift, double guard
) noexcept {
    Vec2 q = p_disk - poly_shift;
    double rsum = r_disk + poly.r;
    double max_s = -1e300;
    const int nv = static_cast<int>(poly.nv);
    for (int i = 0; i < nv; ++i) {
        double s = dot(q - vp[i], np[i]);
        if (s > max_s) max_s = s;
    }
    if (std::abs(max_s)<=guard) return std::numeric_limits<double>::quiet_NaN();
    if (max_s <= 0.0) {
        return (-max_s) + rsum;
    }
    double best_d2 = 1e300;
    for (int i = 0; i < nv; ++i) {
        int j = (i + 1 == nv) ? 0 : (i + 1);
        double d2 = dist2_point_segment(q, vp[i], vp[j]);
        if (d2 < best_d2) best_d2 = d2;
    }
    return rsum - std::sqrt(best_d2);
}

// Public header helper preserving the standalone poly_poly_pd_gt entry point.
inline bool poly_poly_pd_gt(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b,
    double delta_safe, double guard
) noexcept {
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    const double d2 = norm2(dbc);
    const double rbc_eff = (a.br + b.br) - delta_safe;
    if (rbc_eff <= 0.0 || d2 >= rbc_eff * rbc_eff) return false;
    const double rin_eff = (a.r_in_bc + b.r_in_bc) - delta_safe;
    if (rin_eff > 0.0 && d2 < rin_eff * rin_eff) return true;
    return poly_poly_pd_gt_narrow(a, va, na, b, vb, nb, shift_b, dbc, d2, delta_safe, guard);
}

// Cold mixed-primitive narrow-phase kept out-of-line so prim_pd_gt broad-phase
// inlines cleanly with zero stack canary and zero unused RotCapsule stack frame.
[[gnu::noinline]] inline bool prim_pd_gt_mixed(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, Vec2 dbc, double d2,
    double delta_safe, double guard, double squared_guard
) noexcept {
    if (a.kind != PrimKind::Poly && b.kind != PrimKind::Poly) {
        const bool ad = a.kind==PrimKind::Disk, bd=b.kind==PrimKind::Disk;
        RotCapsule ca{va[0],va[ad?0:1],va[ad?0:1]-va[0],a.bc};
        RotCapsule cb{vb[0],vb[bd?0:1],vb[bd?0:1]-vb[0],b.bc};
        ca.cache_edge(); cb.cache_edge();
        return cap_gt(ca,cb,ad,bd,a.r,b.r,a.br,b.br,shift_b,delta_safe,guard,squared_guard);
    }
    if (a.kind==PrimKind::Capsule || b.kind==PrimKind::Capsule)
        return poly_poly_pd_gt_narrow(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard);
    const bool ad=a.kind==PrimKind::Disk;
    // Signed distance to a polygon is 1-Lipschitz under vertex perturbations.
    double pd = ad ? disk_poly_exact_pd(va[0],a.r,b,vb,nb,shift_b,guard)
                   : disk_poly_exact_pd(vb[0],b.r,a,va,na,{-shift_b.x,-shift_b.y},guard);
    if (std::abs(pd-delta_safe)>guard) return pd>delta_safe;
    return exact_core_gt(va,a.nv,vb,b.nv,shift_b,a.r,b.r,delta_safe);
}

// Each broad-circle radius includes the error of compiling and rotating its
// center. An uncertain narrow comparison goes to exact dyadic Minkowski geometry.
[[gnu::always_inline]] inline bool prim_pd_gt(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    const PoseShift& shift_b, double delta_safe, double guard, double squared_guard
) noexcept {
    Vec2 dbc = (b.bc + shift_b) - a.bc;
    const double d2 = norm2(dbc);
    const double outer = a.br + b.br - delta_safe;
    if (outer <= 0 || d2 >= outer*outer) return false;
    const double inner = a.r_in_bc + b.r_in_bc - delta_safe;
    if (inner > 0 && d2 < inner*inner) return true;
    if (a.kind == PrimKind::Poly && b.kind == PrimKind::Poly)
        return poly_poly_pd_gt_narrow(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard);
    return prim_pd_gt_mixed(a,va,na,b,vb,nb,shift_b,dbc,d2,delta_safe,guard,squared_guard);
}

// Exact penetration depth between two general rotated primitives (used for audit & test-pairs)
inline double prims_exact_pd(
    const RotPrimMeta& a, const Vec2* va, const Vec2* na,
    const RotPrimMeta& b, const Vec2* vb, const Vec2* nb,
    Vec2 shift_b, double guard
) noexcept {
    const double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk && b.kind == PrimKind::Disk) {
        return rsum - norm((vb[0] + shift_b) - va[0]);
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Capsule) {
        return rsum - std::sqrt(dist2_point_segment(va[0] - shift_b, vb[0], vb[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Disk) {
        return rsum - std::sqrt(dist2_point_segment(vb[0] + shift_b, va[0], va[1]));
    } else if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Capsule) {
        const double core=cap_core_depth(va[0],va[1]-va[0],vb[0]+shift_b,vb[1]-vb[0],
                                         1/norm(va[1]-va[0]),1/norm(vb[1]-vb[0]));
        if (std::abs(core)<=guard) return std::numeric_limits<double>::quiet_NaN();
        if (core>0.0) return rsum+core;
        return rsum - std::sqrt(dist2_segment_segment(va[0],va[1],vb[0]+shift_b,vb[1]+shift_b));
    } else if (a.kind == PrimKind::Disk && b.kind == PrimKind::Poly) {
        return disk_poly_exact_pd(va[0], a.r, b, vb, nb, shift_b,guard);
    } else if (a.kind == PrimKind::Poly && b.kind == PrimKind::Disk) {
        return disk_poly_exact_pd(vb[0] + shift_b, b.r, a, va, na, {0.0, 0.0},guard);
    } else {
        return poly_poly_exact_pd(a, va, na, b, vb, nb, shift_b,guard);
    }
}

} // namespace nonconvex_rsa
