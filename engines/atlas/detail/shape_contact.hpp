#pragma once

// Contact tests and penetration depths for two copies of the same union.

#include "primitive_contact.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace nonconvex_rsa {

[[gnu::noinline]] inline bool exact_shape_gt(const UnionShape& sh, const RotatedTemplate& a,
                         const PlacedParticle& b, const PoseShift& shift, const double* delta) {
    const size_t m=sh.prims.size();
    for (size_t i=0;i<m;++i) for (size_t j=0;j<m;++j) {
        const double threshold=delta ? delta[i] : 0.0;
        if (sh.all_disks) {
            if (exact_disk_gt({a.rx[i],a.ry[i]}, {b.rot_tpl.rx[j],b.rot_tpl.ry[j]},
                              shift, sh.d_r[i],sh.d_r[j],threshold)) return true;
        } else if (sh.all_capsules) {
            const auto& ca=a.caps[i];
            const auto& cb=b.rot_tpl.caps[j];
            const Vec2 va[]={ca.v0,ca.v1}, vb[]={cb.v0,cb.v1};
            if (exact_core_gt(va,sh.c_is_disk[i]?1:2,vb,sh.c_is_disk[j]?1:2,
                              shift,sh.c_r[i],sh.c_r[j],threshold)) return true;
        } else {
            const auto& ma=a.meta[i];
            const auto& mb=b.rot_tpl.meta[j];
            if (exact_core_gt(a.verts.data()+ma.v_off,ma.nv,b.rot_tpl.verts.data()+mb.v_off,
                              mb.nv,shift,ma.r,mb.r,threshold)) return true;
        }
    }
    return false;
}

// Whole-shape overlap check: probe template A at origin vs placed B shifted by (dx, dy)
inline bool shapes_overlap(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    const PoseShift& shift_b
) noexcept {
    if (sh.extreme_scale) return exact_shape_gt(sh,probe_tpl,pb,shift_b,nullptr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (d2 >= r2max) return false;
    if (sh.r_in > 0.0) {
        const double r2in = 4.0 * sh.r_in * sh.r_in;
        if (d2 < r2in) return true;
    }

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            for (size_t b = 0; b < m; ++b) {
                if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
            }
        }
        return false;
    } else if (sh.all_capsules) {
        const RotCapsule* ca_p = probe_tpl.caps.data();
        const RotCapsule* cb_p = pb.rot_tpl.caps.data();
        const uint8_t* cisd = sh.c_is_disk.data();
        const double* cr = sh.c_r.data();
        const double* cbr = sh.c_br.data();
        auto test_cap_pair = [&](size_t a, size_t b) noexcept -> bool {
            return cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],cbr[a],cbr[b],
                          shift_b,0.0,sh.geom_guard,sh.squared_guard);
        };
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (test_cap_pair(a, b)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                if (test_cap_pair(a, b)) return true;
            }
        }
        return false;
    } else {
        const RotPrimMeta* ma = probe_tpl.meta.data();
        const RotPrimMeta* mb = pb.rot_tpl.meta.data();
        const Vec2* va = probe_tpl.verts.data();
        const Vec2* na = probe_tpl.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const auto& pa = ma[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            const auto& q = mb[b];
                            if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b, 0.0,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = ma[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = mb[b];
                if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                               q, vb + q.v_off, nb + q.n_off, shift_b, 0.0,sh.geom_guard,sh.squared_guard)) return true;
            }
        }
        return false;
    }
}

// Whole-shape conservative voxel elimination check:
// returns true iff there exists component pair (a, b) with PD(K_a, K_b) > delta_safe[a]
// (delta_safe_arr is indexed in sh.cluster_order; cluster_min_delta has per-cluster min).
inline bool particle_eliminates_voxel(
    const UnionShape& sh,
    const RotatedTemplate& probe_tpl,
    const PlacedParticle& pb,
    const PoseShift& shift_b,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double col_in_elim2
) noexcept {
    if (sh.extreme_scale) return exact_shape_gt(sh,probe_tpl,pb,shift_b,delta_safe_arr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double r2max = 4.0 * sh.r_max * sh.r_max;
    if (d2 >= r2max) return false;
    if (col_in_elim2 > 0.0 && d2 < col_in_elim2) return true;

    const size_t m = sh.prims.size();
    if (sh.all_disks) {
        const double* ax = probe_tpl.rx.data();
        const double* ay = probe_tpl.ry.data();
        const double* bx = pb.rot_tpl.rx.data();
        const double* by = pb.rot_tpl.ry.data();
        const double* dr = sh.d_r.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a], da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],da_safe,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double pax = ax[a];
            const double pay = ay[a];
            const double ra = dr[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],da_safe,sh.squared_guard)) return true;
            }
        }
        return false;
    } else if (sh.all_capsules) {
        const RotCapsule* ca_p = probe_tpl.caps.data();
        const RotCapsule* cb_p = pb.rot_tpl.caps.data();
        const uint8_t* cisd = sh.c_is_disk.data();
        const double* cr = sh.c_r.data();
        const double* cbr = sh.c_br.data();
        auto test_cap_elim = [&](size_t a, size_t b, double da_safe) noexcept -> bool {
            return cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],cbr[a],cbr[b],
                          shift_b,da_safe,sh.geom_guard,sh.squared_guard);
        };
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (test_cap_elim(a, b, da_safe)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                if (test_cap_elim(a, b, da_safe)) return true;
            }
        }
        return false;
    } else {
        const RotPrimMeta* ma = probe_tpl.meta.data();
        const RotPrimMeta* mb = pb.rot_tpl.meta.data();
        const Vec2* va = probe_tpl.verts.data();
        const Vec2* na = probe_tpl.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        if (sh.use_clusters) {
            const size_t G = sh.clusters.size();
            const Vec2* ca = probe_tpl.cl_c.data();
            const Vec2* cb = pb.rot_tpl.cl_c.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y;
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const auto& pa = ma[a];
                        const double da_safe = delta_safe_arr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            const auto& q = mb[b];
                            if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b, da_safe,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = ma[a];
            const double da_safe = delta_safe_arr[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = mb[b];
                if (prim_pd_gt(pa, va + pa.v_off, na + pa.n_off,
                               q, vb + q.v_off, nb + q.n_off, shift_b, da_safe,sh.geom_guard,sh.squared_guard)) return true;
            }
        }
        return false;
    }
}

// Exact max pair PD over all component pairs (a, b) (independent audit / test-pairs path)
inline double shapes_max_pd(
    const UnionShape& sh,
    const RotatedTemplate& tpl_a,
    const PlacedParticle& pb,
    const PoseShift& shift_b
) noexcept {
    const double dx=shift_b.x, dy=shift_b.y;
    const size_t m = sh.prims.size();
    double best = -1e300;
    if (sh.all_disks) {
        for (size_t a = 0; a < m; ++a) {
            for (size_t b = 0; b < m; ++b) {
                const double r=sh.d_r[a]+sh.d_r[b];
                const Vec2 diff={(pb.rot_tpl.rx[b]+dx)-tpl_a.rx[a],(pb.rot_tpl.ry[b]+dy)-tpl_a.ry[a]};
                const double reach=r-best+sh.geom_guard;
                const double dd=norm2(diff);
                if (reach<=0.0 || dd>reach*reach) continue;
                double pd = r-(sh.extreme_scale ? norm(diff) : std::sqrt(dd));
                if (std::abs(pd)<=sh.geom_guard) {
                    // Rationalize r-d to avoid rounding a positive grazing depth
                    // down to zero. The sign and numerator are exact dyadics.
                    const auto t=exact_shift(shift_b);
                    const Dyad x=t.x+pb.rot_tpl.rx[b]-tpl_a.rx[a];
                    const Dyad y=t.y+pb.rot_tpl.ry[b]-tpl_a.ry[a];
                    const Dyad rad=Dyad(sh.d_r[a])+sh.d_r[b];
                    const Dyad gap=rad*rad-x*x-y*y;
                    const long double sum=rad.convert_to<long double>()+
                        std::hypot(x.convert_to<long double>(),y.convert_to<long double>());
                    pd=static_cast<double>(gap.convert_to<long double>()/sum);
                }
                if (pd > best) best = pd;
            }
        }
    } else if (sh.all_capsules) {
        for (size_t a = 0; a < m; ++a) {
            const auto& ca = tpl_a.caps[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& cb = pb.rot_tpl.caps[b];
                // A pair of circumscribed circles bounds this component PD.
                // The bound can prune only when it cannot improve the maximum.
                const double reach=sh.c_br[a]+sh.c_br[b]-best;
                if (reach<=0.0 || norm2((cb.bc+shift_b)-ca.bc)>reach*reach) continue;
                const bool disks=sh.c_is_disk[a] || sh.c_is_disk[b];
                const double core=disks ? 0.0 : cap_core_depth(ca.v0,ca.e,cb.v0+shift_b,cb.e,
                                                               ca.inv_len,cb.inv_len);
                if ((!disks && std::abs(core)<=sh.geom_guard) || sh.extreme_scale) {
                    const Vec2 av[]={ca.v0,ca.v1}, bv[]={cb.v0,cb.v1};
                    best=std::max(best,exact_metric_pd(av,sh.c_is_disk[a]?1:2,bv,sh.c_is_disk[b]?1:2,
                                                       shift_b,sh.c_r[a],sh.c_r[b]));
                    continue;
                }
                double sd=core;
                if (!(core>0.0)) {
                    const double d0=dist2_point_segment_pre(cb.v0+shift_b,ca.v0,ca.e,ca.inv_ee);
                    const double d1=dist2_point_segment_pre(cb.v1+shift_b,ca.v0,ca.e,ca.inv_ee);
                    const double d2=dist2_point_segment_pre(ca.v0-shift_b,cb.v0,cb.e,cb.inv_ee);
                    const double d3=dist2_point_segment_pre(ca.v1-shift_b,cb.v0,cb.e,cb.inv_ee);
                    sd=-std::sqrt(std::min({d0,d1,d2,d3}));
                }
                const double pd=sh.c_r[a]+sh.c_r[b]+sd;
                if (pd > best) best = pd;
            }
        }
    } else {
        const Vec2* va = tpl_a.verts.data();
        const Vec2* na = tpl_a.norms.data();
        const Vec2* vb = pb.rot_tpl.verts.data();
        const Vec2* nb = pb.rot_tpl.norms.data();
        for (size_t a = 0; a < m; ++a) {
            const auto& pa = tpl_a.meta[a];
            for (size_t b = 0; b < m; ++b) {
                const auto& q = pb.rot_tpl.meta[b];
                const double reach=pa.br+q.br-best;
                if (reach<=0.0 || norm2((q.bc+shift_b)-pa.bc)>reach*reach) continue;
                double pd = prims_exact_pd(pa, va + pa.v_off, na + pa.n_off,
                                           q, vb + q.v_off, nb + q.n_off, shift_b,sh.geom_guard);
                if (!std::isfinite(pd) || sh.extreme_scale)
                    pd=exact_metric_pd(va+pa.v_off,pa.nv,vb+q.v_off,q.nv,shift_b,pa.r,q.r);
                if (pd > best) best = pd;
            }
        }
    }
    return best;
}

// Audit the strict sign separately from the rounded diagnostic depth.
inline bool audit_overlap(const UnionShape& sh, const RotatedTemplate& a,
                         const PlacedParticle& b, const PoseShift& shift, double pd) {
    if (!sh.extreme_scale && std::abs(pd)>sh.geom_guard) return pd>0;
    return exact_shape_gt(sh,a,b,shift,nullptr);
}

} // namespace nonconvex_rsa
