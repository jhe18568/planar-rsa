#pragma once

// Use the probe and neighbor species to select the two sets of primitives.

#include "voxel_cover.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nonconvex_rsa {

[[gnu::noinline]] inline bool exact_shape_gt_hetero(
    const UnionShape& shA, const RotatedTemplate& a,
    const UnionShape& shB, const PlacedParticle& b,
    const PoseShift& shift, const double* deltaA
) {
    const size_t mA = shA.prims.size();
    const size_t mB = shB.prims.size();
    for (size_t i = 0; i < mA; ++i) {
        const double threshold = deltaA ? deltaA[i] : 0.0;
        Vec2 abuf[2];
        const CoverCore ca = cover_core(shA, a, i, abuf);
        for (size_t j = 0; j < mB; ++j) {
            Vec2 bbuf[2];
            const CoverCore cb = cover_core(shB, b.rot_tpl, j, bbuf);
            if (ca.nv == 1 && cb.nv == 1) {
                if (exact_disk_gt(ca.vertices[0], cb.vertices[0], shift, ca.r, cb.r, threshold)) return true;
            } else {
                if (exact_core_gt(ca.vertices, ca.nv, cb.vertices, cb.nv, shift, ca.r, cb.r, threshold)) return true;
            }
        }
    }
    return false;
}

inline bool shapes_overlap_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b
) noexcept {
    if (shA.extreme_scale || shB.extreme_scale)
        return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, nullptr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double rsum_max = shA.r_max + shB.r_max;
    if (d2 >= rsum_max * rsum_max) return false;
    const double rsum_in = shA.r_in + shB.r_in;
    if (shA.r_in > 0.0 && shB.r_in > 0.0 && d2 < rsum_in * rsum_in) return true;

    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const double sg = std::max(shA.squared_guard, shB.squared_guard);
    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    const bool use_cl = shA.use_clusters && shB.use_clusters;

    if (shA.all_disks && shB.all_disks) {
        const double* ax = tplA.rx.data(); const double* ay = tplA.ry.data(); const double* dra = shA.d_r.data();
        const double* bx = pB.rot_tpl.rx.data(); const double* by = pB.rot_tpl.ry.data(); const double* drb = shB.d_r.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], 0.0, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], 0.0, sg)) return true;
        return false;
    } else if (shA.all_capsules && shB.all_capsules) {
        const RotCapsule* ca_p = tplA.caps.data(); const RotCapsule* cb_p = pB.rot_tpl.caps.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                                       shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b], shift_b, 0.0, gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                           shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b], shift_b, 0.0, gg, sg)) return true;
        return false;
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const RotPrimMeta* ma = tplA.meta.data(); const RotPrimMeta* mb = pB.rot_tpl.meta.data();
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    const double cR = clA.R + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                                           mb[b], vb + mb[b].v_off, nb + mb[b].n_off, shift_b, 0.0, gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                               mb[b], vb + mb[b].v_off, nb + mb[b].n_off, shift_b, 0.0, gg, sg)) return true;
        return false;
    }
    return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, nullptr);
}

inline bool particle_eliminates_voxel_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double h_xy, double center_guard
) noexcept {
    if (shA.extreme_scale || shB.extreme_scale)
        return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, delta_safe_arr);
    const double dx = shift_b.x, dy = shift_b.y;
    const double d2 = dx * dx + dy * dy;
    const double rsum_max = shA.r_max + shB.r_max;
    if (d2 >= rsum_max * rsum_max) return false;
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const double sg = std::max(shA.squared_guard, shB.squared_guard);
    const double col_in = (shA.r_in + shB.r_in) - h_xy - center_guard - gg;
    if (shA.r_in > 0.0 && shB.r_in > 0.0 && col_in > 0.0 && d2 < col_in * col_in) return true;

    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    const bool use_cl = shA.use_clusters && shB.use_clusters && cluster_min_delta != nullptr;

    if (shA.all_disks && shB.all_disks) {
        const double* ax = tplA.rx.data(); const double* ay = tplA.ry.data(); const double* dra = shA.d_r.data();
        const double* bx = pB.rot_tpl.rx.data(); const double* by = pB.rot_tpl.ry.data(); const double* drb = shB.d_r.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], delta_safe_arr[a], sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (disk_gt({ax[a], ay[a]}, {bx[b], by[b]}, shift_b, dra[a], drb[b], delta_safe_arr[a], sg)) return true;
        return false;
    } else if (shA.all_capsules && shB.all_capsules) {
        const RotCapsule* ca_p = tplA.caps.data(); const RotCapsule* cb_p = pB.rot_tpl.caps.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                                       shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b],
                                       shift_b, delta_safe_arr[a], gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (cap_gt(ca_p[a], cb_p[b], shA.c_is_disk[a], shB.c_is_disk[b],
                           shA.c_r[a], shB.c_r[b], shA.c_br[a], shB.c_br[b],
                           shift_b, delta_safe_arr[a], gg, sg)) return true;
        return false;
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const RotPrimMeta* ma = tplA.meta.data(); const RotPrimMeta* mb = pB.rot_tpl.meta.data();
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        if (use_cl) {
            for (size_t gA = 0; gA < shA.clusters.size(); ++gA) {
                const auto& clA = shA.clusters[gA];
                const double rA_eff = clA.R - cluster_min_delta[gA];
                for (size_t gB = 0; gB < shB.clusters.size(); ++gB) {
                    const auto& clB = shB.clusters[gB];
                    const double cR = rA_eff + clB.R;
                    if (cR <= 0.0) continue;
                    const double cdx = (pB.rot_tpl.cl_c[gB].x + dx) - tplA.cl_c[gA].x;
                    const double cdy = (pB.rot_tpl.cl_c[gB].y + dy) - tplA.cl_c[gA].y;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    for (size_t a = clA.start; a < clA.start + clA.count; ++a)
                        for (size_t b = clB.start; b < clB.start + clB.count; ++b)
                            if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                                           mb[b], vb + mb[b].v_off, nb + mb[b].n_off,
                                           shift_b, delta_safe_arr[a], gg, sg)) return true;
                }
            }
            return false;
        }
        for (size_t a = 0; a < mA; ++a)
            for (size_t b = 0; b < mB; ++b)
                if (prim_pd_gt(ma[a], va + ma[a].v_off, na + ma[a].n_off,
                               mb[b], vb + mb[b].v_off, nb + mb[b].n_off,
                               shift_b, delta_safe_arr[a], gg, sg)) return true;
        return false;
    }
    return exact_shape_gt_hetero(shA, tplA, shB, pB, shift_b, delta_safe_arr);
}

inline double shapes_max_pd_hetero(
    const UnionShape& shA, const RotatedTemplate& tplA,
    const UnionShape& shB, const PlacedParticle& pB,
    const PoseShift& shift_b
) noexcept {
    if (&shA == &shB) return shapes_max_pd(shA, tplA, pB, shift_b);
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    const size_t mA = shA.prims.size(), mB = shB.prims.size();
    double best = -1e300;
    if (shA.all_disks && shB.all_disks) {
        for (size_t a = 0; a < mA; ++a) {
            for (size_t b = 0; b < mB; ++b) {
                const double r = shA.d_r[a] + shB.d_r[b];
                const Vec2 diff{(pB.rot_tpl.rx[b] + shift_b.x) - tplA.rx[a],
                                (pB.rot_tpl.ry[b] + shift_b.y) - tplA.ry[a]};
                const double reach = r - best + gg;
                const double dd = norm2(diff);
                if (reach <= 0.0 || dd > reach * reach) continue;
                double pd = r - ((shA.extreme_scale || shB.extreme_scale) ? norm(diff) : std::sqrt(dd));
                if (std::abs(pd) <= gg) {
                    const auto t = exact_shift(shift_b);
                    const Dyad x = t.x + pB.rot_tpl.rx[b] - tplA.rx[a];
                    const Dyad y = t.y + pB.rot_tpl.ry[b] - tplA.ry[a];
                    const Dyad rad = Dyad(shA.d_r[a]) + shB.d_r[b];
                    const Dyad gap = rad * rad - x * x - y * y;
                    const long double sum = rad.convert_to<long double>() +
                        std::hypot(x.convert_to<long double>(), y.convert_to<long double>());
                    pd = static_cast<double>(gap.convert_to<long double>() / sum);
                }
                if (pd > best) best = pd;
            }
        }
    } else if (shA.all_capsules && shB.all_capsules) {
        for (size_t a = 0; a < mA; ++a) {
            const auto& ca = tplA.caps[a];
            for (size_t b = 0; b < mB; ++b) {
                const auto& cb = pB.rot_tpl.caps[b];
                const double reach = shA.c_br[a] + shB.c_br[b] - best;
                if (reach <= 0.0 || norm2((cb.bc + shift_b) - ca.bc) > reach * reach) continue;
                const bool disks = shA.c_is_disk[a] || shB.c_is_disk[b];
                const double core = disks ? 0.0 : cap_core_depth(ca.v0, ca.e, cb.v0 + shift_b, cb.e, ca.inv_len, cb.inv_len);
                if ((!disks && std::abs(core) <= gg) || shA.extreme_scale || shB.extreme_scale) {
                    const Vec2 av[] = {ca.v0, ca.v1}, bv[] = {cb.v0, cb.v1};
                    best = std::max(best, exact_metric_pd(av, shA.c_is_disk[a] ? 1 : 2, bv, shB.c_is_disk[b] ? 1 : 2,
                                                          shift_b, shA.c_r[a], shB.c_r[b]));
                    continue;
                }
                double sd = core;
                if (!(core > 0.0)) {
                    const double d0 = dist2_point_segment_pre(cb.v0 + shift_b, ca.v0, ca.e, ca.inv_ee);
                    const double d1 = dist2_point_segment_pre(cb.v1 + shift_b, ca.v0, ca.e, ca.inv_ee);
                    const double d2 = dist2_point_segment_pre(ca.v0 - shift_b, cb.v0, cb.e, cb.inv_ee);
                    const double d3 = dist2_point_segment_pre(ca.v1 - shift_b, cb.v0, cb.e, cb.inv_ee);
                    sd = -std::sqrt(std::min({d0, d1, d2, d3}));
                }
                const double pd = shA.c_r[a] + shB.c_r[b] + sd;
                if (pd > best) best = pd;
            }
        }
    } else if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
        const Vec2* va = tplA.verts.data(); const Vec2* na = tplA.norms.data();
        const Vec2* vb = pB.rot_tpl.verts.data(); const Vec2* nb = pB.rot_tpl.norms.data();
        for (size_t a = 0; a < mA; ++a) {
            const auto& pa = tplA.meta[a];
            for (size_t b = 0; b < mB; ++b) {
                const auto& q = pB.rot_tpl.meta[b];
                const double reach = pa.br + q.br - best;
                if (reach <= 0.0 || norm2((q.bc + shift_b) - pa.bc) > reach * reach) continue;
                double pd = prims_exact_pd(pa, va + pa.v_off, na + pa.n_off, q, vb + q.v_off, nb + q.n_off, shift_b, gg);
                if (!std::isfinite(pd) || shA.extreme_scale || shB.extreme_scale)
                    pd = exact_metric_pd(va + pa.v_off, pa.nv, vb + q.v_off, q.nv, shift_b, pa.r, q.r);
                if (pd > best) best = pd;
            }
        }
    } else {
        for (size_t a = 0; a < mA; ++a) {
            Vec2 abuf[2]; const CoverCore ca = cover_core(shA, tplA, a, abuf);
            for (size_t b = 0; b < mB; ++b) {
                Vec2 bbuf[2]; const CoverCore cb = cover_core(shB, pB.rot_tpl, b, bbuf);
                double pd = exact_metric_pd(ca.vertices, ca.nv, cb.vertices, cb.nv, shift_b, ca.r, cb.r);
                if (pd > best) best = pd;
            }
        }
    }
    return best;
}

inline bool audit_overlap_hetero(
    const UnionShape& shA, const RotatedTemplate& a,
    const UnionShape& shB, const PlacedParticle& b,
    const PoseShift& shift, double pd
) {
    const double gg = std::max(shA.geom_guard, shB.geom_guard);
    if (!shA.extreme_scale && !shB.extreme_scale && std::abs(pd) > gg) return pd > 0.0;
    return exact_shape_gt_hetero(shA, a, shB, b, shift, nullptr);
}

inline int find_overlap_hetero(
    const UnionShape* shapes[2], int spA,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    RotatedTemplate& probe_tpl,
    double x, double y, double theta, double& ct, double& st, bool& tpl_built
) noexcept {
    const UnionShape& shA = *shapes[spA];
    const double rmax_eff = std::max(shapes[0]->r_max, shapes[1]->r_max);
    const double r2max = 4.0 * rmax_eff * rmax_eff;
    const bool extreme = shapes[0]->extreme_scale || shapes[1]->extreme_scale;
    auto ensure_tpl = [&]() noexcept {
        if (!tpl_built) {
            ct = std::cos(theta);
            st = std::sin(theta);
            build_rotated_template(shA, ct, st, probe_tpl);
            tpl_built = true;
        }
    };
    if (grid.use_grid) {
        int ix = static_cast<int>(x * grid.inv_cell);
        int iy = static_cast<int>(y * grid.inv_cell);
        if (ix >= grid.nc) ix = grid.nc - 1;
        if (iy >= grid.nc) iy = grid.nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        for (int slot = 0; slot < 9; ++slot) {
            int nx = ix + TorusCellList::kCellDX[slot];
            int ny = iy + TorusCellList::kCellDY[slot];
            if (nx < 0) nx += grid.nc; else if (nx >= grid.nc) nx -= grid.nc;
            if (ny < 0) ny += grid.nc; else if (ny >= grid.nc) ny -= grid.nc;
            for (int pid = grid.head[ny * grid.nc + nx]; pid != -1; pid = grid.next[pid]) {
                const auto& pb = placed[pid];
                const double dx = grid.min_img(pb.x, x);
                const double dy = grid.min_img(pb.y, y);
                if (!extreme && dx * dx + dy * dy >= r2max) continue;
                const UnionShape& shB = *shapes[pb.species];
                const double rsum_in = shA.r_in + shB.r_in;
                if (!extreme && shA.r_in > 0.0 && shB.r_in > 0.0 && dx * dx + dy * dy < rsum_in * rsum_in) return pid;
                ensure_tpl();
                if (shapes_overlap_hetero(shA, probe_tpl, shB, pb, {{dx, dy}, {x, y}, &pb, grid.L})) return pid;
            }
        }
        return -1;
    }
    const int n = static_cast<int>(placed.size());
    for (int pid = 0; pid < n; ++pid) {
        const auto& pb = placed[pid];
        const UnionShape& shB = *shapes[pb.species];
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const double dx = grid.image_delta(pb.x, x, sx);
                const double dy = grid.image_delta(pb.y, y, sy);
                if (!extreme && dx * dx + dy * dy >= r2max) continue;
                ensure_tpl();
                if (shapes_overlap_hetero(shA, probe_tpl, shB, pb, {{dx, dy}, {x, y}, &pb, grid.L})) return pid;
            }
        }
    }
    ensure_tpl();
    PlacedParticle self_p;
    self_p.x = x; self_p.y = y; self_p.theta = theta; self_p.ct = ct; self_p.st = st;
    self_p.species = static_cast<uint8_t>(spA);
    self_p.rot_tpl = probe_tpl;
    for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
        for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
            if (sx == 0 && sy == 0) continue;
            if (shapes_overlap_hetero(shA, probe_tpl, shA, self_p, {{sx * grid.L, sy * grid.L}, {x, y}, &self_p, grid.L})) return -2;
        }
    }
    return -1;
}

} // namespace nonconvex_rsa
