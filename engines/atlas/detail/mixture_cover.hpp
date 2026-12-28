#pragma once

// Voxel coverage and local proofs for two species.

#include "mixture_contact.hpp"
#include "voxel_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace nonconvex_rsa {

inline bool check_voxel_killed_hetero(
    const UnionShape* shapes[2], int spA,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedTemplate& probe_tpl,
    double xc, double yc,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double h_xy, double center_guard,
    int& hint_killer,
    int min_pid = 0
) noexcept {
    const UnionShape& shA = *shapes[spA];
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            const double dx = grid.min_img(p.x, xc), dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                    {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard))
                return true;
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            const double dx = grid.min_img(p.x, xc), dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                    {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    }
    for (int pid : nbs) {
        if (pid < min_pid) continue;
        const auto& p = placed[pid];
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                const double dx = grid.image_delta(p.x, xc, sx);
                const double dy = grid.image_delta(p.y, yc, sy);
                if (particle_eliminates_voxel_hetero(shA, probe_tpl, *shapes[p.species], p,
                        {{dx, dy}, {xc, yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, h_xy, center_guard)) {
                    hint_killer = pid;
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool multi_owner_covers_voxel_hetero(
    const UnionShape* shapes[2], int spA, const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
    const RotatedTemplate& probe, const Voxel& v,
    double hx, double hy, double ht, double center_guard
) {
    const UnionShape& shA = *shapes[spA];
    if (shapes[0]->extreme_scale || shapes[1]->extreme_scale || !grid.use_grid) return false;
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0 && std::isfinite(hx + hy + ht + center_guard))) return false;
    if (!shA.is_centered_disk && !cover_rotation_bound(v.tc)) return false;
    std::array<CoverOwner, 7> owners;
    int n = 0, attempts = 0;
    const size_t mA = shA.prims.size();
    const double rmax_eff = std::max(shapes[0]->r_max, shapes[1]->r_max);
    UnionShape sh_scale = shA;
    sh_scale.r_max = rmax_eff;
    const double sweep = hx + hy + ht * shA.r_core_max + center_guard;
    for (int pid : nbs) {
        const auto& b = placed[pid];
        const UnionShape& shB = *shapes[b.species];
        if (!shB.is_centered_disk && !cover_rotation_bound(b.theta, &b)) continue;
        const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
        const size_t mB = shB.prims.size();
        const bool use_cl = shA.use_clusters && shB.use_clusters;
        const size_t gA_cnt = use_cl ? shA.clusters.size() : 1;
        const size_t gB_cnt = use_cl ? shB.clusters.size() : 1;
        for (size_t g = 0; g < gA_cnt; ++g) for (size_t h = 0; h < gB_cnt; ++h) {
            size_t a0 = 0, a1 = mA, b0 = 0, b1 = mB;
            if (use_cl) {
                const auto& ca = shA.clusters[g]; const auto& cb = shB.clusters[h];
                const double reach = ca.R + cb.R + sweep;
                if (norm2(shift + b.rot_tpl.cl_c[h] - probe.cl_c[g]) > reach * reach) continue;
                a0 = ca.start; a1 = a0 + ca.count; b0 = cb.start; b1 = b0 + cb.count;
            }
            for (size_t i = a0; i < a1; ++i) {
                Vec2 abuf[2]; const auto ca = cover_core(shA, probe, i, abuf);
                for (size_t j = b0; j < b1; ++j) {
                    Vec2 bbuf[2]; const auto cb = cover_core(shB, b.rot_tpl, j, bbuf);
                    const double reach = ca.bound + cb.bound + sweep;
                    if (norm2(shift + cb.center - ca.center) > reach * reach) continue;
                    if (++attempts > 128) goto finish;
                    CoverOwner owner{};
                    bool possible = false;
                    if (ca.nv > 2 && cb.nv > 2) {
                        const auto& ma = probe.meta[i]; const auto& mb = b.rot_tpl.meta[j];
                        possible = polygon_cover_owner(sh_scale, ma, ca.vertices, probe.norms.data() + ma.n_off,
                            mb, cb.vertices, b.rot_tpl.norms.data() + mb.n_off, shift, hx, hy, ht, center_guard, owner);
                    } else {
                        possible = material_ball_owner(sh_scale, ca, cb, shift, hx, hy, ht, center_guard, owner);
                    }
                    if (!possible) continue;
                    if (owner.count == 0) return true;
                    owners[n++] = owner;
                    if (n == static_cast<int>(owners.size())) goto finish;
                }
            }
        }
    }
finish:
    if (n < 2) return false;
    const CoverPlane* chosen[7];
    int budget = 128;
    return all_failures_excluded(owners.data(), n, 0, chosen, budget);
}

inline bool corner_owner_covers_hetero(
    const UnionShape* shapes[2], int spA, const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
    const RotatedTemplate& probe, const Voxel& v,
    double hx, double hy, double ht, double center_guard
) {
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0)) return false;
    const double inf = std::numeric_limits<double>::infinity();
    const double x[] = {std::nextafter(v.xc - hx, -inf), std::nextafter(v.xc + hx, inf)};
    const double y[] = {std::nextafter(v.yc - hy, -inf), std::nextafter(v.yc + hy, inf)};
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(y[0]) || !std::isfinite(y[1])) return false;
    const UnionShape& shA = *shapes[spA];
    const size_t mA = shA.prims.size();
    for (int pid : nbs) {
        const auto& p = placed[pid];
        const UnionShape& shB = *shapes[p.species];
        const auto& b = p.rot_tpl;
        const size_t mB = shB.prims.size();
        const double gg = std::max(shA.geom_guard, shB.geom_guard);
        const double sg = std::max(shA.squared_guard, shB.squared_guard);
        const bool extreme = shA.extreme_scale || shB.extreme_scale;
        auto nearest = [&](double a) { return a > grid.half_L ? -1 : a < -grid.half_L ? 1 : 0; };
        const int ix = nearest(p.x - v.xc), iy = nearest(p.y - v.yc);
        const int lim = grid.periodic_lim;
        for (int sx = grid.use_grid ? ix : -lim; sx <= (grid.use_grid ? ix : lim); ++sx) {
            for (int sy = grid.use_grid ? iy : -lim; sy <= (grid.use_grid ? iy : lim); ++sy) {
                std::array<PoseShift, 4> corners;
                int k = 0;
                for (double xc : x) for (double yc : y)
                    corners[k++] = {{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)}, {xc, yc}, &p, grid.L};
                for (size_t i = 0; i < mA; ++i) {
                    const double sweep = shA.prims[shA.cluster_order[i]].r_core * std::min(ht, 2.0);
                    const double d = sweep + center_guard + gg;
                    const double delta = d + roundoff(d);
                    if (!std::isfinite(delta)) continue;
                    for (size_t j = 0; j < mB; ++j) {
                        auto covered = [&](const PoseShift& shift) {
                            if (shA.all_disks && shB.all_disks) {
                                const Vec2 a0{probe.rx[i], probe.ry[i]}, b0{b.rx[j], b.ry[j]};
                                if (extreme) return exact_disk_gt(a0, b0, shift, shA.d_r[i], shB.d_r[j], delta);
                                return disk_gt(a0, b0, shift, shA.d_r[i], shB.d_r[j], delta, sg);
                            }
                            if (shA.all_capsules && shB.all_capsules) {
                                const auto& a0 = probe.caps[i]; const auto& b0 = b.caps[j];
                                if (extreme) {
                                    const Vec2 va[]{a0.v0, a0.v1}, vb[]{b0.v0, b0.v1};
                                    return exact_core_gt(va, shA.c_is_disk[i] ? 1 : 2, vb, shB.c_is_disk[j] ? 1 : 2,
                                                         shift, shA.c_r[i], shB.c_r[j], delta);
                                }
                                return cap_gt(a0, b0, shA.c_is_disk[i], shB.c_is_disk[j], shA.c_r[i], shB.c_r[j],
                                              shA.c_br[i], shB.c_br[j], shift, delta, gg, sg);
                            }
                            if (!shA.all_disks && !shA.all_capsules && !shB.all_disks && !shB.all_capsules) {
                                const auto& ma = probe.meta[i]; const auto& mb = b.meta[j];
                                const auto *va = probe.verts.data() + ma.v_off, *vb = b.verts.data() + mb.v_off;
                                if (extreme) return exact_core_gt(va, ma.nv, vb, mb.nv, shift, ma.r, mb.r, delta);
                                return prim_pd_gt(ma, va, probe.norms.data() + ma.n_off, mb, vb, b.norms.data() + mb.n_off,
                                                  shift, delta, gg, sg);
                            }
                            Vec2 abuf[2], bbuf[2];
                            const auto ca = cover_core(shA, probe, i, abuf);
                            const auto cb = cover_core(shB, b, j, bbuf);
                            return exact_core_gt(ca.vertices, ca.nv, cb.vertices, cb.nv, shift, ca.r, cb.r, delta);
                        };
                        if (std::all_of(corners.begin(), corners.end(), covered)) return true;
                    }
                }
            }
        }
    }
    return false;
}

struct LocalCoverHetero {
    const UnionShape* shapes[2];
    int spA;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    const double rmax_eff;
    std::vector<int> neighbors;
    std::vector<double> deltas, cluster_deltas;
    RotatedTemplate probe;

    LocalCoverHetero(const UnionShape* s[2], int species_a, const TorusCellList& cells,
                     const std::vector<PlacedParticle>& particles, double guard)
        : shapes{s[0], s[1]}, spA(species_a), grid(cells), placed(particles), base_guard(guard),
          rmax_eff(std::max(s[0]->r_max, s[1]->r_max)) {}

    bool prove(const ProofBox& box, int& budget, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const UnionShape& shA = *shapes[spA];
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI * shA.r_core_max);
        const double reach = 2.0 * rmax_eff + std::hypot(hx, hy);
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (!shA.is_centered_disk) {
            if (!cover_rotation_bound(v.tc)) return false;
            std::erase_if(neighbors, [&](int pid) {
                return !shapes[placed[pid].species]->is_centered_disk &&
                       !cover_rotation_bound(placed[pid].theta, &placed[pid]);
            });
        }
        if (neighbors.empty()) return false;
        build_rotated_template(shA, std::cos(v.tc), std::sin(v.tc), probe);
        fill_delta_safe_array(shA, hx, hy, ht, deltas, cluster_deltas, guard);
        const double* cl_min = shA.use_clusters ? cluster_deltas.data() : nullptr;
        const double h_xy = std::hypot(hx, hy);
        int hint = -1;
        if (check_voxel_killed_hetero(shapes, spA, grid, placed, neighbors, probe, v.xc, v.yc,
                deltas.data(), cl_min, h_xy, guard, hint)) return true;
        if (multi_owner_covers_voxel_hetero(shapes, spA, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (corner_owner_covers_hetero(shapes, spA, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;
        const int axis = longest_axis(box.half, shA.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0 && center - step < center && center + step > center)) return false;
        double& coordinate = axis == 0 ? child.center.xc : axis == 1 ? child.center.yc : child.center.tc;
        coordinate = center - step;
        if (!prove(child, budget, depth + 1)) return false;
        coordinate = center + step;
        return prove(child, budget, depth + 1);
    }
};

} // namespace nonconvex_rsa
