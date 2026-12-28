#pragma once

#include "keyhole_pruning.hpp"
#include "cell_list.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace keyhole_rsa {

// ============================================================================
// Multi-Owner Conservative Affine Cover & Private Local DFS Prover
// ============================================================================

struct Voxel {
    double xc = 0.0;
    double yc = 0.0;
    double tc = 0.0;
};

struct ProofBox {
    Voxel center;
    std::array<double, 3> half;
};

struct CoverPlane {
    std::array<double, 3> n{};
    double m = 0.0;
};

struct CoverOwner {
    std::array<CoverPlane, 4> cuts{};
    int count = 0;
};

inline bool positive_combination(const CoverPlane* const* p, const double* weights, int k) noexcept {
    const double sign = weights[0] >= 0.0 ? 1.0 : -1.0;
    double m = 0.0, x = 0.0, y = 0.0, t = 0.0, scale = 0.0;
    for (int i = 0; i < k; ++i) {
        const double w = sign * weights[i];
        if (!(w >= 0.0)) return false;
        m += w * p[i]->m;
        x += w * p[i]->n[0];
        y += w * p[i]->n[1];
        t += w * p[i]->n[2];
        scale += w;
    }
    return m > std::abs(x) + std::abs(y) + std::abs(t) + roundoff(8.0 * scale);
}

inline double det3(const CoverPlane& a, const CoverPlane& b, const CoverPlane& c) noexcept {
    return a.n[0] * (b.n[1] * c.n[2] - b.n[2] * c.n[1]) +
           a.n[1] * (b.n[2] * c.n[0] - b.n[0] * c.n[2]) +
           a.n[2] * (b.n[0] * c.n[1] - b.n[1] * c.n[0]);
}

static bool cover_contradiction(const CoverPlane* const* selected, int depth) noexcept {
    const auto* d = selected[depth - 1];
    for (int i = 0; i + 1 < depth; ++i) {
        const auto* a = selected[i];
        const CoverPlane* p2[] = {a, d};
        for (int h = 0; h < 3; ++h) {
            const double w[] = {d->n[h], -a->n[h]};
            if (positive_combination(p2, w, 2)) return true;
        }
        for (int j = i + 1; j + 1 < depth; ++j) {
            const auto* b = selected[j];
            const CoverPlane* p3[] = {a, b, d};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[] = {
                    b->n[u] * d->n[v] - b->n[v] * d->n[u],
                    d->n[u] * a->n[v] - d->n[v] * a->n[u],
                    a->n[u] * b->n[v] - a->n[v] * b->n[u]
                };
                if (positive_combination(p3, w, 3)) return true;
            }
            for (int l = j + 1; l + 1 < depth; ++l) {
                const auto* c = selected[l];
                const CoverPlane* p4[] = {a, b, c, d};
                const double w[] = {
                    det3(*b, *c, *d), -det3(*a, *c, *d),
                    det3(*a, *b, *d), -det3(*a, *b, *c)
                };
                if (positive_combination(p4, w, 4)) return true;
            }
        }
    }
    return false;
}

static bool all_failures_excluded(
    const CoverOwner* owners, int n, int i, const CoverPlane** chosen, int& budget
) noexcept {
    if (i == n || --budget < 0) return false;
    for (int k = 0; k < owners[i].count; ++k) {
        chosen[i] = &owners[i].cuts[k];
        if (!cover_contradiction(chosen, i + 1) &&
            !all_failures_excluded(owners, n, i + 1, chosen, budget))
            return false;
    }
    return true;
}

// Fast contradiction search for a flat array of 1-facet owners (continuous_c_arc material balls)
static bool flat_planes_contradiction(const CoverPlane* planes, int n) noexcept {
    if (n < 2) return false;
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            const CoverPlane* p2[] = {a, b};
            for (int h = 0; h < 3; ++h) {
                const double w[] = {b->n[h], -a->n[h]};
                if (positive_combination(p2, w, 2)) return true;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            for (int k = j + 1; k < n; ++k) {
                const auto* c = &planes[k];
                const CoverPlane* p3[] = {a, b, c};
                for (int u = 0; u < 3; ++u) {
                    const int v = (u + 1) % 3;
                    const double w[] = {
                        b->n[u] * c->n[v] - b->n[v] * c->n[u],
                        c->n[u] * a->n[v] - c->n[v] * a->n[u],
                        a->n[u] * b->n[v] - a->n[v] * b->n[u]
                    };
                    if (positive_combination(p3, w, 3)) return true;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const auto* a = &planes[i];
        for (int j = i + 1; j < n; ++j) {
            const auto* b = &planes[j];
            for (int k = j + 1; k < n; ++k) {
                const auto* c = &planes[k];
                for (int l = k + 1; l < n; ++l) {
                    const auto* d = &planes[l];
                    const CoverPlane* p4[] = {a, b, c, d};
                    const double w[] = {
                        det3(*b, *c, *d), -det3(*a, *c, *d),
                        det3(*a, *b, *d), -det3(*a, *b, *c)
                    };
                    if (positive_combination(p4, w, 4)) return true;
                }
            }
        }
    }
    return false;
}

static bool add_cover_plane(CoverOwner& owner, double m, double x, double y, double z) noexcept {
    const double range = std::abs(x) + std::abs(y) + std::abs(z);
    if (!std::isfinite(m) || !std::isfinite(range)) return false;
    if (m > range) return true; // always satisfied on [-1,1]^3
    if (!(m + range > 0.0) || owner.count == static_cast<int>(owner.cuts.size())) return false;
    const double scale = std::max({std::abs(x), std::abs(y), std::abs(z)});
    if (!(scale > 0.0)) return false;
    owner.cuts[owner.count++] = {{x / scale, y / scale, z / scale}, m / scale - roundoff(8.0)};
    return true;
}

// Single material-point ball affine cover for continuous_c_arc:
// pa_rel lies on moving centerline arc A (relative to A's center, ||pa_rel|| == R_phys),
// pb_rel lies on fixed centerline arc B (relative to A's center).
// Returns: 1 if entire box is covered immediately, 0 if added plane to `out_plane`, -1 if unusable.
static int arc_ball_plane(
    const KeyholeShape& sh,
    Vec2 pa_rel,
    Vec2 pb_rel,
    double hx, double hy, double ht, double center_guard,
    CoverPlane& out_plane
) noexcept {
    const Vec2 d = pb_rel - pa_rel;
    const double lever = sh.R_phys;
    const double step = std::hypot(hx, hy) + ht * lever;
    const double L_scale = std::abs(d.x) + std::abs(d.y) + 4.0 * sh.r_max + step;
    const double r_inner = sh.two_r - 0.5 * ht * ht * lever - center_guard - roundoff(16.0 * L_scale * (1.0 + ht) * (1.0 + ht));
    if (!(r_inner > 0.0)) return -1;
    const double m = r_inner * r_inner - norm2(d) - step * step - roundoff(32.0 * L_scale * L_scale);
    const double nx = 2.0 * d.x * hx;
    const double ny = 2.0 * d.y * hy;
    const double nt = 2.0 * cross(pa_rel, d) * ht;
    const double range = std::abs(nx) + std::abs(ny) + std::abs(nt);
    if (!std::isfinite(m) || !std::isfinite(range)) return -1;
    if (m > range) return 1;
    if (!(m + range > 0.0)) return -1;
    const double scale = std::max({std::abs(nx), std::abs(ny), std::abs(nt)});
    if (!(scale > 0.0)) return -1;
    out_plane = {{nx / scale, ny / scale, nt / scale}, m / scale - roundoff(8.0)};
    return 0;
}

// OBB-OBB exact 8-facet affine cover owner for square_c_frame
static bool obb_cover_owner(
    const KeyholeShape& sh,
    const LocalRect& ra, Vec2 ca, Vec2 u0, Vec2 u1,
    const LocalRect& rb, Vec2 cb, Vec2 v0, Vec2 v1,
    Vec2 shift, double hx, double hy, double ht, double center_guard,
    CoverOwner& owner
) noexcept {
    // 4 corners of moving rect A (relative to A's center) and fixed rect B (relative to A's center)
    const Vec2 da0 = ra.hx * u0, da1 = ra.hy * u1;
    const std::array<Vec2, 4> va = {
        ca - da0 - da1, ca + da0 - da1, ca + da0 + da1, ca - da0 + da1
    };
    const Vec2 db0 = rb.hx * v0, db1 = rb.hy * v1;
    const std::array<Vec2, 4> vb = {
        cb - db0 - db1, cb + db0 - db1, cb + db0 + db1, cb - db0 + db1
    };

    auto support_max = [](const std::array<Vec2, 4>& pts, Vec2 dir) noexcept -> Vec2 {
        Vec2 best = pts[0];
        double bv = dot(pts[0], dir);
        for (int k = 1; k < 4; ++k) {
            const double val = dot(pts[k], dir);
            if (val > bv) { bv = val; best = pts[k]; }
        }
        return best;
    };

    const double spatial = hx + hy;
    const double limit = std::abs(shift.x) + std::abs(shift.y) + 2.0 * sh.r_max;
    const double slack = 0.5 * ht * ht * limit + ht * spatial + center_guard +
                         roundoff(16.0 * (limit + spatial + center_guard) * (1.0 + ht) * (1.0 + ht));

    owner.count = 0;
    // 4 rotating normals of A: +-u0, +-u1
    const std::array<Vec2, 4> rot_normals = {u0, {-u0.x, -u0.y}, u1, {-u1.x, -u1.y}};
    for (int k = 0; k < 4; ++k) {
        const Vec2 n = rot_normals[k];
        const Vec2 qb = support_max(vb, n);
        const double ea = (k < 2) ? ra.hx : ra.hy;
        const double m = dot(n, qb - ca) + ea - slack;
        const double x = -n.x * hx;
        const double y = -n.y * hy;
        const double z = ht * cross(n, qb);
        if (!add_cover_plane(owner, m, x, y, z)) return false;
    }
    // 4 fixed normals of B: +-v0, +-v1
    const std::array<Vec2, 4> fix_normals = {v0, {-v0.x, -v0.y}, v1, {-v1.x, -v1.y}};
    for (int k = 0; k < 4; ++k) {
        const Vec2 n = fix_normals[k];
        const Vec2 pa = support_max(va, {-n.x, -n.y}); // minimizes n.pa
        const double eb = (k < 2) ? rb.hx : rb.hy;
        const double m = dot(n, cb - pa) + eb - slack;
        const double x = -n.x * hx;
        const double y = -n.y * hy;
        const double z = -ht * cross(pa, n);
        if (!add_cover_plane(owner, m, x, y, z)) return false;
    }
    return true;
}

static bool multi_owner_covers_voxel(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    const Voxel& v,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (!grid.use_grid) return false;
    if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
          std::isfinite(hx + hy + ht + center_guard)))
        return false;

    const double sweep = hx + hy + ht * sh.r_core_max + center_guard;
    if (sh.kind == ShapeKind::ContinuousCArc) {
        if (sh.closed) return false;
        std::array<CoverPlane, 14> planes{};
        int n_planes = 0;
        const Vec2 m1{probe.ct, probe.st};
        const double R = sh.R_phys;
        const double ca = sh.cos_alpha;

        auto push_witness = [&](Vec2 pa_rel, Vec2 pb_rel) noexcept -> int {
            if (n_planes >= static_cast<int>(planes.size())) return 0;
            CoverPlane pl{};
            const int rc = arc_ball_plane(sh, pa_rel, pb_rel, hx, hy, ht, center_guard, pl);
            if (rc == 1) return 1;
            if (rc == 0) {
                // Skip near-duplicate directions to keep the plane set diverse
                bool dup = false;
                for (int k = 0; k < n_planes; ++k) {
                    if (std::abs(planes[k].n[0] - pl.n[0]) < 1e-4 &&
                        std::abs(planes[k].n[1] - pl.n[1]) < 1e-4 &&
                        std::abs(planes[k].n[2] - pl.n[2]) < 1e-4) {
                        if (pl.m > planes[k].m) planes[k] = pl;
                        dup = true;
                        break;
                    }
                }
                if (!dup) planes[n_planes++] = pl;
            }
            return 0;
        };

        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
            const double reach = 2.0 * sh.r_max + sweep;
            if (norm2(shift) > reach * reach) continue;

            // 1. Exact closest pair
            Vec2 pa{}, pb{};
            const double d = exact_arc_arc_dist(sh, probe, b.pose, shift, &pa, &pb);
            if (d < sh.two_r + sweep) {
                if (push_witness(pa, pb) == 1) return true;
            }

            // 2. All 4 endpoint-to-arc witnesses (captures opposing E1+/E1- & E2+/E2- keyhole walls!)
            const Vec2 m2{b.pose.ct, b.pose.st};
            Vec2 tmp{};
            if (point_to_arc_dist2(probe.e0 - shift, m2, b.pose.e0, b.pose.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(probe.e0, shift + tmp) == 1) return true;
            }
            if (point_to_arc_dist2(probe.e1 - shift, m2, b.pose.e0, b.pose.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(probe.e1, shift + tmp) == 1) return true;
            }
            if (point_to_arc_dist2(shift + b.pose.e0, m1, probe.e0, probe.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(tmp, shift + b.pose.e0) == 1) return true;
            }
            if (point_to_arc_dist2(shift + b.pose.e1, m1, probe.e0, probe.e1, R, ca, &tmp) <
                (sh.two_r + sweep) * (sh.two_r + sweep)) {
                if (push_witness(tmp, shift + b.pose.e1) == 1) return true;
            }
            if (n_planes >= static_cast<int>(planes.size())) break;
        }
        return flat_planes_contradiction(planes.data(), n_planes);
    } else {
        std::array<CoverOwner, 7> owners{};
        int n = 0;
        const Vec2 u0{probe.ct, probe.st};
        const Vec2 u1{-probe.st, probe.ct};

        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
            const double reach_shape = 2.0 * sh.r_max + sweep;
            if (norm2(shift) > reach_shape * reach_shape) continue;
            const Vec2 v0{b.pose.ct, b.pose.st};
            const Vec2 v1{-b.pose.st, b.pose.ct};

            for (int i = 0; i < 5; ++i) {
                const auto& ra = sh.rects[i];
                const Vec2 ca = probe.rc[i];
                for (int j = 0; j < 5; ++j) {
                    const auto& rb = sh.rects[j];
                    const Vec2 cb = shift + b.pose.rc[j];
                    const double reach = ra.br + rb.br + sweep;
                    if (norm2(cb - ca) > reach * reach) continue;
                    CoverOwner owner{};
                    if (!obb_cover_owner(sh, ra, ca, u0, u1, rb, cb, v0, v1, shift, hx, hy, ht, center_guard, owner))
                        continue;
                    if (owner.count == 0) return true;
                    owners[n++] = owner;
                    if (n == static_cast<int>(owners.size())) goto done_sq;
                }
            }
        }
    done_sq:
        if (n < 2) return false;
        const CoverPlane* chosen[7];
        int budget = 128;
        return all_failures_excluded(owners.data(), n, 0, chosen, budget);
    }
}

// 4-corner translation convexity cover for square_c_frame:
// For a fixed rectangle pair (ra, rb) and fixed angle theta_c, the set of translations with
// PD(ra, rb) > delta_rot is convex! So if all 4 corners of [xc +- hx] x [yc +- hy] satisfy
// PD(ra, rb) > delta_rot, EVERY pose in V strictly overlaps fixed particle b!
static bool corner_owner_covers_square(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    const Voxel& v,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (sh.kind != ShapeKind::SquareCFrame || !grid.use_grid) return false;
    const double delta_rot = sh.r_core_max * chord_upper(ht) + center_guard + sh.geom_guard;
    const double delta = delta_rot + roundoff(delta_rot);
    const Vec2 u0{probe.ct, probe.st};
    const Vec2 u1{-probe.st, probe.ct};

    const double inf = std::numeric_limits<double>::infinity();
    const double xs[2] = {std::nextafter(v.xc - hx, -inf), std::nextafter(v.xc + hx, inf)};
    const double ys[2] = {std::nextafter(v.yc - hy, -inf), std::nextafter(v.yc + hy, inf)};

    for (int pid : nbs) {
        const auto& b = placed[pid];
        const Vec2 shift_c{grid.min_img(b.x, v.xc), grid.min_img(b.y, v.yc)};
        const double reach = 2.0 * sh.r_max + std::hypot(hx, hy) + delta;
        if (norm2(shift_c) > reach * reach) continue;
        // Use the SAME periodic image across all 4 corners!
        const Vec2 b_img{v.xc + shift_c.x, v.yc + shift_c.y};
        std::array<Vec2, 4> shifts = {
            Vec2{b_img.x - xs[0], b_img.y - ys[0]},
            Vec2{b_img.x - xs[1], b_img.y - ys[0]},
            Vec2{b_img.x - xs[0], b_img.y - ys[1]},
            Vec2{b_img.x - xs[1], b_img.y - ys[1]}
        };
        const Vec2 v0{b.pose.ct, b.pose.st};
        const Vec2 v1{-b.pose.st, b.pose.ct};
        const double abs_c = std::abs(probe.ct * b.pose.ct + probe.st * b.pose.st);
        const double abs_s = std::abs(probe.ct * b.pose.st - probe.st * b.pose.ct);

        for (int i = 0; i < 5; ++i) {
            const auto& ra = sh.rects[i];
            const Vec2 ca = probe.rc[i];
            for (int j = 0; j < 5; ++j) {
                const auto& rb = sh.rects[j];
                bool all_ok = true;
                for (int k = 0; k < 4; ++k) {
                    const Vec2 cb = shifts[k] + b.pose.rc[j];
                    if (rect_rect_pd(ca, ra.hx, ra.hy, u0, u1, cb, rb.hx, rb.hy, v0, v1, abs_c, abs_s) <= delta) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) return true;
            }
        }
    }
    return false;
}

inline double compute_delta_safe(const KeyholeShape& sh, double hx, double hy, double ht, double center_guard) noexcept {
    double h_xy = std::hypot(hx, hy);
    h_xy += roundoff(h_xy) + center_guard;
    const double raw = h_xy + sh.r_core_max * chord_upper(ht);
    return raw + roundoff(raw) + sh.geom_guard;
}

inline bool check_voxel_killed_by_list(
    const KeyholeShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedPose& probe,
    double xc, double yc,
    double h_xy, double ht, double delta_safe, double guard,
    int& hint_killer,
    int min_pid = 0,
    uint64_t* crit_pruned_counter = nullptr
) noexcept {
    const bool track_crit = (crit_pruned_counter != nullptr && is_exact_critical_threshold(sh));
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            const Vec2 shift{grid.min_img(p.x, xc), grid.min_img(p.y, yc)};
            bool used_anal = false;
            if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                if (track_crit && used_anal) ++(*crit_pruned_counter);
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            const Vec2 shift{grid.min_img(p.x, xc), grid.min_img(p.y, yc)};
            bool used_anal = false;
            if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                hint_killer = pid;
                if (track_crit && used_anal) ++(*crit_pruned_counter);
                return true;
            }
        }
        return false;
    } else {
        // Small-box conservative self-image voxel elimination:
        // Translating a particle leaves periodic self-image shift (sx*L, sy*L) unchanged;
        // rotating both copies by <= ht moves their relative point separation by at most 2 * r_core * chord(ht).
        const double raw_self = 2.0 * sh.r_core_max * chord_upper(ht) + 2.0 * guard + sh.geom_guard;
        const double delta_self = raw_self + roundoff(raw_self);
        for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
            for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                if (sx == 0 && sy == 0) continue;
                const Vec2 shift{static_cast<double>(sx) * grid.L, static_cast<double>(sy) * grid.L};
                if (norm2(shift) > sh.r_pair_safe2) continue;
                if (shapes_max_pd(sh, probe, probe, shift) > delta_self) return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid) continue;
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    const Vec2 shift{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)};
                    bool used_anal = false;
                    if (particle_eliminates_voxel(sh, probe, p, shift, h_xy, ht, delta_safe, guard, &used_anal)) {
                        hint_killer = pid;
                        if (track_crit && used_anal) ++(*crit_pruned_counter);
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

static double pose_coordinate(const Voxel& v, int axis) noexcept {
    if (axis == 0) return v.xc;
    if (axis == 1) return v.yc;
    return v.tc;
}

static int longest_axis(const std::array<double, 3>& half, double lever) noexcept {
    const int spatial = (half[0] >= half[1]) ? 0 : 1;
    return (lever * half[2] > half[spatial]) ? 2 : spatial;
}

struct LocalCover {
    const KeyholeShape& sh;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    std::vector<int> neighbors;
    RotatedPose probe;

    LocalCover(const KeyholeShape& shape, const TorusCellList& cells,
               const std::vector<PlacedParticle>& particles, double guard)
        : sh(shape), grid(cells), placed(particles), base_guard(guard) {
        neighbors.reserve(64);
    }

    // Returns true iff the entire ProofBox is proven empty.
    // Sets *out_used_critical_pruner = true ONLY when the entire proof succeeds AND
    // at least one leaf of that committed proof relied on the exact-critical analytical pruner.
    bool prove(const ProofBox& box, int& budget, bool* out_used_critical_pruner = nullptr, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI * sh.r_core_max);
        const double h_xy = std::hypot(hx, hy);
        const double reach = sh.r_pair_safe + h_xy + guard;
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (neighbors.empty() && grid.use_grid) return false;

        build_rotated_pose(sh, v.tc, probe);
        const double delta_safe = compute_delta_safe(sh, hx, hy, ht, guard);
        int hint = -1;
        uint64_t local_crit_hit = 0;
        if (check_voxel_killed_by_list(sh, grid, placed, neighbors, probe, v.xc, v.yc,
                                       h_xy, ht, delta_safe, guard, hint, 0, &local_crit_hit)) {
            if (out_used_critical_pruner && local_crit_hit > 0) *out_used_critical_pruner = true;
            return true;
        }
        if (multi_owner_covers_voxel(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (sh.kind == ShapeKind::SquareCFrame &&
            corner_owner_covers_square(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;

        const int axis = longest_axis(box.half, sh.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0.0 && center - step < center && center + step > center)) return false;
        double& coord = (axis == 0) ? child.center.xc : (axis == 1 ? child.center.yc : child.center.tc);
        bool left_crit = false, right_crit = false;
        coord = center - step;
        if (!prove(child, budget, &left_crit, depth + 1)) return false;
        coord = center + step;
        if (!prove(child, budget, &right_crit, depth + 1)) return false;
        if (out_used_critical_pruner && (left_crit || right_crit)) *out_used_critical_pruner = true;
        return true;
    }
};

} // namespace keyhole_rsa
