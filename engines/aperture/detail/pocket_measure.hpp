#pragma once

// Bound the measure of an isolated pocket and sample its waiting time.

#include "shape_input.hpp"
#include "sampling.hpp"
#include "voxel_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace keyhole_rsa {

// Exact box-to-point distance bounds [d_min, d_max] for rectangle [cx +- hx] x [cy +- hy] and point (px, py)
inline void box_point_dist_bounds(
    double cx, double cy, double hx, double hy, double px, double py,
    double& out_dmin, double& out_dmax
) noexcept {
    const double ax = std::abs(cx - px);
    const double ay = std::abs(cy - py);
    const double lx = std::max(0.0, ax - hx);
    const double ly = std::max(0.0, ay - hy);
    out_dmin = std::hypot(lx, ly);
    out_dmax = std::hypot(ax + hx, ay + hy);
}

// Conservative anisotropic arc certified-valid check against a fixed host at origin (0, 0, 0).
// Checks: (1) collinear interior distances > 2r, (2) circle-circle intersections strictly outside
// at least one arc, (3) all 4 endpoints strictly separated (> 2r) from partner circle!
inline bool arc_aniso_certified_valid_host0(
    const KeyholeShape& sh,
    const Voxel& v,
    double hx, double hy, double ht, double guard
) noexcept {
    if (sh.closed) {
        double dmin = 0.0, dmax = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, 0.0, 0.0, dmin, dmax);
        return dmin > sh.r_pair_safe + guard;
    }
    const double R = sh.R_phys;
    const double h_xy = std::hypot(hx, hy);
    double dmin = 0.0, dmax = 0.0;
    box_point_dist_bounds(v.xc, v.yc, hx, hy, 0.0, 0.0, dmin, dmax);

    // 1. Collinear interior-interior distances: d and |d - 2*R|
    if (!(dmin > sh.two_r + guard)) return false;
    if (!(2.0 * R - dmax > sh.two_r + guard || dmin - 2.0 * R > sh.two_r + guard)) return false;

    // 2. Circle-circle intersections (if circles can intersect)
    const double ct = std::cos(v.tc), st = std::sin(v.tc);
    const Vec2 m1{1.0, 0.0};
    const Vec2 m2{ct, st};
    if (dmin <= 2.0 * R + guard) {
        if (!(dmin > h_xy + 1e-6 * R && dmax < 2.0 * R - 1e-6 * R)) return false;
        const double d_c = std::hypot(v.xc, v.yc);
        const double h = std::sqrt(std::max(0.0, R * R - 0.25 * d_c * d_c));
        const double k = h / d_c;
        const Vec2 mid{0.5 * v.xc, 0.5 * v.yc};
        const Vec2 perp{-k * v.yc, k * v.xc};
        const double dphi = h_xy / std::sqrt(dmin * dmin - h_xy * h_xy)
                          + h_xy / std::sqrt(4.0 * R * R - dmax * dmax)
                          + guard / R;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Vec2 p = (sgn < 0) ? (mid - perp) : (mid + perp);
            const Vec2 q{p.x - v.xc, p.y - v.yc};
            const bool out1 = (dot(p, m1) / R - dphi > sh.cos_alpha);
            const bool out2 = (dot(q, m2) / R - dphi - ht > sh.cos_alpha);
            if (!(out1 || out2)) return false;
        }
    }

    // 3. Host endpoints E1+, E1- strictly separated (> 2r) from Circle 2
    const double rp = sh.lens_r_plus + guard;
    const double rm = sh.lens_r_minus - guard;
    auto check_ep_to_c2 = [&](double ex, double ey) noexcept {
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, ex, ey, lo, hi);
        return (lo > rp) || (hi < rm);
    };
    if (!check_ep_to_c2(sh.xm, sh.e1y)) return false;
    if (!check_ep_to_c2(sh.xm, -sh.e1y)) return false;

    // 4. Moving endpoints E2+, E2- strictly separated (> 2r) from Circle 1 (centered at origin)
    const double rot_quad = 0.5 * R * ht * ht + guard;
    auto check_e2_to_c1 = [&](Vec2 e_loc) noexcept {
        const Vec2 e_rot = rot(e_loc, ct, st);
        const double ex_c = v.xc + e_rot.x;
        const double ey_c = v.yc + e_rot.y;
        const double ehx = hx + std::abs(e_rot.y) * ht + rot_quad;
        const double ehy = hy + std::abs(e_rot.x) * ht + rot_quad;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(ex_c, ey_c, ehx, ehy, 0.0, 0.0, lo, hi);
        return (lo > rp) || (hi < rm);
    };
    if (!check_e2_to_c1({sh.xm, sh.e1y})) return false;
    if (!check_e2_to_c1({sh.xm, -sh.e1y})) return false;
    return true;
}

// Conservative anisotropic arc dead check against fixed host at origin (0, 0, 0) using exact box-to-point
// bounds on all 4 endpoints (certifies endpoint falls in forbidden annulus [R-2r, R+2r] AND on partner arc).
inline bool arc_aniso_dead_host0(
    const KeyholeShape& sh,
    const Voxel& v,
    double hx, double hy, double ht, double guard
) noexcept {
    if (sh.closed) return false;
    const double R = sh.R_phys;
    const double h_xy = std::hypot(hx, hy);
    const double ct = std::cos(v.tc), st = std::sin(v.tc);
    const Vec2 m2{ct, st};
    const double rp = sh.lens_r_plus - guard;
    const double rm = sh.lens_r_minus + guard;

    // Host endpoints E1+, E1- vs moving Arc 2
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        const double ex = sh.xm, ey = sgn * sh.e1y;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(v.xc, v.yc, hx, hy, ex, ey, lo, hi);
        if (lo > rm && hi < rp) {
            const Vec2 w{ex - v.xc, ey - v.yc};
            const double dw = norm(w);
            if (dw > h_xy) {
                const double ang_err = h_xy / std::sqrt(dw * dw - h_xy * h_xy) + ht + guard / R;
                if (dot(w, m2) / dw + ang_err <= sh.cos_alpha) return true;
            }
        }
    }
    // Moving endpoints E2+, E2- vs host Arc 1 (m1 = (1, 0))
    const double rot_quad = 0.5 * R * ht * ht + guard;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        const Vec2 e_rot = rot({sh.xm, sgn * sh.e1y}, ct, st);
        const double ex_c = v.xc + e_rot.x;
        const double ey_c = v.yc + e_rot.y;
        const double ehx = hx + std::abs(e_rot.y) * ht + rot_quad;
        const double ehy = hy + std::abs(e_rot.x) * ht + rot_quad;
        double lo = 0.0, hi = 0.0;
        box_point_dist_bounds(ex_c, ey_c, ehx, ehy, 0.0, 0.0, lo, hi);
        if (lo > rm && hi < rp) {
            const double eh_xy = std::hypot(ehx, ehy);
            const double dw = std::hypot(ex_c, ey_c);
            if (dw > eh_xy) {
                const double ang_err = eh_xy / std::sqrt(dw * dw - eh_xy * eh_xy) + guard / R;
                if (ex_c / dw + ang_err <= sh.cos_alpha) return true;
            }
        }
    }
    return false;
}

// Isolated 2-body pocket Haar measure bracketing + Poisson clock verification
static int cmd_measure_pocket(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }

    std::vector<JsonValue> rows;
    for (const auto& qj : cfg.at("queries").as_array()) {
        const auto& sh = smap.at(qj.at("shape_id").as_string());
        const double x_lo = qj.at("x_lo").as_double();
        const double x_hi = qj.at("x_hi").as_double();
        const double y_lo = qj.at("y_lo").as_double();
        const double y_hi = qj.at("y_hi").as_double();
        const double t_lo = qj.at("t_lo").as_double();
        const double t_hi = qj.at("t_hi").as_double();
        const int max_levels = qj.find("max_levels") ? static_cast<int>(qj.at("max_levels").as_int64()) : 30;
        const int n_clock_trials = qj.find("clock_trials") ? static_cast<int>(qj.at("clock_trials").as_int64()) : 0;
        const uint64_t seed = qj.find("seed") ? static_cast<uint64_t>(qj.at("seed").as_int64()) : 12345ULL;

        // Fixed host particle at origin (0, 0, 0)
        PlacedParticle host{};
        host.x = 0.0; host.y = 0.0; host.theta = 0.0;
        build_rotated_pose(sh, 0.0, host.pose);

        const double root_hx = 0.5 * (x_hi - x_lo);
        const double root_hy = 0.5 * (y_hi - y_lo);
        const double root_ht = 0.5 * (t_hi - t_lo);
        const Voxel root_v{0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.5 * (t_lo + t_hi)};

        auto vox_haar = [](double ahx, double ahy, double aht) noexcept {
            return (2.0 * ahx) * (2.0 * ahy) * (2.0 * aht) / TWO_PI;
        };

        auto classify_voxel = [&](const Voxel& v, double ahx, double ahy, double aht, double guard) noexcept -> int {
            // Returns: -1 = conservatively dead, +1 = conservatively 100% valid, 0 = boundary
            RotatedPose probe;
            build_rotated_pose(sh, v.tc, probe);
            const Vec2 shift{-v.xc, -v.yc};
            const double h_xy = std::hypot(ahx, ahy);
            const double ds = compute_delta_safe(sh, ahx, ahy, aht, guard);
            if (sh.kind == ShapeKind::ContinuousCArc) {
                if (particle_eliminates_voxel(sh, probe, host, shift, h_xy, aht, ds, guard)) return -1;
                if (arc_aniso_dead_host0(sh, v, ahx, ahy, aht, guard)) return -1;
                if (exact_arc_arc_dist(sh, probe, host.pose, shift) > sh.two_r + ds) return +1;
                if (arc_aniso_certified_valid_host0(sh, v, ahx, ahy, aht, guard)) return +1;
                return 0;
            } else {
                const double drot = sh.r_core_max * chord_upper(aht) + guard + sh.geom_guard;
                const double drot_safe = drot + roundoff(drot);
                if (square_aniso_eliminates_voxel(sh, probe, host.pose, shift, ahx, ahy, h_xy, drot_safe)) return -1;
                if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, probe, host.pose, shift, h_xy, aht, ds, guard)) return -1;
                if (square_aniso_certified_valid(sh, probe, host.pose, shift, ahx, ahy, h_xy, drot_safe)) return +1;
                return 0;
            }
        };

        // Memory-free adaptive recursive DFS splitting on largest normalized box fraction (hx/root_hx, hy/root_hy, ht/root_ht)
        double vol_valid = 0.0;
        double vol_boundary = 0.0;
        long long n_boundary_leaves = 0;
        int max_depth_hit = 0;

        auto dfs = [&](auto&& self, const Voxel& v, double ahx, double ahy, double aht, int depth) -> void {
            const double guard = (4.0 + depth) * std::numeric_limits<double>::epsilon() * (32.0 * sh.r_max);
            const int cls = classify_voxel(v, ahx, ahy, aht, guard);
            if (cls == -1) return;
            if (cls == +1) {
                vol_valid += vox_haar(ahx, ahy, aht);
                return;
            }
            if (depth >= max_levels) {
                vol_boundary += vox_haar(ahx, ahy, aht);
                ++n_boundary_leaves;
                if (depth > max_depth_hit) max_depth_hit = depth;
                return;
            }
            // Pick axis with largest relative width wrt pocket box (keeps natural anisotropic aspect ratio!)
            const double fx = ahx / root_hx;
            const double fy = ahy / root_hy;
            const double ft = aht / root_ht;
            int axis = 0;
            if (fy >= fx && fy >= ft) axis = 1;
            else if (ft >= fx && ft >= fy) axis = 2;

            const double nhx = (axis == 0) ? (0.5 * ahx) : ahx;
            const double nhy = (axis == 1) ? (0.5 * ahy) : ahy;
            const double nht = (axis == 2) ? (0.5 * aht) : aht;
            for (int k = -1; k <= 1; k += 2) {
                Voxel cv = v;
                if (axis == 0) cv.xc += k * nhx;
                else if (axis == 1) cv.yc += k * nhy;
                else cv.tc += k * nht;
                self(self, cv, nhx, nhy, nht, depth + 1);
            }
        };

        dfs(dfs, root_v, root_hx, root_hy, root_ht, 0);

        const double vol_lower = vol_valid;
        const double vol_upper = vol_valid + vol_boundary;

        // Optional exact Poisson clock trials over a conservative equal-volume surviving superset
        double clock_inv_mean_tau = 0.0;
        if (n_clock_trials > 0) {
            double shx = root_hx, shy = root_hy, sht = root_ht;
            std::vector<Voxel> sup = {root_v};
            std::vector<Voxel> nsup;
            int slev = 0;
            while (!sup.empty() && slev < 24 && sup.size() < 4096) {
                const double fx = shx / root_hx, fy = shy / root_hy, ft = sht / root_ht;
                int axis = 0;
                if (fy >= fx && fy >= ft) axis = 1;
                else if (ft >= fx && ft >= fy) axis = 2;
                const double nhx = (axis == 0) ? (0.5 * shx) : shx;
                const double nhy = (axis == 1) ? (0.5 * shy) : shy;
                const double nht = (axis == 2) ? (0.5 * sht) : sht;
                const double guard = (4.0 + slev) * std::numeric_limits<double>::epsilon() * (32.0 * sh.r_max);
                nsup.clear();
                for (const auto& pv : sup) {
                    for (int k = -1; k <= 1; k += 2) {
                        Voxel cv = pv;
                        if (axis == 0) cv.xc += k * nhx;
                        else if (axis == 1) cv.yc += k * nhy;
                        else cv.tc += k * nht;
                        if (classify_voxel(cv, nhx, nhy, nht, guard) >= 0) nsup.push_back(cv);
                    }
                }
                sup.swap(nsup);
                shx = nhx; shy = nhy; sht = nht;
                ++slev;
            }
            if (!sup.empty()) {
                const double v_act = static_cast<double>(sup.size()) * vox_haar(shx, shy, sht);
                Rng64 rng(seed ^ 0xA5A5A5A55A5A5A5AULL);
                Rng64 trng(seed ^ 0x517CC1B727220A95ULL);
                double sum_tau = 0.0;
                RotatedPose pp;
                for (int tr = 0; tr < n_clock_trials; ++tr) {
                    double tau = 0.0;
                    while (true) {
                        const double u_exp = std::max(1e-16, 1.0 - trng.uniform01());
                        tau += (-std::log(u_exp)) / v_act;
                        const Voxel& v = sup[rng.uniform_u64(sup.size())];
                        const double x = v.xc + (2.0 * rng.uniform01() - 1.0) * shx;
                        const double y = v.yc + (2.0 * rng.uniform01() - 1.0) * shy;
                        const double th = v.tc + (2.0 * rng.uniform01() - 1.0) * sht;
                        build_rotated_pose(sh, th, pp);
                        if (!shapes_strictly_overlap(sh, pp, host.pose, {-x, -y})) break;
                    }
                    sum_tau += tau;
                }
                clock_inv_mean_tau = static_cast<double>(n_clock_trials) / sum_tau;
            }
        }

        std::map<std::string, JsonValue> row;
        row["shape_id"] = JsonValue::make_string(sh.id);
        row["levels"] = JsonValue::make_int(max_depth_hit);
        row["boundary_voxels"] = JsonValue::make_int(n_boundary_leaves);
        row["vol_lower"] = JsonValue::make_double(vol_lower);
        row["vol_upper"] = JsonValue::make_double(vol_upper);
        row["vol_mid"] = JsonValue::make_double(0.5 * (vol_lower + vol_upper));
        row["rel_gap"] = JsonValue::make_double(vol_lower > 0.0 ? (vol_boundary / vol_lower) : 1.0);
        if (n_clock_trials > 0) {
            row["clock_rate_est"] = JsonValue::make_double(clock_inv_mean_tau);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

} // namespace keyhole_rsa
