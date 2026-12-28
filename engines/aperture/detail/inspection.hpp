#pragma once

// Inspect shapes and evaluate pair and voxel predicates for supplied poses.

#include "shape_input.hpp"
#include "voxel_grid.hpp"

#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace keyhole_rsa {

static JsonValue shape_meta_json(const KeyholeShape& sh) {
    std::map<std::string, JsonValue> m;
    m["id"] = JsonValue::make_string(sh.id);
    m["kind"] = JsonValue::make_string(sh.kind == ShapeKind::ContinuousCArc ? "continuous_c_arc" : "square_c_frame");
    m["area_unscaled"] = JsonValue::make_double(sh.area_unscaled);
    m["scale"] = JsonValue::make_double(sh.scale);
    m["area"] = JsonValue::make_double(sh.area);
    m["r_max"] = JsonValue::make_double(sh.r_max);
    m["r_max_safe"] = JsonValue::make_double(sh.r_max_safe);
    m["r_core_max"] = JsonValue::make_double(sh.r_core_max);
    m["is_isotropic"] = JsonValue::make_bool(sh.is_isotropic);
    if (sh.kind == ShapeKind::ContinuousCArc) {
        m["rho"] = JsonValue::make_double(sh.rho);
        m["q"] = JsonValue::make_double(sh.q);
        m["closed"] = JsonValue::make_bool(sh.closed);
        m["alpha"] = JsonValue::make_double(sh.alpha);
        m["cos_alpha"] = JsonValue::make_double(sh.cos_alpha);
        m["r_phys"] = JsonValue::make_double(sh.r_phys);
        m["R_phys"] = JsonValue::make_double(sh.R_phys);
        m["xm"] = JsonValue::make_double(sh.xm);
        m["e1y"] = JsonValue::make_double(sh.e1y);
        m["lens_rad"] = JsonValue::make_double(sh.lens_rad);
    } else {
        m["w"] = JsonValue::make_double(sh.w);
    }
    return JsonValue::make_object(std::move(m));
}

static int cmd_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::vector<JsonValue> out;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        out.push_back(shape_meta_json(parse_shape(sj)));
    }
    write_json_file(out_path, JsonValue::make_object({{"shapes", JsonValue::make_array(std::move(out))}}));
    return 0;
}

static int cmd_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& pj : cfg.at("pairs").as_array()) {
        const auto& sh = smap.at(pj.at("shape_id").as_string());
        const double x1 = pj.at("x1").as_double();
        const double y1 = pj.at("y1").as_double();
        const double t1 = pj.at("t1").as_double();
        const double x2 = pj.at("x2").as_double();
        const double y2 = pj.at("y2").as_double();
        const double t2 = pj.at("t2").as_double();
        const Vec2 shift{x2 - x1, y2 - y1};
        const Vec2L shift_ld{
            static_cast<long double>(x2) - static_cast<long double>(x1),
            static_cast<long double>(y2) - static_cast<long double>(y1)
        };

        RotatedPose p1, p2;
        build_rotated_pose(sh, t1, p1);
        build_rotated_pose(sh, t2, p2);

        std::map<std::string, JsonValue> row;
        if (sh.kind == ShapeKind::ContinuousCArc) {
            const double dist = exact_arc_arc_dist(sh, p1, p2, shift, nullptr, nullptr, &shift_ld);
            row["dist"] = JsonValue::make_double(dist);
            row["pd"] = JsonValue::make_double(shapes_max_pd(sh, p1, p2, shift, &shift_ld));
        } else {
            row["pd"] = JsonValue::make_double(square_max_pd(sh, p1, p2, shift));
        }
        row["overlap"] = JsonValue::make_bool(shapes_strictly_overlap(sh, p1, p2, shift, &shift_ld));
        if (const auto* hxj = pj.find("hx")) {
            const double hx = hxj->as_double();
            const double hy = pj.at("hy").as_double();
            const double ht = pj.at("ht").as_double();
            const double h_xy = std::hypot(hx, hy);
            const double guard = roundoff(16.0 * sh.r_max);
            const double ds = compute_delta_safe(sh, hx, hy, ht, guard);
            PlacedParticle pp2{x2, y2, t2, p2};
            bool used_anal = false;
            const bool elim = particle_eliminates_voxel(sh, p1, pp2, shift, h_xy, ht, ds, guard, &used_anal);
            row["eliminates"] = JsonValue::make_bool(elim);
            row["used_analytical"] = JsonValue::make_bool(used_anal);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

static int cmd_test_voxels(const std::string& cfg_path, const std::string& out_path) {
    const JsonValue cfg = parse_json_file(cfg_path);
    std::map<std::string, KeyholeShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        KeyholeShape sh = parse_shape(sj);
        smap.emplace(sh.id, std::move(sh));
    }
    std::vector<JsonValue> rows;
    for (const auto& vj : cfg.at("voxels").as_array()) {
        const auto& sh = smap.at(vj.at("shape_id").as_string());
        const double L = vj.at("L").as_double();
        const double xc = vj.at("xc").as_double();
        const double yc = vj.at("yc").as_double();
        const double tc = vj.at("tc").as_double();
        const double hx = vj.at("hx").as_double();
        const double hy = vj.at("hy").as_double();
        const double ht = vj.at("ht").as_double();

        std::vector<PlacedParticle> placed;
        TorusCellList grid;
        const auto& pl_arr = vj.at("placed").as_array();
        grid.init(L, sh.r_max_safe, pl_arr.size());
        for (const auto& p : pl_arr) {
            const auto& xyz = p.as_array();
            PlacedParticle pp;
            pp.x = xyz.at(0).as_double();
            pp.y = xyz.at(1).as_double();
            pp.theta = xyz.at(2).as_double();
            build_rotated_pose(sh, pp.theta, pp.pose);
            grid.insert(static_cast<int>(placed.size()), pp.x, pp.y);
            placed.push_back(pp);
        }

        const double guard = roundoff(L + TWO_PI * sh.r_core_max);
        const double h_xy = std::hypot(hx, hy);
        const double delta_safe = compute_delta_safe(sh, hx, hy, ht, guard);
        const double reach = sh.r_pair_safe + h_xy + guard;
        std::vector<int> nbs;
        grid.gather_neighbors(placed, xc, yc, reach + roundoff(reach), nbs);
        RotatedPose cpose;
        build_rotated_pose(sh, tc, cpose);

        bool single_killed = false;
        bool analytical_killed = false;
        for (int pid : nbs) {
            const auto& b = placed[pid];
            const Vec2 shift{grid.min_img(b.x, xc), grid.min_img(b.y, yc)};
            if (sh.kind == ShapeKind::ContinuousCArc) {
                if (exact_arc_arc_dist(sh, cpose, b.pose, shift) < sh.two_r - delta_safe) single_killed = true;
                if (arc_lens_eliminates_voxel(sh, cpose, b.pose, shift, h_xy, ht, guard)) analytical_killed = true;
            } else {
                if (square_max_pd(sh, cpose, b.pose, shift) > delta_safe) single_killed = true;
                if (sh.w <= 1.0 && square_throat_eliminates_voxel(sh, cpose, b.pose, shift, h_xy, ht, delta_safe, guard))
                    analytical_killed = true;
            }
        }
        const bool multi_killed = multi_owner_covers_voxel(sh, grid, placed, nbs, cpose, {xc, yc, tc}, hx, hy, ht, guard);
        const bool corner_killed = corner_owner_covers_square(sh, grid, placed, nbs, cpose, {xc, yc, tc}, hx, hy, ht, guard);

        LocalCover prover(sh, grid, placed, guard);
        int budget = vj.find("node_budget") ? static_cast<int>(vj.at("node_budget").as_int64()) : 31;
        const bool local_cover_killed = prover.prove({{xc, yc, tc}, {hx, hy, ht}}, budget);

        std::map<std::string, JsonValue> row;
        row["single_killed"] = JsonValue::make_bool(single_killed);
        row["analytical_killed"] = JsonValue::make_bool(analytical_killed);
        row["multi_killed"] = JsonValue::make_bool(multi_killed);
        row["corner_killed"] = JsonValue::make_bool(corner_killed);
        row["local_cover_killed"] = JsonValue::make_bool(local_cover_killed);
        row["eliminated"] = JsonValue::make_bool(single_killed || analytical_killed || multi_killed || corner_killed || local_cover_killed);

        if (const auto* wj = vj.find("witness")) {
            const auto& xyz = wj->as_array();
            const double wx = xyz.at(0).as_double();
            const double wy = xyz.at(1).as_double();
            const double wt = xyz.at(2).as_double();
            RotatedPose wp;
            build_rotated_pose(sh, wt, wp);
            row["witness_feasible"] = JsonValue::make_bool(grid.find_overlap(sh, placed, wp, wx, wy) == -1);
        }
        rows.push_back(JsonValue::make_object(std::move(row)));
    }
    write_json_file(out_path, JsonValue::make_object({{"results", JsonValue::make_array(std::move(rows))}}));
    return 0;
}

} // namespace keyhole_rsa
