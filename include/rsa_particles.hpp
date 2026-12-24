#pragma once

// Thin adapter bridging rsa_input::ParticleGeometry and rsa_fourier::PolarFourierShape
// into the single reusable CPU particles RSA engine (sphero_rsa::run_rsa_engine).
// Include only when compiling with OpenMP (-std=c++20 -fopenmp).

#include "rsa_fourier_collision.hpp"
#include "rsa_input.hpp"
#include "../engines/particles/spheropolygon_rsa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace rsa_input {

// ============================================================================
// Continuous Polar Fourier Geometry Adapter for sphero_rsa::run_rsa_engine
// (Exact same continuous curve across pair collision, 3D voxel pruning, & O(N^2) audit!)
// ============================================================================

struct PolarFourierRsaGeom {
    rsa_fourier::PolarFourierShape shape;
    double period = sphero_rsa::TWO_PI;
    rsa_fourier::CollisionOptions fast_opt{};
    rsa_fourier::CollisionOptions strict_opt{};

    PolarFourierRsaGeom() {
        fast_opt.eps_angle = 1e-12;
        fast_opt.eps_func = 1e-13;
        fast_opt.max_iters = 2048;
        fast_opt.enable_fast_witness = true;

        strict_opt.eps_angle = 1e-15;
        strict_opt.eps_func = 1e-15;
        strict_opt.max_iters = 32768;
        strict_opt.enable_fast_witness = true;
    }

    double r_max() const noexcept { return shape.r_max_hi(); }
    double r_in() const noexcept { return shape.r_min_lo(); }
    double theta_period() const noexcept { return period; }
    bool is_centered_disk() const noexcept { return shape.symmetry_order == 0; }

    static sphero_rsa::PairVerdict map_verdict(rsa_fourier::Verdict v) noexcept {
        if (v == rsa_fourier::Verdict::Overlap) return sphero_rsa::PairVerdict::Overlap;
        if (v == rsa_fourier::Verdict::Disjoint) return sphero_rsa::PairVerdict::Disjoint;
        return sphero_rsa::PairVerdict::Undecided;
    }

    sphero_rsa::PairVerdict collide_pair(
        double dx, double dy,
        double t1, double /*c1*/, double /*s1*/,
        double t2, double /*c2*/, double /*s2*/
    ) const {
        const double dist2 = dx * dx + dy * dy;
        const double rmax_sum = rsa_fourier::iv::up(2.0 * shape.r_max_hi(), 4.0);
        if (dist2 >= rsa_fourier::iv::up(rmax_sum * rmax_sum, 4.0)) {
            return sphero_rsa::PairVerdict::Disjoint;
        }
        const double rmin_sum = rsa_fourier::iv::down(2.0 * shape.r_min_lo(), 4.0);
        if (rmin_sum > 0.0 && dist2 < rsa_fourier::iv::down(rmin_sum * rmin_sum, 4.0)) {
            return sphero_rsa::PairVerdict::Overlap;
        }

        auto r = rsa_fourier::collide_polar_fourier(
            shape, {0.0, 0.0, t1}, shape, {dx, dy, t2}, fast_opt);
        if (r.verdict == rsa_fourier::Verdict::Undecided &&
            (strict_opt.max_iters > fast_opt.max_iters ||
             strict_opt.eps_angle < fast_opt.eps_angle ||
             strict_opt.eps_func < fast_opt.eps_func)) {
            r = rsa_fourier::collide_polar_fourier(
                shape, {0.0, 0.0, t1}, shape, {dx, dy, t2}, strict_opt);
        }
        return map_verdict(r.verdict);
    }

    bool voxel_killed_by_particle_cert(
        double dx, double dy,
        double vc_t, double /*vc_ct*/, double /*vc_st*/,
        double p_t, double /*p_ct*/, double /*p_st*/,
        double hx, double hy, double ht,
        double /*delta_safe*/,
        sphero_rsa::VoxelKillInfo* out_kill
    ) const {
        const double h_xy = rsa_fourier::iv::up(std::hypot(hx, hy), 4.0);
        const double fp_xy = std::max(
            1e-12,
            32.0 * std::numeric_limits<double>::epsilon() *
                (std::abs(dx) + std::abs(dy) + hx + hy + 1.0));
        const double dist2 = dx * dx + dy * dy;

        const double outer = rsa_fourier::iv::up(2.0 * shape.r_max_hi() + h_xy + fp_xy, 4.0);
        if (dist2 >= rsa_fourier::iv::up(outer * outer, 4.0)) {
            return false;
        }
        const double inner = rsa_fourier::iv::down(2.0 * shape.r_min_lo() - h_xy - fp_xy, 4.0);
        if (inner > 0.0 && dist2 < rsa_fourier::iv::down(inner * inner, 4.0)) {
            if (out_kill != nullptr) {
                out_kill->cert_kind = 1; // InnerDisk
                out_kill->dx_p = dx;
                out_kill->dy_p = dy;
            }
            return true;
        }

        const double fp_t = std::max(
            1e-13,
            32.0 * std::numeric_limits<double>::epsilon() *
                (std::abs(vc_t) + std::abs(p_t) + ht + 1.0));
        const rsa_fourier::Iv x2_iv(
            rsa_fourier::iv::down(-(hx + fp_xy)), rsa_fourier::iv::up(hx + fp_xy));
        const rsa_fourier::Iv y2_iv(
            rsa_fourier::iv::down(-(hy + fp_xy)), rsa_fourier::iv::up(hy + fp_xy));
        const rsa_fourier::Iv t2_iv(
            rsa_fourier::iv::down(vc_t - ht - fp_t), rsa_fourier::iv::up(vc_t + ht + fp_t));
        const auto vr = rsa_fourier::voxel_blocked_polar_fourier(
            shape, {dx, dy, p_t}, shape, x2_iv, y2_iv, t2_iv);
        if (vr.blocked && out_kill != nullptr) {
            out_kill->cert_kind = static_cast<uint8_t>(vr.cert);
            out_kill->dx_p = dx;
            out_kill->dy_p = dy;
            out_kill->w_x = vr.witness_world.x;
            out_kill->w_y = vr.witness_world.y;
            out_kill->w_phi2 = vr.witness_phi2;
            out_kill->w_r2 = vr.witness_r2;
        }
        return vr.blocked;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double vc_t, double vc_ct, double vc_st,
        double p_t, double p_ct, double p_st,
        double hx, double hy, double ht,
        double delta_safe
    ) const {
        return voxel_killed_by_particle_cert(
            dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe, nullptr);
    }

    sphero_rsa::PairAuditResult audit_pair(
        double dx, double dy,
        double t1, double /*c1*/, double /*s1*/,
        double t2, double /*c2*/, double /*s2*/
    ) const {
        const auto r = rsa_fourier::collide_polar_fourier(
            shape, {0.0, 0.0, t1}, shape, {dx, dy, t2}, strict_opt);
        return {map_verdict(r.verdict), r.max_f_enclosure.hi};
    }
};

// Build PolarFourierRsaGeom with strict canonical rotational symmetry validation.
// When requested_period is std::nullopt (omitted), uses the provably exact algebraic period
// (2*pi / symmetry_order, or 2*pi for symmetry_order <= 1 / centered disk).
// When explicitly supplied, ONLY bit-exact TWO_PI or canonical TWO_PI / order_d for a proven
// divisor order_d of symmetry_order is accepted; approximate, adjacent, non-positive, non-finite,
// or unverified values throw std::invalid_argument.
inline PolarFourierRsaGeom make_polar_fourier_rsa_geom(
    rsa_fourier::PolarFourierShape shape,
    std::optional<double> requested_period = std::nullopt
) {
    PolarFourierRsaGeom g;
    g.shape = std::move(shape);
    if (!requested_period.has_value()) {
        g.period = (g.shape.symmetry_order == 0) ? sphero_rsa::TWO_PI : g.shape.theta_period();
    } else {
        const double rp = *requested_period;
        if (!std::isfinite(rp) || !(rp > 0.0)) {
            throw std::invalid_argument(
                "Invalid non-positive or non-finite theta_period for polar_fourier '" + g.shape.id + "'");
        }
        if (rp == sphero_rsa::TWO_PI) {
            g.period = sphero_rsa::TWO_PI;
        } else {
            const double order_d = std::round(sphero_rsa::TWO_PI / rp);
            if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
                  rp == sphero_rsa::TWO_PI / order_d)) {
                throw std::invalid_argument(
                    "theta_period for polar_fourier '" + g.shape.id +
                    "' must be exact TWO_PI or canonical TWO_PI / order (no approximate values)");
            }
            if (g.shape.symmetry_order == 0) {
                g.period = sphero_rsa::TWO_PI / order_d;
            } else if (order_d <= static_cast<double>(g.shape.symmetry_order) &&
                       (g.shape.symmetry_order % static_cast<int>(order_d) == 0)) {
                g.period = sphero_rsa::TWO_PI / order_d;
            } else {
                throw std::invalid_argument(
                    "Continuous polar_fourier '" + g.shape.id + "' has exact symmetry order " +
                    std::to_string(g.shape.symmetry_order) + " and lacks requested theta_period");
            }
        }
    }
    return g;
}

inline PolarFourierRsaGeom to_particles_fourier_geom(
    const ParticleGeometry& g,
    std::optional<double> requested_period = std::nullopt
) {
    if (g.kind != GeometryKind::PolarFourier) {
        throw std::invalid_argument(
            "to_particles_fourier_geom requires GeometryKind::PolarFourier (got '" + g.id + "')");
    }
    std::vector<rsa_fourier::PolarMode> ms;
    ms.reserve(g.fourier_modes.size());
    for (const auto& m : g.fourier_modes) {
        ms.push_back(rsa_fourier::PolarMode{m.k, m.cos_coeff, m.sin_coeff});
    }
    return make_polar_fourier_rsa_geom(
        rsa_fourier::make_polar_fourier_shape(g.id, g.fourier_a0, ms, g.fourier_normalize_area),
        requested_period);
}

inline sphero_rsa::ShapeDef to_particles_shape(
    const ParticleGeometry& g,
    double requested_period = sphero_rsa::TWO_PI
) {
    if (g.kind == GeometryKind::PolarFourier) {
        throw std::invalid_argument(
            "continuous PolarFourier geometry '" + g.id +
            "' cannot be converted to ArcBody ShapeDef (never silently discretized); "
            "use to_particles_fourier_geom() or run_particles_task()");
    }
    if (!g.fits_particles_cpu()) {
        throw std::invalid_argument(
            "geometry '" + g.id + "' exceeds CPU particles capacity (MAX_ARCS=" +
            std::to_string(kParticlesMaxCompiledArcs) + ") or is a multi-primitive union; use rsa_atlas.hpp");
    }
    switch (g.kind) {
        case GeometryKind::Disk:
            return sphero_rsa::build_disk_hull_shape(g.id, {{0.0, 0.0, 1.0}}, requested_period);
        case GeometryKind::Ellipse:
            return sphero_rsa::build_ellipse_shape(g.id, g.ellipse_ar, requested_period);
        case GeometryKind::Polygon: {
            std::vector<std::array<double, 3>> disks;
            disks.reserve(g.vertices.size());
            for (const auto& v : g.vertices) disks.push_back({v.x, v.y, 0.0});
            return sphero_rsa::build_disk_hull_shape(g.id, disks, requested_period);
        }
        case GeometryKind::Spheropolygon: {
            std::vector<std::array<double, 3>> disks;
            disks.reserve(g.vertices.size());
            for (const auto& v : g.vertices) disks.push_back({v.x, v.y, g.rounding_r});
            return sphero_rsa::build_disk_hull_shape(g.id, disks, requested_period);
        }
        case GeometryKind::DiskHull: {
            std::vector<std::array<double, 3>> disks;
            disks.reserve(g.disks.size());
            for (const auto& d : g.disks) disks.push_back({d.x, d.y, d.r});
            return sphero_rsa::build_disk_hull_shape(g.id, disks, requested_period);
        }
        case GeometryKind::ArcSpline: {
            std::vector<sphero_rsa::RawArc> raw;
            raw.reserve(g.arcs.size());
            for (const auto& a : g.arcs) raw.push_back({a.cx, a.cy, a.r, a.a0, a.a1});
            return sphero_rsa::finalize_arc_body(g.id, std::move(raw), requested_period);
        }
        case GeometryKind::PrimitiveUnion:
        case GeometryKind::PolarFourier:
            break;
    }
    throw std::invalid_argument("unsupported geometry kind for sphero_rsa");
}

// Opt-in symmetry-folding helper: passes g.verified_atlas_theta_period() ONLY when exact
// C4 or C2 dyadic symmetry was proven bit-identically on the actual compiled geometry.
inline sphero_rsa::ShapeDef to_particles_shape_folded(const ParticleGeometry& g) {
    return to_particles_shape(g, g.verified_atlas_theta_period());
}

// Unified runner: dispatches BOTH native ShapeDef geometries and continuous PolarFourier
// through the exact same sphero_rsa::run_rsa_engine Monte Carlo + voxel-elimination core.
inline sphero_rsa::SimResult run_particles_task(
    const ParticleGeometry& g,
    const sphero_rsa::SimTask& task,
    std::optional<double> requested_period = std::nullopt
) {
    if (g.kind == GeometryKind::PolarFourier) {
        const auto fg = to_particles_fourier_geom(g, requested_period);
        return sphero_rsa::run_rsa_engine(fg, task);
    }
    if (g.kind == GeometryKind::Ellipse) {
        const auto sh = sphero_rsa::build_ellipse_shape(g.id, g.ellipse_ar, requested_period);
        return sphero_rsa::run_single_task(sh, task);
    }
    const double per = requested_period.has_value() ? *requested_period : sphero_rsa::TWO_PI;
    const auto sh = to_particles_shape(g, per);
    return sphero_rsa::run_single_task(sh, task);
}

// ============================================================================
// Unified Particles CLI Dispatch (Native ShapeDef + Continuous "polar_fourier")
// ============================================================================

using ParticlesAnyShape = std::variant<sphero_rsa::ShapeDef, PolarFourierRsaGeom>;

inline PolarFourierRsaGeom parse_polar_fourier_json(const sphero_rsa::JsonValue& j) {
    const std::string id = j.at("id").as_string();
    double a0 = 0.0;
    if (const auto* pa0 = j.find("a0")) a0 = pa0->as_double();
    else if (const auto* pr0 = j.find("r0")) a0 = pr0->as_double();
    else throw std::runtime_error("polar_fourier shape '" + id + "' requires 'a0' (or 'r0')");
    std::vector<rsa_fourier::PolarMode> modes;
    if (const auto* mj = j.find("modes")) {
        for (const auto& item : mj->as_array()) {
            const auto& arr = item.as_array();
            if (arr.size() != 3) {
                throw std::runtime_error("polar_fourier mode must be [k, a_k, b_k]");
            }
            modes.push_back(rsa_fourier::PolarMode{
                static_cast<int>(arr[0].as_int64()),
                arr[1].as_double(),
                arr[2].as_double()
            });
        }
    }
    const bool norm = j.find("normalize_area") ? j.at("normalize_area").as_bool() : true;
    std::optional<double> req_per = std::nullopt;
    if (const auto* tp = j.find("theta_period")) req_per = tp->as_double();
    return make_polar_fourier_rsa_geom(
        rsa_fourier::make_polar_fourier_shape(id, a0, modes, norm), req_per);
}

inline ParticlesAnyShape parse_particles_any_shape(const sphero_rsa::JsonValue& j) {
    if (j.at("kind").as_string() == "polar_fourier") {
        return parse_polar_fourier_json(j);
    }
    return sphero_rsa::parse_shape(j);
}

inline double polar_fourier_perimeter(const rsa_fourier::PolarFourierShape& sh) noexcept {
    const int n = std::max(512, 64 * std::max(1, sh.max_k));
    const double h = sphero_rsa::TWO_PI / static_cast<double>(n);
    double perim = 0.0;
    for (int i = 0; i < n; ++i) {
        double r, dr, d2r;
        sh.eval_r_dr_d2r(i * h, r, dr, d2r);
        perim += std::hypot(r, dr) * h;
    }
    return perim;
}

inline sphero_rsa::JsonValue particles_shape_meta_json(const ParticlesAnyShape& any_sh) {
    using sphero_rsa::JsonValue;
    std::map<std::string, JsonValue> m;
    if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&any_sh)) {
        m["id"] = JsonValue::make_string(sd->id);
        m["area"] = JsonValue::make_double(sd->area);
        m["perimeter"] = JsonValue::make_double(sd->perimeter);
        m["vex_exact"] = JsonValue::make_double(sd->vex_exact);
        m["r_max"] = JsonValue::make_double(sd->r_max);
        m["r_in"] = JsonValue::make_double(sd->r_in);
        m["theta_period"] = JsonValue::make_double(sd->theta_period);
        m["n_arcs"] = JsonValue::make_int(sd->M);
    } else {
        const auto& fg = std::get<PolarFourierRsaGeom>(any_sh);
        const double perim = polar_fourier_perimeter(fg.shape);
        m["id"] = JsonValue::make_string(fg.shape.id);
        m["kind"] = JsonValue::make_string("polar_fourier");
        m["area"] = JsonValue::make_double(fg.shape.area);
        m["perimeter"] = JsonValue::make_double(perim);
        m["r_max"] = JsonValue::make_double(fg.r_max());
        m["r_in"] = JsonValue::make_double(fg.r_in());
        m["theta_period"] = JsonValue::make_double(fg.theta_period());
        m["symmetry_order"] = JsonValue::make_int(fg.shape.symmetry_order);
        const char* cvx = (fg.shape.convexity == rsa_fourier::ConvexityStatus::StrictlyConvex)
            ? "strictly_convex"
            : ((fg.shape.convexity == rsa_fourier::ConvexityStatus::StrictlyNonconvex)
                ? "strictly_nonconvex"
                : "boundary_or_flat");
        m["convexity"] = JsonValue::make_string(cvx);
        m["n_modes"] = JsonValue::make_int(static_cast<long long>(fg.shape.modes.size()));
    }
    return JsonValue::make_object(std::move(m));
}

inline int cmd_particles_inspect_shapes(const std::string& cfg_path, const std::string& out_path) {
    using sphero_rsa::JsonValue;
    JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    int n_pts = cfg.find("n_boundary_pts") ? static_cast<int>(cfg.at("n_boundary_pts").as_int64()) : 360;
    std::vector<JsonValue> results;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ParticlesAnyShape any_sh = parse_particles_any_shape(sj);
        JsonValue meta = particles_shape_meta_json(any_sh);
        if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&any_sh)) {
            meta.obj_val["boundary"] = sphero_rsa::sample_shape_boundary_json(*sd, n_pts);
        } else {
            const auto& fg = std::get<PolarFourierRsaGeom>(any_sh);
            std::vector<JsonValue> pts;
            pts.reserve(static_cast<size_t>(n_pts));
            for (int k = 0; k < n_pts; ++k) {
                const double phi = sphero_rsa::TWO_PI * k / n_pts;
                const auto p = fg.shape.boundary_point(phi);
                pts.push_back(JsonValue::make_array({
                    JsonValue::make_double(p.x), JsonValue::make_double(p.y)
                }));
            }
            meta.obj_val["boundary"] = JsonValue::make_array(std::move(pts));
        }
        results.push_back(std::move(meta));
    }
    std::map<std::string, JsonValue> root;
    root["shapes"] = JsonValue::make_array(std::move(results));
    sphero_rsa::write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_particles_test_pairs(const std::string& cfg_path, const std::string& out_path) {
    using sphero_rsa::JsonValue;
    JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    std::map<std::string, ParticlesAnyShape> smap;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ParticlesAnyShape sh = parse_particles_any_shape(sj);
        const std::string id = sj.at("id").as_string();
        smap.emplace(id, std::move(sh));
    }
    std::vector<JsonValue> out_pairs;
    for (const auto& pj : cfg.at("pairs").as_array()) {
        const auto& any_sh = smap.at(pj.at("shape_id").as_string());
        const double x1 = pj.at("x1").as_double();
        const double y1 = pj.at("y1").as_double();
        const double t1 = pj.at("t1").as_double();
        const double x2 = pj.at("x2").as_double();
        const double y2 = pj.at("y2").as_double();
        const double t2 = pj.at("t2").as_double();
        const double dx = x2 - x1;
        const double dy = y2 - y1;
        const double c1 = std::cos(t1), s1 = std::sin(t1);
        const double c2 = std::cos(t2), s2 = std::sin(t2);
        std::map<std::string, JsonValue> row;
        if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&any_sh)) {
            const bool ov = sphero_rsa::shapes_overlap(*sd, dx, dy, t1, c1, s1, t2, c2, s2);
            const double pd = (sd->kind == sphero_rsa::BodyKind::Ellipse)
                ? (1.0 - sphero_rsa::ellipse_pw_contact(dx, dy, c1, s1, c2, s2, sd->ell_a2, sd->ell_b2))
                : sphero_rsa::arc_body_min_support_sum(*sd, dx, dy, t1, c1, s1, t2, c2, s2, -1e9);
            row["verdict"] = JsonValue::make_string(ov ? "Overlap" : "Disjoint");
            row["overlap"] = JsonValue::make_bool(ov);
            row["undecided"] = JsonValue::make_bool(false);
            row["pd"] = JsonValue::make_double(pd);
        } else {
            const auto& fg = std::get<PolarFourierRsaGeom>(any_sh);
            const auto cr = rsa_fourier::collide_polar_fourier(
                fg.shape, {0.0, 0.0, t1}, fg.shape, {dx, dy, t2}, fg.strict_opt);
            const char* vname = (cr.verdict == rsa_fourier::Verdict::Overlap)
                ? "Overlap"
                : ((cr.verdict == rsa_fourier::Verdict::Disjoint) ? "Disjoint" : "Undecided");
            row["verdict"] = JsonValue::make_string(vname);
            row["overlap"] = JsonValue::make_bool(cr.verdict == rsa_fourier::Verdict::Overlap);
            row["undecided"] = JsonValue::make_bool(cr.verdict == rsa_fourier::Verdict::Undecided);
            row["max_f_lo"] = JsonValue::make_double(cr.max_f_enclosure.lo);
            row["max_f_hi"] = JsonValue::make_double(cr.max_f_enclosure.hi);
        }
        out_pairs.push_back(JsonValue::make_object(std::move(row)));
    }
    std::map<std::string, JsonValue> root;
    root["results"] = JsonValue::make_array(std::move(out_pairs));
    sphero_rsa::write_json_file(out_path, JsonValue::make_object(std::move(root)));
    return 0;
}

inline int cmd_particles_run_batch(const std::string& cfg_path, const std::string& out_path, int req_workers) {
    int workers = sphero_rsa::clamp_workers(req_workers);
    omp_set_num_threads(workers);

    const sphero_rsa::JsonValue cfg = sphero_rsa::parse_json_file(cfg_path);
    std::map<std::string, ParticlesAnyShape> smap;
    std::vector<sphero_rsa::JsonValue> shape_meta;
    for (const auto& sj : cfg.at("shapes").as_array()) {
        ParticlesAnyShape sh = parse_particles_any_shape(sj);
        shape_meta.push_back(particles_shape_meta_json(sh));
        smap.emplace(sj.at("id").as_string(), std::move(sh));
    }

    const std::vector<sphero_rsa::SimTask> tasks = sphero_rsa::parse_tasks_json(cfg);
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<sphero_rsa::SimResult> results(n_tasks);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int i = 0; i < n_tasks; ++i) {
        const auto& any_sh = smap.at(tasks[i].shape_id);
        if (const auto* sd = std::get_if<sphero_rsa::ShapeDef>(&any_sh)) {
            results[i] = sphero_rsa::run_single_task(*sd, tasks[i]);
        } else {
            const auto& fg = std::get<PolarFourierRsaGeom>(any_sh);
            results[i] = sphero_rsa::run_rsa_engine(fg, tasks[i]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double batch_wall = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());

    (void)sphero_rsa::write_batch_report_json(out_path, workers, batch_wall, std::move(shape_meta), results);
    return 0;
}

} // namespace rsa_input
