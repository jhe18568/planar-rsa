#pragma once

// Geometry operations used by the adaptive sampler. A point collision
// test and a proof that all poses in a cell overlap have different
// contracts. A failed proof always leaves the cell available for sampling.
// The adapters reuse the existing convex, union and polar Fourier inputs.

#include "multi_owner_cover.hpp"
#include "physics.hpp"
#include "spatial_index.hpp"

#include "../../include/rsa_particles.hpp"
#include "../atlas/detail/shape_contact.hpp"
#include "../atlas/detail/voxel_cover.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rf {

// ============================================================================
// 1. ShapeDefAdapter (Polygon, Spheropolygon, DiskHull, ArcSpline, Ellipse)
// ============================================================================
struct ShapeDefAdapter {
    sphero_rsa::ShapeDef sh;
    ArcBodyPolyCover poly_cover;
    PieceHalfspaceCover piece_escape_cover;
    EllipseRollingBallCover ell_cover;
    std::vector<CertifiedBall> empty_balls;

    explicit ShapeDefAdapter(sphero_rsa::ShapeDef s) : sh(std::move(s)) {
        if (sh.kind == sphero_rsa::BodyKind::ArcBody) {
            poly_cover.init_from_shapedef(sh);
            if (poly_cover.enabled) {
                piece_escape_cover.init_from_union_shape(poly_cover.poly_sh);
            }
        } else {
            ell_cover.init_from_ellipse(sh);
        }
    }

    struct PlacedPose {
        double x = 0.0, y = 0.0, theta = 0.0, ct = 1.0, st = 0.0;
    };

    struct ProbeState {
        double x = 0.0, y = 0.0, theta = 0.0, ct = 1.0, st = 0.0;
        bool trig_ready = false;
    };

    const std::string& id() const noexcept { return sh.id; }
    double r_max() const noexcept { return sh.r_max; }
    double r_core_max() const noexcept { return sh.r_max; }
    double r_in() const noexcept { return sh.r_in; }
    double theta_period() const noexcept { return sh.theta_period; }
    bool is_centered_disk() const noexcept { return sh.is_centered_disk; }
    bool is_extreme_scale() const noexcept { return !(sh.r_max > 1e-6 && sh.r_max < 1e6); }

    void on_solver_init(double /*L*/, int /*max_levels*/) {}

    double default_prefill_tau(double L) const noexcept {
        return (L >= 10.0) ? 24.0 : 0.0;
    }

    bool sweep_initial_grid(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        int nx, int nt, double dx, double dt, double center_guard,
        std::vector<uint32_t>& out_killed_mask
    ) const {
        if (sh.kind == sphero_rsa::BodyKind::ArcBody && poly_cover.enabled && poly_cover.exact_body) {
            return sweep_sharp_poly_initial_grid(
                poly_cover.poly_sh, grid, placed,
                [this](const PlacedPose& o, nonconvex_rsa::RotatedTemplate& scratch) -> const nonconvex_rsa::RotatedTemplate& {
                    nonconvex_rsa::build_rotated_template(poly_cover.poly_sh, o.ct, o.st, scratch);
                    return scratch;
                },
                nx, nt, dx, dt, center_guard, out_killed_mask);
        }
        return false;
    }

    const std::vector<CertifiedBall>& full_angle_balls() const noexcept { return empty_balls; }

    PlacedPose make_placed(double x, double y, double theta) const noexcept {
        return PlacedPose{x, y, theta, std::cos(theta), std::sin(theta)};
    }

    void init_probe(double x, double y, double theta, ProbeState& pr) const noexcept {
        pr.x = x; pr.y = y; pr.theta = theta;
        pr.trig_ready = sh.is_centered_disk;
        if (pr.trig_ready) { pr.ct = 1.0; pr.st = 0.0; }
    }

    PlacedPose finalize_probe(ProbeState& pr) const noexcept {
        if (!pr.trig_ready) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            pr.trig_ready = true;
        }
        return PlacedPose{pr.x, pr.y, pr.theta, pr.ct, pr.st};
    }

    PairVerdict collide_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const noexcept {
        return sphero_rsa::ShapeDefGeom{sh}.collide_pair(
            dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
    }

    PairVerdict collide_probe(ProbeState& pr, const PlacedPose& p, double dx, double dy) const noexcept {
        const double d2 = dx * dx + dy * dy;
        const double rmax2 = 2.0 * sh.r_max;
        if (d2 >= rmax2 * rmax2) return PairVerdict::Disjoint;
        const double rin2 = 2.0 * sh.r_in;
        if (d2 < rin2 * rin2) return PairVerdict::Overlap;
        if (!pr.trig_ready) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            pr.trig_ready = true;
        }
        return sphero_rsa::shapes_overlap(sh, dx, dy, pr.theta, pr.ct, pr.st, p.theta, p.ct, p.st)
            ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }

    PairVerdict collide_self_image(ProbeState& pr, double dx, double dy) const noexcept {
        const double d2 = dx * dx + dy * dy;
        const double rmax2 = 2.0 * sh.r_max;
        if (d2 >= rmax2 * rmax2) return PairVerdict::Disjoint;
        const double rin2 = 2.0 * sh.r_in;
        if (d2 < rin2 * rin2) return PairVerdict::Overlap;
        if (!pr.trig_ready) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            pr.trig_ready = true;
        }
        return sphero_rsa::shapes_overlap(sh, dx, dy, pr.theta, pr.ct, pr.st, pr.theta, pr.ct, pr.st)
            ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }

    bool can_kill_level(double /*hx*/, double /*hy*/, double /*ht*/, double delta_safe) const noexcept {
        return delta_safe < 2.0 * sh.r_max;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double /*xc*/, double /*yc*/,
        double tc, double c_t, double s_t,
        const PlacedPose& p,
        double /*hx*/, double /*hy*/, double /*ht*/,
        double delta_safe, double /*center_guard*/,
        int /*lt*/, uint32_t /*t_idx*/, double /*L*/
    ) const noexcept {
        return sphero_rsa::particle_eliminates_voxel(
            sh, dx, dy, tc, c_t, s_t, p.theta, p.ct, p.st, delta_safe);
    }

    bool corner_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int /*lt*/, uint32_t /*t_idx*/
    ) const noexcept {
        return shapedef_corner_owner_covers(
            sh, grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
    }

    bool fast_two_owner_covers(
        const PeriodicNeighborGrid& grid,
        const PlacedPose& pa, const PlacedPose& pb,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int /*lt*/, uint32_t /*t_idx*/
    ) const noexcept {
        if (sh.kind == sphero_rsa::BodyKind::ArcBody) {
            return piece_escape_cover.blocks_voxel_pair(
                grid, pa, pb, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
        }
        return false;
    }

    bool multi_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int /*lt*/, uint32_t /*t_idx*/
    ) const {
        if (sh.kind == sphero_rsa::BodyKind::ArcBody) {
            if (piece_escape_cover.blocks_voxel(
                    grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard)) {
                return true;
            }
            return poly_cover.multi_owner_covers(
                grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
        }
        return ell_cover.multi_owner_covers(
            grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
    }

    PairAuditResult audit_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const noexcept {
        return sphero_rsa::ShapeDefGeom{sh}.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
    }
};

// ============================================================================
// 2. UnionShapeAdapter (Non-Convex Unions: Arrow, Dimer, Compound Polygons)
// ============================================================================
struct UnionShapeAdapter {
    nonconvex_rsa::UnionShape sh;
    static constexpr int kMaxCachedTLevel = 10; // up to 2^10 = 1024 cached templates & chords

    std::vector<CertifiedBall> balls;
    PieceHalfspaceCover piece_escape_cover;
    double ball_slack = 1e-12;

    // Flat per-primitive delta buffers + 1-entry memoization (eliminates redundant hypot+Taylor!)
    mutable std::vector<double> scratch_delta_;
    mutable std::vector<double> scratch_cl_min_;
    mutable double last_hx_ = -1.0, last_hy_ = -1.0, last_ht_ = -1.0, last_cg_ = -1.0;
    mutable double last_cie2_ = -1.0;
    mutable nonconvex_rsa::RotatedTemplate scratch_tpl_;
    mutable std::vector<BallChord> scratch_chords_;

    // Lazy (lt, t_idx) caches for lt <= kMaxCachedTLevel
    mutable std::vector<std::unique_ptr<nonconvex_rsa::RotatedTemplate>> tpl_cache_;
    mutable std::vector<std::vector<BallChord>> chord_cache_;
    mutable std::vector<uint8_t> chord_ready_;

    // Direct-mapped 256-slot cache for deep lt > kMaxCachedTLevel templates (keyed by tc bits)
    struct DeepTplSlot {
        uint64_t tc_bits = ~0ULL;
        bool valid = false;
        nonconvex_rsa::RotatedTemplate tpl;
    };
    mutable std::array<DeepTplSlot, 256> deep_tpl_cache_{};

    explicit UnionShapeAdapter(nonconvex_rsa::UnionShape s) : sh(std::move(s)) {
        const size_t n_slots = 1ULL << (kMaxCachedTLevel + 1);
        tpl_cache_.resize(n_slots);
        chord_cache_.resize(n_slots);
        chord_ready_.assign(n_slots, 0);
        scratch_delta_.resize(sh.prims.size());
        if (sh.use_clusters) scratch_cl_min_.resize(sh.clusters.size());
    }

    UnionShapeAdapter(const UnionShapeAdapter& o)
        : sh(o.sh), balls(o.balls), piece_escape_cover(o.piece_escape_cover), ball_slack(o.ball_slack) {
        const size_t n_slots = 1ULL << (kMaxCachedTLevel + 1);
        tpl_cache_.resize(n_slots);
        chord_cache_.resize(n_slots);
        chord_ready_.assign(n_slots, 0);
        scratch_delta_.resize(sh.prims.size());
        if (sh.use_clusters) scratch_cl_min_.resize(sh.clusters.size());
    }
    UnionShapeAdapter(UnionShapeAdapter&&) noexcept = default;
    UnionShapeAdapter& operator=(UnionShapeAdapter&&) noexcept = default;

    using PlacedPose = nonconvex_rsa::PlacedParticle;

    struct ProbeState {
        double x = 0.0, y = 0.0, theta = 0.0, ct = 1.0, st = 0.0;
        bool tpl_built = false;
        nonconvex_rsa::RotatedTemplate rot_tpl;
    };

    const std::string& id() const noexcept { return sh.id; }
    double r_max() const noexcept { return sh.r_max; }
    double r_core_max() const noexcept { return sh.r_core_max; }
    double r_in() const noexcept { return sh.r_in; }
    double theta_period() const noexcept { return sh.theta_period; }
    bool is_centered_disk() const noexcept { return false; }
    bool is_extreme_scale() const noexcept { return sh.extreme_scale || !(sh.r_max > 1e-6 && sh.r_max < 1e6); }

    void on_solver_init(double L, int max_levels) {
        // Build exact certified inscribed material balls (identical to Atlas GlobalBallCover!)
        balls.clear();
        ball_slack = (1.0 + L + sh.r_max) * (512.0 + 8.0 * static_cast<double>(max_levels)) *
                     std::numeric_limits<double>::epsilon();
        if (!sh.extreme_scale && sh.prims.size() <= 64 && sh.r_max >= 1e-6 && sh.r_max <= 1e6) {
            for (auto k : sh.cluster_order) {
                const auto& a = sh.prims.at(k);
                if (a.r_in_bc > ball_slack) {
                    balls.push_back(CertifiedBall{a.bc.x, a.bc.y, a.r_in_bc, std::hypot(a.bc.x, a.bc.y), 0.0});
                }
            }
            if (!balls.empty()) {
                compute_ball_full_angle_rho2(balls, sh.r_max, ball_slack);
            }
        }
        std::fill(chord_ready_.begin(), chord_ready_.end(), uint8_t{0});
        piece_escape_cover.init_from_union_shape(sh);
    }

    double default_prefill_tau(double L) const noexcept {
        return (L >= 10.0) ? 24.0 : 0.0;
    }

    bool sweep_initial_grid(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        int nx, int nt, double dx, double dt, double center_guard,
        std::vector<uint32_t>& out_killed_mask
    ) const {
        return sweep_sharp_poly_initial_grid(
            sh, grid, placed,
            [](const PlacedPose& o, nonconvex_rsa::RotatedTemplate&) -> const nonconvex_rsa::RotatedTemplate& {
                return o.rot_tpl;
            },
            nx, nt, dx, dt, center_guard, out_killed_mask);
    }

    const std::vector<CertifiedBall>& full_angle_balls() const noexcept { return balls; }

    PlacedPose make_placed(double x, double y, double theta) const {
        PlacedPose p;
        p.x = x; p.y = y; p.theta = theta;
        p.ct = std::cos(theta); p.st = std::sin(theta);
        nonconvex_rsa::build_rotated_template(sh, p.ct, p.st, p.rot_tpl);
        return p;
    }

    void init_probe(double x, double y, double theta, ProbeState& pr) const noexcept {
        pr.x = x; pr.y = y; pr.theta = theta;
        pr.tpl_built = false;
    }

    PlacedPose finalize_probe(ProbeState& pr) const {
        if (!pr.tpl_built) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            nonconvex_rsa::build_rotated_template(sh, pr.ct, pr.st, pr.rot_tpl);
            pr.tpl_built = true;
        }
        PlacedPose p;
        p.x = pr.x; p.y = pr.y; p.theta = pr.theta; p.ct = pr.ct; p.st = pr.st;
        p.rot_tpl = pr.rot_tpl;
        return p;
    }

    PairVerdict collide_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const noexcept {
        const bool ov = nonconvex_rsa::shapes_overlap(sh, a.rot_tpl, b, {{dx, dy}, {a.x, a.y}, &b, 0.0});
        return ov ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }

    PairVerdict collide_probe(ProbeState& pr, const PlacedPose& p, double dx, double dy) const {
        const double d2 = dx * dx + dy * dy;
        const double rmax2 = 2.0 * sh.r_max;
        if (d2 >= rmax2 * rmax2) return PairVerdict::Disjoint;
        const double rin2 = 2.0 * sh.r_in;
        if (rin2 > 0.0 && d2 < rin2 * rin2) return PairVerdict::Overlap;
        if (!pr.tpl_built) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            nonconvex_rsa::build_rotated_template(sh, pr.ct, pr.st, pr.rot_tpl);
            pr.tpl_built = true;
        }
        const bool ov = nonconvex_rsa::shapes_overlap(
            sh, pr.rot_tpl, p, {{dx, dy}, {pr.x, pr.y}, &p, 0.0});
        return ov ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }

    PairVerdict collide_self_image(ProbeState& pr, double dx, double dy) const {
        const double d2 = dx * dx + dy * dy;
        const double rmax2 = 2.0 * sh.r_max;
        if (d2 >= rmax2 * rmax2) return PairVerdict::Disjoint;
        const double rin2 = 2.0 * sh.r_in;
        if (rin2 > 0.0 && d2 < rin2 * rin2) return PairVerdict::Overlap;
        if (!pr.tpl_built) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            nonconvex_rsa::build_rotated_template(sh, pr.ct, pr.st, pr.rot_tpl);
            pr.tpl_built = true;
        }
        PlacedPose self_p;
        self_p.x = pr.x; self_p.y = pr.y; self_p.theta = pr.theta;
        self_p.ct = pr.ct; self_p.st = pr.st;
        self_p.rot_tpl = pr.rot_tpl;
        const bool ov = nonconvex_rsa::shapes_overlap(
            sh, pr.rot_tpl, self_p, {{dx, dy}, {pr.x, pr.y}, &self_p, 0.0});
        return ov ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }

    bool can_kill_level(double hx, double hy, double ht, double delta_safe) const noexcept {
        const double h_xy = std::hypot(hx, hy);
        if (delta_safe < 2.0 * sh.r_max || 2.0 * sh.r_in > h_xy + sh.geom_guard) return true;
        // Material balls can kill even at coarse angles when ht < 1.5.
        return !balls.empty() && ht < 1.5;
    }

    const nonconvex_rsa::RotatedTemplate& get_template(
        int lt, uint32_t t_idx, double tc, double c_t, double s_t
    ) const {
        if (lt >= 0 && lt <= kMaxCachedTLevel) {
            const size_t slot = (1ULL << lt) + static_cast<size_t>(t_idx);
            if (!tpl_cache_[slot]) {
                auto ptr = std::make_unique<nonconvex_rsa::RotatedTemplate>();
                nonconvex_rsa::build_rotated_template(sh, c_t, s_t, *ptr);
                tpl_cache_[slot] = std::move(ptr);
            }
            return *tpl_cache_[slot];
        }
        const uint64_t bits = std::bit_cast<uint64_t>(tc);
        auto& ds = deep_tpl_cache_[(bits ^ (bits >> 17) ^ (bits >> 37)) & 255u];
        if (!ds.valid || ds.tc_bits != bits) {
            nonconvex_rsa::build_rotated_template(sh, c_t, s_t, ds.tpl);
            ds.tc_bits = bits;
            ds.valid = true;
        }
        return ds.tpl;
    }

    const std::vector<BallChord>& get_chords(int lt, uint32_t t_idx, double tc, double ht) const {
        if (lt >= 0 && lt <= kMaxCachedTLevel) {
            const size_t slot = (1ULL << lt) + static_cast<size_t>(t_idx);
            if (!chord_ready_[slot]) {
                build_ball_chords(balls, tc, ht, ball_slack, chord_cache_[slot]);
                chord_ready_[slot] = 1;
            }
            return chord_cache_[slot];
        }
        build_ball_chords(balls, tc, ht, ball_slack, scratch_chords_);
        return scratch_chords_;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double xc, double yc,
        double tc, double c_t, double s_t,
        const PlacedPose& p,
        double hx, double hy, double ht,
        double /*delta_safe*/, double center_guard,
        int lt, uint32_t t_idx, double L
    ) const {
        // 1. Ultra-fast 6-FLOP inscribed material-ball chord check.
        if (!balls.empty() && ht < 1.5) {
            const auto& ch = get_chords(lt, t_idx, tc, ht);
            if (balls_kill_voxel_single(balls, ch, dx, dy, p.ct, p.st, hx, hy)) return true;
        }
        // 2. Full exact conservative per-primitive penetration-depth check (memoized delta!)
        const auto& tpl = get_template(lt, t_idx, tc, c_t, s_t);
        if (hx != last_hx_ || hy != last_hy_ || ht != last_ht_ || center_guard != last_cg_) {
            last_cie2_ = nonconvex_rsa::fill_delta_safe_array(
                sh, hx, hy, ht, scratch_delta_, scratch_cl_min_, center_guard);
            last_hx_ = hx;
            last_hy_ = hy;
            last_ht_ = ht;
            last_cg_ = center_guard;
        }
        const double* cl_ptr = sh.use_clusters ? scratch_cl_min_.data() : nullptr;
        return nonconvex_rsa::particle_eliminates_voxel(
            sh, tpl, p, {{dx, dy}, {xc, yc}, &p, L},
            scratch_delta_.data(), cl_ptr, last_cie2_);
    }

    bool fast_two_owner_covers(
        const PeriodicNeighborGrid& grid,
        const PlacedPose& pa, const PlacedPose& pb,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int /*lt*/, uint32_t /*t_idx*/
    ) const noexcept {
        return piece_escape_cover.blocks_voxel_pair(
            grid, pa, pb, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
    }

    // 4-Corner spatial convexity certificate (reuses Atlas's proven prim_pd_gt / disk_gt / cap_gt!)
    bool corner_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int lt, uint32_t t_idx
    ) const {
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0)) return false;
        const double inf = std::numeric_limits<double>::infinity();
        const double xs[2] = {std::nextafter(xc - hx, -inf), std::nextafter(xc + hx, inf)};
        const double ys[2] = {std::nextafter(yc - hy, -inf), std::nextafter(yc + hy, inf)};
        if (!std::isfinite(xs[0]) || !std::isfinite(xs[1]) ||
            !std::isfinite(ys[0]) || !std::isfinite(ys[1])) return false;

        const auto& probe = get_template(lt, t_idx, tc, c_t, s_t);
        const size_t m = sh.prims.size();
        const double ht_clamped = std::min(ht, 2.0);
        double prim_delta_buf[16];
        std::vector<double> prim_delta_vec;
        double* prim_delta = prim_delta_buf;
        if (m > 16) {
            prim_delta_vec.resize(m);
            prim_delta = prim_delta_vec.data();
        }
        for (size_t i = 0; i < m; ++i) {
            const double sweep = sh.prims[sh.cluster_order[i]].r_core * ht_clamped;
            const double d = sweep + center_guard + sh.geom_guard;
            prim_delta[i] = d + nonconvex_rsa::roundoff(d);
        }
        const auto nearest_img = [&](double d) noexcept -> int {
            return (d > grid.half_L()) ? -1 : ((d < -grid.half_L()) ? 1 : 0);
        };

        for (int pid : nbs) {
            const auto& p = placed[static_cast<size_t>(pid)];
            const auto& b = p.rot_tpl;
            const int ix = nearest_img(p.x - xc), iy = nearest_img(p.y - yc);
            const int lim = grid.periodic_lim();
            const int sx0 = grid.single_image() ? ix : -lim;
            const int sx1 = grid.single_image() ? ix : lim;
            const int sy0 = grid.single_image() ? iy : -lim;
            const int sy1 = grid.single_image() ? iy : lim;
            for (int sx = sx0; sx <= sx1; ++sx) {
                for (int sy = sy0; sy <= sy1; ++sy) {
                    std::array<nonconvex_rsa::PoseShift, 4> corners;
                    int k = 0;
                    for (double xk : xs) for (double yk : ys) {
                        corners[static_cast<size_t>(k++)] = {
                            {grid.image_delta(p.x, xk, sx), grid.image_delta(p.y, yk, sy)},
                            {xk, yk}, &p, grid.L()
                        };
                    }
                    auto pair_covers = [&](size_t i, size_t j, double delta) noexcept -> bool {
                        for (const auto& shift : corners) {
                            bool ok = false;
                            if (sh.all_disks) {
                                ok = nonconvex_rsa::disk_gt(
                                    {probe.rx[i], probe.ry[i]}, {b.rx[j], b.ry[j]},
                                    shift, sh.d_r[i], sh.d_r[j], delta, sh.squared_guard);
                            } else if (sh.all_capsules) {
                                ok = nonconvex_rsa::cap_gt(
                                    probe.caps[i], b.caps[j], sh.c_is_disk[i], sh.c_is_disk[j],
                                    sh.c_r[i], sh.c_r[j], sh.c_br[i], sh.c_br[j],
                                    shift, delta, sh.geom_guard, sh.squared_guard);
                            } else {
                                const auto& ma = probe.meta[i];
                                const auto& mb = b.meta[j];
                                ok = nonconvex_rsa::prim_pd_gt(
                                    ma, probe.verts.data() + ma.v_off, probe.norms.data() + ma.n_off,
                                    mb, b.verts.data() + mb.v_off, b.norms.data() + mb.n_off,
                                    shift, delta, sh.geom_guard, sh.squared_guard);
                            }
                            if (!ok) return false;
                        }
                        return true;
                    };
                    for (size_t i = 0; i < m; ++i) {
                        const double delta = prim_delta[i];
                        if (!std::isfinite(delta)) continue;
                        for (size_t j = 0; j < m; ++j) {
                            if (pair_covers(i, j, delta)) return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Multi-owner cover: fast 2-owner inscribed-ball corner mix FIRST, then full
    // Atlas Farkas-lemma multi-owner polygon + material-ball prover.
    bool multi_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int lt, uint32_t t_idx
    ) const {
        if (sh.extreme_scale || !grid.single_image()) return false;
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
              std::isfinite(hx + hy + ht + center_guard))) return false;

        // 1. Fast 2-owner concave corner-combination check via inscribed material balls
        if (!balls.empty() && ht < 1.5) {
            const auto& ch = get_chords(lt, t_idx, tc, ht);
            if (balls_kill_voxel_mixed2(balls, ch, grid, placed, nbs, xc, yc, hx, hy, ht, sh.r_max, ball_slack)) {
                return true;
            }
        }

        // 1b. Rotation-invariant pairwise vertex-escape inequality on exact material pieces
        //     (NEVER uses convex hull of non-convex body; preserves off-center offsets!)
        if (piece_escape_cover.blocks_voxel(
                grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard)) {
            return true;
        }

        // 2. Full Atlas Farkas-lemma multi-owner polygon/ball prover (up to 7 owners!)
        if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;
        const auto& probe = get_template(lt, t_idx, tc, c_t, s_t);
        std::array<nonconvex_rsa::CoverOwner, 7> owners;
        int n = 0, attempts = 0;
        const size_t m = sh.prims.size();
        const size_t groups = sh.use_clusters ? sh.clusters.size() : 1;
        const double sweep = hx + hy + ht * sh.r_core_max + center_guard;

        for (int pid : nbs) {
            const auto& b = placed[static_cast<size_t>(pid)];
            if (!nonconvex_rsa::cover_rotation_bound(b.theta, &b)) continue;
            const nonconvex_rsa::Vec2 shift{grid.min_img(b.x, xc), grid.min_img(b.y, yc)};
            for (size_t g = 0; g < groups; ++g) {
                for (size_t h = 0; h < groups; ++h) {
                    size_t a0 = 0, a1 = m, b0 = 0, b1 = m;
                    if (sh.use_clusters) {
                        const auto& ca = sh.clusters[g];
                        const auto& cb = sh.clusters[h];
                        const double reach = ca.R + cb.R + sweep;
                        const auto diff = shift + b.rot_tpl.cl_c[h] - probe.cl_c[g];
                        if (nonconvex_rsa::norm2(diff) > reach * reach) continue;
                        a0 = ca.start; a1 = a0 + ca.count;
                        b0 = cb.start; b1 = b0 + cb.count;
                    }
                    for (size_t i = a0; i < a1; ++i) {
                        nonconvex_rsa::Vec2 abuf[2];
                        const auto ca = nonconvex_rsa::cover_core(sh, probe, i, abuf);
                        for (size_t j = b0; j < b1; ++j) {
                            nonconvex_rsa::Vec2 bbuf[2];
                            const auto cb = nonconvex_rsa::cover_core(sh, b.rot_tpl, j, bbuf);
                            const double reach = ca.bound + cb.bound + sweep;
                            if (nonconvex_rsa::norm2(shift + cb.center - ca.center) > reach * reach) continue;
                            if (++attempts > 128) goto finish_union;
                            nonconvex_rsa::CoverOwner owner{};
                            bool possible = false;
                            if (ca.nv > 2 && cb.nv > 2) {
                                const auto& ma = probe.meta[i];
                                const auto& mb = b.rot_tpl.meta[j];
                                possible = nonconvex_rsa::polygon_cover_owner(
                                    sh, ma, ca.vertices, probe.norms.data() + ma.n_off,
                                    mb, cb.vertices, b.rot_tpl.norms.data() + mb.n_off,
                                    shift, hx, hy, ht, center_guard, owner);
                            } else {
                                possible = nonconvex_rsa::material_ball_owner(
                                    sh, ca, cb, shift, hx, hy, ht, center_guard, owner);
                            }
                            if (!possible) continue;
                            if (owner.count == 0) return true;
                            owners[static_cast<size_t>(n++)] = owner;
                            if (n == static_cast<int>(owners.size())) goto finish_union;
                        }
                    }
                }
            }
        }
    finish_union:
        if (n < 2) return false;
        const nonconvex_rsa::CoverPlane* chosen[7];
        int budget = 128;
        return nonconvex_rsa::all_failures_excluded(owners.data(), n, 0, chosen, budget);
    }

    PairAuditResult audit_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const noexcept {
        const double pd = nonconvex_rsa::shapes_max_pd(sh, a.rot_tpl, b, {{dx, dy}, {a.x, a.y}, &b, 0.0});
        const bool ov = nonconvex_rsa::audit_overlap(sh, a.rot_tpl, b, {{dx, dy}, {a.x, a.y}, &b, 0.0}, pd);
        return PairAuditResult{ov ? PairVerdict::Overlap : PairVerdict::Disjoint, pd};
    }
};

// ============================================================================
// 3. PolarFourierAdapter (Continuous Polar Fourier Curve r(phi), Zero Polygonization!)
// ============================================================================
struct PolarFourierAdapter {
    rsa_input::PolarFourierRsaGeom geom;
    static constexpr int kMaxCachedTLevel = 10;

    std::vector<CertifiedBall> balls;
    double ball_slack = 1e-11;
    mutable std::vector<std::vector<BallChord>> chord_cache_;
    mutable std::vector<uint8_t> chord_ready_;
    mutable std::vector<BallChord> scratch_chords_;

    explicit PolarFourierAdapter(rsa_input::PolarFourierRsaGeom g) : geom(std::move(g)) {
        const size_t n_slots = 1ULL << (kMaxCachedTLevel + 1);
        chord_cache_.resize(n_slots);
        chord_ready_.assign(n_slots, 0);
    }

    struct PlacedPose {
        double x = 0.0, y = 0.0, theta = 0.0, ct = 1.0, st = 0.0;
    };

    struct ProbeState {
        double x = 0.0, y = 0.0, theta = 0.0, ct = 1.0, st = 0.0;
        bool trig_ready = false;
    };

    const std::string& id() const noexcept { return geom.shape.id; }
    double r_max() const noexcept { return geom.r_max(); }
    double r_core_max() const noexcept { return geom.r_max(); }
    double r_in() const noexcept { return geom.r_in(); }
    double theta_period() const noexcept { return geom.theta_period(); }
    bool is_centered_disk() const noexcept { return geom.is_centered_disk(); }
    bool is_extreme_scale() const noexcept { return !(r_max() > 1e-6 && r_max() < 1e6); }

    void on_solver_init(double L, int max_levels) {
        ball_slack = (1.0 + L + r_max()) * (512.0 + 8.0 * static_cast<double>(max_levels)) *
                     std::numeric_limits<double>::epsilon();
        balls = certify_polar_fourier_balls(geom.shape, ball_slack);
        std::fill(chord_ready_.begin(), chord_ready_.end(), uint8_t{0});
    }

    double default_prefill_tau(double /*L*/) const noexcept {
        return 0.0;
    }

    bool sweep_initial_grid(
        const PeriodicNeighborGrid&, const std::vector<PlacedPose>&,
        int, int, double, double, double, std::vector<uint32_t>&
    ) const noexcept {
        return false;
    }

    const std::vector<CertifiedBall>& full_angle_balls() const noexcept { return balls; }

    PlacedPose make_placed(double x, double y, double theta) const noexcept {
        return PlacedPose{x, y, theta, std::cos(theta), std::sin(theta)};
    }

    void init_probe(double x, double y, double theta, ProbeState& pr) const noexcept {
        pr.x = x; pr.y = y; pr.theta = theta;
        pr.trig_ready = false;
    }

    PlacedPose finalize_probe(ProbeState& pr) const noexcept {
        if (!pr.trig_ready) {
            pr.ct = std::cos(pr.theta);
            pr.st = std::sin(pr.theta);
            pr.trig_ready = true;
        }
        return PlacedPose{pr.x, pr.y, pr.theta, pr.ct, pr.st};
    }

    PairVerdict collide_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const {
        return geom.collide_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
    }

    PairVerdict collide_probe(ProbeState& pr, const PlacedPose& p, double dx, double dy) const {
        return geom.collide_pair(dx, dy, pr.theta, pr.ct, pr.st, p.theta, p.ct, p.st);
    }

    PairVerdict collide_self_image(ProbeState& pr, double dx, double dy) const {
        return geom.collide_pair(dx, dy, pr.theta, pr.ct, pr.st, pr.theta, pr.ct, pr.st);
    }

    bool can_kill_level(double hx, double hy, double ht, double delta_safe) const noexcept {
        const double h_xy = std::hypot(hx, hy);
        return (delta_safe < 2.0 * r_max()) || (2.0 * r_in() > h_xy + 1e-9) || (!balls.empty() && ht < 1.5);
    }

    const std::vector<BallChord>& get_chords(int lt, uint32_t t_idx, double tc, double ht) const {
        if (lt >= 0 && lt <= kMaxCachedTLevel) {
            const size_t slot = (1ULL << lt) + static_cast<size_t>(t_idx);
            if (!chord_ready_[slot]) {
                build_ball_chords(balls, tc, ht, ball_slack, chord_cache_[slot]);
                chord_ready_[slot] = 1;
            }
            return chord_cache_[slot];
        }
        build_ball_chords(balls, tc, ht, ball_slack, scratch_chords_);
        return scratch_chords_;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double /*xc*/, double /*yc*/,
        double tc, double c_t, double s_t,
        const PlacedPose& p,
        double hx, double hy, double ht,
        double delta_safe, double /*center_guard*/,
        int lt, uint32_t t_idx, double /*L*/
    ) const {
        // 1. Fast interval-certified inscribed material-ball chord check (6 FLOPs!)
        if (!balls.empty() && ht < 1.5) {
            const auto& ch = get_chords(lt, t_idx, tc, ht);
            if (balls_kill_voxel_single(balls, ch, dx, dy, p.ct, p.st, hx, hy)) return true;
        }
        // 2. Exact continuous interval-arithmetic PolarFourier voxel exclusion
        return geom.voxel_killed_by_particle(
            dx, dy, tc, c_t, s_t, p.theta, p.ct, p.st, hx, hy, ht, delta_safe);
    }

    bool corner_owner_covers(
        const PeriodicNeighborGrid&, const std::vector<PlacedPose>&, const std::vector<int>&,
        double, double, double, double, double, double, double, double, double, int, uint32_t
    ) const noexcept {
        // PolarFourier shapes may be non-convex, so spatial 4-corner convexity is NOT assumed.
        return false;
    }

    bool fast_two_owner_covers(
        const PeriodicNeighborGrid&, const PlacedPose&, const PlacedPose&,
        double, double, double, double, double, double, double, double, double, int, uint32_t
    ) const noexcept {
        return false;
    }

    bool multi_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard,
        int lt, uint32_t t_idx
    ) const noexcept {
        if (!balls.empty() && ht < 1.5) {
            const auto& ch = get_chords(lt, t_idx, tc, ht);
            if (balls_kill_voxel_mixed2(balls, ch, grid, placed, nbs, xc, yc, hx, hy, ht, r_max(), ball_slack)) {
                return true;
            }
        }
        return certified_balls_multi_owner_covers(
            balls, r_max(), grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, center_guard);
    }

    PairAuditResult audit_pair(const PlacedPose& a, const PlacedPose& b, double dx, double dy) const {
        return geom.audit_pair(dx, dy, a.theta, a.ct, a.st, b.theta, b.ct, b.st);
    }
};

} // namespace rf
