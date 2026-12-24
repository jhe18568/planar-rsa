#pragma once

#include "strict_barrier/json_sha256.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <gmpxx.h>
#include <limits>
#include <mpfr.h>
#include <optional>
#include <string>
#include <vector>

namespace strict_barrier {

// Outward-rounded IEEE-754 interval filter with exact MPFR conversion for rationals.
struct DInterval {
    double lo = 0.0;
    double hi = 0.0;

    static DInterval whole() noexcept {
        return {-std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()};
    }

    static DInterval from_double(double v) noexcept { return {v, v}; }

    static DInterval from_mpq(const mpq_class& q, mpfr_t tmp) {
        if (q.get_den() == 1 && mpz_fits_slong_p(q.get_num_mpz_t())) {
            long long v = mpz_get_si(q.get_num_mpz_t());
            if (v >= -(1LL << 53) && v <= (1LL << 53)) {
                double d = static_cast<double>(v);
                return {d, d};
            }
        }
        mpfr_set_q(tmp, q.get_mpq_t(), MPFR_RNDD);
        double lo_v = mpfr_get_d(tmp, MPFR_RNDD);
        mpfr_set_q(tmp, q.get_mpq_t(), MPFR_RNDU);
        double hi_v = mpfr_get_d(tmp, MPFR_RNDU);
        return {lo_v, hi_v};
    }

    static DInterval from_mpz(const mpz_class& z, mpfr_t tmp) {
        if (mpz_fits_slong_p(z.get_mpz_t())) {
            long long v = mpz_get_si(z.get_mpz_t());
            if (v >= -(1LL << 53) && v <= (1LL << 53)) {
                double d = static_cast<double>(v);
                return {d, d};
            }
        }
        mpfr_set_z(tmp, z.get_mpz_t(), MPFR_RNDD);
        double lo_v = mpfr_get_d(tmp, MPFR_RNDD);
        mpfr_set_z(tmp, z.get_mpz_t(), MPFR_RNDU);
        double hi_v = mpfr_get_d(tmp, MPFR_RNDU);
        return {lo_v, hi_v};
    }

    bool is_finite() const noexcept { return std::isfinite(lo) && std::isfinite(hi); }
    bool strictly_pos() const noexcept { return lo > 0.0; }
    bool strictly_neg() const noexcept { return hi < 0.0; }
    bool contains_zero() const noexcept { return lo <= 0.0 && hi >= 0.0; }

    DInterval operator+(const DInterval& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return whole();
        double inf_n = -std::numeric_limits<double>::infinity();
        double inf_p = std::numeric_limits<double>::infinity();
        return {std::nextafter(lo + o.lo, inf_n), std::nextafter(hi + o.hi, inf_p)};
    }

    DInterval operator-(const DInterval& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return whole();
        double inf_n = -std::numeric_limits<double>::infinity();
        double inf_p = std::numeric_limits<double>::infinity();
        return {std::nextafter(lo - o.hi, inf_n), std::nextafter(hi - o.lo, inf_p)};
    }

    DInterval operator-() const noexcept { return {-hi, -lo}; }

    DInterval operator*(const DInterval& o) const noexcept {
        if (!is_finite() || !o.is_finite()) return whole();
        double p1 = lo * o.lo;
        double p2 = lo * o.hi;
        double p3 = hi * o.lo;
        double p4 = hi * o.hi;
        double mn = std::min(std::min(p1, p2), std::min(p3, p4));
        double mx = std::max(std::max(p1, p2), std::max(p3, p4));
        double inf_n = -std::numeric_limits<double>::infinity();
        double inf_p = std::numeric_limits<double>::infinity();
        return {std::nextafter(mn, inf_n), std::nextafter(mx, inf_p)};
    }

    DInterval operator*(double s) const noexcept { return (*this) * DInterval{s, s}; }
};

struct QPoint {
    mpq_class x;
    mpq_class y;

    bool operator==(const QPoint& o) const noexcept { return x == o.x && y == o.y; }
    bool operator<(const QPoint& o) const noexcept {
        return (x < o.x) || (x == o.x && y < o.y);
    }
};

using Polygon = std::vector<QPoint>;

// Parameter box [x0, x1] x [y0, y1] x [t0, t1]
struct Box {
    mpq_class q[6];
    DInterval d[6];

    void sync_intervals(mpfr_t tmp) {
        for (int i = 0; i < 6; ++i) d[i] = DInterval::from_mpq(q[i], tmp);
    }
};

struct Image {
    Polygon a;
    Polygon q;
    mpq_class bbox[4];  // [l, r, b, t]
    DInterval dbbox[4];
};

struct SceneData {
    mpq_class period;
    std::vector<Polygon> candidate_parts;
    std::vector<Image> images;
};

// Exact GMP floor / ceil for mpq_class -> mpz_class
mpz_class floor_mpq(const mpq_class& q);
mpz_class ceil_mpq(const mpq_class& q);
mpq_class mod_period(const mpq_class& v, const mpq_class& period);

mpq_class turn_cross(const QPoint& p, const QPoint& q, const QPoint& r);
Polygon convex_hull(std::vector<QPoint> points);
std::vector<Polygon> filled_rings(const std::vector<Polygon>& rings);
std::vector<Polygon> parse_parts(const JsonValue& obj, const std::string& single_key);

// Validates field==None, spatial_period > 0, and builds candidate_parts + periodic lifts.
SceneData parse_and_lift_scene(const JsonValue& scene, int workers = 0);

// Default grid: max(1, floor(period / (4 * radius)))
mpz_class compute_default_grid_z(const mpq_class& period, const std::vector<Polygon>& cand_parts);
int64_t compute_default_grid(const mpq_class& period, const std::vector<Polygon>& cand_parts);

// Checks empty tile / builds tile image indices for arbitrary mpz_class grid.
std::optional<int64_t> index_tiles_cpp_z(
    const mpq_class& period,
    const std::vector<Image>& images,
    const mpz_class& grid_z,
    std::vector<std::vector<int>>& out_tile_indices);

std::optional<int64_t> index_tiles_cpp(
    const mpq_class& period,
    const std::vector<Image>& images,
    int64_t grid,
    std::vector<std::vector<int>>& out_tile_indices);

Box make_tile_box_z(const mpq_class& period, const mpz_class& grid_z, int64_t tile_j, mpfr_t tmp);
Box make_tile_box(const mpq_class& period, int64_t grid, int64_t tile_j, mpfr_t tmp);
std::pair<Box, Box> split_box_cpp(const Box& b, int depth, mpfr_t tmp);

// Exact convex polygon interior overlap test (SAT). Zero-area boundary grazing returns false.
bool polygons_overlap_interior_exact(const Polygon& a, const Polygon& b);

// O(N) spatial-hash zero-tolerance interior overlap check across all owners modulo torus period.
void validate_scene_zero_overlap_linear(const JsonValue& scene);

// Converts FP64 (x, y, theta_rad) poses into an exact rational scene using GMP mpq_set_d.
struct Fp64Pose {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
};
std::pair<int, mpq_class> theta_to_branch_t(double theta);
JsonValue make_rotated_owner(
    const std::vector<Polygon>& cand_parts,
    const mpq_class& x,
    const mpq_class& y,
    int branch,
    const mpq_class& t_q);
JsonValue convert_fp64_poses_to_rational_scene(
    const JsonValue& candidate_polygon_json,
    const std::vector<Fp64Pose>& poses,
    const mpq_class& period);

std::vector<Image> compute_owner_lifts_against_probes(
    const JsonValue& owner_obj,
    const std::vector<Polygon>& probes,
    const mpq_class& period,
    mpfr_t tmp);

}  // namespace strict_barrier
