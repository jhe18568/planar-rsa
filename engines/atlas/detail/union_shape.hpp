#pragma once

#include "union_moments.hpp"

#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nonconvex_rsa {

// ============================================================================
// Compiled UnionShape
// ============================================================================

// Prove a permutation of the primitive multiset under rotation about center.
// Half and quarter turns on centered binary coordinates use only signs and
// coordinate permutations. A tolerance is used solely to recognize nominal
// input symmetries that must be sampled over the full circle.
inline bool rotation_matches(const std::vector<Primitive>& prims, Vec2 center,
                             double ct, double st, double tolerance = 0.0) {
    std::vector<bool> used(prims.size(), false);
    for (const auto& p : prims) {
        bool matched = false;
        for (size_t j = 0; j < prims.size() && !matched; ++j) {
            const auto& q = prims[j];
            if (used[j] || p.kind != q.kind || p.r != q.r || p.nv != q.nv) continue;
            for (int shift = 0; shift < p.nv && !matched; ++shift) {
                int k = 0;
                for (; k < p.nv; ++k) {
                    Vec2 u = rot(p.v[k] - center, ct, st);
                    Vec2 w = q.v[(k + shift) % q.nv] - center;
                    if (std::abs(u.x - w.x) > tolerance || std::abs(u.y - w.y) > tolerance) break;
                    if (tolerance == 0 && (center.x != 0 || center.y != 0)) {
                        // For the translated half-turn, rounded offsets can agree
                        // when the original points are not exactly antipodal.
                        using boost::multiprecision::cpp_rational;
                        const Vec2 v = p.v[k], partner = q.v[(k + shift) % q.nv];
                        if (cpp_rational(v.x) + partner.x != 2 * cpp_rational(center.x) ||
                            cpp_rational(v.y) + partner.y != 2 * cpp_rational(center.y)) break;
                    }
                }
                matched = (k == p.nv);
            }
            if (matched) used[j] = true;
        }
        if (!matched) return false;
    }
    return true;
}

struct PrimCluster {
    Vec2 c{};
    double R = 0.0;
    uint16_t start = 0;
    uint16_t count = 0;
};

struct UnionShape {
    std::string id;
    std::vector<Primitive> prims;
    bool all_disks = false;
    bool all_capsules = false;
    bool is_centered_disk = false;
    bool use_clusters = false;
    double area = 1.0;
    double perimeter = 0.0;
    double r_max = 0.0;
    double geom_guard = 0.0;
    double squared_guard = 0.0;
    bool extreme_scale = false;
    double r_core_max = 0.0;
    double r_in = 0.0;
    double theta_period = TWO_PI;
    double requested_theta_period = TWO_PI;
    int exposed_pieces = 0;

    // Spatial cluster hierarchy (for m >= 6 primitives) + cache-contiguous ordering
    std::vector<uint16_t> cluster_order; // maps ordered slot k -> prims index
    std::vector<PrimCluster> clusters;

    // Flat disk-only cache (in cluster_order) for ultra-fast pure-disk inner loops
    std::vector<double> d_cx;
    std::vector<double> d_cy;
    std::vector<double> d_r;
    std::vector<double> d_rcore;

    // Flat capsule/disk-only cache (in cluster_order) when shape has NO Poly primitives
    // (covers pure capsules AND mixed capsule+disk shapes like L5b ring+satellite!)
    std::vector<uint8_t> c_is_disk;
    std::vector<Vec2> c_v0;
    std::vector<Vec2> c_v1;
    std::vector<Vec2> c_bc;
    std::vector<double> c_r;
    std::vector<double> c_br;

    // General packed counts (in cluster_order)
    size_t total_verts = 0;
    size_t total_norms = 0;

    void compile(bool normalize_area = true, double pre_rotate_rad = 0.0, double req_theta_period = TWO_PI) {
        if (prims.empty()) throw std::runtime_error("UnionShape has zero primitives: " + id);
        for (auto& p : prims) p.finalize();

        // Compute exact union area & centroid
        UnionMoments m0 = compute_exact_union_moments(prims);
        // For a centrally symmetric core multiset the bounding-box center is
        // also the exact union centroid. Using it preserves antipodal coordinates
        // through normalization instead of injecting integration roundoff.
        Vec2 lo = prims[0].v[0], hi = lo;
        size_t n_core_points = 0;
        for (const auto& p : prims) {
            n_core_points += p.nv;
            for (int k = 0; k < p.nv; ++k) {
                lo.x = std::min(lo.x, p.v[k].x); hi.x = std::max(hi.x, p.v[k].x);
                lo.y = std::min(lo.y, p.v[k].y); hi.y = std::max(hi.y, p.v[k].y);
            }
        }
        const Vec2 center{std::midpoint(lo.x, hi.x), std::midpoint(lo.y, hi.y)};
        if (rotation_matches(prims, center, -1.0, 0.0)) {
            m0.cx = center.x;
            m0.cy = center.y;
        }
        double scale = normalize_area ? (1.0 / std::sqrt(m0.area)) : 1.0;
        double cr = std::cos(pre_rotate_rad);
        double sr = std::sin(pre_rotate_rad);

        for (auto& p : prims) {
            for (int i = 0; i < p.nv; ++i) {
                Vec2 shifted{ (p.v[i].x - m0.cx) * scale, (p.v[i].y - m0.cy) * scale };
                p.v[i] = rot(shifted, cr, sr);
            }
            p.r *= scale;
            p.finalize();
        }

        // Recompute exact moments on normalized shape to verify |A - 1.0| < 1e-12
        UnionMoments m1 = compute_exact_union_moments(prims);
        area = m1.area;
        perimeter = m1.perimeter;
        exposed_pieces = m1.exposed_pieces;
        if (normalize_area && std::abs(area - 1.0) > 1e-12) {
            throw std::runtime_error("Unit-area normalization failed for " + id + ": area=" + std::to_string(area));
        }

        all_disks = true;
        all_capsules = true; // true iff NO Poly primitives (all Disk or Capsule, and not all_disks)
        r_max = 0.0;
        r_core_max = 0.0;
        r_in = 0.0;
        for (const auto& p : prims) {
            if (p.kind != PrimKind::Disk) all_disks = false;
            if (p.kind == PrimKind::Poly) all_capsules = false;
            r_max = std::max(r_max, p.r_outer);
            r_core_max = std::max(r_core_max, p.r_core);
            // Conservative inscribed radius around origin from any single primitive covering (0,0)
            double sd0 = signed_dist_point_prim({0.0, 0.0}, p);
            if (-sd0 > r_in) r_in = -sd0;
        }
        // Squared distances and the GJK dual bound use powers through four.
        // Outside this normal-exponent envelope use unscaled exact predicates.
        extreme_scale = r_max < 0x1p-200 || r_max > 0x1p200;
        for (const auto& p : prims) {
            if (p.r>0 && p.r<0x1p-200) extreme_scale=true;
            for (int j=1;j<=p.nv && p.nv>1;++j) {
                if (norm(p.v[j%p.nv]-p.v[j-1])<0x1p-200) extreme_scale=true;
            }
        }
        geom_guard = roundoff(r_max);
        squared_guard = roundoff(16 * r_max * r_max);
        r_in = std::max(0.0, r_in - geom_guard);
        if (all_disks) all_capsules = false;
        is_centered_disk = (prims.size() == 1 && all_disks && prims[0].v[0].x == 0.0 && prims[0].v[0].y == 0.0);

        requested_theta_period = req_theta_period;
        theta_period = TWO_PI;
        if (req_theta_period != TWO_PI) {
            double order = std::round(TWO_PI / req_theta_period);
            bool circular = std::all_of(prims.begin(), prims.end(), [](const Primitive& p) {
                return p.kind == PrimKind::Disk && p.v[0].x == 0.0 && p.v[0].y == 0.0;
            });
            if (!(req_theta_period > 0.0 && std::isfinite(order) && order >= 2.0 &&
                  order <= 0x1p53 && req_theta_period == TWO_PI / order &&
                  (circular || order <= n_core_points)))
                throw std::runtime_error("Invalid finite-order theta_period for " + id);
            const double ct = order == 2 ? -1 : order == 4 ? 0 : std::cos(req_theta_period);
            const double st = order == 2 ? 0 : order == 4 ? 1 : std::sin(req_theta_period);
            // A nonzero dyadic vector and its dyadic image determine rational
            // sine and cosine. Among finite rotations these can both be rational
            // only for orders 1, 2 and 4. Trig-generated regular n-gons may
            // approximate higher orders; reducing their domain would be unsound.
            if (circular || ((order == 2 || order == 4) && rotation_matches(prims, {}, ct, st))) {
                theta_period = req_theta_period;
            } else if (!rotation_matches(prims, {}, ct, st, 1e-9 * r_max)) {
                throw std::runtime_error("Shape " + id + " lacks requested theta_period symmetry");
            }
        }

        // Build 2-level spatial cluster hierarchy for multi-primitive shapes (m >= 8)
        const size_t m = prims.size();
        cluster_order.clear();
        clusters.clear();
        use_clusters = (m >= 8);
        if (!use_clusters) {
            cluster_order.resize(m);
            for (size_t i = 0; i < m; ++i) cluster_order[i] = static_cast<uint16_t>(i);
        } else {
            const size_t target_sz = (m <= 16) ? 4 : 5;
            std::vector<uint8_t> used(m, 0);
            size_t placed_cnt = 0;
            while (placed_cnt < m) {
                // Pick unclustered primitive farthest from origin as seed (tight outer arc groups)
                int seed = -1;
                double best_r2 = -1.0;
                for (size_t i = 0; i < m; ++i) {
                    if (!used[i]) {
                        double r2 = norm2(prims[i].bc);
                        if (r2 > best_r2) { best_r2 = r2; seed = static_cast<int>(i); }
                    }
                }
                std::vector<std::pair<double, uint16_t>> dists;
                for (size_t i = 0; i < m; ++i) {
                    if (!used[i]) {
                        dists.push_back({norm2(prims[i].bc - prims[seed].bc), static_cast<uint16_t>(i)});
                    }
                }
                std::sort(dists.begin(), dists.end());
                size_t take = std::min(target_sz, dists.size());
                // Avoid leaving a tiny trailing 1-element cluster if possible
                if (dists.size() > target_sz && dists.size() - take == 1) {
                    take = dists.size();
                }
                PrimCluster cl;
                cl.start = static_cast<uint16_t>(cluster_order.size());
                cl.count = static_cast<uint16_t>(take);
                Vec2 csum{0.0, 0.0};
                for (size_t t = 0; t < take; ++t) {
                    uint16_t idx = dists[t].second;
                    used[idx] = 1;
                    cluster_order.push_back(idx);
                    csum = csum + prims[idx].bc;
                    ++placed_cnt;
                }
                cl.c = (1.0 / static_cast<double>(take)) * csum;
                double max_R = 0.0;
                for (size_t t = 0; t < take; ++t) {
                    const auto& p = prims[cluster_order[cl.start + t]];
                    double rad = std::sqrt(norm2(p.bc - cl.c)) + p.br;
                    if (rad > max_R) max_R = rad;
                }
                cl.R = max_R + geom_guard;
                clusters.push_back(cl);
            }
        }

        d_cx.clear(); d_cy.clear(); d_r.clear(); d_rcore.clear();
        if (all_disks) {
            d_cx.reserve(m); d_cy.reserve(m); d_r.reserve(m); d_rcore.reserve(m);
            for (size_t k = 0; k < m; ++k) {
                const auto& p = prims[cluster_order[k]];
                d_cx.push_back(p.v[0].x);
                d_cy.push_back(p.v[0].y);
                d_r.push_back(p.r);
                d_rcore.push_back(p.r_core);
            }
        }

        c_is_disk.clear(); c_v0.clear(); c_v1.clear(); c_bc.clear();
        c_r.clear(); c_br.clear();
        if (all_capsules) {
            c_is_disk.reserve(m); c_v0.reserve(m); c_v1.reserve(m); c_bc.reserve(m);
            c_r.reserve(m); c_br.reserve(m);
            for (size_t k = 0; k < m; ++k) {
                const auto& p = prims[cluster_order[k]];
                bool is_d = (p.kind == PrimKind::Disk);
                c_is_disk.push_back(is_d ? 1 : 0);
                c_v0.push_back(p.v[0]);
                c_v1.push_back(p.v[is_d ? 0 : 1]);
                c_bc.push_back(p.bc);
                c_r.push_back(p.r);
                c_br.push_back(p.br);
            }
        }

        total_verts = 0;
        total_norms = 0;
        for (size_t k = 0; k < m; ++k) {
            const auto& p = prims[cluster_order[k]];
            total_verts += static_cast<size_t>(p.nv);
            if (p.kind == PrimKind::Poly) total_norms += static_cast<size_t>(p.nv);
            else if (p.kind == PrimKind::Capsule) total_norms += 2;
        }
    }
};

} // namespace nonconvex_rsa
