#pragma once

// Compile a primitive union and its cluster bounds for the device.

#if !defined(__CUDA_ARCH__)

#include "union_moments.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_voxel {

namespace detail_host {

inline bool prims_rotation_matches(const std::vector<HostPrim>& prims, Vec2 center, double ct, double st, double tol = 1e-11) {
    std::vector<bool> used(prims.size(), false);
    for (const auto& p : prims) {
        bool ok = false;
        for (size_t j = 0; j < prims.size() && !ok; ++j) {
            const auto& q = prims[j];
            if (used[j] || p.kind != q.kind || std::abs(p.r - q.r) > tol || p.nv != q.nv) continue;
            for (int shift = 0; shift < p.nv && !ok; ++shift) {
                int k = 0;
                for (; k < p.nv; ++k) {
                    const Vec2 u = v2_rot(v2_sub(p.v[k], center), ct, st);
                    const Vec2 w = v2_sub(q.v[(k + shift) % q.nv], center);
                    if (std::abs(u.x - w.x) > tol || std::abs(u.y - w.y) > tol) break;
                }
                ok = (k == p.nv);
            }
            if (ok) used[j] = true;
        }
        if (!ok) return false;
    }
    return true;
}

inline Shape2D compile_primitive_union(
    const std::string& id,
    std::vector<HostPrim> prims,
    bool normalize_area = true,
    double requested_period = VX_TWO_PI,
    bool builtin_symmetry = false
) {
    if (prims.empty() || static_cast<int>(prims.size()) > MAX_PRIMS) {
        throw std::runtime_error("Primitive count out of [1, 160] for " + id);
    }
    for (auto& p : prims) p.finalize();

    double A0 = 0.0, P0 = 0.0;
    Vec2 C0{0.0, 0.0};
    compute_union_moments(prims, A0, P0, C0);

    // Preserve exact antipodal symmetry if centrally symmetric
    Vec2 lo = prims[0].v[0], hi = lo;
    for (const auto& p : prims) {
        for (int k = 0; k < p.nv; ++k) {
            lo.x = std::min(lo.x, p.v[k].x); hi.x = std::max(hi.x, p.v[k].x);
            lo.y = std::min(lo.y, p.v[k].y); hi.y = std::max(hi.y, p.v[k].y);
        }
    }
    const Vec2 bmid{0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y)};
    if (prims_rotation_matches(prims, bmid, -1.0, 0.0, 0.0)) {
        C0 = bmid;
    }

    if (normalize_area) {
        const double sc = 1.0 / std::sqrt(A0);
        for (auto& p : prims) {
            for (int i = 0; i < p.nv; ++i) {
                p.v[i] = {(p.v[i].x - C0.x) * sc, (p.v[i].y - C0.y) * sc};
            }
            p.r *= sc;
            p.finalize();
        }
        compute_union_moments(prims, A0, P0, C0);
        if (std::abs(A0 - 1.0) > 1e-9) {
            throw std::runtime_error("Unit-area normalization failed for " + id + ": A=" + std::to_string(A0));
        }
    }

    Shape2D sh{};
    sh.mode = ShapeMode::PrimitiveUnion;
    set_shape_name(sh, id);
    const int m = static_cast<int>(prims.size());
    sh.n_prims = m;
    sh.area = A0;
    sh.perimeter = P0;
    // Santaló's formula requires convexity, which is known for a single primitive.
    sh.vex_exact = (m == 1) ? 2.0 * A0 + (P0 * P0) / VX_TWO_PI
                            : std::numeric_limits<double>::quiet_NaN();

    bool all_d = true, all_c = true;
    double rmax = 0.0, rcore_max = 0.0, rin = 0.0;
    for (const auto& p : prims) {
        if (p.kind != PrimKind::Disk) all_d = false;
        if (p.kind == PrimKind::Poly) all_c = false;
        rmax = std::max(rmax, p.r_outer);
        rcore_max = std::max(rcore_max, p.r_core);
        rsa_iv::FpuRoundUpGuard guard;
        rin = std::max(rin, p.inscribed_at({0.0, 0.0}));
    }
    sh.r_max = rmax;
    sh.r_core_max = rcore_max;
    sh.geom_guard = vx_roundoff(rmax);
    sh.squared_guard = vx_roundoff(16.0 * rmax * rmax);
    sh.r_in = rin;
    sh.all_disks = all_d ? 1 : 0;
    sh.all_capsules = (!all_d && all_c) ? 1 : 0;
    sh.is_centered_disk = (m == 1 && all_d && prims[0].v[0].x == 0.0 && prims[0].v[0].y == 0.0) ? 1 : 0;

    // Exact rotational symmetry checks (C2 / C4) and strict canonical manual theta_period validation
    sh.is_c2_symmetric = (sh.is_centered_disk || (builtin_symmetry && prims_rotation_matches(prims, {0.0, 0.0}, -1.0, 0.0, 0.0))) ? 1 : 0;
    sh.is_c4_symmetric = (sh.is_centered_disk || (builtin_symmetry && prims_rotation_matches(prims, {0.0, 0.0}, 0.0, 1.0, 0.0))) ? 1 : 0;
    if (requested_period != VX_TWO_PI) {
        if (!std::isfinite(requested_period) || !(requested_period > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for " + id);
        }
        const double order_d = std::round(VX_TWO_PI / requested_period);
        if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
              requested_period == VX_TWO_PI / order_d)) {
            throw std::runtime_error("Invalid non-canonical theta_period for " + id);
        }
        if (sh.is_centered_disk) {
            sh.theta_period = VX_TWO_PI;
        } else if (order_d == 4.0 && sh.is_c4_symmetric) {
            sh.theta_period = VX_HALF_PI;
        } else if (order_d == 2.0 && sh.is_c2_symmetric) {
            sh.theta_period = VX_PI;
        } else {
            throw std::runtime_error("PrimitiveUnion " + id + " lacks verified exact symmetry for requested theta_period");
        }
    } else if (sh.is_centered_disk) {
        sh.theta_period = VX_TWO_PI;
    } else if (sh.is_c4_symmetric) {
        sh.theta_period = VX_HALF_PI;
    } else if (sh.is_c2_symmetric) {
        sh.theta_period = VX_PI;
    } else {
        sh.theta_period = VX_TWO_PI;
    }

    // Build 2-level spatial cluster hierarchy (4-5 primitives/cluster) for m >= 8
    std::vector<int> order;
    order.reserve(m);
    sh.use_clusters = (m >= 8) ? 1 : 0;
    if (!sh.use_clusters) {
        for (int i = 0; i < m; ++i) order.push_back(i);
        sh.n_clusters = 0;
    } else {
        const size_t target_sz = (m <= 16) ? 4 : 5;
        std::vector<uint8_t> used(m, 0);
        int placed_cnt = 0;
        int cl_idx = 0;
        while (placed_cnt < m) {
            if (cl_idx >= MAX_CLUSTERS) throw std::runtime_error("Exceeded MAX_CLUSTERS");
            int seed = -1;
            double best_r2 = -1.0;
            for (int i = 0; i < m; ++i) {
                if (!used[i]) {
                    const double r2 = v2_norm2(prims[i].bc);
                    if (r2 > best_r2) { best_r2 = r2; seed = i; }
                }
            }
            std::vector<std::pair<double, int>> dists;
            for (int i = 0; i < m; ++i) {
                if (!used[i]) dists.push_back({v2_norm2(v2_sub(prims[i].bc, prims[seed].bc)), i});
            }
            std::sort(dists.begin(), dists.end());
            size_t take = std::min(target_sz, dists.size());
            if (dists.size() > target_sz && dists.size() - take == 1) take = dists.size();
            const uint16_t start = static_cast<uint16_t>(order.size());
            Vec2 csum{0.0, 0.0};
            for (size_t t = 0; t < take; ++t) {
                const int idx = dists[t].second;
                used[idx] = 1;
                order.push_back(idx);
                csum.x += prims[idx].bc.x;
                csum.y += prims[idx].bc.y;
                ++placed_cnt;
            }
            const Vec2 clc{csum.x / static_cast<double>(take), csum.y / static_cast<double>(take)};
            double max_R = 0.0;
            for (size_t t = 0; t < take; ++t) {
                const auto& p = prims[order[start + t]];
                rsa_iv::FpuRoundUpGuard guard;
                const Iv dist = rsa_iv::hypot_iv(rsa_iv::sub(Iv(p.bc.x), Iv(clc.x)),
                                                 rsa_iv::sub(Iv(p.bc.y), Iv(clc.y)));
                max_R = std::max(max_R, rsa_iv::add(dist, Iv(p.br)).hi);
            }
            sh.cl_cx[cl_idx] = clc.x;
            sh.cl_cy[cl_idx] = clc.y;
            sh.cl_R[cl_idx] = max_R;
            sh.cl_start[cl_idx] = start;
            sh.cl_count[cl_idx] = static_cast<uint16_t>(take);
            ++cl_idx;
        }
        sh.n_clusters = cl_idx;
    }

    // Pack primitives directly in cluster_order
    int v_cur = 0;
    for (int k = 0; k < m; ++k) {
        const auto& p = prims[order[k]];
        sh.prim_kind[k] = static_cast<uint8_t>(p.kind);
        sh.prim_nv[k] = static_cast<uint16_t>(p.nv);
        sh.prim_r[k] = p.r;
        sh.prim_br[k] = p.br;
        sh.prim_rin[k] = p.r_in_bc;
        sh.prim_rcore[k] = p.r_core;
        sh.prim_bcx[k] = p.bc.x;
        sh.prim_bcy[k] = p.bc.y;
        sh.prim_x0[k] = p.v[0].x;
        sh.prim_y0[k] = p.v[0].y;
        sh.prim_x1[k] = (p.nv >= 2) ? p.v[1].x : p.v[0].x;
        sh.prim_y1[k] = (p.nv >= 2) ? p.v[1].y : p.v[0].y;
        if (p.kind == PrimKind::Poly) {
            if (v_cur + p.nv > MAX_POLY_VERTS_TOTAL) throw std::runtime_error("Exceeded MAX_POLY_VERTS_TOTAL");
            sh.prim_voff[k] = static_cast<uint16_t>(v_cur);
            for (int i = 0; i < p.nv; ++i) {
                sh.poly_vx[v_cur] = p.v[i].x;
                sh.poly_vy[v_cur] = p.v[i].y;
                sh.poly_nx[v_cur] = p.n[i].x;
                sh.poly_ny[v_cur] = p.n[i].y;
                ++v_cur;
            }
        } else {
            sh.prim_voff[k] = 0;
        }
    }
    sh.n_poly_verts = v_cur;
    return sh;
}

} // namespace detail_host

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
