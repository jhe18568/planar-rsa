#pragma once

// Replay the arrival prefix and verify the direct or isolation certificate.

#include "geometry.hpp"
#include "partition.hpp"
#include "receipt.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace {

// Replay & verify Stage 1 3-state {R, A, U} for one arm in FLINT Arb!
// Supports verifiable partial prefix ONLY when a genuine prefix cap flag fired on UNSEALED_SAFE_INTERVAL!
struct VerifiedPrefix {
    std::vector<Pose> A;
    std::vector<Pose> U;
    uint32_t n_A_in_W = 0;
    uint32_t n_U_in_W = 0;
    bool partial_cap = false;
};

VerifiedPrefix verify_stage1_prefix(
    const VerifiedShape& sh,
    const Params& params,
    const RegenRain& rrain,
    const ArmReceipt& rec
) {
    const auto& rain = rrain.pts;
    constexpr uint32_t F_PREFIX_CAPS = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5);
    const bool has_cap_flag = (rec.summary.flags & F_PREFIX_CAPS) != 0u;
    VerifiedPrefix out;
    if (rec.arrival_states.size() < rain.size()) {
        // Partial prefix permitted ONLY for UNSEALED_SAFE_INTERVAL with a verified real cap!
        require(rec.status == 3u && has_cap_flag,
                "truncated arrival_states without UNSEALED prefix-cap flag");
        out.partial_cap = true;
    } else {
        require(rec.arrival_states.size() == rain.size(),
                "arrival count mismatch between regenerated rain and receipt");
    }

    const size_t n_check = rec.arrival_states.size();
    const double cut2 = (2.0 * sh.r_max_arb + 1e-6) * (2.0 * sh.r_max_arb + 1e-6);
    uint64_t n_rej_cnt = 0;

    for (size_t i = 0; i < n_check; ++i) {
        const auto& pt = rain[i];
        const Pose p{pt.x, pt.y, pt.t_half, int(pt.chart)};
        const uint8_t cls = rec.arrival_states[i];
        if (cls == 1u) {
            // Engine marked R: MUST prove strict overlap with at least one earlier A!
            bool proved_ov = false;
            for (const auto& a : out.A) {
                const double dx = a.x - p.x, dy = a.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (certify_pair_overlap(sh, p, a, rec.delta_half)) { proved_ov = true; break; }
            }
            require(proved_ov, "Stage 1 R arrival failed Arb overlap proof against earlier A");
            ++n_rej_cnt;
        } else if (cls == 0u) {
            // Engine marked A: MUST prove M(p)+R_* <= R_out AND disjoint from ALL earlier A and U!
            g_prec = 128;
            const V2<B> cs = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(p.t_half), p.chart, B(rec.delta_half));
            require(arb_exterior_safe(sh, B(p.x), B(p.y), cs, B(0), params.R_out),
                    "Stage 1 A arrival failed Arb exterior exclusion M(p)+R_* <= R_out");
            for (const auto& a : out.A) {
                const double dx = a.x - p.x, dy = a.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                require(certify_voxels_disjoint(sh, p, B(0), B(0), a, B(0), B(0), rec.delta_half),
                        "Stage 1 A arrival failed Arb disjointness against earlier A");
            }
            for (const auto& u : out.U) {
                const double dx = u.x - p.x, dy = u.y - p.y;
                if (dx*dx + dy*dy > cut2) continue;
                require(certify_voxels_disjoint(sh, p, B(0), B(0), u, B(0), B(0), rec.delta_half),
                        "Stage 1 A arrival failed Arb disjointness against earlier U");
            }
            out.A.push_back(p);
        } else {
            require(cls == 2u, "invalid 3-state tag");
            out.U.push_back(p);
        }
    }

    if (out.partial_cap) {
        // Verify that a real engine cap was actually hit at rain[n_check]!
        bool ok_acc = false;
        if (((rec.summary.flags & (1u << 4)) != 0u) && (out.A.size() == 2048u) && (n_check < rain.size())) {
            // Confirm rain[n_check] genuinely qualifies as A (exterior-safe and disjoint from all A and U)!
            const auto& nxt = rain[n_check];
            const Pose np{nxt.x, nxt.y, nxt.t_half, int(nxt.chart)};
            g_prec = 128;
            const V2<B> ncs = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(np.t_half), np.chart, B(rec.delta_half));
            bool ok_next_a = arb_exterior_safe(sh, B(np.x), B(np.y), ncs, B(0), params.R_out);
            for (const auto& a : out.A) {
                if (!ok_next_a) break;
                const double dx = a.x - np.x, dy = a.y - np.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (!certify_voxels_disjoint(sh, np, B(0), B(0), a, B(0), B(0), rec.delta_half)) ok_next_a = false;
            }
            for (const auto& u : out.U) {
                if (!ok_next_a) break;
                const double dx = u.x - np.x, dy = u.y - np.y;
                if (dx*dx + dy*dy > cut2) continue;
                if (!certify_voxels_disjoint(sh, np, B(0), B(0), u, B(0), B(0), rec.delta_half)) ok_next_a = false;
            }
            ok_acc = ok_next_a;
        }
        const bool ok_unc  = ((rec.summary.flags & (1u << 5)) != 0u) && (out.U.size() == 24576u) && (n_check < rain.size());
        const bool ok_slab = ((rec.summary.flags & (1u << 3)) != 0u) && rrain.hit_slab_cap &&
                             (n_check == rrain.cap_prefix_len);
        require(ok_acc || ok_unc || ok_slab,
                "partial prefix did not actually hit claimed ACC/UNC/SLAB cap!");
    }

    require(out.A.size() == rec.summary.n_acc_p1, "n_acc_p1 mismatch");
    require(out.U.size() == rec.summary.n_unc_p1, "n_unc_p1 mismatch");
    require(n_rej_cnt == rec.summary.n_rej_p1, "n_rej_p1 mismatch");
    require(n_check == rec.summary.n_arrivals, "n_arrivals mismatch");

    const bool bdy_flag = (rec.status == 3u) && ((rec.summary.flags & (1u << 17)) != 0u);
    g_prec = 128;
    const B rw2 = B(params.R_W) * B(params.R_W);
    for (const auto& a : out.A) {
        const B r2 = B(a.x)*B(a.x) + B(a.y)*B(a.y);
        if (r2 <= rw2) ++out.n_A_in_W;
        else if (!(r2 > rw2)) require(bdy_flag, "Stage 1 A center ambiguous on boundary of W");
    }
    for (const auto& u : out.U) {
        const B r2 = B(u.x)*B(u.x) + B(u.y)*B(u.y);
        if (r2 <= rw2) ++out.n_U_in_W;
        else if (!(r2 > rw2)) require(bdy_flag, "Stage 1 U center ambiguous on boundary of W");
    }
    if (!bdy_flag) {
        require(out.n_A_in_W == rec.summary.n_A_in_W, "n_A_in_W mismatch");
        require(out.n_U_in_W == rec.summary.n_U_in_W, "n_U_in_W mismatch");
    }
    if (rec.status != 3u) {
        // Enforce n_U(W) == 0 for DIRECT_STRICT, ISOLATED_ACTIVE, and FINISHED_STRICT!
        require(out.n_U_in_W == 0u && rec.summary.n_U_in_W == 0u,
                "non-UNSEALED status has n_U(W) > 0!");
    }
    return out;
}

// Verify Stage 2 DIRECT_STRICT certificate in FLINT Arb!
void verify_direct_strict(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const ArmReceipt& rec
) {
    require(!rec.direct_leaves.empty(), "DIRECT_STRICT receipt has empty leaf list");
    require(pref.n_U_in_W == 0u && rec.summary.n_U_in_W == 0u, "DIRECT_STRICT has n_U(W) != 0");
    std::vector<DyadicBoxKey> keys;
    keys.reserve(rec.direct_leaves.size());
    for (const auto& l : rec.direct_leaves) {
        keys.push_back({l.ix, l.iy, l.it, l.lx, l.ly, l.lt});
        const Box3D box = make_box3d(l.ix, l.iy, l.it, l.lx, l.ly, l.lt, params.B_root, sh.is_disk);
        if (l.kind == 0u) {
            g_prec = 128;
            require(arb_box_out_of_window(box, params.R_W), "OUT_OF_WINDOW leaf intersects closed W");
        } else {
            require(l.blocker_fin == 0u && l.blocker_id < pref.A.size(), "DIRECT_STRICT blocker not in A_T1");
            require(certify_leaf_elim(sh, box, pref.A[l.blocker_id], rec.delta_half, l.kind, l.pa, l.pb),
                    "DIRECT_STRICT leaf failed Arb blocker elimination proof");
        }
    }
    // Exact dyadic partition completeness over root [-B_root, B_root]^2 x S^1 (already verified B_root >= R_W)!
    verify_dyadic_tile_partition(0u, 0u, 0u, 0u, sh.charts, keys);
    require(rec.summary.L_int == pref.n_A_in_W && rec.summary.U_int == pref.n_A_in_W,
            "DIRECT_STRICT L_int / U_int != n_A_in_W");
}

// Verify Stage 3 Isolation Theorem (Conditions 1-4) in FLINT Arb!
void verify_isolation_certificate(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const ArmReceipt& rec
) {
    const uint8_t l_xy = rec.iso_lxy;
    const uint8_t l_tile = (l_xy > 6u) ? 6u : l_xy;
    const uint32_t n_tiles_side = 1u << l_tile;
    require(rec.iso_tile_shift == uint8_t(l_xy - l_tile), "iso_tile_shift mismatch");

    std::set<std::pair<uint16_t, uint16_t>> exp_tiles;
    for (const auto& tc : rec.iso_tiles) {
        require(tc.first < n_tiles_side && tc.second < n_tiles_side, "iso tile out of range");
        require(exp_tiles.insert(tc).second, "duplicate tile in iso_tiles");
    }

    // Condition (a): EVERY tile overlapping closed W = B_{R_W}(0) MUST be in exp_tiles!
    g_prec = 128;
    for (uint32_t ty = 0; ty < n_tiles_side; ++ty) {
        for (uint32_t tx = 0; tx < n_tiles_side; ++tx) {
            const Box3D tbox = make_box3d(tx, ty, 0u, l_tile, l_tile, 0u, params.B_root, true);
            if (!arb_box_out_of_window(tbox, params.R_W)) {
                require(exp_tiles.count({uint16_t(tx), uint16_t(ty)}) > 0,
                        "tile intersecting W missing from iso_tiles!");
            }
        }
    }

    // Group all moat leaves + iso_active + iso_disjoint_surv by expanded tile & verify exact partition!
    std::map<std::pair<uint16_t, uint16_t>, std::vector<DyadicBoxKey>> by_tile;
    for (const auto& tc : exp_tiles) by_tile[tc];

    for (const auto& l : rec.iso_moat_leaves) {
        require(l.lx >= l_tile && l.ly >= l_tile, "iso moat leaf coarser than tile");
        const uint16_t tx = uint16_t(l.ix >> (l.lx - l_tile));
        const uint16_t ty = uint16_t(l.iy >> (l.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso moat leaf outside exp_tiles");
        require(l.blocker_fin == 0u && l.blocker_id < pref.A.size(), "iso moat blocker not in A_T1");
        const Box3D box = make_box3d(l.ix, l.iy, l.it, l.lx, l.ly, l.lt, params.B_root, sh.is_disk);
        require(certify_leaf_elim(sh, box, pref.A[l.blocker_id], rec.delta_half, l.kind, l.pa, l.pb),
                "iso moat leaf failed Arb blocker elimination");
        by_tile[{tx, ty}].push_back({l.ix, l.iy, l.it, l.lx, l.ly, l.lt});
    }
    for (const auto& v : rec.iso_active) {
        require(v.lx == l_xy && v.ly == l_xy && v.lt == rec.iso_lt, "iso_active voxel wrong level");
        const uint16_t tx = uint16_t(v.ix >> (v.lx - l_tile));
        const uint16_t ty = uint16_t(v.iy >> (v.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso_active voxel outside exp_tiles");
        by_tile[{tx, ty}].push_back({v.ix, v.iy, v.it, v.lx, v.ly, v.lt});
    }
    for (const auto& w : rec.iso_disjoint_surv) {
        require(w.lx == l_xy && w.ly == l_xy && w.lt == rec.iso_lt, "iso_disjoint_surv voxel wrong level");
        const uint16_t tx = uint16_t(w.ix >> (w.lx - l_tile));
        const uint16_t ty = uint16_t(w.iy >> (w.ly - l_tile));
        require(exp_tiles.count({tx, ty}) > 0, "iso_disjoint_surv voxel outside exp_tiles");
        const Box3D wbox = make_box3d(w.ix, w.iy, w.it, w.lx, w.ly, w.lt, params.B_root, sh.is_disk);
        g_prec = 128;
        require(arb_box_out_of_window(wbox, params.R_W), "iso_disjoint_surv voxel intersects W!");
        by_tile[{tx, ty}].push_back({w.ix, w.iy, w.it, w.lx, w.ly, w.lt});
    }
    for (const auto& [tc, keys] : by_tile) {
        verify_dyadic_tile_partition(tc.first, tc.second, l_tile, l_tile, sh.charts, keys);
    }

    // Condition (b)-(d): For EVERY active voxel v in C_0:
    //   1. Exterior safety M(v) + R_* <= R_out
    //   2. Every tile within 2*R_max + 2*h_xy of v is in exp_tiles (no omitted domain!)
    //   3. Certified disjoint from EVERY u in U_T1!
    //   4. Certified disjoint from EVERY w in iso_disjoint_surv!
    const double S_root = 2.0 * params.B_root;
    const double tile_side = std::ldexp(S_root, -int(l_tile));
    const double fine_h = std::ldexp(S_root, -int(l_xy));
    const double hxy_ub = fine_h * 0.7071067811865476 + 1e-12;
    const double R_reach = 2.0 * sh.r_max_arb + 2.0 * hxy_ub + 1e-6;

    for (const auto& v : rec.iso_active) {
        const Box3D vbox = make_box3d(v.ix, v.iy, v.it, v.lx, v.ly, v.lt, params.B_root, sh.is_disk);
        g_prec = 128;
        const B h1 = sqrt_b(B(vbox.hx)*B(vbox.hx) + B(vbox.hy)*B(vbox.hy));
        const B ch1 = sh.is_disk ? B(0) : half_angle_chord_b(vbox.t0, vbox.t1);
        const V2<B> cs1 = sh.is_disk ? V2<B>{B(1), B(0)} : arm_rot(B(vbox.tm), vbox.chart, B(rec.delta_half));
        const B sweep1 = h1 + B(sh.r_max_arb) * ch1;
        require(arb_exterior_safe(sh, B(vbox.xm), B(vbox.ym), cs1, sweep1, params.R_out),
                "iso_active voxel failed Arb exterior exclusion!");

        // Tile-neighborhood closure (no omitted tile can touch N(v)!)
        const int32_t tx0 = static_cast<int32_t>(std::floor((vbox.xm - R_reach + params.B_root) / tile_side));
        const int32_t tx1 = static_cast<int32_t>(std::floor((vbox.xm + R_reach + params.B_root) / tile_side));
        const int32_t ty0 = static_cast<int32_t>(std::floor((vbox.ym - R_reach + params.B_root) / tile_side));
        const int32_t ty1 = static_cast<int32_t>(std::floor((vbox.ym + R_reach + params.B_root) / tile_side));
        require(tx0 >= 0 && tx1 < int32_t(n_tiles_side) && ty0 >= 0 && ty1 < int32_t(n_tiles_side),
                "iso_active conflict neighborhood reaches outside B_root!");
        for (int32_t ty = ty0; ty <= ty1; ++ty) {
            for (int32_t tx = tx0; tx <= tx1; ++tx) {
                require(exp_tiles.count({uint16_t(tx), uint16_t(ty)}) > 0,
                        "iso_active conflict neighborhood touches unexpanded tile!");
            }
        }

        const Pose pv{vbox.xm, vbox.ym, vbox.tm, vbox.chart};
        for (const auto& u : pref.U) {
            const double dx = u.x - pv.x, dy = u.y - pv.y;
            if (dx*dx + dy*dy > (R_reach + 1e-3)*(R_reach + 1e-3)) continue;
            require(certify_voxels_disjoint(sh, pv, h1, ch1, u, B(0), B(0), rec.delta_half),
                    "iso_active voxel failed Arb disjointness from U!");
        }
        for (const auto& w : rec.iso_disjoint_surv) {
            const Box3D wbox = make_box3d(w.ix, w.iy, w.it, w.lx, w.ly, w.lt, params.B_root, sh.is_disk);
            const double dx = wbox.xm - pv.x, dy = wbox.ym - pv.y;
            if (dx*dx + dy*dy > (R_reach + 1e-3)*(R_reach + 1e-3)) continue;
            g_prec = 128;
            const B h2 = sqrt_b(B(wbox.hx)*B(wbox.hx) + B(wbox.hy)*B(wbox.hy));
            const B ch2 = sh.is_disk ? B(0) : half_angle_chord_b(wbox.t0, wbox.t1);
            const Pose pw{wbox.xm, wbox.ym, wbox.tm, wbox.chart};
            require(certify_voxels_disjoint(sh, pv, h1, ch1, pw, h2, ch2, rec.delta_half),
                    "iso_active voxel failed Arb disjointness from iso_disjoint_surv!");
        }
    }
}

} // namespace
