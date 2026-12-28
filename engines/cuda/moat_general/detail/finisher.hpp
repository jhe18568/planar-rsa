#pragma once

// Reconstruct voxel order, draws, splits and eliminations from the receipt.

#include "prefix.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

uint64_t ind_unbiased_u64_below(IndPhilox& rng, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    const uint64_t thresh = (0ULL - bound) % bound;
    while (true) {
        const uint64_t x = rng.next_u64();
        const unsigned __int128 prod = static_cast<unsigned __int128>(x) * bound;
        if (static_cast<uint64_t>(prod) >= thresh) return static_cast<uint64_t>(prod >> 64);
    }
}

bool voxel_key_less(const VoxelRec& a, const VoxelRec& b) {
    if (a.lx != b.lx) return a.lx < b.lx;
    if (a.ly != b.ly) return a.ly < b.ly;
    if (a.lt != b.lt) return a.lt < b.lt;
    if (a.it != b.it) return a.it < b.it;
    if (a.iy != b.iy) return a.iy < b.iy;
    return a.ix < b.ix;
}

void sort_voxels_canonical(std::vector<VoxelRec>& C) {
    std::sort(C.begin(), C.end(), voxel_key_less);
}

struct VerifiedFinisher {
    std::array<std::vector<Pose>, 2> fin_acc;
    std::array<uint32_t, 2> fin_in_W{0u, 0u};
};

// Zero-Trust Bit-Exact Finisher Op Replay in FLINT Arb!
//   - Canonical-sorts C at entry, before every DRAW_STEP, and before every SPLIT batch!
//   - Independently tracks consec_rej and enforces the EXACT deterministic integer SPLIT schedule!
//   - Replays BOTH FINISHED_STRICT AND ISOLATED_ACTIVE (when finisher ran) and returns independently
//     verified fin_acc & fin_in_W counts (NEVER trusting self-reported n_fin_acc_in_W!).
VerifiedFinisher verify_finisher_replay(
    uint64_t pair_id,
    uint32_t fin_stream_tag,
    const Params& params,
    std::vector<VoxelRec> C,
    const std::vector<FinOpRec>& ops,
    const VerifiedShape* sh[2],
    const VerifiedPrefix* pref[2],
    const ArmReceipt* rec[2]
) {
    if (sh[0] != nullptr && sh[1] != nullptr) {
        require(sh[0]->is_disk == sh[1]->is_disk,
                "FORBIDDEN: coupled finisher cannot mix disk and oriented shapes!");
    }
    const bool is_disk = (sh[0] != nullptr) ? sh[0]->is_disk : sh[1]->is_disk;
    VerifiedFinisher out;
    bool arm_done[2] = {sh[0] == nullptr, sh[1] == nullptr};
    uint32_t expected_step = 0u;
    uint32_t consec_rej = 0u;
    size_t op_i = 0u;

    auto consume_clear_arm = [&](int a) {
        require(op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a),
                "expected CLEAR_ARM_DONE op for sealed arm");
        ++op_i;
        const uint8_t bit = uint8_t(1u << a);
        g_prec = 128;
        size_t i = 0;
        while (i < C.size()) {
            if (C[i].mask & bit) {
                const Box3D box = make_box3d(C[i].ix, C[i].iy, C[i].it, C[i].lx, C[i].ly, C[i].lt,
                                             params.B_root, is_disk);
                require(arb_box_out_of_window(box, params.R_W),
                        "CLEAR_ARM_DONE claimed while active voxel still intersects W!");
                C[i].mask = uint8_t(C[i].mask & ~bit);
            }
            if (C[i].mask == 0u) { C[i] = C.back(); C.pop_back(); }
            else ++i;
        }
        arm_done[a] = true;
    };

    auto consume_elims_and_maybe_clear = [&](int a, bool only_newest_fin) {
        const uint8_t bit = uint8_t(1u << a);
        while (op_i < ops.size() && ops[op_i].op == 1u && ops[op_i].axis_or_arm == uint8_t(a)) {
            const auto& op = ops[op_i++];
            require(op.idx < C.size(), "ELIM_ARM idx out of bounds");
            require((C[op.idx].mask & bit) != 0u, "ELIM_ARM on inactive arm bit");
            if (only_newest_fin) {
                require(op.blocker_fin == 1u && !out.fin_acc[a].empty() &&
                        op.blocker_id == out.fin_acc[a].size() - 1u,
                        "post-accept ELIM_ARM must cite newest accepted particle");
            }
            const Pose blocker = (op.blocker_fin == 0u)
                ? (require(op.blocker_id < pref[a]->A.size(), "ELIM A id OOB"), pref[a]->A[op.blocker_id])
                : (require(op.blocker_id < out.fin_acc[a].size(), "ELIM A_fin id OOB"), out.fin_acc[a][op.blocker_id]);
            const Box3D box = make_box3d(C[op.idx].ix, C[op.idx].iy, C[op.idx].it,
                                         C[op.idx].lx, C[op.idx].ly, C[op.idx].lt, params.B_root, is_disk);
            require(certify_leaf_elim(*sh[a], box, blocker, rec[a]->delta_half, op.leaf_kind, op.pa, op.pb),
                    "Finisher ELIM_ARM witness failed FLINT Arb check!");
            C[op.idx].mask = uint8_t(C[op.idx].mask & ~bit);
            if (C[op.idx].mask == 0u) {
                C[op.idx] = C.back();
                C.pop_back();
            }
        }
        if (op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a)) {
            consume_clear_arm(a);
        }
    };

    // Initial canonical sort & optional immediate CLEAR_ARM_DONE if C already disjoint from W
    sort_voxels_canonical(C);
    for (int a = 0; a < 2; ++a) {
        if (!arm_done[a] && op_i < ops.size() && ops[op_i].op == 2u && ops[op_i].axis_or_arm == uint8_t(a)) {
            consume_clear_arm(a);
        }
    }

    bool stopped_fin_acc_cap = false;
    bool stopped_ambig_pred  = false;

    while (op_i < ops.size()) {
        require(!arm_done[0] || !arm_done[1], "unexpected finisher ops after all arms done");
        require(!C.empty(), "DRAW_STEP on empty C");
        require(expected_step < params.fin_max_steps, "finisher exceeded fin_max_steps");

        // Canonical sort C BEFORE DRAW_STEP (eliminates any dependence on voxel / ELIM order!)
        sort_voxels_canonical(C);

        const auto& dop = ops[op_i++];
        require(dop.op == 3u, "expected DRAW_STEP op (unexpected SPLIT/ELIM outside deterministic cadence!)");
        require(dop.blocker_id == expected_step, "DRAW_STEP fin_step sequence mismatch");
        ++expected_step;

        uint32_t d_min = 999u, d_max = 0u;
        for (const auto& v : C) {
            const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
            if (d < d_min) d_min = d;
            if (d > d_max) d_max = d;
        }
        require(d_max - d_min <= 48u, "finisher weight exponent spread > 48");
        std::vector<uint64_t> cum(C.size());
        uint64_t total_w = 0;
        for (size_t i = 0; i < C.size(); ++i) {
            const uint32_t d = uint32_t(C[i].lx) + uint32_t(C[i].ly) + uint32_t(C[i].lt);
            const uint64_t w = 1ULL << (d_max - d);
            require(total_w <= (~uint64_t{0} - w), "finisher cumulative weight overflow");
            total_w += w;
            cum[i] = total_w;
        }

        IndPhilox rng(params.seed_base, pair_id, fin_stream_tag, 0u, 3u, dop.blocker_id);
        const uint64_t target = ind_unbiased_u64_below(rng, total_w);
        const double ux = rng.uniform01();
        const double uy = rng.uniform01();
        const double ut = is_disk ? 0.0 : rng.uniform01();
        const double uv = is_disk ? 0.0 : rng.uniform01();

        const size_t j = size_t(std::upper_bound(cum.begin(), cum.end(), target) - cum.begin());
        require(j < C.size(), "binary search out of bounds");
        const auto v = C[j];
        const Box3D box = make_box3d(v.ix, v.iy, v.it, v.lx, v.ly, v.lt, params.B_root, is_disk);
        const double px = box.x0 + ux * (box.x1 - box.x0);
        const double py = box.y0 + uy * (box.y1 - box.y0);
        const double pt = is_disk ? 0.0 : (box.t0 + ut * (box.t1 - box.t0));

        if (!is_disk && !ind_haar_accept_exact(pt, uv)) {
            continue; // Haar-thinned reject: consec_rej unchanged, NO splits/elims allowed!
        }

        const Pose cand{px, py, pt, box.chart};
        bool any_accepted = false;
        bool early_stop = false;
        for (int a = 0; a < 2; ++a) {
            if (sh[a] == nullptr || arm_done[a]) continue;
            const uint8_t bit = uint8_t(1u << a);
            if ((v.mask & bit) == 0u) continue;
            const double cut2 = (2.0 * sh[a]->r_max_arb + 1e-6) * (2.0 * sh[a]->r_max_arb + 1e-6);

            bool blocked = false;
            bool ambig_hit = false;
            bool near_bdy = false;
            const bool allow_ambig_stop =
                (op_i == ops.size()) && (rec[a]->status == 1u) && ((rec[a]->summary.flags & (1u << 19)) != 0u);
            auto check_list = [&](const std::vector<Pose>& list) {
                for (const auto& q : list) {
                    const double dx = q.x - cand.x, dy = q.y - cand.y;
                    if (dx*dx + dy*dy > cut2) continue;
                    if (certify_pair_overlap(*sh[a], cand, q, rec[a]->delta_half)) {
                        blocked = true;
                        return;
                    }
                    if (!certify_voxels_disjoint(*sh[a], cand, B(0), B(0), q, B(0), B(0), rec[a]->delta_half)) {
                        if (allow_ambig_stop) {
                            ambig_hit = true;
                            return;
                        }
                        throw std::runtime_error("finisher proposal ambiguous against A union A_fin!");
                    }
                    if (allow_ambig_stop &&
                        !certify_voxels_disjoint(*sh[a], cand, B(1e-6), B(0), q, B(0), B(0), rec[a]->delta_half)) {
                        near_bdy = true;
                    }
                }
            };
            check_list(out.fin_acc[a]);
            if (!blocked && !ambig_hit) check_list(pref[a]->A);
            if (ambig_hit) {
                stopped_ambig_pred = true;
                early_stop = true;
                break;
            }
            if (!blocked) {
                if (out.fin_acc[a].size() >= 256u && op_i == ops.size() && rec[a]->status == 1u &&
                    ((rec[a]->summary.flags & (1u << 14)) != 0u)) {
                    stopped_fin_acc_cap = true;
                    early_stop = true;
                    break;
                }
                if (allow_ambig_stop && out.fin_acc[a].size() == rec[a]->fin_accepted.size() && near_bdy) {
                    stopped_ambig_pred = true;
                    early_stop = true;
                    break;
                }
                const size_t idx = out.fin_acc[a].size();
                require(idx < rec[a]->fin_accepted.size(), "cold replay accepted more particles than receipt!");
                const auto& exp_acc = rec[a]->fin_accepted[idx];
                if (!(std::bit_cast<uint64_t>(cand.x) == std::bit_cast<uint64_t>(exp_acc.x) &&
                      std::bit_cast<uint64_t>(cand.y) == std::bit_cast<uint64_t>(exp_acc.y) &&
                      std::bit_cast<uint64_t>(cand.t_half) == std::bit_cast<uint64_t>(exp_acc.t_half) &&
                      cand.chart == exp_acc.chart &&
                      dop.blocker_id == exp_acc.fin_step)) {
                    std::ostringstream oss;
                    oss << std::setprecision(17)
                        << "bit-exact finisher accepted pose mismatch! step=" << dop.blocker_id
                        << " exp_step=" << exp_acc.fin_step
                        << " cand=(" << cand.x << "," << cand.y << "," << cand.t_half << "," << cand.chart << ")"
                        << " exp=(" << exp_acc.x << "," << exp_acc.y << "," << exp_acc.t_half << "," << exp_acc.chart << ")"
                        << " j=" << j << " C_sz=" << C.size() << " total_w=" << total_w;
                    throw std::runtime_error(oss.str());
                }
                out.fin_acc[a].push_back(cand);
                any_accepted = true;
                consume_elims_and_maybe_clear(a, true);
            }
        }
        if (early_stop) break;

        if (any_accepted) consec_rej = 0u;
        else ++consec_rej;

        // Enforce 100% pure-integer deterministic SPLIT batch if and only if consec_rej == params.fin_refine_rej!
        if ((!arm_done[0] || !arm_done[1]) && !C.empty() && consec_rej >= params.fin_refine_rej) {
            consec_rej = 0u;
            sort_voxels_canonical(C);

            uint32_t cur_dmin = 999u;
            for (const auto& cv : C) {
                const uint32_t d = uint32_t(cv.lx) + uint32_t(cv.ly) + uint32_t(cv.lt);
                if (d < cur_dmin) cur_dmin = d;
            }
            const size_t snap_n = C.size();
            const uint32_t max_split_d = (snap_n <= 128u) ? (cur_dmin + 1u) : cur_dmin;
            for (size_t i = 0; i < snap_n; ++i) {
                if (C.size() >= 32768u) break;
                const VoxelRec cur = C[i];
                const uint32_t d = uint32_t(cur.lx) + uint32_t(cur.ly) + uint32_t(cur.lt);
                if (d >= params.fin_max_depth || d > max_split_d || d > cur_dmin + 40u) continue;

                const uint32_t ex_lvl = uint32_t(cur.lx);
                const uint32_t ey_lvl = uint32_t(cur.ly);
                const uint32_t et_lvl = is_disk ? 255u : (uint32_t(cur.lt) + uint32_t(params.fin_ang_shift));
                uint8_t exp_axis = 0u;
                if (ex_lvl <= ey_lvl && ex_lvl <= et_lvl) exp_axis = 0u;
                else if (ey_lvl <= et_lvl) exp_axis = 1u;
                else exp_axis = 2u;
                if (exp_axis == 2u && cur.lt >= 28u) exp_axis = (ex_lvl <= ey_lvl) ? 0u : 1u;

                require(op_i < ops.size(), "missing required deterministic SPLIT op!");
                const auto& sop = ops[op_i++];
                require(sop.op == 0u && sop.idx == uint16_t(i) && sop.axis_or_arm == exp_axis,
                        "SPLIT op violated canonical deterministic schedule (idx/axis mismatch)!");

                VoxelRec c0 = cur, c1 = cur;
                if (exp_axis == 0u) {
                    ++c0.lx; ++c1.lx; c0.ix = cur.ix << 1; c1.ix = c0.ix | 1u;
                } else if (exp_axis == 1u) {
                    ++c0.ly; ++c1.ly; c0.iy = cur.iy << 1; c1.iy = c0.iy | 1u;
                } else {
                    const uint32_t cidx = cur.it >> cur.lt;
                    const uint32_t lit = cur.it & ((cur.lt == 0u) ? 0u : ((1u << cur.lt) - 1u));
                    const uint8_t nlt = uint8_t(cur.lt + 1u);
                    c0.lt = c1.lt = nlt;
                    c0.it = (cidx << nlt) | (lit << 1);
                    c1.it = (cidx << nlt) | (lit << 1) | 1u;
                }
                C[i] = c0;
                C.push_back(c1);
            }

            for (int a = 0; a < 2; ++a) {
                if (sh[a] == nullptr || arm_done[a]) continue;
                consume_elims_and_maybe_clear(a, false);
            }
        }
    }

    require(op_i == ops.size(), "trailing unconsumed finisher ops!");
    const bool any_unfinished = (sh[0] != nullptr && !arm_done[0]) || (sh[1] != nullptr && !arm_done[1]);
    if (any_unfinished) {
        // Prove a GENUINE finisher stop condition actually fired at the end of replay!
        // Rejects forged header fin_max_steps = 65536 when replay only ran 2 steps!
        bool valid_stop = false;
        if (expected_step == params.fin_max_steps) {
            bool all_flag = true;
            for (int a = 0; a < 2; ++a) {
                if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 12)) == 0u)) all_flag = false;
            }
            if (all_flag) valid_stop = true;
        }
        if (!valid_stop && !C.empty()) {
            uint32_t dm = 999u, dx = 0u;
            for (const auto& v : C) {
                const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
                if (d < dm) dm = d;
                if (d > dx) dx = d;
            }
            bool w_bad = (dx - dm > 48u);
            if (!w_bad) {
                uint64_t tw = 0;
                for (const auto& v : C) {
                    const uint32_t d = uint32_t(v.lx) + uint32_t(v.ly) + uint32_t(v.lt);
                    const uint64_t w = 1ULL << (dx - d);
                    if (tw > (~uint64_t{0} - w)) { w_bad = true; break; }
                    tw += w;
                }
            }
            if (w_bad) {
                bool all_flag = true;
                for (int a = 0; a < 2; ++a) {
                    if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 16)) == 0u)) all_flag = false;
                }
                if (all_flag) valid_stop = true;
            }
        }
        if (!valid_stop && stopped_fin_acc_cap) valid_stop = true;
        if (!valid_stop && expected_step >= 0x400000u) {
            bool any_rng = false;
            for (int a = 0; a < 2; ++a) {
                if (sh[a] != nullptr && !arm_done[a] && ((rec[a]->summary.flags & (1u << 0)) != 0u)) any_rng = true;
            }
            if (any_rng) valid_stop = true;
        }
        if (!valid_stop && stopped_ambig_pred) valid_stop = true;
        require(valid_stop,
                "ISOLATED_ACTIVE finisher stopped early without a verified stop condition!");
    }

    for (int a = 0; a < 2; ++a) {
        if (sh[a] == nullptr) continue;
        require(out.fin_acc[a].size() == rec[a]->fin_accepted.size(), "fin_accepted count mismatch");
        require(out.fin_acc[a].size() == rec[a]->summary.n_fin_acc, "summary.n_fin_acc mismatch");
        require(rec[a]->summary.n_fin_thin_steps == expected_step, "summary.n_fin_thin_steps mismatch");
        if (rec[a]->status == 2u) {
            require(arm_done[a], "FINISHED_STRICT arm never proved CLEAR_ARM_DONE!");
        } else if (rec[a]->status == 1u) {
            require(!arm_done[a], "ISOLATED_ACTIVE arm already proved CLEAR_ARM_DONE!");
        }
        g_prec = 128;
        const B rw2 = B(params.R_W) * B(params.R_W);
        uint32_t fin_in_W = 0;
        for (const auto& p : out.fin_acc[a]) {
            const B r2 = B(p.x)*B(p.x) + B(p.y)*B(p.y);
            if (r2 <= rw2) ++fin_in_W;
            else require(r2 > rw2, "finisher accepted center ambiguous on boundary of W");
        }
        require(fin_in_W == rec[a]->summary.n_fin_acc_in_W, "n_fin_acc_in_W mismatch");
        out.fin_in_W[a] = fin_in_W;
    }
    return out;
}

} // namespace
