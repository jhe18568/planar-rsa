#pragma once

// Read the receipt and bind each arm to the declared task and shape.

#include "frozen_shapes.hpp"
#include "rain_replay.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {

struct LeafRec {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt, kind, blocker_fin;
    uint16_t pa, pb;
    uint32_t blocker_id;
};

struct VoxelRec {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt, mask;
};

struct FinOpRec {
    uint8_t op, axis_or_arm, leaf_kind, blocker_fin;
    uint16_t idx, pa, pb;
    uint32_t blocker_id;
};

struct FinAccRec {
    double x, y, t_half;
    int32_t chart;
    uint32_t fin_step;
};

struct ArmSummary {
    uint64_t pair_id;
    uint8_t status, iso_used_fine, arm_idx;
    uint32_t flags;
    uint64_t n_arrivals, n_acc_p1, n_rej_p1, n_unc_p1;
    uint32_t n_A_in_W, n_U_in_W;
    uint64_t n_fin_thin_steps, n_fin_proposals;
    uint32_t n_fin_acc, n_fin_acc_in_W;
    uint32_t L_int, U_int;
    double X_lo, X_hi;
    uint32_t direct_leaves, iso_tiles_exp, iso_active_init, iso_moat_leaves, iso_disjoint_surv, fin_ops_count;
    uint64_t witness_digest;
};

struct ArmReceipt {
    uint64_t pair_id;
    uint8_t arm_idx, status, iso_lxy, iso_lt, iso_tile_shift;
    uint32_t fin_stream_tag;
    double delta_half;
    std::string shape_name;
    ArmSummary summary;
    std::vector<uint8_t> arrival_states;
    std::vector<LeafRec> direct_leaves;
    std::vector<std::pair<uint16_t, uint16_t>> iso_tiles;
    std::vector<LeafRec> iso_moat_leaves;
    std::vector<VoxelRec> iso_active;
    std::vector<VoxelRec> iso_disjoint_surv;
    std::vector<FinAccRec> fin_accepted;
    std::vector<FinOpRec> fin_ops;
};

struct PairReceipt {
    uint64_t pair_id;
    uint8_t is_paired, coupled_finisher;
    ArmReceipt arm_a, arm_b;
    std::vector<VoxelRec> coupled_init_C;
    std::vector<FinOpRec> coupled_fin_ops;
};

ArmReceipt read_arm_receipt(BinReader& r) {
    ArmReceipt a{};
    a.pair_id        = r.u64();
    a.arm_idx        = r.u8();
    a.status         = r.u8();
    a.iso_lxy        = r.u8();
    a.iso_lt         = r.u8();
    a.iso_tile_shift = r.u8();
    r.take(3);
    a.fin_stream_tag = r.u32();
    a.delta_half     = r.f64();
    a.shape_name     = r.cstr64();

    // MoatGenArmRecord exact layout
    auto& s = a.summary;
    s.pair_id       = r.u64();
    s.status        = r.u8();
    s.iso_used_fine = r.u8();
    s.arm_idx       = r.u8();
    r.u8(); // pad0
    s.flags         = r.u32();
    s.n_arrivals    = r.u64();
    s.n_acc_p1      = r.u64();
    s.n_rej_p1      = r.u64();
    s.n_unc_p1      = r.u64();
    s.n_A_in_W      = r.u32();
    s.n_U_in_W      = r.u32();
    s.n_fin_thin_steps = r.u64();
    s.n_fin_proposals  = r.u64();
    s.n_fin_acc        = r.u32();
    s.n_fin_acc_in_W   = r.u32();
    s.L_int         = r.u32();
    s.U_int         = r.u32();
    s.X_lo          = r.f64();
    s.X_hi          = r.f64();
    s.direct_leaves     = r.u32();
    s.iso_tiles_exp     = r.u32();
    s.iso_active_init   = r.u32();
    s.iso_moat_leaves   = r.u32();
    s.iso_disjoint_surv = r.u32();
    s.fin_ops_count     = r.u32();
    s.witness_digest    = r.u64();

    auto read_leaves = [&]() {
        const uint32_t n = r.u32();
        std::vector<LeafRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].ix = r.u32(); out[i].iy = r.u32(); out[i].it = r.u32();
            out[i].lx = r.u8(); out[i].ly = r.u8(); out[i].lt = r.u8();
            out[i].kind = r.u8(); out[i].blocker_fin = r.u8(); r.u8();
            out[i].pa = r.u16(); out[i].pb = r.u16(); r.u16(); // 2-byte alignment pad before blocker_id
            out[i].blocker_id = r.u32();
        }
        return out;
    };
    auto read_voxels = [&]() {
        const uint32_t n = r.u32();
        std::vector<VoxelRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].ix = r.u32(); out[i].iy = r.u32(); out[i].it = r.u32();
            out[i].lx = r.u8(); out[i].ly = r.u8(); out[i].lt = r.u8(); out[i].mask = r.u8();
        }
        return out;
    };
    auto read_ops = [&]() {
        const uint32_t n = r.u32();
        std::vector<FinOpRec> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].op = r.u8(); out[i].axis_or_arm = r.u8();
            out[i].leaf_kind = r.u8(); out[i].blocker_fin = r.u8();
            out[i].idx = r.u16(); out[i].pa = r.u16(); out[i].pb = r.u16(); r.u16();
            out[i].blocker_id = r.u32();
        }
        return out;
    };

    const uint32_t n_as = r.u32();
    auto as_bytes = r.take(n_as);
    a.arrival_states.assign(as_bytes.begin(), as_bytes.end());
    a.direct_leaves = read_leaves();
    const uint32_t n_tiles = r.u32();
    a.iso_tiles.resize(n_tiles);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        uint16_t tx = r.u16(), ty = r.u16();
        a.iso_tiles[i] = {tx, ty};
    }
    a.iso_moat_leaves   = read_leaves();
    a.iso_active        = read_voxels();
    a.iso_disjoint_surv = read_voxels();
    const uint32_t n_fa = r.u32();
    a.fin_accepted.resize(n_fa);
    for (uint32_t i = 0; i < n_fa; ++i) {
        a.fin_accepted[i].x = r.f64();
        a.fin_accepted[i].y = r.f64();
        a.fin_accepted[i].t_half = r.f64();
        a.fin_accepted[i].chart = r.i32();
        a.fin_accepted[i].fin_step = r.u32();
    }
    a.fin_ops = read_ops();
    return a;
}

// Strict header parameter validation BEFORE touching rain or any receipt!
void validate_header_params(const Params& p, double max_rmax) {
    require(std::isfinite(p.R_W) && std::isfinite(p.R_out) && std::isfinite(p.T_1) &&
            std::isfinite(p.tile_size) && std::isfinite(p.slab_dt) && std::isfinite(p.B_root) &&
            std::isfinite(p.delta_half_a) && std::isfinite(p.delta_half_b),
            "non-finite header parameter");
    require(p.R_W > 0.0 && p.R_W <= 1000.0, "header R_W out of valid range (0, 1000]");
    require(p.R_out > p.R_W + 2.0 * max_rmax, "header R_out <= R_W + 2*r_max");
    require(p.T_1 > 0.0 && p.tile_size > 0.0 && p.slab_dt > 0.0, "non-positive header T_1 / tile_size / slab_dt");
    require(p.B_root >= p.R_W && p.B_root >= p.R_out && p.B_root >= 1.0 && p.B_root <= 1024.0,
            "header B_root fails B_root >= max(R_W, R_out) or out of [1, 1024]");
    // Exact power-of-2 check on B_root (zero fraction bits in IEEE-754 binary64)
    require((std::bit_cast<uint64_t>(p.B_root) & ((1ULL << 52) - 1ULL)) == 0ULL,
            "header B_root is not an exact power of 2");
    require(std::abs(p.delta_half_a) <= 1.0 && std::abs(p.delta_half_b) <= 1.0,
            "header delta_half out of [-1, 1]");
    require(p.max_cover_depth >= 1u && p.max_cover_depth <= 60u, "header max_cover_depth out of [1, 60]");
    require(p.iso_lxy_coarse >= 1u && p.iso_lxy_coarse <= 16u &&
            p.iso_lxy_fine >= 1u && p.iso_lxy_fine <= 16u, "header iso_lxy out of [1, 16]");
    require(p.iso_lt_coarse <= 14u && p.iso_lt_fine <= 14u, "header iso_lt out of [0, 14]");
    require(p.iso_tile_shift <= 6u && p.iso_lxy_coarse >= p.iso_tile_shift &&
            p.iso_lxy_fine >= p.iso_tile_shift, "header iso_tile_shift invalid");
    require(p.fin_max_depth >= 1u && p.fin_max_depth <= 60u && p.fin_refine_rej >= 1u &&
            p.fin_max_steps >= 1u && p.fin_ang_shift <= 12u, "header finisher params out of bounds");
    require(p.enable_stage3 <= 1u && p.enable_finisher <= 1u, "header enable flags invalid");
    const double n_slabs_d = std::ceil(p.T_1 / p.slab_dt);
    require(std::isfinite(n_slabs_d) && n_slabs_d >= 1.0 && n_slabs_d <= 256.0, "header n_slabs out of [1, 256]");
    const double t_span = std::floor(p.R_out / p.tile_size) + 2.0;
    require(t_span <= 63.0, "header tile span exceeds ZigZag [-64, 63] bijection");
}

// Strict per-arm record binding against header (pair_id, arm_idx, shape, delta_half, status, iso levels!)
void bind_arm_receipt(
    const ArmReceipt& rec,
    uint64_t expected_pair_id,
    uint8_t expected_arm_idx,
    const VerifiedShape& sh,
    const Params& params,
    double expected_delta_half
) {
    require(rec.pair_id == expected_pair_id, "arm pair_id mismatch");
    require(rec.summary.pair_id == expected_pair_id, "arm summary.pair_id mismatch");
    require(rec.arm_idx == expected_arm_idx && rec.summary.arm_idx == expected_arm_idx, "arm_idx mismatch");
    require(rec.status <= 3u && rec.status == rec.summary.status, "arm status invalid or summary mismatch");
    require(rec.shape_name == sh.name, "arm shape_name does not match header shape!");
    require(std::bit_cast<uint64_t>(rec.delta_half) == std::bit_cast<uint64_t>(expected_delta_half),
            "arm delta_half does not match header delta_half_a/b!");
    require(rec.summary.iso_used_fine <= 1u, "arm iso_used_fine invalid");
    if (params.enable_stage3 == 0u) {
        require(rec.status != 1u && rec.status != 2u,
                "ISOLATED_ACTIVE / FINISHED_STRICT claimed when header.enable_stage3 == 0!");
        require(rec.iso_tiles.empty() && rec.iso_moat_leaves.empty() &&
                rec.iso_active.empty() && rec.iso_disjoint_surv.empty() &&
                rec.fin_ops.empty() && rec.fin_accepted.empty(),
                "Stage-3 isolation/finisher payload present when header.enable_stage3 == 0!");
    }
    if (rec.status == 0u) {
        require(rec.iso_tiles.empty() && rec.iso_moat_leaves.empty() &&
                rec.iso_active.empty() && rec.iso_disjoint_surv.empty(),
                "DIRECT_STRICT has Stage-3 isolation payload!");
    }
    if (rec.status == 1u || rec.status == 2u) {
        const uint8_t exp_lxy = (rec.summary.iso_used_fine != 0u) ? params.iso_lxy_fine : params.iso_lxy_coarse;
        const uint8_t exp_lt  = sh.is_disk ? 0u : ((rec.summary.iso_used_fine != 0u) ? params.iso_lt_fine : params.iso_lt_coarse);
        require(rec.iso_lxy == exp_lxy && rec.iso_lt == exp_lt,
                "arm iso_lxy/iso_lt does not match header coarse/fine resolution!");
    }
}

} // namespace
