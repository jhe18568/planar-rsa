#pragma once

// Check the reported density bounds and witness digest against verified poses.

#include "prefix.hpp"

#include <bit>
#include <cstdint>
#include <vector>

namespace {

uint64_t compute_witness_digest_cold(
    const ArmSummary& s,
    const std::vector<Pose>& A,
    const std::vector<Pose>& U,
    const std::vector<Pose>& fin_acc
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(s.pair_id);
    mix((uint64_t(s.status) << 32) | (uint64_t(s.iso_used_fine) << 24) |
        (uint64_t(s.arm_idx) << 16) | uint64_t(s.flags));
    mix(s.n_arrivals);
    mix(s.n_acc_p1);
    mix(s.n_rej_p1);
    mix(s.n_unc_p1);
    mix((uint64_t(s.n_A_in_W) << 32) | uint64_t(s.n_U_in_W));
    mix(s.n_fin_thin_steps);
    mix(s.n_fin_proposals);
    mix((uint64_t(s.n_fin_acc) << 32) | uint64_t(s.n_fin_acc_in_W));
    mix((uint64_t(s.L_int) << 32) | uint64_t(s.U_int));
    mix(std::bit_cast<uint64_t>(s.X_lo));
    mix(std::bit_cast<uint64_t>(s.X_hi));
    mix((uint64_t(s.direct_leaves) << 32) | uint64_t(s.iso_tiles_exp));
    mix((uint64_t(s.iso_active_init) << 32) | uint64_t(s.iso_moat_leaves));
    mix((uint64_t(s.iso_disjoint_surv) << 32) | uint64_t(s.fin_ops_count));
    for (const auto& p : A) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    for (const auto& p : U) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    for (const auto& p : fin_acc) {
        mix(std::bit_cast<uint64_t>(p.x));
        mix(std::bit_cast<uint64_t>(p.y));
        mix(std::bit_cast<uint64_t>(p.t_half));
        mix(uint64_t(uint32_t(p.chart)));
    }
    return h;
}

void verify_arm_bounds(
    const VerifiedShape& sh,
    const Params& params,
    const VerifiedPrefix& pref,
    const std::vector<Pose>& verified_fin_acc,
    uint32_t verified_fin_in_W,
    const ArmReceipt& rec
) {
    g_prec = 128;
    const B W_area = pi_b() * B(params.R_W) * B(params.R_W);
    const B A_lo(sh.area_lo_arb), A_hi(sh.area_hi_arb);
    const B num_area = pi_b() * (B(params.R_W) + B(sh.r_max_arb)) * (B(params.R_W) + B(sh.r_max_arb));
    const B ratio = num_area / A_lo;

    // Exact FLINT fmpz lower bound on required U_int:
    //   U_int MUST be >= floor(upper_bound(|W + B_{R_max}| / |K|)) AND U_int >= L_int!
    //   Rejects R_W = 2^-60, U_int = 0 counterexample cleanly!
    arf_t ratio_ub; arf_init(ratio_ub);
    arb_get_ubound_arf(ratio_ub, ratio.v, g_prec);
    fmpz_t u_req; fmpz_init(u_req);
    arf_get_fmpz(u_req, ratio_ub, ARF_RND_FLOOR);
    fmpz_t u_rep; fmpz_init(u_rep);
    fmpz_set_ui(u_rep, rec.summary.U_int);
    const bool u_ge_req = (fmpz_cmp(u_rep, u_req) >= 0);
    fmpz_clear(u_rep);
    fmpz_clear(u_req);
    arf_clear(ratio_ub);

    require(rec.summary.L_int <= rec.summary.U_int, "L_int > U_int!");
    if (rec.status == 0u) { // DIRECT_STRICT
        require(verified_fin_acc.empty() && rec.summary.n_fin_acc == 0u && rec.summary.n_fin_acc_in_W == 0u,
                "DIRECT_STRICT has non-empty finisher counts");
        require(rec.summary.L_int == pref.n_A_in_W && rec.summary.U_int == pref.n_A_in_W,
                "DIRECT_STRICT bounds != n_A_in_W");
    } else if (rec.status == 2u) { // FINISHED_STRICT
        const uint32_t exact_n = pref.n_A_in_W + verified_fin_in_W;
        require(rec.summary.L_int == exact_n && rec.summary.U_int == exact_n,
                "FINISHED_STRICT bounds != n_A_in_W + verified_fin_in_W");
    } else if (rec.status == 1u) { // ISOLATED_ACTIVE
        require(rec.summary.L_int <= pref.n_A_in_W + verified_fin_in_W,
                "ISOLATED_ACTIVE L_int exceeds verified n_A_in_W + verified_fin_in_W!");
        require(u_ge_req, "ISOLATED_ACTIVE U_int < floor(Arb upper bound of |W+B_rmax|/|K|)!");
    } else { // UNSEALED_SAFE_INTERVAL
        require(verified_fin_acc.empty() && rec.summary.n_fin_acc == 0u,
                "UNSEALED has unverified fin_acc");
        const uint32_t max_L = pref.partial_cap ? 0u : pref.n_A_in_W;
        require(rec.summary.L_int <= max_L, "UNSEALED L_int too high");
        require(u_ge_req, "UNSEALED U_int < floor(Arb upper bound of |W+B_rmax|/|K|)!");
    }

    const B true_X_lo = (A_lo * B(double(rec.summary.L_int))) / W_area;
    const B true_X_hi = (A_hi * B(double(rec.summary.U_int))) / W_area;
    require(B(rec.summary.X_lo) <= true_X_lo, "reported X_lo exceeds Arb true X_lo");
    require(B(rec.summary.X_hi) >= true_X_hi, "reported X_hi below Arb true X_hi");

    // Verify deterministic 64-bit witness digest matches independently verified poses & summary!
    const uint64_t calc_dig = compute_witness_digest_cold(rec.summary, pref.A, pref.U, verified_fin_acc);
    require(calc_dig == rec.summary.witness_digest, "witness_digest mismatch between cold replay and receipt!");
}

} // namespace
