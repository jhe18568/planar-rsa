#pragma once

#include "arc_clipper.hpp"
#include "arc_clipper_mpfr.hpp"
#include "arc_math.hpp"
#include "audit.hpp"
#include "bucket_sampler.hpp"
#include "poisson_clock.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__BMI2__) || defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace disk_rf {

inline int select_nth_set_bit(uint64_t mask, int k) noexcept {
#if defined(__BMI2__)
    return __builtin_ctzll(_pdep_u64(1ULL << k, mask));
#else
    while (k-- > 0) mask &= (mask - 1);
    return __builtin_ctzll(mask);
#endif
}

// Exact Lemire-debiased uniform uint32 in [0, bound) (bound >= 1): rejection to avoid modulo bias.
inline uint32_t uniform_u32_unbiased(uint32_t bound, Rng64& rng) noexcept {
    uint64_t m = static_cast<uint64_t>(static_cast<uint32_t>(rng.next_u64() >> 32)) * bound;
    uint32_t l = static_cast<uint32_t>(m);
    if (l < bound) {
        const uint32_t thresh = static_cast<uint32_t>(0u - bound) % bound;
        while (l < thresh) {
            m = static_cast<uint64_t>(static_cast<uint32_t>(rng.next_u64() >> 32)) * bound;
            l = static_cast<uint32_t>(m);
        }
    }
    return static_cast<uint32_t>(m >> 32);
}

// A 4096 by 4096 array of macro-cells already has 2^32 fine cells.
// Keep the fast 32-bit draw for smaller domains.
inline uint64_t uniform_cell_rank(uint64_t bound, Rng64& rng) noexcept {
    if (bound <= std::numeric_limits<uint32_t>::max()) {
        return uniform_u32_unbiased(static_cast<uint32_t>(bound), rng);
    }
    const uint64_t threshold = (0ULL - bound) % bound;
    uint64_t draw;
    do {
        draw = rng.next_u64();
    } while (draw < threshold);
    return draw % bound;
}

struct alignas(32) MacroMask {
    uint16_t row[16]; // 16 rows x 16 cols = 256 bits = ONE __m256i register!

    inline uint64_t word(int q) const noexcept {
        uint64_t v;
        std::memcpy(&v, row + (q << 2), sizeof(uint64_t));
        return v;
    }
    inline bool any() const noexcept {
        return (word(0) | word(1) | word(2) | word(3)) != 0ULL;
    }
    inline bool test(int lidx) const noexcept {
        return (row[lidx >> 4] & static_cast<uint16_t>(1u << (lidx & 15))) != 0u;
    }
    inline void set(int lidx) noexcept {
        row[lidx >> 4] |= static_cast<uint16_t>(1u << (lidx & 15));
    }
    inline void clear(int lidx) noexcept {
        row[lidx >> 4] &= static_cast<uint16_t>(~(1u << (lidx & 15)));
    }
};

// Fused 64-byte cache line (ONE cache miss loads BOTH unc and dirty!):
//   `unc`   bit lidx == 1 iff micro-cell lidx is LIVE AND UNCLIPPED (exact area h^2)
//   `dirty` bit lidx == 1 iff micro-cell lidx is LIVE AND DIRTY (unclipped or clipped)
struct alignas(64) MacroBits16 {
    MacroMask unc;
    MacroMask dirty;
};

struct DiskCell16 {
    double x; // < 0 sentinel means empty
    double y;
};

struct SolverConfig {
    double L = 32.0;
    uint64_t seed = 1200;
    bool track_clock = false;
    bool verify_overlap = true;
    bool verify_saturation = false;
    bool dump_poses = false;
    bool dump_events = false;
    std::vector<double> tau_milestones;
};

struct AcceptedEvent {
    double x = 0.0;
    double y = 0.0;
    double wait_trials = 0.0;
    double delta_tau = 0.0;
    double tau = 0.0;
    uint64_t wait_u64 = 0;
    bool wait_u64_overflow = false;
};

struct SolverResult {
    double L = 0.0;
    uint64_t seed = 0;
    std::string endpoint_status;
    int final_accepted = 0;
    double final_coverage = 0.0;

    double init_wall_s = 0.0;
    double solve_wall_s = 0.0;
    double audit_wall_s = 0.0;
    double total_wall_s = 0.0;

    uint64_t tree_draws = 0;
    uint64_t bucket_thins = 0;
    uint64_t clean_full_accepts = 0;
    uint64_t clean_partial_accepts = 0;
    uint64_t dirty_full_clips = 0;
    uint64_t dirty_partial_clips = 0;
    uint64_t area_thins = 0;
    uint64_t mpfr_escalations = 0;
    uint64_t candidate_point_rejects = 0;
    uint64_t peak_clipped_nodes = 0;
    double final_tau = 0.0;
    double total_wait_trials = 0.0;
    uint64_t total_wait_u64 = 0;
    bool wait_u64_overflow = false;
    bool clock_fp64_overflow = false;

    int overlap_pairs = -1;
    int undecided_pairs = 0;
    double max_pair_pd = 0.0;
    double min_pair_clearance = 0.0;
    bool saturation_audited = false;
    bool saturation_certified = false;
    int uncovered_vertices = -1;
    double min_hole_clearance = 0.0;

    std::vector<std::pair<double, double>> tau_curve;
    std::vector<DiskPose> poses;
    std::vector<AcceptedEvent> events;
};

// Each macro-cell contains 16 x 16 squares. Integer counts track the
// cells with an unchanged area bound. Partially clipped cells carry
// individual weights. Choose between these pools by their total bounds
// and account for rejected draws in the same clock.
class DiskRfSolver {
public:
    void init(double L, uint64_t seed) {
        if (!(L > 0) || !(L * L <= std::numeric_limits<int>::max()))
            throw std::invalid_argument("disk box is outside the indexed area range");
        L_ = L;
        half_L_ = 0.5 * L;
        area_box_ = L * L;
        D_ = disk_diameter();
        D2_ = disk_diameter2();
        rng_ = Rng64(seed ^ 0xA5A5A5A55A5A5A5AULL);
        clock_rng_ = Rng64(seed ^ 0x5A5A5A5AA5A5A5A5ULL);
        ncache_ = NormalCache{};

        placed_.clear();
        if (L_ <= D_) {
            tree_draws_ = area_thins_ = bucket_thins_ = mpfr_escalations_ = 0;
            dirty_full_clips_ = dirty_partial_clips_ = 0;
            clean_full_accepts_ = clean_partial_accepts_ = peak_clipped_ = 0;
        }
        placed_.reserve(static_cast<size_t>(0.65 * area_box_) + 64);

        if (L_ <= D_) {
            degenerate_empty_ = true;
            M_macro_ = 0;
            M_ = 0;
            n_macro_ = 0;
            total_unc_ = 0;
            return;
        }
        degenerate_empty_ = false;

        if (L_ > 3.5 * (D_ + 1e-4)) {
            M_macro_ = std::max(3, static_cast<int>(std::floor(L_ / (D_ + 1e-4))));
            M_ = M_macro_ * 16;
            h_ = L_ / static_cast<double>(M_);
            H_ = 16.0 * h_;
            single_image_ = (L_ > 2.0 * D_ + 2.0 * H_ + 1e-4);
        } else {
            M_macro_ = std::max(1, static_cast<int>(std::ceil(L_ / (16.0 * 0.20 * D_))));
            M_ = M_macro_ * 16;
            h_ = L_ / static_cast<double>(M_);
            H_ = 16.0 * h_;
            single_image_ = false;
        }

        hx_ = 0.5 * h_;
        inv_h_ = static_cast<double>(M_) / L_;
        inv_H_ = static_cast<double>(M_macro_) / L_;
        cell_area_ = h_ * h_;
        n_macro_ = M_macro_ * M_macro_;
        plim_ = single_image_ ? 0 : (static_cast<int>(std::ceil((D_ + 1.5 * h_ + 0.5) / L_)) + 1);

        const size_t nm = static_cast<size_t>(n_macro_);
        const size_t n_words = (nm + 63ULL) >> 6;
        const size_t n_super = (nm + 31ULL) >> 5;   // 32 macro-cells per super-block (64 B = 1 cache line!)
        const size_t n_top = (n_super + 31ULL) >> 5; // 32 super-blocks per top-block (1024 macro-cells)

        bits_.resize(nm);
        for (size_t i = 0; i < nm; ++i) {
            std::memset(bits_[i].unc.row, 0xFF, sizeof(MacroMask));
            std::memset(bits_[i].dirty.row, 0x00, sizeof(MacroMask));
        }

        // Pool 1 exact integer unclipped hierarchy
        n_unc_.assign(n_super * 32ULL, 0);
        for (size_t i = 0; i < nm; ++i) n_unc_[i] = 256u;
        super_unc_.assign(n_top * 32ULL, 0);
        for (size_t sc = 0; sc < n_super; ++sc) {
            const size_t base = sc << 5;
            const size_t cnt = std::min<size_t>(32ULL, nm - base);
            super_unc_[sc] = static_cast<uint16_t>(cnt * 256ULL);
        }
        top_unc_.assign(n_top, 0);
        for (size_t ti = 0; ti < n_top; ++ti) {
            uint32_t s = 0;
            const size_t sb = ti << 5;
            for (size_t k = 0; k < 32ULL; ++k) s += super_unc_[sb + k];
            top_unc_[ti] = s;
        }
        n_top_ = static_cast<int>(n_top);
        total_unc_ = nm * 256ULL;

        disk_first_.assign(nm, DiskCell16{-1.0, 0.0});
        has_disk_bits_.assign(n_words, 0ULL);
        has_extra_bits_.assign(n_words, 0ULL);
        has_clipped_bits_.assign(n_words, 0ULL);
        disk_extra_head_.assign(nm, -1);
        disk_extra_.clear();
        disk_extra_.reserve(static_cast<size_t>(0.15 * area_box_) + 64);

        clipped_head_.assign(nm, -1);
        nodes_.clear();
        nodes_.reserve(static_cast<size_t>(0.12 * area_box_) + 256);
        free_node_ = -1;
        cur_clipped_ = 0;
        peak_clipped_ = 0;

        clip_sampler_.init(0, cell_area_);

        if (single_image_) {
            build_stencils();
        }

        tree_draws_ = 0;
        bucket_thins_ = 0;
        clean_full_accepts_ = 0;
        clean_partial_accepts_ = 0;
        dirty_full_clips_ = 0;
        dirty_partial_clips_ = 0;
        area_thins_ = 0;
        mpfr_escalations_ = 0;
    }

    void place_external_disk(double x, double y) {
        place_disk(wrap_periodic(x, L_), wrap_periodic(y, L_));
    }

    // Read-only / exact-stream replay helper: returns true iff the micro-cell
    // containing (x, y) is still live (unclipped or clipped) in the solver's envelope.
    bool envelope_contains_point(double x, double y) const noexcept {
        if (degenerate_empty_) return false;
        const double wx = wrap_periodic(x, L_);
        const double wy = wrap_periodic(y, L_);
        int gx = static_cast<int>(wx * inv_h_);
        int gy = static_cast<int>(wy * inv_h_);
        if (gx >= M_) gx = M_ - 1; else if (gx < 0) gx = 0;
        if (gy >= M_) gy = M_ - 1; else if (gy < 0) gy = 0;
        const int mc = (gy >> 4) * M_macro_ + (gx >> 4);
        const int lidx = ((gy & 15) << 4) | (gx & 15);
        if (bits_[static_cast<size_t>(mc)].unc.test(lidx)) return true;
        if (has_clipped_bits_[static_cast<size_t>(mc >> 6)] & (1ULL << (mc & 63))) {
            for (int32_t ni = clipped_head_[static_cast<size_t>(mc)]; ni != -1; ni = nodes_[static_cast<size_t>(ni)].next) {
                if (static_cast<int>(nodes_[static_cast<size_t>(ni)].lidx) == lidx) return true;
            }
        }
        return false;
    }

    // Refresh the micro-cell containing (x, y) if it is dirty (exercising the exact
    // arc clipper + MPFR escalation during same-stream replay!).
    bool replay_refresh_cell_at(double x, double y) {
        if (degenerate_empty_) return true;
        const double wx = wrap_periodic(x, L_);
        const double wy = wrap_periodic(y, L_);
        int gx = static_cast<int>(wx * inv_h_);
        int gy = static_cast<int>(wy * inv_h_);
        if (gx >= M_) gx = M_ - 1; else if (gx < 0) gx = 0;
        if (gy >= M_) gy = M_ - 1; else if (gy < 0) gy = 0;
        const int mc = (gy >> 4) * M_macro_ + (gx >> 4);
        const int lidx = ((gy & 15) << 4) | (gx & 15);
        if (!bits_[static_cast<size_t>(mc)].dirty.test(lidx)) return true;
        CellLoops tmp_geom;
        DiskLocal tmp_d[32];
        int tmp_nd = 0;
        bool is_mpfr = false;
        double new_a = 0.0;
        if (bits_[static_cast<size_t>(mc)].unc.test(lidx)) {
            return refresh_unclipped_cell(mc, lidx, tmp_geom, is_mpfr, new_a, tmp_d, tmp_nd);
        }
        if (has_clipped_bits_[static_cast<size_t>(mc >> 6)] & (1ULL << (mc & 63))) {
            for (int32_t ni = clipped_head_[static_cast<size_t>(mc)]; ni != -1; ni = nodes_[static_cast<size_t>(ni)].next) {
                if (static_cast<int>(nodes_[static_cast<size_t>(ni)].lidx) == lidx) {
                    double old_a = 0.0;
                    return refresh_clipped_node(ni, tmp_geom, is_mpfr, old_a, new_a, tmp_d, tmp_nd);
                }
            }
        }
        return true;
    }

    double compute_exact_total_area() {
        if (degenerate_empty_) return 0.0;
        for (int mc = 0; mc < n_macro_; ++mc) {
            for (int q = 0; q < 4; ++q) {
                uint64_t du = bits_[mc].unc.word(q) & bits_[mc].dirty.word(q);
                while (du) {
                    const int bi = __builtin_ctzll(du);
                    du &= (du - 1);
                    const int lidx = (q << 6) | bi;
                    CellLoops tmp_geom;
                    DiskLocal tmp_d[32];
                    int tmp_nd = 0;
                    bool is_mpfr = false;
                    double new_a = 0.0;
                    (void)refresh_unclipped_cell(mc, lidx, tmp_geom, is_mpfr, new_a, tmp_d, tmp_nd);
                }
            }
            if (has_clipped_bits_[mc >> 6] & (1ULL << (mc & 63))) {
                int32_t ni = clipped_head_[mc];
                while (ni != -1) {
                    const int32_t nxt = nodes_[static_cast<size_t>(ni)].next;
                    const int lidx = static_cast<int>(nodes_[static_cast<size_t>(ni)].lidx);
                    if (bits_[mc].dirty.test(lidx)) {
                        CellLoops tmp_geom;
                        DiskLocal tmp_d[32];
                        int tmp_nd = 0;
                        bool is_mpfr = false;
                        double old_a = 0.0, new_a = 0.0;
                        (void)refresh_clipped_node(ni, tmp_geom, is_mpfr, old_a, new_a, tmp_d, tmp_nd);
                    }
                    ni = nxt;
                }
            }
        }
        double clip_sum = 0.0;
        for (int mc = 0; mc < n_macro_; ++mc) {
            if (!(has_clipped_bits_[mc >> 6] & (1ULL << (mc & 63)))) continue;
            for (int32_t ni = clipped_head_[mc]; ni != -1; ni = nodes_[static_cast<size_t>(ni)].next) {
                clip_sum += nodes_[static_cast<size_t>(ni)].area;
            }
        }
        return static_cast<double>(total_unc_) * cell_area_ + clip_sum;
    }

    struct StepOutcome {
        bool accepted = false;
        bool error = false;
        std::string error_status;
        double x = 0.0;
        double y = 0.0;
        double wait_trials = 0.0;
        double delta_tau = 0.0;
        long double wait_ld = 0.0L;
        long double delta_tau_ld = 0.0L;
        uint64_t wait_u64 = 0;
        bool wait_u64_overflow = false;
    };

    inline void finish_accept_clock(StepOutcome& out, const StepClockAccum& clk, bool track_clock) noexcept {
        if (!track_clock) return;
        const long double dt_ld = clk.sample_delta_tau_ld(area_box_, clock_rng_, ncache_);
        out.wait_ld = clk.wait_ld;
        out.delta_tau_ld = dt_ld;
        out.wait_trials = static_cast<double>(clk.wait_ld);
        out.delta_tau = static_cast<double>(dt_ld);
        out.wait_u64 = clk.wait_u64;
        out.wait_u64_overflow = clk.wait_u64_overflow;
    }

    StepOutcome sample_next_step(bool track_clock, bool commit_disk) {
        StepOutcome out;
        if (degenerate_empty_) return out;

        StepClockAccum clk;

        while (true) {
            const double V_unc = static_cast<double>(total_unc_) * cell_area_;
            const double V_clip = clip_sampler_.total_envelope();
            const double V_tot = V_unc + V_clip;
            if (!(V_tot > 0.0)) {
                out.accepted = false;
                return out;
            }

            if (track_clock) {
                clk.record_envelope_draw(V_tot, area_box_, clock_rng_);
            }

            ++tree_draws_;

            // Pool 1 (unclipped micro-cells, exact uniform, no bucket thinning!)
            if (total_unc_ > 0 && (V_clip == 0.0 || rng_.uniform01() * V_tot < V_unc)) {
                int mc = 0, lidx = 0;
                sample_unclipped_cell(mc, lidx);

                const int mx = mc % M_macro_;
                const int my = mc / M_macro_;
                const int gx = (mx << 4) | (lidx & 15);
                const int gy = (my << 4) | (lidx >> 4);
                const double xc = (gx + 0.5) * h_;
                const double yc = (gy + 0.5) * h_;

                if (!bits_[mc].dirty.test(lidx)) {
                    const double lx = (2.0 * rng_.uniform01() - 1.0) * hx_;
                    const double ly = (2.0 * rng_.uniform01() - 1.0) * hx_;
                    const double px = wrap_periodic(xc + lx, L_);
                    const double py = wrap_periodic(yc + ly, L_);
                    ++clean_full_accepts_;
                    if (commit_disk) place_disk(px, py);
                    out.accepted = true;
                    out.x = px;
                    out.y = py;
                    finish_accept_clock(out, clk, track_clock);
                    return out;
                }

                ++dirty_full_clips_;
                CellLoops geom;
                DiskLocal dlist[32];
                int nd = 0;
                bool is_mpfr = false;
                double new_a = 0.0;
                if (!refresh_unclipped_cell(mc, lidx, geom, is_mpfr, new_a, dlist, nd)) {
                    out.error = true;
                    out.error_status = "mpfr_failed";
                    return out;
                }
                if (new_a > 0.0 && (new_a >= cell_area_ || rng_.uniform01() * cell_area_ < new_a)) {
                    double lx = 0.0, ly = 0.0;
                    if (!is_mpfr && new_a >= cell_area_) {
                        lx = (2.0 * rng_.uniform01() - 1.0) * hx_;
                        ly = (2.0 * rng_.uniform01() - 1.0) * hx_;
                    } else if (!sample_inside_micro_cell(gx, gy, geom, is_mpfr, dlist, nd, lx, ly)) {
                        out.error = true;
                        out.error_status = "undecided_sub_ulp_fp64";
                        return out;
                    }
                    const double px = wrap_periodic(xc + lx, L_);
                    const double py = wrap_periodic(yc + ly, L_);
                    if (commit_disk) place_disk(px, py);
                    out.accepted = true;
                    out.x = px;
                    out.y = py;
                    finish_accept_clock(out, clk, track_clock);
                    return out;
                }
                ++area_thins_;
                continue;
            }

            // Pool 2 (clipped partial micro-cells in sparse BucketSampler)
            int ni = -1;
            double v_ceil = 0.0, u_w = 0.0;
            if (!clip_sampler_.sample_envelope_unbiased(rng_, ni, v_ceil, u_w)) {
                if (total_unc_ > 0) continue;
                out.accepted = false;
                return out;
            }
            if (rng_.uniform01() * v_ceil >= u_w) {
                ++bucket_thins_;
                continue;
            }

            const ClippedNode nd_copy = nodes_[static_cast<size_t>(ni)];
            const int mc = nd_copy.mc;
            const int lidx = static_cast<int>(nd_copy.lidx);
            const int mx = mc % M_macro_;
            const int my = mc / M_macro_;
            const int gx = (mx << 4) | (lidx & 15);
            const int gy = (my << 4) | (lidx >> 4);
            const double xc = (gx + 0.5) * h_;
            const double yc = (gy + 0.5) * h_;

            if (!bits_[mc].dirty.test(lidx)) {
                const bool mpfr_only = (nd_copy.flags & 1u) != 0;
                CellLoops geom;
                DiskLocal dlist[32];
                int nd = 0;
                bool use_mpfr = mpfr_only;
                if (!use_mpfr) {
                    nd = gather_micro_disks(gx, gy, dlist, 32);
                    if (nd < 0 || clip_square_by_disks_double(hx_, dlist, nd, D_, D2_, geom) != ClipStatus::Exact) {
                        use_mpfr = true;
                        ++mpfr_escalations_;
                    }
                }
                double lx = 0.0, ly = 0.0;
                if (!sample_inside_micro_cell(gx, gy, geom, use_mpfr, dlist, nd, lx, ly)) {
                    out.error = true;
                    out.error_status = "undecided_sub_ulp_fp64";
                    return out;
                }
                const double px = wrap_periodic(xc + lx, L_);
                const double py = wrap_periodic(yc + ly, L_);
                ++clean_partial_accepts_;
                if (commit_disk) place_disk(px, py);
                out.accepted = true;
                out.x = px;
                out.y = py;
                finish_accept_clock(out, clk, track_clock);
                return out;
            }

            ++dirty_partial_clips_;
            CellLoops geom;
            DiskLocal dlist[32];
            int nd = 0;
            bool is_mpfr = false;
            double old_a = 0.0, new_a = 0.0;
            if (!refresh_clipped_node(ni, geom, is_mpfr, old_a, new_a, dlist, nd)) {
                out.error = true;
                out.error_status = "mpfr_failed";
                return out;
            }
            if (new_a > 0.0 && (new_a >= old_a || rng_.uniform01() * old_a < new_a)) {
                double lx = 0.0, ly = 0.0;
                if (!sample_inside_micro_cell(gx, gy, geom, is_mpfr, dlist, nd, lx, ly)) {
                    out.error = true;
                    out.error_status = "undecided_sub_ulp_fp64";
                    return out;
                }
                const double px = wrap_periodic(xc + lx, L_);
                const double py = wrap_periodic(yc + ly, L_);
                if (commit_disk) place_disk(px, py);
                out.accepted = true;
                out.x = px;
                out.y = py;
                finish_accept_clock(out, clk, track_clock);
                return out;
            }
            ++area_thins_;
        }
    }

    SolverResult solve(const SolverConfig& cfg) {
        auto t0 = std::chrono::steady_clock::now();
        init(cfg.L, cfg.seed);
        auto t_init_end = std::chrono::steady_clock::now();

        SolverResult res;
        res.L = cfg.L;
        res.seed = cfg.seed;
        res.init_wall_s = std::chrono::duration<double>(t_init_end - t0).count();

        std::vector<double> miles = cfg.tau_milestones;
        std::sort(miles.begin(), miles.end());
        size_t next_mile = 0;
        const bool track_clock = cfg.track_clock || cfg.dump_events || !miles.empty();

        if (cfg.dump_events) {
            res.events.reserve(static_cast<size_t>(0.65 * area_box_) + 64);
        }

        long double cur_tau_ld = 0.0L;
        long double tot_wait_ld = 0.0L;
        uint64_t tot_wait_u64 = 0;
        bool wait_u64_ovf = false;
        bool clock_fp64_ovf = false;
        std::string status = "exact_arc_saturated";

        while (true) {
            StepOutcome step = sample_next_step(track_clock, true);
            if (step.error) {
                status = step.error_status;
                break;
            }
            if (!step.accepted) {
                break;
            }
            if (track_clock) {
                const long double next_tau_ld = cur_tau_ld + step.delta_tau_ld;
                const int prev_n = static_cast<int>(placed_.size()) - 1;
                while (next_mile < miles.size() && static_cast<long double>(miles[next_mile]) < next_tau_ld) {
                    res.tau_curve.push_back({miles[next_mile], static_cast<double>(prev_n) / area_box_});
                    ++next_mile;
                }
                cur_tau_ld = next_tau_ld;
                tot_wait_ld += step.wait_ld;
                if (step.wait_u64_overflow) {
                    wait_u64_ovf = true;
                    tot_wait_u64 = std::numeric_limits<uint64_t>::max();
                } else if (!wait_u64_ovf) {
                    if (std::numeric_limits<uint64_t>::max() - tot_wait_u64 < step.wait_u64) {
                        wait_u64_ovf = true;
                        tot_wait_u64 = std::numeric_limits<uint64_t>::max();
                    } else {
                        tot_wait_u64 += step.wait_u64;
                    }
                }
                if (!std::isfinite(static_cast<double>(cur_tau_ld)) ||
                    !std::isfinite(static_cast<double>(tot_wait_ld))) {
                    clock_fp64_ovf = true;
                }
                if (cfg.dump_events) {
                    res.events.push_back(AcceptedEvent{
                        step.x, step.y, step.wait_trials, step.delta_tau,
                        static_cast<double>(cur_tau_ld), step.wait_u64, step.wait_u64_overflow});
                }
            }
        }

        auto t_solve_end = std::chrono::steady_clock::now();
        res.solve_wall_s = std::chrono::duration<double>(t_solve_end - t_init_end).count();

        auto t_aud_start = std::chrono::steady_clock::now();
        if (cfg.verify_overlap) {
            const OverlapAudit oa = audit_overlaps_independent(placed_, L_, D_, D2_, &audit_scratch_);
            res.overlap_pairs = oa.overlap_pairs;
            res.undecided_pairs = oa.undecided_pairs;
            res.max_pair_pd = oa.max_pair_pd;
            res.min_pair_clearance = oa.min_pair_clearance;
            if (oa.overlap_pairs > 0 || oa.undecided_pairs > 0) {
                status = "audit_overlap_failed";
            }
        }
        if (cfg.verify_saturation) {
            const SaturationAudit sa = audit_saturation_independent_ld(placed_, L_, D_);
            res.saturation_audited = true;
            res.saturation_certified = sa.saturated;
            res.uncovered_vertices = sa.uncovered_vertices;
            res.min_hole_clearance = sa.min_hole_clearance;
            if (!sa.saturated && status == "exact_arc_saturated") {
                status = "audit_saturation_failed";
            }
        }
        auto t_aud_end = std::chrono::steady_clock::now();

        if (track_clock && status == "exact_arc_saturated") {
            const double fin_cov = static_cast<double>(placed_.size()) / area_box_;
            while (next_mile < miles.size()) {
                res.tau_curve.push_back({miles[next_mile], fin_cov});
                ++next_mile;
            }
        }

        res.endpoint_status = status;
        res.final_accepted = static_cast<int>(placed_.size());
        res.final_coverage = static_cast<double>(placed_.size()) / area_box_;
        res.audit_wall_s = std::chrono::duration<double>(t_aud_end - t_aud_start).count();
        res.total_wall_s = std::chrono::duration<double>(t_aud_end - t0).count();

        res.tree_draws = tree_draws_;
        res.bucket_thins = bucket_thins_;
        res.clean_full_accepts = clean_full_accepts_;
        res.clean_partial_accepts = clean_partial_accepts_;
        res.dirty_full_clips = dirty_full_clips_;
        res.dirty_partial_clips = dirty_partial_clips_;
        res.area_thins = area_thins_;
        res.mpfr_escalations = mpfr_escalations_;
        res.candidate_point_rejects = 0;
        res.peak_clipped_nodes = peak_clipped_;
        res.final_tau = static_cast<double>(cur_tau_ld);
        res.total_wait_trials = static_cast<double>(tot_wait_ld);
        res.total_wait_u64 = tot_wait_u64;
        res.wait_u64_overflow = wait_u64_ovf;
        res.clock_fp64_overflow = clock_fp64_ovf;

        if (cfg.dump_poses) {
            res.poses = placed_;
        }
        return res;
    }

    const std::vector<DiskPose>& placed() const noexcept { return placed_; }
    double diameter() const noexcept { return D_; }
    double diameter2() const noexcept { return D2_; }

private:
    static constexpr double kKillEps = 1e-10;
    static constexpr double kTouchEps = 1e-10;
    static constexpr int kSubBins = 8;

    // Padded 64-entry stencil: real 33 rows [0..32] sit at indices [16..48],
    // surrounded by zeros at [0..15] and [49..63] so ANY macro-row slice
    // [16 + dy*16 - sy0 .. +15] is ALWAYS a contiguous 16-row AVX-512 load without per-row branches.
    struct alignas(64) Stencil16Padded {
        uint64_t kill_row[64];
        uint64_t touch_row[64];
    };

    struct ClippedNode {
        double area;
        int32_t next;
        int32_t mc;
        uint8_t lidx;
        uint8_t flags;
    };

    struct ExtraDisk {
        double x, y;
        int32_t next;
    };

    inline void sub_unc(int mc, uint32_t dk) noexcept {
        n_unc_[static_cast<size_t>(mc)] -= static_cast<uint16_t>(dk);
        super_unc_[static_cast<size_t>(mc >> 5)] -= static_cast<uint16_t>(dk);
        top_unc_[static_cast<size_t>(mc >> 10)] -= dk;
        total_unc_ -= dk;
    }

    // L1/L2 exact integer walk: zero FP arithmetic, zero bucket thins, zero modulo bias.
    inline void sample_unclipped_cell(int& out_mc, int& out_lidx) noexcept {
        uint64_t rank = uniform_cell_rank(total_unc_, rng_);

        int ti = 0;
        const uint32_t* __restrict top = top_unc_.data();
        while (ti + 1 < n_top_ && rank >= top[ti]) {
            rank -= top[ti];
            ++ti;
        }
        // The selected top block contains at most 1024 * 256 cells.
        uint32_t k = static_cast<uint32_t>(rank);

        // Scan 32 uint16_t entries (1 single 64-byte cache line in L1!)
        int sc = ti << 5;
        const uint16_t* __restrict sup = super_unc_.data() + sc;
        int so = 0;
        for (int blk = 0; blk < 7; ++blk) {
            const uint32_t s4 = static_cast<uint32_t>(sup[so]) + sup[so + 1] + sup[so + 2] + sup[so + 3];
            if (k < s4) break;
            k -= s4;
            so += 4;
        }
        while (so < 31 && k >= sup[so]) {
            k -= sup[so];
            ++so;
        }
        sc += so;

        // Scan 32 uint16_t entries of n_unc_ (1 single 64-byte cache line!)
        const uint16_t* __restrict nu = n_unc_.data() + (sc << 5);
        int off = 0;
        for (int blk = 0; blk < 7; ++blk) {
            const uint32_t s4 = static_cast<uint32_t>(nu[off]) + nu[off + 1] + nu[off + 2] + nu[off + 3];
            if (k < s4) break;
            k -= s4;
            off += 4;
        }
        while (off < 31 && k >= nu[off]) {
            k -= nu[off];
            ++off;
        }
        out_mc = (sc << 5) + off;

        const MacroMask& um = bits_[static_cast<size_t>(out_mc)].unc;
        const uint64_t w0 = um.word(0);
        const int c0 = __builtin_popcountll(w0);
        if (static_cast<int>(k) < c0) { out_lidx = select_nth_set_bit(w0, static_cast<int>(k)); return; }
        k -= static_cast<uint32_t>(c0);
        const uint64_t w1 = um.word(1);
        const int c1 = __builtin_popcountll(w1);
        if (static_cast<int>(k) < c1) { out_lidx = 64 + select_nth_set_bit(w1, static_cast<int>(k)); return; }
        k -= static_cast<uint32_t>(c1);
        const uint64_t w2 = um.word(2);
        const int c2 = __builtin_popcountll(w2);
        if (static_cast<int>(k) < c2) { out_lidx = 128 + select_nth_set_bit(w2, static_cast<int>(k)); return; }
        k -= static_cast<uint32_t>(c2);
        out_lidx = 192 + select_nth_set_bit(um.word(3), static_cast<int>(k));
    }

    void build_stencils() noexcept {
        const double delta = h_ / static_cast<double>(kSubBins);
        const double touch_r2 = D2_ + kTouchEps;
        const double kill_r2 = D2_ - kKillEps;

        for (int qy = 0; qy < kSubBins; ++qy) {
            const double py0 = qy * delta;
            const double py1 = py0 + delta;
            for (int qx = 0; qx < kSubBins; ++qx) {
                const double px0 = qx * delta;
                const double px1 = px0 + delta;
                Stencil16Padded& st = stencils_[(qy << 3) | qx];
                std::memset(st.kill_row, 0, sizeof(st.kill_row));
                std::memset(st.touch_row, 0, sizeof(st.touch_row));

                for (int r = 0; r < 33; ++r) {
                    const double uy0 = (r - 16) * h_;
                    const double uy1 = uy0 + h_;
                    const double mindy = std::max(0.0, std::max(uy0 - py1, py0 - uy1));
                    const double miny2 = mindy * mindy;
                    if (miny2 >= touch_r2) continue;

                    const double tdx = std::sqrt(touch_r2 - miny2);
                    int tc0 = std::max(0, static_cast<int>(std::floor((px0 - tdx) * inv_h_)) + 15);
                    int tc1 = std::min(32, static_cast<int>(std::ceil((px1 + tdx) * inv_h_)) + 16);
                    auto is_touch = [&](int c) noexcept {
                        const double ux0 = (c - 16) * h_, ux1 = ux0 + h_;
                        const double mindx = std::max(0.0, std::max(ux0 - px1, px0 - ux1));
                        return mindx * mindx + miny2 < touch_r2;
                    };
                    while (tc0 <= tc1 && !is_touch(tc0)) ++tc0;
                    while (tc1 >= tc0 && !is_touch(tc1)) --tc1;
                    uint64_t tm_all = (tc0 <= tc1) ? (((2ULL << (tc1 - tc0)) - 1ULL) << tc0) : 0ULL;

                    uint64_t km = 0ULL;
                    const double maxdy = std::max(std::abs(uy0 - py1), std::abs(uy1 - py0));
                    const double maxy2 = maxdy * maxdy;
                    if (maxy2 < kill_r2) {
                        const double kdx = std::sqrt(kill_r2 - maxy2);
                        int kc0 = std::max(0, static_cast<int>(std::ceil((px1 - kdx) * inv_h_)) + 16);
                        int kc1 = std::min(32, static_cast<int>(std::floor((px0 + kdx) * inv_h_)) + 15);
                        auto is_kill = [&](int c) noexcept {
                            const double ux0 = (c - 16) * h_, ux1 = ux0 + h_;
                            const double maxdx = std::max(std::abs(ux0 - px1), std::abs(ux1 - px0));
                            return maxdx * maxdx + maxy2 < kill_r2;
                        };
                        while (kc0 <= kc1 && !is_kill(kc0)) ++kc0;
                        while (kc1 >= kc0 && !is_kill(kc1)) --kc1;
                        if (kc0 <= kc1) km = ((2ULL << (kc1 - kc0)) - 1ULL) << kc0;
                    }
                    st.kill_row[16 + r] = km;
                    st.touch_row[16 + r] = tm_all & ~km;
                }
            }
        }
    }

    inline int32_t alloc_node() {
        ++cur_clipped_;
        if (cur_clipped_ > peak_clipped_) peak_clipped_ = cur_clipped_;
        if (free_node_ != -1) {
            int32_t idx = free_node_;
            free_node_ = nodes_[static_cast<size_t>(idx)].next;
            return idx;
        }
        int32_t idx = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(ClippedNode{0.0, -1, 0, 0, 0});
        return idx;
    }

    inline void free_node(int32_t idx) noexcept {
        --cur_clipped_;
        nodes_[static_cast<size_t>(idx)].next = free_node_;
        free_node_ = idx;
    }

    inline void update_clipped_in_macro(int mc, const uint16_t* krows, const uint16_t* trows) noexcept {
        MacroBits16& mb = bits_[static_cast<size_t>(mc)];
        int32_t prev = -1;
        int32_t ni = clipped_head_[static_cast<size_t>(mc)];
        while (ni != -1) {
            const int32_t nxt = nodes_[static_cast<size_t>(ni)].next;
            const int lidx = static_cast<int>(nodes_[static_cast<size_t>(ni)].lidx);
            const int r = lidx >> 4;
            const uint16_t bit = static_cast<uint16_t>(1u << (lidx & 15));
            if (krows[r] & bit) {
                mb.dirty.row[r] &= static_cast<uint16_t>(~bit);
                if (prev == -1) clipped_head_[static_cast<size_t>(mc)] = nxt;
                else nodes_[static_cast<size_t>(prev)].next = nxt;
                clip_sampler_.remove(static_cast<size_t>(ni));
                free_node(ni);
            } else {
                if (trows[r] & bit) mb.dirty.row[r] |= bit;
                prev = ni;
            }
            ni = nxt;
        }
        if (clipped_head_[static_cast<size_t>(mc)] == -1) {
            has_clipped_bits_[static_cast<size_t>(mc >> 6)] &= ~(1ULL << (mc & 63));
        }
    }

    int gather_micro_disks(int gx, int gy, DiskLocal* out, int cap) const noexcept {
        const double xc = (gx + 0.5) * h_;
        const double yc = (gy + 0.5) * h_;
        const double touch_d2 = D2_ + kTouchEps;
        int n = 0;

        if (single_image_) {
            const int mx0 = gx >> 4;
            const int my0 = gy >> 4;

            int nx_arr[3], ny_arr[3];
            double sx_off[3], sy_off[3];
            for (int d = -1; d <= 1; ++d) {
                int nx = mx0 + d;
                double ox = 0.0;
                if (nx < 0) { nx += M_macro_; ox = -L_; }
                else if (nx >= M_macro_) { nx -= M_macro_; ox = L_; }
                nx_arr[d + 1] = nx;
                sx_off[d + 1] = ox - xc;

                int ny = my0 + d;
                double oy = 0.0;
                if (ny < 0) { ny += M_macro_; oy = -L_; }
                else if (ny >= M_macro_) { ny -= M_macro_; oy = L_; }
                ny_arr[d + 1] = ny;
                sy_off[d + 1] = oy - yc;
            }

            const DiskCell16* __restrict dfirst = disk_first_.data();
            const uint64_t* __restrict disk_bits = has_disk_bits_.data();
            const uint64_t* __restrict extra_bits = has_extra_bits_.data();

            for (int j = 0; j < 3; ++j) {
                const int row = ny_arr[j] * M_macro_;
                const double oy = sy_off[j];
                for (int i = 0; i < 3; ++i) {
                    const int mc = row + nx_arr[i];
                    const uint64_t mbit = 1ULL << (mc & 63);
                    if (!(disk_bits[mc >> 6] & mbit)) continue;
                    const DiskCell16& df = dfirst[mc];
                    const double ox = sx_off[i];
                    {
                        const double lx = df.x + ox;
                        const double ly = df.y + oy;
                        const double minx = std::max(0.0, std::abs(lx) - hx_);
                        const double miny = std::max(0.0, std::abs(ly) - hx_);
                        if (minx * minx + miny * miny < touch_d2) {
                            if (n >= cap) return -1;
                            out[n++] = DiskLocal{lx, ly};
                        }
                    }
                    if (extra_bits[mc >> 6] & mbit) {
                        for (int32_t ei = disk_extra_head_[mc]; ei != -1; ei = disk_extra_[ei].next) {
                            const double lx = disk_extra_[ei].x + ox;
                            const double ly = disk_extra_[ei].y + oy;
                            const double minx = std::max(0.0, std::abs(lx) - hx_);
                            const double miny = std::max(0.0, std::abs(ly) - hx_);
                            if (minx * minx + miny * miny < touch_d2) {
                                if (n >= cap) return -1;
                                out[n++] = DiskLocal{lx, ly};
                            }
                        }
                    }
                }
            }
            return n;
        }

        for (const auto& p : placed_) {
            for (int sx = -plim_; sx <= plim_; ++sx) {
                const double lx = (p.x - xc) + sx * L_;
                const double minx = std::max(0.0, std::abs(lx) - hx_);
                if (minx * minx >= touch_d2) continue;
                for (int sy = -plim_; sy <= plim_; ++sy) {
                    const double ly = (p.y - yc) + sy * L_;
                    const double miny = std::max(0.0, std::abs(ly) - hx_);
                    if (minx * minx + miny * miny < touch_d2) {
                        if (n >= cap) return -1;
                        out[n++] = DiskLocal{lx, ly};
                    }
                }
            }
        }
        return n;
    }

    void gather_micro_disks_vec(int gx, int gy, std::vector<DiskLocal>& out) const {
        out.clear();
        DiskLocal stack_buf[32];
        const int n = gather_micro_disks(gx, gy, stack_buf, 32);
        if (n >= 0) {
            out.assign(stack_buf, stack_buf + n);
            return;
        }
        const double xc = (gx + 0.5) * h_;
        const double yc = (gy + 0.5) * h_;
        const double touch_d2 = D2_ + kTouchEps;
        const int pl = single_image_ ? 1 : plim_;
        for (const auto& p : placed_) {
            for (int sx = -pl; sx <= pl; ++sx) {
                const double lx = (p.x - xc) + sx * L_;
                const double minx = std::max(0.0, std::abs(lx) - hx_);
                if (minx * minx >= touch_d2) continue;
                for (int sy = -pl; sy <= pl; ++sy) {
                    const double ly = (p.y - yc) + sy * L_;
                    const double miny = std::max(0.0, std::abs(ly) - hx_);
                    if (minx * minx + miny * miny < touch_d2) {
                        out.push_back(DiskLocal{lx, ly});
                    }
                }
            }
        }
    }

    bool verify_point_disjoint(double px, double py, int gx, int gy) const noexcept {
        if (single_image_) {
            const int mx0 = gx >> 4;
            const int my0 = gy >> 4;
            const DiskCell16* __restrict dfirst = disk_first_.data();
            const uint64_t* __restrict disk_bits = has_disk_bits_.data();
            const uint64_t* __restrict extra_bits = has_extra_bits_.data();
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = my0 + dy;
                double oy = 0.0;
                if (ny < 0) { ny += M_macro_; oy = -L_; }
                else if (ny >= M_macro_) { ny -= M_macro_; oy = L_; }
                const int row = ny * M_macro_;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = mx0 + dx;
                    double ox = 0.0;
                    if (nx < 0) { nx += M_macro_; ox = -L_; }
                    else if (nx >= M_macro_) { nx -= M_macro_; ox = L_; }
                    const int mc = row + nx;
                    const uint64_t mbit = 1ULL << (mc & 63);
                    if (!(disk_bits[mc >> 6] & mbit)) continue;
                    const DiskCell16& df = dfirst[mc];
                    {
                        const double ddx = (df.x + ox) - px;
                        const double ddy = (df.y + oy) - py;
                        if (ddx * ddx + ddy * ddy < D2_) return false;
                    }
                    if (extra_bits[mc >> 6] & mbit) {
                        for (int32_t ei = disk_extra_head_[mc]; ei != -1; ei = disk_extra_[ei].next) {
                            const double ddx = (disk_extra_[ei].x + ox) - px;
                            const double ddy = (disk_extra_[ei].y + oy) - py;
                            if (ddx * ddx + ddy * ddy < D2_) return false;
                        }
                    }
                }
            }
            return true;
        }
        for (const auto& p : placed_) {
            for (int sx = -plim_; sx <= plim_; ++sx) {
                for (int sy = -plim_; sy <= plim_; ++sy) {
                    const double ddx = (p.x - px) + sx * L_;
                    const double ddy = (p.y - py) + sy * L_;
                    if (ddx * ddx + ddy * ddy < D2_) return false;
                }
            }
        }
        return true;
    }

    bool refresh_unclipped_cell(
        int mc, int lidx,
        CellLoops& out_geom,
        bool& out_is_mpfr,
        double& out_new_a,
        DiskLocal* out_dlist,
        int& out_nd
    ) {
        const int mx = mc % M_macro_;
        const int my = mc / M_macro_;
        const int gx = (mx << 4) | (lidx & 15);
        const int gy = (my << 4) | (lidx >> 4);

        const int nd = gather_micro_disks(gx, gy, out_dlist, 32);
        out_nd = nd;
        out_is_mpfr = false;

        if (nd == 0) {
            bits_[mc].dirty.clear(lidx);
            out_new_a = cell_area_;
            return true;
        }

        double new_a = 0.0;
        if (nd > 0 && clip_square_by_disks_double(hx_, out_dlist, nd, D_, D2_, out_geom) == ClipStatus::Exact) {
            new_a = out_geom.total_area;
        } else {
            ++mpfr_escalations_;
            out_is_mpfr = true;
            std::vector<DiskLocal> dvec;
            gather_micro_disks_vec(gx, gy, dvec);
            MpfrCellResult mr = clip_and_maybe_sample_mpfr(
                hx_, dvec.data(), static_cast<int>(dvec.size()), D_, D2_,
                false, 0.0, 0.0, 0.0);
            if (!mr.ok) return false;
            new_a = mr.empty ? 0.0 : mr.area;
        }

        bits_[mc].dirty.clear(lidx);
        out_new_a = new_a;

        if (!out_is_mpfr && new_a >= cell_area_) {
            return true;
        }

        bits_[mc].unc.clear(lidx);
        sub_unc(mc, 1u);

        if (!(new_a > 0.0)) {
            return true;
        }

        const int32_t ni = alloc_node();
        nodes_[static_cast<size_t>(ni)] = ClippedNode{
            new_a, clipped_head_[mc], mc, static_cast<uint8_t>(lidx), out_is_mpfr ? uint8_t(1) : uint8_t(0)
        };
        clipped_head_[mc] = ni;
        has_clipped_bits_[mc >> 6] |= (1ULL << (mc & 63));
        clip_sampler_.set(static_cast<size_t>(ni), new_a);
        return true;
    }

    bool refresh_clipped_node(
        int32_t ni,
        CellLoops& out_geom,
        bool& out_is_mpfr,
        double& out_old_a,
        double& out_new_a,
        DiskLocal* out_dlist,
        int& out_nd
    ) {
        const ClippedNode cur = nodes_[static_cast<size_t>(ni)];
        const int mc = cur.mc;
        const int lidx = static_cast<int>(cur.lidx);
        out_old_a = cur.area;

        const int mx = mc % M_macro_;
        const int my = mc / M_macro_;
        const int gx = (mx << 4) | (lidx & 15);
        const int gy = (my << 4) | (lidx >> 4);

        const int nd = gather_micro_disks(gx, gy, out_dlist, 32);
        out_nd = nd;
        out_is_mpfr = false;

        double new_a = 0.0;
        if (nd > 0 && clip_square_by_disks_double(hx_, out_dlist, nd, D_, D2_, out_geom) == ClipStatus::Exact) {
            new_a = out_geom.total_area;
        } else {
            ++mpfr_escalations_;
            out_is_mpfr = true;
            std::vector<DiskLocal> dvec;
            gather_micro_disks_vec(gx, gy, dvec);
            MpfrCellResult mr = clip_and_maybe_sample_mpfr(
                hx_, dvec.data(), static_cast<int>(dvec.size()), D_, D2_,
                false, 0.0, 0.0, 0.0);
            if (!mr.ok) return false;
            new_a = mr.empty ? 0.0 : mr.area;
        }

        bits_[mc].dirty.clear(lidx);
        out_new_a = new_a;

        if (!(new_a > 0.0)) {
            int32_t prev = -1;
            for (int32_t p = clipped_head_[mc]; p != -1; prev = p, p = nodes_[static_cast<size_t>(p)].next) {
                if (p == ni) {
                    if (prev == -1) clipped_head_[mc] = nodes_[static_cast<size_t>(ni)].next;
                    else nodes_[static_cast<size_t>(prev)].next = nodes_[static_cast<size_t>(ni)].next;
                    break;
                }
            }
            if (clipped_head_[mc] == -1) {
                has_clipped_bits_[mc >> 6] &= ~(1ULL << (mc & 63));
            }
            clip_sampler_.remove(static_cast<size_t>(ni));
            free_node(ni);
            return true;
        }

        nodes_[static_cast<size_t>(ni)].area = new_a;
        nodes_[static_cast<size_t>(ni)].flags = out_is_mpfr ? 1u : 0u;
        clip_sampler_.set(static_cast<size_t>(ni), new_a);
        return true;
    }

    bool sample_inside_micro_cell(
        int gx, int gy,
        const CellLoops& geom,
        bool use_mpfr,
        const DiskLocal* dlist,
        int nd,
        double& lx, double& ly
    ) {
        const double xc = (gx + 0.5) * h_;
        const double yc = (gy + 0.5) * h_;
        const double u_loop = rng_.uniform01();
        const double u1 = rng_.uniform01_open();
        const double u2 = rng_.uniform01_open();

        if (!use_mpfr && geom.n_loops > 0) {
            int chosen = geom.n_loops - 1;
            if (geom.n_loops > 1) {
                double rem = u_loop * geom.total_area;
                for (int l = 0; l < geom.n_loops; ++l) {
                    if (rem <= geom.loops[l].area || l + 1 == geom.n_loops) {
                        chosen = l;
                        break;
                    }
                    rem -= geom.loops[l].area;
                }
            }
            if (sample_loop_exact_slabs_double(geom.loops[chosen], D_, D2_, u1, u2, lx, ly)) {
                bool clearly_safe = (nd >= 0 && single_image_);
                if (clearly_safe) {
                    const double safe_d2 = D2_ + 1e-11 * D2_;
                    for (int k = 0; k < nd; ++k) {
                        const double dx = lx - dlist[k].cx;
                        const double dy = ly - dlist[k].cy;
                        if (dx * dx + dy * dy < safe_d2) { clearly_safe = false; break; }
                    }
                }
                if (clearly_safe) return true;
                const double px = wrap_periodic(xc + lx, L_);
                const double py = wrap_periodic(yc + ly, L_);
                if (verify_point_disjoint(px, py, gx, gy)) return true;
            }
            ++mpfr_escalations_;
        }

        std::vector<DiskLocal> dvec;
        gather_micro_disks_vec(gx, gy, dvec);
        MpfrCellResult mr = clip_and_maybe_sample_mpfr(
            hx_, dvec.data(), static_cast<int>(dvec.size()), D_, D2_,
            true, u_loop, u1, u2);
        if (!mr.ok || !mr.sampled) return false;
        lx = mr.sx;
        ly = mr.sy;
        const double px = wrap_periodic(xc + lx, L_);
        const double py = wrap_periodic(yc + ly, L_);
        return verify_point_disjoint(px, py, gx, gy);
    }

    void place_disk(double x, double y) {
        placed_.push_back(DiskPose{x, y});

        const double gx_f = x * inv_h_;
        const double gy_f = y * inv_h_;
        int gx0 = static_cast<int>(gx_f);
        int gy0 = static_cast<int>(gy_f);
        if (gx0 >= M_) gx0 = M_ - 1;
        if (gy0 >= M_) gy0 = M_ - 1;
        if (gx0 < 0) gx0 = 0;
        if (gy0 < 0) gy0 = 0;

        const int mx0 = gx0 >> 4;
        const int my0 = gy0 >> 4;
        const int mc0 = my0 * M_macro_ + mx0;
        const uint64_t mbit0 = 1ULL << (mc0 & 63);

        if (!(has_disk_bits_[mc0 >> 6] & mbit0)) {
            disk_first_[mc0] = DiskCell16{x, y};
            has_disk_bits_[mc0 >> 6] |= mbit0;
        } else {
            int32_t ei = static_cast<int32_t>(disk_extra_.size());
            disk_extra_.push_back(ExtraDisk{x, y, disk_extra_head_[mc0]});
            disk_extra_head_[mc0] = ei;
            has_extra_bits_[mc0 >> 6] |= mbit0;
        }

        if (single_image_) {
            int qx = static_cast<int>((gx_f - static_cast<double>(gx0)) * static_cast<double>(kSubBins));
            int qy = static_cast<int>((gy_f - static_cast<double>(gy0)) * static_cast<double>(kSubBins));
            if (qx < 0) qx = 0; else if (qx >= kSubBins) qx = kSubBins - 1;
            if (qy < 0) qy = 0; else if (qy >= kSubBins) qy = kSubBins - 1;
            place_disk_stencil_single_image(mx0, my0, gx0 & 15, gy0 & 15, (qy << 3) | qx);
        } else {
            place_disk_small_box(x, y);
        }
    }

    // Zero-loop AVX-512 padded Stencil16 update: updates ALL 256 bits of each macro-cell
    // in 6 vector ops + 1 AVX-512 popcnt + 4 L1 integer subtractions.
    void place_disk_stencil_single_image(int mx0, int my0, int sx0, int sy0, int qidx) noexcept {
        const Stencil16Padded& st = stencils_[qidx];

        const int nx0 = (mx0 == 0) ? (M_macro_ - 1) : (mx0 - 1);
        const int nx1 = mx0;
        const int nx2 = (mx0 + 1 == M_macro_) ? 0 : (mx0 + 1);
        const int ny_m[3] = {
            (my0 == 0) ? (M_macro_ - 1) : (my0 - 1),
            my0,
            (my0 + 1 == M_macro_) ? 0 : (my0 + 1),
        };

        const unsigned sh = static_cast<unsigned>(sx0);
        MacroBits16* __restrict mb_arr = bits_.data();
        const uint64_t* __restrict cbits = has_clipped_bits_.data();

#if defined(__AVX512F__) && defined(__AVX2__)
        auto pack3 = [](__m512i vlo, __m512i vhi, __m256i& c0, __m256i& c1, __m256i& c2) noexcept {
            c0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm512_cvtepi64_epi16(vlo)),
                _mm512_cvtepi64_epi16(vhi), 1);
            c1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm512_cvtepi64_epi16(_mm512_srli_epi64(vlo, 16))),
                _mm512_cvtepi64_epi16(_mm512_srli_epi64(vhi, 16)), 1);
            c2 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm512_cvtepi64_epi16(_mm512_srli_epi64(vlo, 32))),
                _mm512_cvtepi64_epi16(_mm512_srli_epi64(vhi, 32)), 1);
        };

        auto apply_macro_vec = [&](int m, __m256i km, __m256i tm) noexcept {
            const __m256i any_kt = _mm256_or_si256(km, tm);
            if (_mm256_testz_si256(any_kt, any_kt)) return;

            MacroBits16& mb = mb_arr[m];
            const __m256i u = _mm256_load_si256(reinterpret_cast<const __m256i*>(mb.unc.row));
            const __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(mb.dirty.row));
            const __m256i ku = _mm256_and_si256(km, u);
            const __m256i tu = _mm256_and_si256(tm, u);
            const __m256i new_d = _mm256_andnot_si256(ku, _mm256_or_si256(d, tu));
            const __m256i new_u = _mm256_andnot_si256(ku, u);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mb.unc.row), new_u);
            _mm256_store_si256(reinterpret_cast<__m256i*>(mb.dirty.row), new_d);

            if (!_mm256_testz_si256(ku, ku)) {
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512VL__)
                const __m256i pc = _mm256_popcnt_epi64(ku);
                const __m128i lo = _mm256_castsi256_si128(pc);
                const __m128i hi = _mm256_extracti128_si256(pc, 1);
                const __m128i s2 = _mm_add_epi64(lo, hi);
                const uint32_t dk = static_cast<uint32_t>(
                    _mm_cvtsi128_si64(s2) + _mm_cvtsi128_si64(_mm_srli_si128(s2, 8)));
#else
                alignas(32) uint64_t tmp[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), ku);
                const uint32_t dk = static_cast<uint32_t>(
                    __builtin_popcountll(tmp[0]) + __builtin_popcountll(tmp[1]) +
                    __builtin_popcountll(tmp[2]) + __builtin_popcountll(tmp[3]));
#endif
                sub_unc(m, dk);
            }

            if (cbits[m >> 6] & (1ULL << (m & 63))) {
                alignas(32) uint16_t kr[16], tr[16];
                _mm256_store_si256(reinterpret_cast<__m256i*>(kr), km);
                _mm256_store_si256(reinterpret_cast<__m256i*>(tr), tm);
                update_clipped_in_macro(m, kr, tr);
            }
        };

        for (int dy = 0; dy < 3; ++dy) {
            const int base = 16 + (dy << 4) - sy0;
            const __m512i klo = _mm512_slli_epi64(_mm512_loadu_si512(st.kill_row + base), sh);
            const __m512i khi = _mm512_slli_epi64(_mm512_loadu_si512(st.kill_row + base + 8), sh);
            const __m512i tlo = _mm512_slli_epi64(_mm512_loadu_si512(st.touch_row + base), sh);
            const __m512i thi = _mm512_slli_epi64(_mm512_loadu_si512(st.touch_row + base + 8), sh);

            __m256i km0, km1, km2, tm0, tm1, tm2;
            pack3(klo, khi, km0, km1, km2);
            pack3(tlo, thi, tm0, tm1, tm2);

            const int row_base = ny_m[dy] * M_macro_;
            apply_macro_vec(row_base + nx0, km0, tm0);
            apply_macro_vec(row_base + nx1, km1, tm1);
            apply_macro_vec(row_base + nx2, km2, tm2);
        }
#else
        for (int dy = 0; dy < 3; ++dy) {
            const int base = 16 + (dy << 4) - sy0;
            const int row_base = ny_m[dy] * M_macro_;
            const int mcs[3] = {row_base + nx0, row_base + nx1, row_base + nx2};
            uint16_t kr[3][16], tr[3][16];
            uint32_t dk[3] = {0, 0, 0};
            for (int sy = 0; sy < 16; ++sy) {
                const uint64_t k48 = st.kill_row[base + sy] << sh;
                const uint64_t t48 = st.touch_row[base + sy] << sh;
                for (int c = 0; c < 3; ++c) {
                    const uint16_t km = static_cast<uint16_t>(k48 >> (c << 4));
                    const uint16_t tm = static_cast<uint16_t>(t48 >> (c << 4));
                    kr[c][sy] = km;
                    tr[c][sy] = tm;
                    MacroBits16& mb = mb_arr[mcs[c]];
                    const uint16_t u = mb.unc.row[sy];
                    const uint16_t ku = km & u;
                    mb.dirty.row[sy] = static_cast<uint16_t>((mb.dirty.row[sy] | (tm & u)) & ~ku);
                    mb.unc.row[sy] = static_cast<uint16_t>(u & ~ku);
                    if (ku) dk[c] += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(ku)));
                }
            }
            for (int c = 0; c < 3; ++c) {
                if (dk[c]) sub_unc(mcs[c], dk[c]);
                if (cbits[mcs[c] >> 6] & (1ULL << (mcs[c] & 63))) {
                    update_clipped_in_macro(mcs[c], kr[c], tr[c]);
                }
            }
        }
#endif
    }

    void place_disk_small_box(double x, double y) {
        const double touch_r2 = D2_ + kTouchEps;
        const double kill_r2 = D2_ - kKillEps;

        for (int mc = 0; mc < n_macro_; ++mc) {
            MacroBits16& mb = bits_[mc];
            const bool has_cl = (has_clipped_bits_[mc >> 6] & (1ULL << (mc & 63))) != 0;
            if (!mb.unc.any() && !has_cl) continue;
            const int mx = mc % M_macro_;
            const int my = mc / M_macro_;
            uint16_t kr[16] = {};
            uint16_t tr[16] = {};
            uint32_t dk = 0;

            uint16_t active_row[16];
            std::memcpy(active_row, mb.unc.row, sizeof(active_row));
            if (has_cl) {
                for (int32_t ni = clipped_head_[mc]; ni != -1; ni = nodes_[static_cast<size_t>(ni)].next) {
                    const int li = static_cast<int>(nodes_[static_cast<size_t>(ni)].lidx);
                    active_row[li >> 4] |= static_cast<uint16_t>(1u << (li & 15));
                }
            }
            for (int sy = 0; sy < 16; ++sy) {
                uint16_t rem = active_row[sy];
                if (!rem) continue;
                const int gy = (my << 4) | sy;
                const double yc = (gy + 0.5) * h_;
                while (rem) {
                    const int sx = __builtin_ctz(static_cast<unsigned>(rem));
                    rem &= static_cast<uint16_t>(rem - 1);
                    const int gx = (mx << 4) | sx;
                    const double xc = (gx + 0.5) * h_;

                    bool killed = false, touched = false;
                    for (int sx_p = -plim_; sx_p <= plim_ && !killed; ++sx_p) {
                        const double lx = std::abs((x - xc) + sx_p * L_);
                        const double minx = std::max(0.0, lx - hx_);
                        if (minx * minx >= touch_r2) continue;
                        const double maxx = lx + hx_;
                        for (int sy_p = -plim_; sy_p <= plim_; ++sy_p) {
                            const double ly = std::abs((y - yc) + sy_p * L_);
                            const double miny = std::max(0.0, ly - hx_);
                            if (minx * minx + miny * miny >= touch_r2) continue;
                            touched = true;
                            const double maxy = ly + hx_;
                            if (maxx * maxx + maxy * maxy < kill_r2) {
                                killed = true;
                                break;
                            }
                        }
                    }
                    const uint16_t bit = static_cast<uint16_t>(1u << sx);
                    if (killed) kr[sy] |= bit;
                    else if (touched) tr[sy] |= bit;
                }
                const uint16_t u = mb.unc.row[sy];
                const uint16_t ku = kr[sy] & u;
                mb.dirty.row[sy] = static_cast<uint16_t>((mb.dirty.row[sy] | (tr[sy] & u)) & ~ku);
                mb.unc.row[sy] = static_cast<uint16_t>(u & ~ku);
                if (ku) dk += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(ku)));
            }
            if (dk) sub_unc(mc, dk);
            if (has_cl) update_clipped_in_macro(mc, kr, tr);
        }
    }

    double L_ = 0.0, half_L_ = 0.0, area_box_ = 0.0;
    double D_ = 0.0, D2_ = 0.0;
    bool degenerate_empty_ = false;
    bool single_image_ = true;
    int M_macro_ = 0, M_ = 0, n_macro_ = 0, plim_ = 0, n_top_ = 0;
    double h_ = 0.0, hx_ = 0.0, H_ = 0.0, inv_h_ = 0.0, inv_H_ = 0.0, cell_area_ = 0.0;

    Rng64 rng_{0};
    Rng64 clock_rng_{0};
    NormalCache ncache_{};
    std::vector<DiskPose> placed_;

    std::vector<DiskCell16> disk_first_;
    std::vector<uint64_t> has_disk_bits_;
    std::vector<uint64_t> has_extra_bits_;
    std::vector<uint64_t> has_clipped_bits_;
    std::vector<int32_t> disk_extra_head_;
    std::vector<ExtraDisk> disk_extra_;

    std::vector<MacroBits16> bits_;
    std::vector<uint16_t> n_unc_;
    std::vector<uint16_t> super_unc_;
    std::vector<uint32_t> top_unc_;
    uint64_t total_unc_ = 0;

    std::vector<int32_t> clipped_head_;
    std::vector<ClippedNode> nodes_;
    int32_t free_node_ = -1;
    uint64_t cur_clipped_ = 0;
    uint64_t peak_clipped_ = 0;

    Stencil16Padded stencils_[kSubBins * kSubBins] = {};
    BucketSampler clip_sampler_;
    OverlapAuditScratch audit_scratch_;

    uint64_t tree_draws_ = 0;
    uint64_t bucket_thins_ = 0;
    uint64_t clean_full_accepts_ = 0;
    uint64_t clean_partial_accepts_ = 0;
    uint64_t dirty_full_clips_ = 0;
    uint64_t dirty_partial_clips_ = 0;
    uint64_t area_thins_ = 0;
    uint64_t mpfr_escalations_ = 0;
};

} // namespace disk_rf
