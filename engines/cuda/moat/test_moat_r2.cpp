// Disk envelope, external-boundary replay and confidence-interval regressions.
#include "moat_r2_kernels.cuh"
#include "../orchestrator/multi_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                                \
            return;                                                                      \
        }                                                                                \
    } while (0)

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("moat_r2_test_" + tag + "_" + std::to_string(ns));
        fs::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Reference point-estimate disk coverage (used ONLY inside verification comparisons)
double ref_disk_lens(double r1, double r2, double d) {
    if (d >= r1 + r2) return 0.0;
    if (d <= std::fabs(r1 - r2)) {
        const double rm = std::min(r1, r2);
        return moat_r2::MOAT_PI * rm * rm;
    }
    const double a = (r1 + r2) - d;
    const double b = d + (r1 - r2);
    const double c = d + (r2 - r1);
    const double e = d + (r1 + r2);
    const double s = std::sqrt(std::max(0.0, a * b * c * e));
    const double diff_sq = (r1 - r2) * (r1 + r2);
    const double th1 = std::atan2(s, d * d + diff_sq);
    const double th2 = std::atan2(s, d * d - diff_sq);
    return std::max(0.0, r1 * r1 * th1 + r2 * r2 * th2 - 0.5 * s);
}

double ref_disk_cov(const std::vector<moat_r2::Pt2>& pts, double R_in) {
    if (R_in <= 0.5 + 1e-12) {
        for (const auto& p : pts) {
            if (p.x * p.x + p.y * p.y < 0.25) return 1.0;
        }
        return 0.0;
    }
    const double r_cov = R_in - 0.5;
    const double target_area = moat_r2::MOAT_PI * r_cov * r_cov;
    double covered = 0.0;
    for (const auto& p : pts) {
        const double d2 = p.x * p.x + p.y * p.y;
        if (d2 >= R_in * R_in) continue;
        covered += ref_disk_lens(r_cov, 0.5, std::sqrt(d2));
    }
    return std::min(1.0, covered / target_area);
}

// Ideal (eta = 0) 3-valued disk state for contrasting exact and guarded decisions
struct IdealDiskThreeVal {
    double R_out = 0.0;
    double inner_r2 = 0.0;
    std::vector<moat_r2::Pt2> acc;
    std::vector<moat_r2::Pt2> unc;

    void init(double r_out) {
        R_out = r_out;
        const double ir = std::max(0.0, R_out - 1.0);
        inner_r2 = ir * ir;
        acc.clear();
        unc.clear();
    }

    moat_r2::ArrivalStatus add_arrival(double x, double y) {
        for (const auto& a : acc) {
            const double dx = x - a.x, dy = y - a.y;
            if (dx * dx + dy * dy < 1.0) return moat_r2::ArrivalStatus::CERTAIN_REJ;
        }
        if (x * x + y * y > inner_r2) {
            unc.push_back({x, y});
            return moat_r2::ArrivalStatus::UNCERTAIN;
        }
        for (const auto& u : unc) {
            const double dx = x - u.x, dy = y - u.y;
            if (dx * dx + dy * dy < 1.0) {
                unc.push_back({x, y});
                return moat_r2::ArrivalStatus::UNCERTAIN;
            }
        }
        acc.push_back({x, y});
        return moat_r2::ArrivalStatus::CERTAIN_ACC;
    }
};

struct DiskArrival {
    double x, y, t;
};

// Exact 2-valued disk RSA replay under external boundary conditions
std::vector<uint8_t> replay_disk_rsa(
    const std::vector<DiskArrival>& interior,
    const std::vector<moat_r2::Pt2>& frozen_ext,
    const std::vector<DiskArrival>& dyn_ext,
    double R_bound
) {
    std::vector<uint8_t> int_acc(interior.size(), 0);
    std::vector<moat_r2::Pt2> all_acc;
    all_acc.reserve(frozen_ext.size() + 512);

    const double half = R_bound + 2.0;
    const double inv_c = 1.0 / moat_r2::HASH_CELL;
    const int nx = static_cast<int>(std::ceil((2.0 * half) * inv_c)) + 2;
    std::vector<std::vector<uint32_t>> grid(static_cast<size_t>(nx) * static_cast<size_t>(nx));
    auto cell_of = [&](double x, double y) -> std::pair<int, int> {
        int ix = std::clamp(static_cast<int>(std::floor((x + half) * inv_c)), 0, nx - 1);
        int iy = std::clamp(static_cast<int>(std::floor((y + half) * inv_c)), 0, nx - 1);
        return {ix, iy};
    };

    for (const auto& f : frozen_ext) {
        const uint32_t id = static_cast<uint32_t>(all_acc.size());
        all_acc.push_back(f);
        auto [ix, iy] = cell_of(f.x, f.y);
        grid[static_cast<size_t>(iy) * nx + ix].push_back(id);
    }

    auto try_acc = [&](double x, double y) -> bool {
        auto [cx, cy] = cell_of(x, y);
        const int x0 = std::max(0, cx - 2), x1 = std::min(nx - 1, cx + 2);
        const int y0 = std::max(0, cy - 2), y1 = std::min(nx - 1, cy + 2);
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                for (uint32_t id : grid[static_cast<size_t>(iy) * nx + ix]) {
                    const double dx = x - all_acc[id].x;
                    const double dy = y - all_acc[id].y;
                    if (dx * dx + dy * dy < 1.0) return false;
                }
            }
        }
        const uint32_t id = static_cast<uint32_t>(all_acc.size());
        all_acc.push_back({x, y});
        grid[static_cast<size_t>(cy) * nx + cx].push_back(id);
        return true;
    };

    size_t i = 0, j = 0;
    while (i < interior.size() || j < dyn_ext.size()) {
        const bool take_int = (i < interior.size()) &&
            (j >= dyn_ext.size() || interior[i].t <= dyn_ext[j].t);
        if (take_int) {
            if (try_acc(interior[i].x, interior[i].y)) int_acc[i] = 1;
            ++i;
        } else {
            (void)try_acc(dyn_ext[j].x, dyn_ext[j].y);
            ++j;
        }
    }
    return int_acc;
}

// ============================================================================
// SUITE 1: Adversarial disk isolation Suite + Stats + Poisson + Geometry Checks
// ============================================================================

void run_philox_rng_tests() {
    using namespace moat_r2;

    // 1. Official Salmon et al. (SC'11) Random123 Philox-4x32-10 KAT vectors.
    {
        uint32_t out[4] = {};
        rsa::philox4x32_10(0u, 0u, 0u, 0u, 0u, 0u, out);
        CHECK(out[0] == 0x6627e8d5u && out[1] == 0xe169c58du &&
              out[2] == 0xbc57ac4cu && out[3] == 0x9b00dbd8u);

        rsa::philox4x32_10(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
                               0xffffffffu, 0xffffffffu, out);
        CHECK(out[0] == 0x408f276du && out[1] == 0x41c83b0eu &&
              out[2] == 0xa20bc7c6u && out[3] == 0x6d5451fdu);

        // Pi-digits Random123 KAT vector.
        rsa::philox4x32_10(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u,
                               0xa4093822u, 0x299f31d0u, out);
        CHECK(out[0] == 0xd16cfe09u && out[1] == 0x94fdcceb &&
              out[2] == 0x5001e420u && out[3] == 0x24126ea1u);

        // Verify 64-bit word packing and caching in MoatRng::next_u64().
        MoatRng r0(0ULL, 0ULL, 0ULL);
        CHECK(!r0.overflow);
        CHECK(r0.next_u64() == 0xe169c58d6627e8d5ULL);
        CHECK(r0.next_u64() == 0x9b00dbd8bc57ac4cULL);
        CHECK(r0.c0 == 1u && r0.has_cached == 0u && !r0.overflow);

        MoatRng r_single(0x123456789abcdef0ULL);
        MoatRng r_full(0x123456789abcdef0ULL, 0ULL, 0ULL);
        for (int k = 0; k < 6; ++k) CHECK(r_single.next_u64() == r_full.next_u64());

        // Pi-digits vector mapped through MoatRng key/counter layout.
        MoatRng r_pi(0x299f31d0a4093822ULL, 0x0370734413198a2eULL, 0x85a308d3ULL);
        r_pi.c0 = 0x243f6a88u;
        CHECK(!r_pi.overflow);
        CHECK(r_pi.next_u64() == 0x94fdcceb00000000ULL + 0xd16cfe09ULL);
        CHECK(r_pi.next_u64() == 0x24126ea15001e420ULL);
        CHECK(!r_pi.overflow && r_pi.c0 == 0x243f6a89u);
    }

    // 2. Explicit counter-overflow & stream_tag-overflow detection (no silent wraparound).
    {
        MoatRng rng(0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffULL);
        rng.c0 = 0xffffffffu;
        CHECK(!rng.overflow);
        CHECK(rng.next_u64() == 0x41c83b0e408f276dULL);
        CHECK(!rng.overflow);
        CHECK(rng.next_u64() == 0x6d5451fda20bc7c6ULL);
        CHECK(!rng.overflow);
        CHECK(rng.next_u64() == 0ULL);
        CHECK(rng.overflow && rng.c0 == 0xffffffffu);
        // Post-overflow draws & samplers must remain overflowed and terminate cleanly.
        CHECK(rng.next_u64() == 0ULL && rng.overflow);
        const Pt2 p = rng.sample_disk(5.0);
        CHECK(p.x == 0.0 && p.y == 0.0 && rng.overflow);
        CHECK(rng.sample_poisson(5.0) == 0ULL && rng.overflow);
        CHECK(rng.sample_poisson(50.0) == 0ULL && rng.overflow);

        // stream_tag > 0xFFFFFFFF immediately flags overflow.
        MoatRng bad_tag(0x1234ULL, 7ULL, 0x100000000ULL);
        CHECK(bad_tag.overflow);
        CHECK(bad_tag.next_u64() == 0ULL && bad_tag.overflow);

        // Propagating rng.overflow into MoatSampleRecord conservatively forces [0, 1] unsealed.
        auto sc = std::make_unique<DiskMoatScratch>();
        DiskMoatParams dp{};
        dp.R_in = 0.5;
        dp.R_out = 5.0;
        DiskThreeValState st;
        st.init(sc.get(), dp.R_out);
        st.insert_acc(0.0, 0.0); // Without rng_overflow, origin is covered (lb=1).
        const auto rec_pre = finish_disk_sample(99, dp, st, bad_tag);
        CHECK(rec_pre.rng_overflow == 1 && !rec_pre.sealed &&
              rec_pre.lb == 0.0 && rec_pre.ub_geom == 1.0 && rec_pre.ub_triv == 1.0);

        // Phase-3 finisher overflow: sealed ring around origin with non-empty F_in,
        // rng has only 2 u64 words left before overflow while a finisher trial needs 3.
        st.init(sc.get(), dp.R_out);
        for (int k = 0; k < 10; ++k) {
            const double th = MOAT_TWO_PI * k / 10.0;
            CHECK(st.add_arrival(1.7 * std::cos(th), 1.7 * std::sin(th)) == ArrivalStatus::CERTAIN_ACC);
        }
        MoatRng fin_ov_rng(0x5555ULL, 123ULL, 0ULL);
        fin_ov_rng.c0 = 0xffffffffu;
        const auto rec_fin = finish_disk_sample(123, dp, st, fin_ov_rng);
        CHECK(fin_ov_rng.overflow && rec_fin.rng_overflow == 1 && !rec_fin.sealed &&
              rec_fin.lb == 0.0 && rec_fin.ub_geom == 1.0 && rec_fin.ub_triv == 1.0);

        // Phase-3 FastOnly early-return invariant: even before slow replay, transient record
        // must have rng_overflow=1, flags=NEEDS_SLOW_PATH, sealed=0, and [0, 1] bounds.
        {
            auto fsc = std::make_unique<DiskMoatFastScratch>();
            DiskState<FastDiskLimits> fst;
            fst.init(fsc.get(), dp.R_out);
            for (int k = 0; k < 10; ++k) {
                const double th = MOAT_TWO_PI * k / 10.0;
                CHECK(fst.add_arrival(1.7 * std::cos(th), 1.7 * std::sin(th)) == ArrivalStatus::CERTAIN_ACC);
            }
            MoatRng fast_ov_rng(0x5555ULL, 123ULL, 0ULL);
            fast_ov_rng.c0 = 0xffffffffu;
            moat_stats::MoatSampleRecord rec_fast{};
            finish_disk_sample_impl<true>(123, dp, fst, fast_ov_rng, rec_fast);
            CHECK(fast_ov_rng.overflow && rec_fast.flags == NEEDS_SLOW_PATH &&
                  rec_fast.rng_overflow == 1 && !rec_fast.sealed &&
                  rec_fast.lb == 0.0 && rec_fast.ub_geom == 1.0 &&
                  rec_fast.ub_triv == 1.0 && rec_fast.center_theta == 0.0);
        }

        const auto ens = moat_stats::aggregate_moat_stats({rec_fin}, 0.001);
        CHECK(ens.n_rng_overflow_samples == 1 && ens.n_sealed == 0 && ens.n_unsealed == 1 &&
              ens.mean_lb.lo == 0.0 && ens.mean_lb.hi == 0.0 &&
              ens.mean_ub_geom.lo == 1.0 && ens.mean_ub_geom.hi == 1.0);
    }

    // 3. Cancellation-free Poisson PTRS log-PMF (large-lambda witness & regime sweep).
    {
        const double lam_big = MOAT_PI * 9.5 * 9.5 * 8388608.0;
        const double rhs_big = mmath::poisson_log_pmf_fp64(2378395726ULL, lam_big);
        CHECK(std::fabs(rhs_big - (-11.76563795234271)) < 1e-12);
        CHECK(-11.765637040273234 > rhs_big); // Must reject false-accept witness.

        MoatRng wrng(0xE2B10000ULL, 256823ULL, 0ULL);
        const uint64_t k_drawn = wrng.sample_poisson(lam_big);
        CHECK(k_drawn != 2378395726ULL && k_drawn == 2378455617ULL);

        for (double lam : {10.0, 25.0, 100.0}) {
            for (uint64_t k : {0ULL, 1ULL, 9ULL, 10ULL, 11ULL, 25ULL, 87ULL, 100ULL, 113ULL, 150ULL}) {
                const double got = mmath::poisson_log_pmf_fp64(k, lam);
                const double ref = -lam + (k ? static_cast<double>(k) * std::log(lam) : 0.0) -
                                   std::lgamma(static_cast<double>(k) + 1.0);
                CHECK(std::fabs(got - ref) < 1e-12 * std::max(1.0, std::fabs(ref)));
            }
        }
    }

    // 3. Disjointness across seed_id, high 64-bit seed_id, stream_tag, and seed_id_offset slicing.
    {
        auto sc = std::make_unique<DiskMoatScratch>();
        DiskMoatParams dp{};
        dp.seed_base = 0xC0FFEE0123456789ULL;
        std::vector<moat_stats::MoatSampleRecord> full_run(16);
        for (uint64_t i = 0; i < 16; ++i) {
            full_run[static_cast<size_t>(i)] = run_disk_moat_realization(i, dp, sc.get());
            CHECK(full_run[static_cast<size_t>(i)].seed_id == i);
            CHECK(full_run[static_cast<size_t>(i)].rng_overflow == 0);
        }
        constexpr uint64_t offset = 5;
        for (uint64_t j = 0; j < 8; ++j) {
            const auto sliced = run_disk_moat_realization(offset + j, dp, sc.get());
            CHECK(std::memcmp(&sliced, &full_run[static_cast<size_t>(offset + j)], sizeof(sliced)) == 0);
        }
        const auto hi_rec = run_disk_moat_realization((1ULL << 40) + offset, dp, sc.get());
        const auto max_rec = run_disk_moat_realization(UINT64_MAX, dp, sc.get());
        CHECK(hi_rec.seed_id == (1ULL << 40) + offset && hi_rec.rng_overflow == 0);
        CHECK(max_rec.seed_id == UINT64_MAX && max_rec.rng_overflow == 0);
        CHECK(std::memcmp(&hi_rec, &full_run[offset], sizeof(hi_rec)) != 0);

        MoatRng s0(dp.seed_base, 7ULL, 0ULL);
        MoatRng s1(dp.seed_base, 7ULL, 1ULL);
        MoatRng s2(dp.seed_base, 7ULL, 2ULL);
        const uint64_t w0 = s0.next_u64(), w1 = s1.next_u64(), w2 = s2.next_u64();
        CHECK(w0 != w1 && w1 != w2 && w0 != w2);
    }

    std::printf("  [PASS] Philox-4x32-10 KAT (zero/ffff/pi), overflow guards, & disjoint seed_id_offset slicing\n");
}

void run_disk_domain_and_capacity_regressions() {
    using namespace moat_r2;
    DiskMoatParams p{};
    CHECK(valid_disk_params(p));
    p.R_in = std::nextafter(0.5, 0.0);
    CHECK(!valid_disk_params(p));
    p.R_in = 3.0;
    p.R_out = 0.1;
    p.t1 = 0.0;
    auto scratch = std::make_unique<DiskMoatScratch>();
    auto whole = [](const moat_stats::MoatSampleRecord& r) {
        return !r.sealed && r.lb == 0.0 && r.ub_geom == 1.0 && r.ub_triv == 1.0;
    };
    CHECK(!valid_disk_params(p) && whole(run_disk_moat_realization(1, p, scratch.get())));
    p.R_out = 4.0 + 3.0 * ETA;
    CHECK(!valid_disk_params(p)); // t1 == 0.0 is rejected.
    p.t1 = 24.0;
    p.R_out = 4.0 + ETA;
    CHECK(!valid_disk_params(p));
    p.R_out = 4.0 + 3.0 * ETA;
    CHECK(valid_disk_params(p));
    p.t1 = 1024.0;
    CHECK(valid_disk_params(p));
    p.t1 = std::nextafter(1024.0, 2000.0);
    CHECK(!valid_disk_params(p));
    p.t1 = 24.0;
    p.R_out = 30.0;
    CHECK(!valid_disk_params(p));
    DiskThreeValState st;
    st.init(scratch.get(), p.R_out);
    CHECK(st.nx == 0);
    for (double x : {10.0, 13.0, 10.1})
        CHECK(st.add_arrival(x, 0.0) == ArrivalStatus::UNCERTAIN);
    p.R_out = 9.5;
    MoatRng rng(1);
    for (int fault = 0; fault < 3; ++fault) {
        st.init(scratch.get(), p.R_out);
        st.insert_acc(0.0, 0.0);  // An intact prefix would give a positive lower bound.
        if (fault == 0) {
            st.acc_count = DISK_MAX_ACC;
            st.insert_acc(2.0, 0.0);
            CHECK(st.acc_overflow);
        } else if (fault == 1) {
            st.unc_count = DISK_MAX_UNC;
            st.insert_unc(2.0, 0.0);
            CHECK(st.unc_overflow);
        } else {
            st.insert_acc(0.0, 0.0);
            CHECK(st.acc_slot_collision && st.acc_count == 1);
        }
        CHECK(st.add_arrival(3.0, 0.0) == ArrivalStatus::UNCERTAIN);
        CHECK(whole(finish_disk_sample(17, p, st, rng)));
    }
    // Exercise the freeze through the normal Poisson -> envelope -> output path.
    p.t1 = 1024.0;
    auto r = run_disk_moat_realization(2, p, scratch.get());
    CHECK(r.unc_overflow && whole(r));
    std::printf("  [PASS] disk window, t1 in (0,1024], R_out=30, acc/unc overflow and collision -> unsealed [0,1]; scratch=%zu B/slot\n",
                sizeof(DiskMoatScratch));
}

void check_compact_replay() {
    using namespace moat_r2;
    auto fast = std::make_unique<DiskMoatFastScratch>();
    auto slow = std::make_unique<DiskMoatScratch>();
    DiskMoatParams p{};
    auto check = [&](uint64_t id, bool needs_replay) {
        moat_stats::MoatSampleRecord rec;
        run_disk_moat_realization_impl<true>(id, p, fast.get(), rec);
        CHECK((rec.flags == NEEDS_SLOW_PATH) == needs_replay);
        if (needs_replay) rec = run_disk_moat_realization(id, p, slow.get());
        const auto ref = run_disk_moat_realization(id, p, slow.get());
        CHECK(rec.flags == 0 && std::memcmp(&rec, &ref, sizeof(rec)) == 0);
    };
    check(0, false);
    check(22, true);   // Coarse BFS fails and stays unsealed under Philox-4x32-10.
    check(941, true);  // Coarse BFS fails and fine BFS seals under Philox-4x32-10.
    p.R_out = 15.0;
    check(0, true);    // Grid exceeds the compact dimensions.
    p.R_out = 9.5;
    p.t1 = 1024.0;
    check(2, true);    // Both passes exhaust U_eta. Preserve the full overflow record.
    std::printf("  Compact replay scratch=%zu B, full=%zu B\n", sizeof(*fast), sizeof(*slow));
}

void run_suite1_adversarial_theorem_2g() {
    std::printf("=== SUITE 1: Adversarial disk isolation, rsa_iv Lens, Stats, Poisson Checks ===\n");

    // 1A: rsa_iv outward lens containment + outward stats + Clopper-Pearson + decimal rounding
    {
        std::vector<moat_r2::Pt2> grazing = {
            {0.0, 0.0},
            {1.0 + 1e-14, 0.0},
            {2.0 - 1e-14, 0.0},
            {0.0, 3.0 - 1e-14}
        };
        const auto ci = moat_r2::exact_disk_coverage_iv(grazing.data(), static_cast<int>(grazing.size()), 3.0);
        const double ref = ref_disk_cov(grazing, 3.0);
        CHECK(ci.lb <= ref && ref <= ci.ub);
        CHECK(ci.ub - ci.lb < 1e-13); // Tighter than 1e-12 heuristic LENS_EPS!

        // Outward decimal rounding self-test
        CHECK(moat_stats::format_lb_outward(0.5430284, 5) == "0.54302");
        CHECK(moat_stats::format_ub_outward(0.5498767, 5) == "0.54988");
        CHECK(moat_stats::format_lb_outward(0.5430284, 6) == "0.543028");
        CHECK(moat_stats::format_ub_outward(0.5498767, 6) == "0.549877");

        // Certified log_iv verification against exp_iv across 12 decades
        {
            rsa_iv::FpuRoundUpGuard guard;
            const double ys[] = {1e-30, 1e-10, 0.0005, 0.5, 1.0, 2.0, 100.0, 1e8, 1e12};
            for (double y : ys) {
                const rsa_iv::Iv l = moat_stats::detail::log_point_iv(y);
                CHECK(!l.is_nan());
                CHECK(rsa_iv::exp_iv(rsa_iv::Iv(l.lo)).hi <= y);
                CHECK(rsa_iv::exp_iv(rsa_iv::Iv(l.hi)).lo >= y);
                CHECK(l.hi - l.lo <= 1e-14 * std::max(1.0, std::fabs(l.lo)));
            }
        }

        // Clopper-Pearson upper bounds for 41 events out of 100,000 trials.
        // 95% CP UB = 0.000532 (outward 6dp), 99.9% CP UB = 0.000649 (outward 6dp)
        const double cp95 = moat_stats::clopper_pearson_one_sided_ub(41, 100000, 0.05);
        const double cp999 = moat_stats::clopper_pearson_one_sided_ub(41, 100000, 0.001);
        CHECK(moat_stats::format_ub_outward(cp95, 6) == "0.000532");
        CHECK(moat_stats::format_ub_outward(cp999, 6) == "0.000649");
        // k = 0 / 10000 exact analytic: 1 - 0.05^(1/10000) ~= 0.000299528...
        const double cp0 = moat_stats::clopper_pearson_one_sided_ub(0, 10000, 0.05);
        CHECK(std::fabs(cp0 - (1.0 - std::pow(0.05, 1e-4))) < 1e-12);
        CHECK(cp0 >= 1.0 - std::pow(0.05, 1e-4) - 1e-16);

        // Exact Poisson sampler mean & variance validation (Knuth + Hormann PTRS)
        const double lambdas[] = {0.5, 5.0, 10.0, 29.9, 30.0, 100.0, 6804.7};
        moat_r2::MoatRng prng(0x9015504ULL);
        for (double lam : lambdas) {
            constexpr int NS = 40000;
            long double sum = 0.0L, sum2 = 0.0L;
            for (int i = 0; i < NS; ++i) {
                const double k = static_cast<double>(prng.sample_poisson(lam));
                sum += k;
                sum2 += k * k;
            }
            const double mean = static_cast<double>(sum / NS);
            const double var = static_cast<double>((sum2 - sum * sum / NS) / (NS - 1));
            const double se_mean = std::sqrt(lam / NS);
            const double se_var = std::sqrt((2.0 * lam * lam + lam) / NS);
            CHECK(std::fabs(mean - lam) < 4.5 * se_mean);
            CHECK(std::fabs(var - lam) < 5.0 * se_var);
        }
        std::printf("  [PASS] 1A: rsa_iv outward lens, outward stats, Clopper-Pearson, & FP64 Poisson\n");
    }

    auto sc = std::make_unique<moat_r2::DiskMoatScratch>();

    // 1B: Ideal Corollary 1 (U subset F) + 1-slot acc_cell invariant verification
    {
        const double R_out = 5.0;
        int ideal_viol = 0;
        for (int s = 0; s < 100; ++s) {
            moat_r2::MoatRng rng(0x11110000ULL, static_cast<uint64_t>(s));
            IdealDiskThreeVal ist;
            ist.init(R_out);
            const uint64_t n = rng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * 16.0);
            for (uint64_t k = 0; k < n; ++k) {
                const auto p = rng.sample_disk(R_out);
                ist.add_arrival(p.x, p.y);
            }
            for (const auto& u : ist.unc) {
                for (const auto& a : ist.acc) {
                    const double dx = u.x - a.x, dy = u.y - a.y;
                    if (dx * dx + dy * dy < 1.0) ++ideal_viol;
                }
            }
        }
        CHECK(ideal_viol == 0);

        // Verify 1-slot acc_cell invariant: 0 collisions across 200 random runs AND fires on forced injection!
        for (int s = 0; s < 200; ++s) {
            moat_r2::MoatRng rng(0x15107000ULL, static_cast<uint64_t>(s));
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 8.0);
            const uint64_t n = rng.sample_poisson(moat_r2::MOAT_PI * 64.0 * 12.0);
            for (uint64_t k = 0; k < n; ++k) {
                const auto p = rng.sample_disk(8.0);
                (void)st.add_arrival(p.x, p.y);
            }
            CHECK(st.acc_slot_collision == 0);
        }
        // Forced collision test on insert_acc directly
        {
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 5.0);
            st.insert_acc(0.0, 0.0);
            CHECK(st.acc_slot_collision == 0);
            st.insert_acc(0.05, 0.05); // Same 0.55 cell -> MUST trip assertion flag!
            CHECK(st.acc_slot_collision == 1);
        }
        std::printf("  [PASS] 1B: Ideal Corollary 1 & 1-slot acc_cell invariant assertion\n");
    }

    // 1C: Synthetic d = 1 +/- ETA/2, guarded non-monotonicity, u in BLOCKED cell, 10-BC replay
    {
        // 3a: Exact d = 1 - ETA/2 and d = 1 + ETA/2 contrast
        IdealDiskThreeVal ist;
        ist.init(5.0);
        CHECK(ist.add_arrival(0.0, 0.0) == moat_r2::ArrivalStatus::CERTAIN_ACC);
        CHECK(ist.add_arrival(1.0 - 0.5 * moat_r2::ETA, 0.0) == moat_r2::ArrivalStatus::CERTAIN_REJ);
        CHECK(ist.add_arrival(0.0, 1.0 + 0.5 * moat_r2::ETA) == moat_r2::ArrivalStatus::CERTAIN_ACC);

        moat_r2::DiskThreeValState gst;
        gst.init(sc.get(), 5.0);
        CHECK(gst.add_arrival(0.0, 0.0) == moat_r2::ArrivalStatus::CERTAIN_ACC);
        CHECK(gst.add_arrival(1.0 - 0.5 * moat_r2::ETA, 0.0) == moat_r2::ArrivalStatus::UNCERTAIN);
        CHECK(gst.add_arrival(0.0, 1.0 + 0.5 * moat_r2::ETA) == moat_r2::ArrivalStatus::UNCERTAIN);

        auto build_moat_ring = [&](moat_r2::DiskThreeValState& st) {
            st.init(sc.get(), 5.0);
            for (int k = 0; k < 10; ++k) {
                const double th = moat_r2::MOAT_TWO_PI * k / 10.0;
                const auto s = st.add_arrival(1.7 * std::cos(th), 1.7 * std::sin(th));
                CHECK(s == moat_r2::ArrivalStatus::CERTAIN_ACC);
            }
        };

        // 3b: d = 1 - ETA/2 inside moat flips SEALED -> UNSEALED
        {
            moat_r2::DiskThreeValState st;
            build_moat_ring(st);
            const auto sr0 = moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05);
            CHECK(sr0.sealed && !sr0.target_already_empty);
            CHECK(st.add_arrival(1.7 - (1.0 - 0.5 * moat_r2::ETA), 0.0) == moat_r2::ArrivalStatus::UNCERTAIN);
            const auto sr1 = moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05);
            CHECK(!sr1.sealed);
        }

        // 3c: Synthetic u in U_eta strictly inside a BLOCKED grid cell is NEVER dropped from CONTAM_SEED!
        {
            moat_r2::DiskThreeValState st;
            build_moat_ring(st);
            CHECK(st.square_strictly_blocked_by_acc(0.975, 0.025, 0.05));
            st.insert_unc(0.95, 0.0); // Outside B_{0.5}(0), inside BLOCKED cell, within < 1 of target!
            const auto sr = moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05);
            CHECK(!sr.sealed);
        }

        // 3d: d = 1 + ETA/2 near target -> UNSEALED; behind moat -> SEALED + 10-BC invariance check!
        {
            moat_r2::DiskThreeValState st;
            build_moat_ring(st);
            CHECK(st.add_arrival(1.7 - (1.0 + 0.5 * moat_r2::ETA), 0.0) == moat_r2::ArrivalStatus::UNCERTAIN);
            CHECK(!moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05).sealed);

            build_moat_ring(st);
            std::vector<DiskArrival> interior;
            double tc = 0.1;
            for (int k = 0; k < 10; ++k) {
                const double th = moat_r2::MOAT_TWO_PI * k / 10.0;
                interior.push_back({1.7 * std::cos(th), 1.7 * std::sin(th), tc});
                tc += 0.1;
            }
            const double px = 1.7 + (1.0 + 0.5 * moat_r2::ETA);
            CHECK(st.add_arrival(px, 0.0) == moat_r2::ArrivalStatus::UNCERTAIN);
            interior.push_back({px, 0.0, tc});
            tc += 0.1;
            CHECK(moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05).sealed);

            moat_r2::MoatRng trng(0x3D3D3D3DULL);
            for (int k = 0; k < 200; ++k) {
                const auto p = trng.sample_disk(5.0);
                interior.push_back({p.x, p.y, tc + 0.05 * (k + 1)});
            }
            std::vector<uint8_t> bc0;
            for (int bc = 0; bc < 10; ++bc) {
                std::vector<moat_r2::Pt2> frozen;
                std::vector<DiskArrival> dyn;
                if (bc >= 1 && bc <= 4) {
                    const double rad = 5.001 + 0.01 * (bc - 1);
                    const int m = static_cast<int>(std::floor(moat_r2::MOAT_PI / std::asin(0.5001 / rad)));
                    for (int j = 0; j < m; ++j) {
                        const double th = 0.2 * bc + moat_r2::MOAT_TWO_PI * j / m;
                        frozen.push_back({rad * std::cos(th), rad * std::sin(th)});
                    }
                } else if (bc >= 5) {
                    moat_r2::MoatRng erng(0x3D0000ULL + static_cast<uint64_t>(bc));
                    for (int j = 0; j < 150; ++j) {
                        const double ang = moat_r2::MOAT_TWO_PI * erng.uniform01();
                        const double rad = 5.0 + 2.0 * erng.uniform01();
                        dyn.push_back({rad * std::cos(ang), rad * std::sin(ang), erng.uniform01() * 12.0});
                    }
                    std::sort(dyn.begin(), dyn.end(), [](const DiskArrival& a, const DiskArrival& b) { return a.t < b.t; });
                }
                auto acc_bc = replay_disk_rsa(interior, frozen, dyn, 7.5);
                for (int k = 0; k < 10; ++k) CHECK(acc_bc[static_cast<size_t>(k)] == 1);
                if (bc == 0) bc0 = std::move(acc_bc);
                else {
                    for (size_t k = 0; k < interior.size(); ++k) {
                        if (interior[k].x * interior[k].x + interior[k].y * interior[k].y < 0.25) {
                            CHECK(acc_bc[k] == bc0[k]);
                        }
                    }
                }
            }
        }
        std::printf("  [PASS] 1C: Near contact (d=1+/-ETA/2, u in BLOCKED cell, 10-BC replay)\n");
    }

    // 1D: Forced undecided terminal cell (side=1e-11) & microscopic open pocket
    {
        // 4a: Triple-disk near-tangency at r = 1 - 1.3*ETA_FIN, forced cell side = 1e-11
        {
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 5.0);
            const double r_tri = 1.0 - 1.3 * moat_r2::ETA_FIN;
            for (int k = 0; k < 3; ++k) {
                const double th = moat_r2::MOAT_TWO_PI * k / 3.0;
                (void)st.add_arrival(r_tri * std::cos(th), r_tri * std::sin(th));
            }
            CHECK(st.acc_count == 3);
            sc->fin_active[0] = moat_r2::FineCell2D{0.0, 0.0, 1e-11};
            moat_r2::MoatRng rng(0x4A4A4A4AULL);
            const auto fin = moat_r2::finish_exact_disk_F_in_interval(st, 1, rng);
            CHECK(fin.hit_min_side && !fin.hit_boundary_ambiguous && fin.undecided_count == 1);
            const auto ci = moat_r2::compute_disk_sealed_coverage_iv(st, fin, 2.0);
            std::vector<moat_r2::Pt2> pts(3);
            for (int k = 0; k < 3; ++k) pts[static_cast<size_t>(k)] = {sc->acc_x[k], sc->acc_y[k]};
            const double cov_wo = ref_disk_cov(pts, 2.0);
            pts.push_back({0.0, 0.0});
            const double cov_w = ref_disk_cov(pts, 2.0);
            CHECK(ci.lb < ci.ub && ci.lb <= cov_wo && cov_w <= ci.ub);
        }

        // 4b: Genuinely open microscopic pocket at r = 1 + 0.2*ETA_FIN starting from side = 0.02
        {
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 5.0);
            const double r_open = 1.0 + 0.2 * moat_r2::ETA_FIN;
            for (int k = 0; k < 3; ++k) {
                const double th = moat_r2::MOAT_TWO_PI * k / 3.0;
                (void)st.add_arrival(r_open * std::cos(th), r_open * std::sin(th));
            }
            sc->fin_active[0] = moat_r2::FineCell2D{0.0, 0.0, 0.02};
            moat_r2::MoatRng rng(0x4B4B4B4BULL);
            const auto fin = moat_r2::finish_exact_disk_F_in_interval(st, 1, rng);
            CHECK(fin.undecided_count > 0 && (fin.hit_boundary_ambiguous || fin.hit_min_side));
            const auto ci = moat_r2::compute_disk_sealed_coverage_iv(st, fin, 2.0);
            std::vector<moat_r2::Pt2> pts(3);
            for (int k = 0; k < 3; ++k) pts[static_cast<size_t>(k)] = {sc->acc_x[k], sc->acc_y[k]};
            const double cov_wo = ref_disk_cov(pts, 2.0);
            pts.push_back({0.0, 0.0});
            const double cov_w = ref_disk_cov(pts, 2.0);
            CHECK(ci.lb < ci.ub && ci.lb <= cov_wo && cov_w <= ci.ub);
        }

        // 4c: Origin case R_in = 0.5 with forced undecided terminal cell
        {
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 5.0);
            const double r_tri = 1.0 - 1.3 * moat_r2::ETA_FIN;
            for (int k = 0; k < 3; ++k) {
                const double th = moat_r2::MOAT_TWO_PI * k / 3.0;
                (void)st.add_arrival(r_tri * std::cos(th), r_tri * std::sin(th));
            }
            sc->fin_active[0] = moat_r2::FineCell2D{0.0, 0.0, 1e-11};
            moat_r2::MoatRng rng(0x4C4C4C4CULL);
            const auto fin = moat_r2::finish_exact_disk_F_in_interval(st, 1, rng);
            const auto ci = moat_r2::compute_disk_sealed_coverage_iv(st, fin, 0.5);
            CHECK(fin.hit_min_side && ci.lb == 0.0 && ci.ub == 1.0);
        }
        std::printf("  [PASS] 1D: Small pocket (forced side=1e-11 undecided & microscopic AMBIGUOUS pocket)\n");
    }

    // 1E: Grid-resolution conservatism (sealed at h=0.05 => sealed at h=0.025) & Unsealed UB_geom soundness
    {
        for (int s = 0; s < 100; ++s) {
            moat_r2::MoatRng rng(0x22220000ULL, static_cast<uint64_t>(s));
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), 4.5);
            const uint64_t n = rng.sample_poisson(moat_r2::MOAT_PI * 4.5 * 4.5 * 8.0);
            for (uint64_t k = 0; k < n; ++k) {
                const auto p = rng.sample_disk(4.5);
                (void)st.add_arrival(p.x, p.y);
            }
            const auto r_c = moat_r2::check_disk_moat_seal_single(st, 0.5, 0.05);
            const auto r_f = moat_r2::check_disk_moat_seal_single(st, 0.5, 0.025);
            CHECK(!(r_c.sealed && !r_f.sealed));
        }

        // Unsealed LB & UB_geom soundness across 150 seeds x 2 BCs
        int u_in_cases = 0;
        const double R_in = 2.0, R_out = 4.0, t1 = 4.0;
        for (int s = 0; s < 150; ++s) {
            moat_r2::MoatRng rng(0x33330000ULL, static_cast<uint64_t>(s));
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), R_out);
            const uint64_t n1 = rng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * t1);
            std::vector<moat_r2::Pt2> pts1(static_cast<size_t>(n1));
            for (uint64_t k = 0; k < n1; ++k) {
                pts1[static_cast<size_t>(k)] = rng.sample_disk(R_out);
                (void)st.add_arrival(pts1[static_cast<size_t>(k)].x, pts1[static_cast<size_t>(k)].y);
            }
            if (st.has_uncertain_in_disk(R_in)) ++u_in_cases;
            std::vector<moat_r2::Pt2> acc_in;
            for (int i = 0; i < st.acc_count; ++i) {
                if (sc->acc_x[i] * sc->acc_x[i] + sc->acc_y[i] * sc->acc_y[i] < (R_in + moat_r2::ETA_FIN) * (R_in + moat_r2::ETA_FIN)) {
                    acc_in.push_back({sc->acc_x[i], sc->acc_y[i]});
                }
            }
            const double lb = moat_r2::exact_disk_coverage_iv(acc_in.data(), static_cast<int>(acc_in.size()), R_in).lb;
            const double ub = moat_r2::compute_disk_unsealed_geom_ub_iv(st, R_in, 0.04);
            CHECK(lb <= ub + 1e-15);

            const uint64_t n2 = rng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * 28.0);
            std::vector<moat_r2::Pt2> pts2(static_cast<size_t>(n2));
            for (uint64_t k = 0; k < n2; ++k) pts2[static_cast<size_t>(k)] = rng.sample_disk(R_out);

            for (int bc = 0; bc < 2; ++bc) {
                std::vector<moat_r2::Pt2> acc_bc;
                if (bc == 1) {
                    const double rad = R_out + 0.001;
                    const int m = static_cast<int>(std::floor(moat_r2::MOAT_PI / std::asin(0.5001 / rad)));
                    for (int k = 0; k < m; ++k) {
                        const double th = moat_r2::MOAT_TWO_PI * k / m;
                        acc_bc.push_back({rad * std::cos(th), rad * std::sin(th)});
                    }
                }
                auto add_ok = [&](moat_r2::Pt2 p) {
                    for (const auto& a : acc_bc) {
                        const double dx = p.x - a.x, dy = p.y - a.y;
                        if (dx * dx + dy * dy < 1.0) return;
                    }
                    acc_bc.push_back(p);
                };
                for (const auto& p : pts1) add_ok(p);
                for (const auto& p : pts2) add_ok(p);
                std::vector<moat_r2::Pt2> in_pts;
                for (const auto& a : acc_bc) {
                    if (a.x * a.x + a.y * a.y < R_in * R_in) in_pts.push_back(a);
                }
                const double th = ref_disk_cov(in_pts, R_in);
                CHECK(th >= lb - 1e-15 && th <= ub + 1e-15);
            }
        }
        CHECK(u_in_cases > 0);
        std::printf("  [PASS] 1E: Grid-resolution conservatism (100 seeds) & Unsealed UB_geom soundness (300 runs)\n");
    }

}

void run_disk_external_bc_regime(double R_in, double R_out, double t1, double T_verify,
                                 int target_sealed, uint64_t seed_base, int n_threads) {
    // Harvest `target_sealed` sealed seeds deterministically
    std::vector<uint64_t> sealed_seeds;
    sealed_seeds.reserve(static_cast<size_t>(target_sealed));
    {
        auto sc = std::make_unique<moat_r2::DiskMoatScratch>();
        uint64_t cand = 0;
        while (static_cast<int>(sealed_seeds.size()) < target_sealed) {
            const uint64_t s = seed_base + cand++;
            moat_r2::MoatRng rng(s);
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), R_out);
            const uint64_t n1 = rng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * t1);
            for (uint64_t k = 0; k < n1; ++k) {
                const auto p = rng.sample_disk(R_out);
                (void)st.add_arrival(p.x, p.y);
            }
            if (moat_r2::check_disk_moat_seal_2stage(st, R_in, 0.05, 0.02).sealed) {
                sealed_seeds.push_back(s);
            }
        }
    }

    std::atomic<int> inner_disc{0}, env_acc_v{0}, env_rej_v{0}, nonempty_fin{0};
    std::atomic<uint64_t> outer_flips{0}, late_inner{0};
    std::atomic<int> next_idx{0};

    auto worker = [&]() {
        auto sc = std::make_unique<moat_r2::DiskMoatScratch>();
        while (true) {
            const int idx = next_idx.fetch_add(1);
            if (idx >= target_sealed) break;
            const uint64_t s = sealed_seeds[static_cast<size_t>(idx)];
            moat_r2::MoatRng rng(s);
            moat_r2::DiskThreeValState st;
            st.init(sc.get(), R_out);

            const uint64_t n1 = rng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * t1);
            std::vector<moat_r2::Pt2> pts1(static_cast<size_t>(n1));
            for (uint64_t k = 0; k < n1; ++k) pts1[static_cast<size_t>(k)] = rng.sample_disk(R_out);

            moat_r2::MoatRng trng(s ^ 0xA5A5A5A5A5A5A5A5ULL);
            std::vector<double> times1(static_cast<size_t>(n1));
            for (uint64_t k = 0; k < n1; ++k) times1[static_cast<size_t>(k)] = trng.uniform01() * t1;
            std::sort(times1.begin(), times1.end());

            std::vector<DiskArrival> interior;
            std::vector<moat_r2::ArrivalStatus> statuses1(static_cast<size_t>(n1));
            interior.reserve(static_cast<size_t>(n1 * 8));
            for (uint64_t k = 0; k < n1; ++k) {
                statuses1[static_cast<size_t>(k)] = st.add_arrival(pts1[static_cast<size_t>(k)].x, pts1[static_cast<size_t>(k)].y);
                interior.push_back({pts1[static_cast<size_t>(k)].x, pts1[static_cast<size_t>(k)].y, times1[static_cast<size_t>(k)]});
            }

            const auto sr = moat_r2::check_disk_moat_seal_2stage(st, R_in, 0.05, 0.02);
            if (sr.f_in_count > 0) ++nonempty_fin;

            const uint64_t n2 = trng.sample_poisson(moat_r2::MOAT_PI * R_out * R_out * (T_verify - t1));
            std::vector<double> times2(static_cast<size_t>(n2));
            for (uint64_t k = 0; k < n2; ++k) times2[static_cast<size_t>(k)] = t1 + trng.uniform01() * (T_verify - t1);
            std::sort(times2.begin(), times2.end());
            for (uint64_t k = 0; k < n2; ++k) {
                const auto p = trng.sample_disk(R_out);
                interior.push_back({p.x, p.y, times2[static_cast<size_t>(k)]});
            }

            auto build_ring = [&](double rad, double phase, int stride) {
                const int m = static_cast<int>(std::floor(moat_r2::MOAT_PI / std::asin(0.5001 / rad)));
                std::vector<moat_r2::Pt2> ring;
                for (int k = 0; k < m; k += stride) {
                    const double th = phase + moat_r2::MOAT_TWO_PI * k / m;
                    ring.push_back({rad * std::cos(th), rad * std::sin(th)});
                }
                return ring;
            };
            auto build_poisson_ext = [&](uint64_t salt) {
                moat_r2::MoatRng erng(s ^ salt);
                const double R_ext = R_out + 3.0;
                const double ann_a = moat_r2::MOAT_PI * (R_ext * R_ext - R_out * R_out);
                const uint64_t ne = erng.sample_poisson(ann_a * T_verify);
                std::vector<DiskArrival> ext;
                ext.reserve(static_cast<size_t>(ne));
                for (uint64_t k = 0; k < ne; ++k) {
                    double x, y, r2;
                    do {
                        x = (2.0 * erng.uniform01() - 1.0) * R_ext;
                        y = (2.0 * erng.uniform01() - 1.0) * R_ext;
                        r2 = x * x + y * y;
                    } while (r2 < R_out * R_out || r2 >= R_ext * R_ext);
                    ext.push_back({x, y, erng.uniform01() * T_verify});
                }
                std::sort(ext.begin(), ext.end(), [](const DiskArrival& a, const DiskArrival& b) { return a.t < b.t; });
                return ext;
            };

            std::vector<uint8_t> bc0;
            for (int bc = 0; bc < 10; ++bc) {
                std::vector<moat_r2::Pt2> frozen;
                std::vector<DiskArrival> dyn;
                double R_bound = R_out + 0.5;
                if (bc == 1) frozen = build_ring(R_out + 0.001, 0.0, 1);
                else if (bc == 2) {
                    const int m = static_cast<int>(std::floor(moat_r2::MOAT_PI / std::asin(0.5001 / (R_out + 0.001))));
                    frozen = build_ring(R_out + 0.001, moat_r2::MOAT_PI / m, 1);
                } else if (bc == 3) frozen = build_ring(R_out + 0.001, 0.0, 2);
                else if (bc == 4) frozen = build_ring(R_out + 0.01, 0.17, 1);
                else if (bc == 5) {
                    auto ring = build_ring(R_out + 0.001, 0.33, 1);
                    for (size_t k = 0; k < ring.size(); ++k) dyn.push_back({ring[k].x, ring[k].y, 0.5 * t1 + 1e-9 * k});
                } else if (bc == 6) { dyn = build_poisson_ext(0xBC600001ULL); R_bound = R_out + 3.5; }
                else if (bc == 7) { dyn = build_poisson_ext(0xBC700002ULL); R_bound = R_out + 3.5; }
                else if (bc == 8) { dyn = build_poisson_ext(0xBC800003ULL); R_bound = R_out + 3.5; }
                else if (bc == 9) {
                    for (const auto& ar : interior) {
                        const double r = std::hypot(ar.x, ar.y);
                        if (r > R_out - 1.0 && r > 1e-9) {
                            const double sc_r = (R_out + 0.001) / r;
                            frozen.push_back({ar.x * sc_r, ar.y * sc_r});
                        }
                    }
                }

                auto acc_bc = replay_disk_rsa(interior, frozen, dyn, R_bound);
                for (size_t k = 0; k < n1; ++k) {
                    if (statuses1[k] == moat_r2::ArrivalStatus::CERTAIN_ACC && !acc_bc[k]) ++env_acc_v;
                    if (statuses1[k] == moat_r2::ArrivalStatus::CERTAIN_REJ && acc_bc[k]) ++env_rej_v;
                }
                bool disc = false;
                for (size_t k = 0; k < interior.size(); ++k) {
                    const bool in_t = (interior[k].x * interior[k].x + interior[k].y * interior[k].y < R_in * R_in);
                    if (in_t) {
                        if (bc == 0 && k >= n1 && acc_bc[k]) ++late_inner;
                        if (bc > 0 && acc_bc[k] != bc0[k]) disc = true;
                    } else if (bc > 0 && acc_bc[k] != bc0[k]) {
                        ++outer_flips;
                    }
                }
                if (bc == 0) bc0 = std::move(acc_bc);
                else if (disc) ++inner_disc;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int i = 0; i < n_threads; ++i) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    std::printf("  [DISK BC-REPLAY] R_in=%.1f R_out=%.1f t1=%.1f | %d sealed x 10 BCs = %d trials | "
                "inner_disc=%d | env_viol=%d/%d | outer_flips=%" PRIu64 " | nonempty_fin=%d | late_inner=%" PRIu64 "\n",
                R_in, R_out, t1, target_sealed, target_sealed * 10,
                inner_disc.load(), env_acc_v.load(), env_rej_v.load(),
                outer_flips.load(), nonempty_fin.load(), late_inner.load());
    CHECK(inner_disc.load() == 0);
    CHECK(env_acc_v.load() == 0 && env_rej_v.load() == 0);
    CHECK(outer_flips.load() > 1000ULL);
}

void run_suite2_external_bc_replay() {
    std::printf("\n=== SUITE 2: External-BC Replay Verification (5,000 disk trials) ===\n");
    const auto t0 = std::chrono::steady_clock::now();
    const int n_threads = 8;

    // Disks: 250 + 250 = 500 sealed x 10 BCs = 5,000 trials!
    run_disk_external_bc_regime(0.5, 4.0, 8.0, 64.0, 250, 0xE4010000ULL, n_threads);
    run_disk_external_bc_regime(1.5, 5.5, 8.0, 64.0, 250, 0xE4020000ULL, n_threads);

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  [PASS] SUITE 2 complete in %.2fs (0 / 5,000 total adversarial external-BC discrepancies!)\n", dt);
}

// ============================================================================
// SUITE 3: 1-Worker == 8-Worker Bitwise Determinism via rsa_devices::MultiGpuRuntime
// ============================================================================

template <typename Fn>
std::string run_sharded_hash(int num_workers, int n_shards, uint64_t total_n, Fn&& exec_shard) {
    TempDirGuard tmp("det_" + std::to_string(num_workers));
    std::vector<rsa_devices::ShardTask> tasks;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    const uint64_t base = total_n / static_cast<uint64_t>(n_shards);
    const uint64_t rem = total_n % static_cast<uint64_t>(n_shards);
    uint64_t cur = 0;
    for (int s = 0; s < n_shards; ++s) {
        const uint64_t cnt = base + (static_cast<uint64_t>(s) < rem ? 1ULL : 0ULL);
        rsa_devices::ShardTask t{};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "det_%03d", s);
        t.shard_id = buf;
        t.estimated_cost = static_cast<double>(cnt);
        tasks.push_back(t);
        ranges.emplace_back(cur, cnt);
        cur += cnt;
    }

    rsa_devices::RuntimeConfig cfg{};
    cfg.out_dir = tmp.path;
    cfg.num_gpus = num_workers;
    cfg.pin_cpu = false;
    rsa_devices::MultiGpuRuntime rt(cfg);
    const auto summary = rt.run(tasks, [&](int /*gpu_id*/, const rsa_devices::ShardTask& t, int /*att*/) {
        const int idx = std::stoi(t.shard_id.substr(4));
        const auto [start_id, cnt] = ranges[static_cast<size_t>(idx)];
        rsa_devices::ShardExecResult r{};
        r.outcome = rsa_devices::ShardOutcome::Success;
        r.output_bytes = exec_shard(start_id, cnt);
        r.metrics.realizations_completed = cnt;
        return r;
    });
    if (summary.failed_shards != 0 || summary.completed_shards != static_cast<uint64_t>(n_shards)) {
        return "ERROR";
    }

    // Hash concatenated shard files in canonical order 0..n_shards-1
    rsa_devices::Sha256 h;
    for (const auto& t : tasks) {
        std::ifstream ifs(tmp.path / t.resolved_relpath(), std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        h.update(bytes);
    }
    return h.hex_digest();
}

void run_suite3_bitwise_determinism() {
    std::printf("\n=== SUITE 3: 1-Worker == 8-Worker Bitwise Determinism via rsa_devices::MultiGpuRuntime ===\n");

    // 3A: Stage 2A Hard Disks (128 realizations across 16 shards)
    {
        moat_r2::DiskMoatParams dp{};
        dp.R_in = 3.0; dp.R_out = 9.5; dp.t1 = 24.0; dp.seed_base = 0xDE700001ULL;
        auto fn = [&](uint64_t start_id, uint64_t cnt) {
            thread_local std::unique_ptr<moat_r2::DiskMoatScratch> sc;
            if (!sc) sc = std::make_unique<moat_r2::DiskMoatScratch>();
            std::vector<moat_stats::MoatSampleRecord> recs(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                recs[static_cast<size_t>(i)] = moat_r2::run_disk_moat_realization(start_id + i, dp, sc.get());
            }
            return std::string(reinterpret_cast<const char*>(recs.data()), recs.size() * sizeof(moat_stats::MoatSampleRecord));
        };
        const std::string h1 = run_sharded_hash(1, 16, 128, fn);
        const std::string h8 = run_sharded_hash(8, 16, 128, fn);
        CHECK(h1 != "ERROR" && h1 == h8);
        std::printf("  [PASS] 3A Disks 1W == 8W SHA-256: %s\n", h1.c_str());
    }

}

void run_suite4_statistical_benchmarks() {
    std::printf("\n=== SUITE 4: Statistical Benchmarks (10k disks) ===\n");
    const int n_workers = 8;

    // 4A: 10,000 Hard-Disk Realizations at (R_in = 3.0, R_out = 9.5, t_1 = 24.0) via rsa_devices::MultiGpuRuntime
    {
        TempDirGuard tmp("bench_disks10k");
        constexpr uint64_t N = 10000;
        constexpr int SHARDS = 32;
        moat_r2::DiskMoatParams dp{};
        dp.R_in = 3.0; dp.R_out = 9.5; dp.t1 = 24.0; dp.seed_base = 0xB2A10000ULL;

        std::vector<rsa_devices::ShardTask> tasks;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        uint64_t cur = 0;
        for (int s = 0; s < SHARDS; ++s) {
            const uint64_t cnt = (N / SHARDS) + (static_cast<uint64_t>(s) < (N % SHARDS) ? 1ULL : 0ULL);
            rsa_devices::ShardTask t{};
            char buf[32];
            std::snprintf(buf, sizeof(buf), "d10k_%03d", s);
            t.shard_id = buf;
            t.estimated_cost = static_cast<double>(cnt);
            tasks.push_back(t);
            ranges.emplace_back(cur, cnt);
            cur += cnt;
        }

        rsa_devices::RuntimeConfig rcfg{};
        rcfg.out_dir = tmp.path;
        rcfg.num_gpus = n_workers;
        rcfg.pin_cpu = false;
        rsa_devices::MultiGpuRuntime rt(rcfg);

        std::vector<moat_stats::MoatSampleRecord> all_recs(N);
        const auto summary = rt.run(tasks, [&](int /*gpu_id*/, const rsa_devices::ShardTask& t, int /*att*/) {
            const int idx = std::stoi(t.shard_id.substr(5));
            const auto [start_id, cnt] = ranges[static_cast<size_t>(idx)];
            thread_local std::unique_ptr<moat_r2::DiskMoatScratch> sc;
            if (!sc) sc = std::make_unique<moat_r2::DiskMoatScratch>();
            uint64_t props = 0, accs = 0;
            for (uint64_t i = 0; i < cnt; ++i) {
                const auto r = moat_r2::run_disk_moat_realization(start_id + i, dp, sc.get());
                all_recs[static_cast<size_t>(start_id + i)] = r;
                props += r.n_proposals;
                accs += r.n_acc_phase1 + r.n_acc_finisher;
            }
            rsa_devices::ShardExecResult res{};
            res.outcome = rsa_devices::ShardOutcome::Success;
            res.output_bytes.assign(
                reinterpret_cast<const char*>(&all_recs[static_cast<size_t>(start_id)]),
                static_cast<size_t>(cnt) * sizeof(moat_stats::MoatSampleRecord)
            );
            res.metrics.gross_proposals = props;
            res.metrics.accepted_moves = accs;
            res.metrics.realizations_completed = cnt;
            return res;
        });

        CHECK(summary.failed_shards == 0);
        const auto st = moat_stats::aggregate_moat_stats(all_recs, 0.001);
        std::printf(
            "  [BENCH 4A DISKS 10K] (R_in=3.0, R_out=9.5, t1=24.0, %d threads) | %.2f real/s (wall=%.1fms, %.2fM prop/s)\n"
            "    p_seal=%.6f (%" PRIu64 "/%" PRIu64 ", CP99.9 delta<=%.6f) | undec=%" PRIu64 " ambig=%" PRIu64 " acc_coll=%" PRIu64 "\n"
            "    raw=[%.6f, %.6f] (mean_gap_sealed=%.3e) | 99.9%% EB CI=[%s, %s] | 99.9%% Hoeff=[%s, %s]\n",
            n_workers, summary.realizations_per_sec_wall, summary.cluster_wall_ms,
            summary.gross_proposals_per_sec_wall * 1e-6,
            st.p_seal, st.n_sealed, st.n, st.delta_cp999_ub,
            st.n_undecided_samples, st.n_boundary_ambig_samples, st.n_acc_slot_collisions,
            st.mean_lb.lo, st.mean_ub_geom.hi, st.mean_gap_sealed,
            moat_stats::format_lb_outward(st.eb_999_geom_lb, 6).c_str(),
            moat_stats::format_ub_outward(st.eb_999_geom_ub, 6).c_str(),
            moat_stats::format_lb_outward(st.hoeffding_999_triv_lb, 6).c_str(),
            moat_stats::format_ub_outward(st.hoeffding_999_triv_ub, 6).c_str()
        );
        CHECK(st.p_seal > 0.999);
        CHECK(st.n_undecided_samples == 0);
        CHECK(st.n_acc_slot_collisions == 0);
        CHECK(st.mean_gap_sealed < 1e-13); // rsa_iv certified lens precision!
        CHECK(st.eb_999_geom_lb < 0.547069 && 0.547069 < st.eb_999_geom_ub);
        CHECK(st.eb_999_geom_ub - st.eb_999_geom_lb < 0.01);
        std::printf("  [PASS] 4A Hard-Disk 10,000-realization benchmark passed!\n");
    }

}

} // namespace

int main() {
    run_philox_rng_tests();
    if (g_failures > 0) return 1;
    run_disk_domain_and_capacity_regressions();
    check_compact_replay();
    if (g_failures > 0) return 1;
    run_suite1_adversarial_theorem_2g();
    if (g_failures > 0) return 1;

    run_suite2_external_bc_replay();
    if (g_failures > 0) return 1;

    run_suite3_bitwise_determinism();
    if (g_failures > 0) return 1;

    run_suite4_statistical_benchmarks();

    if (g_failures == 0) {
        std::printf("\n====================================================================\n");
        std::printf("Disk moat tests and benchmarks passed.\n");
        std::printf("====================================================================\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED %d check(s)!\n", g_failures);
    return 1;
}
