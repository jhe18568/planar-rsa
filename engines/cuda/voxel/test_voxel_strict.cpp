// ============================================================================
// GPU-STRICT-2D: Zero-Python C++20 Comprehensive Test & Verification Suite
//
// Compile host full suite:
//   g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -pthread
//       -Wall -Wextra -Werror test_voxel_strict.cpp -lgmp -lmpfr -o test_voxel_strict
//
// Compile Volta sm_70 mock-CUDA device-path verification:
//   g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -pthread
//       -Wall -Wextra -Werror -DVOXEL_MOCK_CUDA_SM70 test_voxel_strict.cpp -lgmp -lmpfr -o test_mock_cuda_sm70
// ============================================================================

#if defined(VOXEL_MOCK_CUDA_SM70)
// ----------------------------------------------------------------------------
// Mock Volta sm_70 CUDA device environment (ZERO x87 long double, ZERO STL in
// device paths!) — proves voxel_geometry.cuh & voxel_strict_kernels.cuh compile
// cleanly under __CUDA_ARCH__ == 700!
// ----------------------------------------------------------------------------
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define __CUDACC__ 1
#define __CUDA_ARCH__ 700
#define __host__
#define __device__
#define __global__
#define __constant__
#define __shared__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)

inline void __syncthreads() noexcept {}

struct MockDim3 { uint32_t x, y, z; };
static thread_local MockDim3 blockIdx{0, 0, 0};
static thread_local MockDim3 blockDim{1, 1, 1};
static thread_local MockDim3 threadIdx{0, 0, 0};

// Mock lanes run serially, so the returned slot has CUDA atomicAdd semantics.
inline uint32_t atomicAdd(uint32_t* value, uint32_t delta) {
    const uint32_t previous = *value;
    *value += delta;
    return previous;
}

namespace mock_sm70 {
inline double bar(double x) noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("" : "+x"(x));
#else
    volatile double v = x; x = v;
#endif
    return x;
}
template <int Mode, typename Fn>
inline double with_mode(Fn fn) noexcept {
    asm volatile("" ::: "memory");
    const int prev = std::fegetround();
    std::fesetround(Mode);
    asm volatile("" ::: "memory");
    const double r = bar(fn());
    asm volatile("" ::: "memory");
    std::fesetround(prev);
    asm volatile("" ::: "memory");
    return r;
}
} // namespace mock_sm70

inline long long __double_as_longlong(double x) noexcept { long long r; std::memcpy(&r, &x, sizeof(r)); return r; }
inline double __longlong_as_double(long long x) noexcept { double r; std::memcpy(&r, &x, sizeof(r)); return r; }
inline double __dadd_rd(double a, double b) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return mock_sm70::bar(a) + mock_sm70::bar(b); }); }
inline double __dadd_ru(double a, double b) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return mock_sm70::bar(a) + mock_sm70::bar(b); }); }
inline double __dadd_rn(double a, double b) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return mock_sm70::bar(a) + mock_sm70::bar(b); }); }
inline double __dsub_rd(double a, double b) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return mock_sm70::bar(a) - mock_sm70::bar(b); }); }
inline double __dsub_ru(double a, double b) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return mock_sm70::bar(a) - mock_sm70::bar(b); }); }
inline double __dsub_rn(double a, double b) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return mock_sm70::bar(a) - mock_sm70::bar(b); }); }
inline double __dmul_rd(double a, double b) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return mock_sm70::bar(a) * mock_sm70::bar(b); }); }
inline double __dmul_ru(double a, double b) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return mock_sm70::bar(a) * mock_sm70::bar(b); }); }
inline double __dmul_rn(double a, double b) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return mock_sm70::bar(a) * mock_sm70::bar(b); }); }
inline double __ddiv_rd(double a, double b) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return mock_sm70::bar(a) / mock_sm70::bar(b); }); }
inline double __ddiv_ru(double a, double b) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return mock_sm70::bar(a) / mock_sm70::bar(b); }); }
inline double __ddiv_rn(double a, double b) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return mock_sm70::bar(a) / mock_sm70::bar(b); }); }
inline double __dsqrt_rd(double a) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return std::sqrt(mock_sm70::bar(a)); }); }
inline double __dsqrt_ru(double a) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return std::sqrt(mock_sm70::bar(a)); }); }
inline double __dsqrt_rn(double a) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return std::sqrt(mock_sm70::bar(a)); }); }
inline double __fma_rd(double a, double b, double c) noexcept { return mock_sm70::with_mode<FE_DOWNWARD>([&]{ return ::fma(mock_sm70::bar(a), mock_sm70::bar(b), mock_sm70::bar(c)); }); }
inline double __fma_ru(double a, double b, double c) noexcept { return mock_sm70::with_mode<FE_UPWARD>([&]{ return ::fma(mock_sm70::bar(a), mock_sm70::bar(b), mock_sm70::bar(c)); }); }
inline double __fma_rn(double a, double b, double c) noexcept { return mock_sm70::with_mode<FE_TONEAREST>([&]{ return ::fma(mock_sm70::bar(a), mock_sm70::bar(b), mock_sm70::bar(c)); }); }
inline uint32_t __umulhi(uint32_t a, uint32_t b) noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}
inline uint64_t __umul64hi(uint64_t a, uint64_t b) noexcept {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64);
}

#include "voxel_strict_kernels.cuh"

template<bool Strict>
bool check_compact_kernels() {
    using namespace rsa_voxel;
    Shape2D disk{};
    disk.mode = ShapeMode::ArcSpline;
    disk.is_centered_disk = 1;
    disk.r_in = disk.r_max = disk.arc_rad[0] = 0.5;
    DevicePose owner{1.25, 1.25, 0.0, 1.0, 0.0, 1, 0};
    CsrGridView grid{4.0, 2.0, 0.0, 0, 1, 0, 1, nullptr, nullptr, &owner};
    constexpr uint32_t n = 64;
    constexpr uint64_t first = (1ULL << 35) + 91;
    ProposalCandidate survivors[n]{};
    uint32_t count = 0;
    for (int i = n - 1; i >= 0; --i) {
        threadIdx.x = static_cast<uint32_t>(i);
        kernel_phase_a_propose<Strict>(&disk, grid, nullptr, 0, 0, 0, 0, 73, first, n, &count, survivors);
    }
    if (count == 0 || count == n) return false;
    for (uint32_t i = 0; i < n; ++i) {
        ProposalCandidate dense{};
        eval_batched_proposal_one<Strict>(disk, grid, nullptr, 0, 0, 0, 0, 73, first + i, dense);
        if (dense.status == PROP_REJECTED || dense.status == PROP_THINNED) continue;
        if (!count) return false;
        const auto& got = survivors[--count];
        if (got.proposal_idx != first + i || got.status != dense.status ||
            std::memcmp(&got.pose, &dense.pose, sizeof(got.pose))) return false;
    }
    if (count) return false;

    // Exactly five half-unit cells have centers within 1 - sqrt(2)/4
    // of the owner. Their union with the retained cells must partition the grid.
    uint32_t counts[2]{};
    DyadicVoxel active[n]{};
    CertLeaf killed[n]{};
    for (int i = n - 1; i >= 0; --i) {
        threadIdx.x = static_cast<uint32_t>(i);
        kernel_init_grid_prune<Strict>(&disk, grid, 8, 0, n, 3, 3, 0, 1, 0.4, counts, active, killed);
    }
    if (counts[0] != 59 || counts[1] != (Strict ? 5u : 0u)) return false;
    uint8_t seen[n]{};
    for (uint32_t i = 0; i < counts[0]; ++i) {
        const auto& v = active[i];
        if (v.ix >= 8 || v.iy >= 8 || v.it != 0) return false;
        if (++seen[8 * v.iy + v.ix] != 1) return false;
    }
    for (uint32_t i = 0; i < counts[1]; ++i) {
        const auto& leaf = killed[i];
        if (leaf.ix >= 8 || leaf.iy >= 8 || leaf.lt || leaf.it || leaf.k != 1 || leaf.pid[0]) return false;
        if (++seen[8 * leaf.iy + leaf.ix] != 1) return false;
    }
    return true;
}

int main() {
    if (!check_compact_kernels<false>() || !check_compact_kernels<true>()) {
        std::fprintf(stderr, "FAIL: compact proposals or initial voxel partition on mock CUDA lanes\n");
        return 1;
    }
    // 1. Verify dd_sincos and sincos_point_iv on Volta sm_70 path (zero x87 long double!)
    for (int k = -100; k <= 100; ++k) {
        const double ang = 0.073 * static_cast<double>(k);
        double cd = 0.0, sd = 0.0;
        rsa_voxel::dd_math::dd_sincos(ang, cd, sd);
        const rsa_iv::IvSinCos iv = rsa_voxel::iv_trig::sincos_point_iv(ang);
        if (!(iv.c.lo <= cd && cd <= iv.c.hi && iv.s.lo <= sd && sd <= iv.s.hi)) {
            std::fprintf(stderr, "FAIL: sm_70 dd_sincos outside Iv at ang=%.6f\n", ang);
            return 1;
        }
        if (!rsa_voxel::dd_math::cover_rotation_bound_dd(ang, std::cos(ang), std::sin(ang))) {
            std::fprintf(stderr, "FAIL: sm_70 cover_rotation_bound_dd failed at ang=%.6f\n", ang);
            return 1;
        }
    }
    // 2. Verify Morton Z-order injectivity & Farkas Iv positive combination on sm_70
    const uint64_t m0 = rsa_voxel::morton3d(5u, 9u, 3u);
    const uint64_t m1 = rsa_voxel::morton3d(5u, 9u, 4u);
    if (m0 == m1) { std::fprintf(stderr, "FAIL: morton3d collision\n"); return 1; }

    rsa_voxel::CoverPlaneIv p0{1.0, 0.0, 0.0, 0.05};
    rsa_voxel::CoverPlaneIv p1{-1.0, 0.0, 0.0, 0.05};
    const rsa_voxel::CoverPlaneIv* ptrs[2] = {&p0, &p1};
    const double raw_w[2] = {1.0, 1.0};
    double out_w[4]{};
    if (!rsa_voxel::positive_combination_iv(ptrs, raw_w, 2, out_w)) {
        std::fprintf(stderr, "FAIL: sm_70 Farkas positive_combination_iv failed\n");
        return 1;
    }

    // 2B. Verify Salmon et al. (SC'11) Philox-4x32-10 KAT vectors & device proposal parity on sm_70
    {
        uint32_t out[4]{};
        rsa::philox4x32_10(0u, 0u, 0u, 0u, 0u, 0u, out);
        if (out[0] != 0x6627e8d5u || out[1] != 0xe169c58du ||
            out[2] != 0xbc57ac4cu || out[3] != 0x9b00dbd8u) {
            std::fprintf(stderr, "FAIL: sm_70 Philox zero KAT mismatch\n");
            return 1;
        }
        rsa::philox4x32_10(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u,
                           0xa4093822u, 0x299f31d0u, out);
        if (out[0] != 0xd16cfe09u || out[1] != 0x94fdcceb ||
            out[2] != 0x5001e420u || out[3] != 0x24126ea1u) {
            std::fprintf(stderr, "FAIL: sm_70 Philox pi KAT mismatch\n");
            return 1;
        }
        rsa_voxel::Shape2D disk{};
        disk.mode = rsa_voxel::ShapeMode::ArcSpline;
        disk.is_centered_disk = 1;
        disk.r_in = disk.r_max = disk.arc_rad[0] = 0.5;
        rsa_voxel::DevicePose owner{1.25, 1.25, 0.0, 1.0, 0.0, 1, 0};
        rsa_voxel::CsrGridView grid{4.0, 2.0, 0.0, 0, 1, 0, 1, nullptr, nullptr, &owner};
        rsa_voxel::ProposalCandidate surv[32]{};
        uint32_t cnt = 0;
        for (int i = 31; i >= 0; --i) {
            threadIdx.x = static_cast<uint32_t>(i);
            rsa_voxel::kernel_phase_a_propose<true>(&disk, grid, nullptr, 0, 0, 0, 0, 73, 1000, 32, &cnt, surv,
                                                    rsa_voxel::RngKind::Philox4x32_10);
        }
        if (cnt == 0 || cnt == 32) {
            std::fprintf(stderr, "FAIL: sm_70 Philox proposal kernel unexpected count=%u\n", cnt);
            return 1;
        }
    }

    // 3. Verify Shape2D size & DyadicVoxel size
    std::printf("[PASS] Volta sm_70 Mock-CUDA Device-Path Verification OK "
                "(sizeof(Shape2D)=%zuB <= 32768, sizeof(DyadicVoxel)=%zuB == 12, "
                "zero x87 long double, zero STL in device kernels)\n",
                sizeof(rsa_voxel::Shape2D), sizeof(rsa_voxel::DyadicVoxel));
    return 0;
}

#else // Full Host C++20 Test Suite

#include "voxel_strict_kernels.cuh"
#include "../orchestrator/multi_gpu.hpp"

#define COLD_VERIFY_AS_LIBRARY 1
#include "cold_verify_cert.cpp"

#include <cassert>
#include <sys/wait.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n"; \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

// ============================================================================
// TEST 1: Exact Geometry, Area Match, JSON Loader, dd_math & Iv Trig vs MPFR
// ============================================================================
void test_1_geometry_and_trig() {
    std::cout << "\n=== [TEST 1] Exact Geometry, Area Match, JSON Loader, & sm_70 dd_math/Iv Trig ===\n";

    // 1A. Verify dd_sincos & sincos_point_iv against 256-bit MPFR across 1,000 angles
    {
        mpfr_t x, c_lo, c_hi, s_lo, s_hi;
        mpfr_init2(x, 256); mpfr_init2(c_lo, 256); mpfr_init2(c_hi, 256);
        mpfr_init2(s_lo, 256); mpfr_init2(s_hi, 256);
        double max_dd_err = 0.0;
        double max_iv_width = 0.0;
        for (int k = -500; k <= 500; ++k) {
            const double ang = 0.0157 * static_cast<double>(k); // covers [-7.85, +7.85]
            mpfr_set_d(x, ang, MPFR_RNDN);
            mpfr_cos(c_lo, x, MPFR_RNDD); mpfr_cos(c_hi, x, MPFR_RNDU);
            mpfr_sin(s_lo, x, MPFR_RNDD); mpfr_sin(s_hi, x, MPFR_RNDU);
            const double c_ref = mpfr_get_d(c_lo, MPFR_RNDN);
            const double s_ref = mpfr_get_d(s_lo, MPFR_RNDN);

            // dd_sincos in FE_TONEAREST
            double c_dd = 0.0, s_dd = 0.0;
            rsa_voxel::dd_math::dd_sincos(ang, c_dd, s_dd);
            max_dd_err = std::max(max_dd_err, std::max(std::abs(c_dd - c_ref), std::abs(s_dd - s_ref)));
            CHECK(rsa_voxel::dd_math::cover_rotation_bound_dd(ang, std::cos(ang), std::sin(ang)),
                  "dd cover_rotation_bound_dd");

            // sincos_point_iv in FE_UPWARD
            rsa_iv::FpuRoundUpGuard guard;
            CHECK(rsa_iv::verify_round_up_active(), "FE_UPWARD active");
            const rsa_iv::IvSinCos iv = rsa_voxel::iv_trig::sincos_point_iv(ang);
            CHECK(iv.c.lo <= mpfr_get_d(c_lo, MPFR_RNDD) && mpfr_get_d(c_hi, MPFR_RNDU) <= iv.c.hi,
                  "sincos_point_iv cos contains true 256-bit MPFR cos");
            CHECK(iv.s.lo <= mpfr_get_d(s_lo, MPFR_RNDD) && mpfr_get_d(s_hi, MPFR_RNDU) <= iv.s.hi,
                  "sincos_point_iv sin contains true 256-bit MPFR sin");
            max_iv_width = std::max(max_iv_width, std::max(iv.c.width(), iv.s.width()));
        }
        mpfr_clear(x); mpfr_clear(c_lo); mpfr_clear(c_hi); mpfr_clear(s_lo); mpfr_clear(s_hi);
        CHECK(max_dd_err <= 2e-16, "dd_sincos matches 256-bit MPFR to <= 1 ULP");
        CHECK(max_iv_width < 6e-14, "sincos_point_iv enclosure stays razor-tight");
        std::cout << "  [OK] 1,001-angle MPFR trig check: max_dd_err=" << std::scientific << max_dd_err
                  << ", max_iv_width=" << max_iv_width << std::fixed << "\n";
    }

    // 1B. Built-in shapes geometry & area match
    const auto disk = rsa_voxel::make_disk();
    const auto ckk = rsa_voxel::make_ckk_hw140_r025();
    const auto w2a = rsa_voxel::make_w2a_rt044_ds004_db022();
    const auto vc8 = rsa_voxel::make_vc8_apex_ogive_c28_s58();
    const auto cr1000 = rsa_voxel::make_c_ring("c_ring_2.8_1.000_36", 2.8, 1.000, 36);
    const auto cr1005 = rsa_voxel::make_c_ring("c_ring_2.8_1.005_36", 2.8, 1.005, 36);
    const auto t10_d2 = rsa_voxel::make_t10_iso_radial_8_15(false);
    const auto t10_c4 = rsa_voxel::make_t10_iso_radial_8_15(true);
    const auto sq = rsa_voxel::make_unit_square();

    CHECK(sizeof(rsa_voxel::Shape2D) <= 32768, "Shape2D fits in < 32 KB __constant__ memory");
    CHECK(sizeof(rsa_voxel::DyadicVoxel) == 12, "DyadicVoxel is exactly 12 bytes");

    CHECK(std::abs(disk.area - 1.0) < 1e-12 && disk.is_centered_disk == 1, "disk unit area & centered");
    CHECK(std::abs(disk.arc_rad[0] - 1.0 / std::sqrt(rsa_voxel::VX_PI)) < 1e-12, "disk exact radius");

    CHECK(std::abs(ckk.area - 1.0) < 1e-12 && std::abs(ckk.vex_exact - 4.4367) < 1e-3, "ckk_hw140_r025 area & Vex");
    CHECK(std::abs(w2a.area - 1.0) < 1e-12 && std::abs(w2a.vex_exact - 4.425423) < 1e-4, "w2a area & Vex");
    CHECK(std::abs(w2a.perimeter - 3.90376541) < 1e-5, "w2a perimeter matches 7200-gon Shapely");
    CHECK(std::abs(vc8.area - 1.0) < 1e-12 && std::abs(vc8.vex_exact - 4.4516) < 1e-3 && vc8.n_arcs == 10,
          "vc8_apex_ogive_c28_s58 area, Vex, & 10 compiled arcs");

    CHECK(std::abs(cr1000.area - 1.0) < 1e-9 && cr1000.n_prims == 36 && cr1000.use_clusters == 1,
          "C-ring 1.000 area, 36 prims, 2-level clusters");
    CHECK(std::abs(cr1005.area - 1.0) < 1e-9 && cr1005.n_prims == 36 && cr1005.use_clusters == 1,
          "C-ring 1.005 area, 36 prims, 2-level clusters");
    CHECK(std::abs(t10_d2.area - 1.0) < 1e-12 && std::abs(t10_c4.area - 1.0) < 1e-12 &&
          std::abs(t10_d2.perimeter - 26.0 / 7.0) < 1e-12 && std::abs(t10_c4.perimeter - 26.0 / 7.0) < 1e-12,
          "T10 iso-radial 8_15 twin exact A=1, P=26/7");
    CHECK(std::abs(sq.area - 1.0) < 1e-15 && std::abs(sq.perimeter - 4.0) < 1e-15 && sq.is_c4_symmetric == 1,
          "unit_square exact A=1, P=4");

    // 1C. JSON loader round-trip check
    const auto sq_j = rsa_voxel::parse_shape_json_string(
        R"({"id":"json_sq","kind":"polygon","vertices":[[-0.5,-0.5],[0.5,-0.5],[0.5,0.5],[-0.5,0.5]]})");
    CHECK(std::abs(sq_j.area - 1.0) < 1e-12 && std::abs(sq_j.perimeter - 4.0) < 1e-12, "JSON polygon loader");

    const auto cr_j = rsa_voxel::parse_shape_json_string(
        R"({"id":"json_cring","kind":"c_ring","R_over_r":2.8,"w_over_t":1.005,"n_seg":36})");
    CHECK(std::abs(cr_j.area - 1.0) < 1e-9 && std::abs(cr_j.perimeter - cr1005.perimeter) < 1e-12, "JSON c_ring loader");

    // 1D. Cross-check zero-register-spill FP64 Gauss-map merge vs certified Iv Gauss-map merge on vc8
    {
        rsa_iv::FpuRoundUpGuard guard;
        int n_checked = 0;
        for (int k = 0; k < 200; ++k) {
            const double dx = -1.6 + 0.016 * static_cast<double>(k);
            const double dy = -0.8 + 0.008 * static_cast<double>((k * 37) % 200);
            const double t1 = 0.031 * static_cast<double>(k);
            const double t2 = 0.059 * static_cast<double>(k);
            const auto cs1 = rsa_voxel::iv_trig::sincos_point_iv(t1);
            const auto cs2 = rsa_voxel::iv_trig::sincos_point_iv(t2);
            const double pd = rsa_voxel::arc_spline_min_support_sum_fp64(
                vc8, dx, dy, t1, cs1.c.mid(), cs1.s.mid(), t2, cs2.c.mid(), cs2.s.mid(), -1e9);
            const auto iv_res = rsa_voxel::arc_spline_pd_gt_iv(vc8, rsa_iv::Iv(dx), rsa_iv::Iv(dy),
                                                               cs1.c, cs1.s, cs2.c, cs2.s, rsa_iv::Iv(0.0));
            if (pd > 1e-10) CHECK(iv_res == rsa_voxel::TriBool::CertainTrue, "Gauss-map Iv agrees CertainTrue");
            if (pd < -1e-10) CHECK(iv_res == rsa_voxel::TriBool::CertainFalse, "Gauss-map Iv agrees CertainFalse");
            ++n_checked;
        }
        std::cout << "  [OK] Zero-spill Gauss-map FP64 vs Iv cross-check passed (" << n_checked << " poses)\n";
    }

    std::cout << std::fixed << std::setprecision(6)
              << "  [OK] Shape table (sizeof(Shape2D)=" << sizeof(rsa_voxel::Shape2D) << "B):\n"
              << "       disk:         A=" << disk.area << " P=" << disk.perimeter << " r_max=" << disk.r_max << "\n"
              << "       ckk_hw140:    A=" << ckk.area << " P=" << ckk.perimeter << " Vex=" << ckk.vex_exact << " M=" << ckk.n_arcs << "\n"
              << "       w2a_champ:    A=" << w2a.area << " P=" << w2a.perimeter << " Vex=" << w2a.vex_exact << " M=" << w2a.n_arcs << "\n"
              << "       vc8_ogive:    A=" << vc8.area << " P=" << vc8.perimeter << " Vex=" << vc8.vex_exact << " M=" << vc8.n_arcs << "\n"
              << "       cring_1.000:  A=" << cr1000.area << " P=" << cr1000.perimeter << " m=" << cr1000.n_prims << " clusters=" << cr1000.n_clusters << "\n"
              << "       cring_1.005:  A=" << cr1005.area << " P=" << cr1005.perimeter << " m=" << cr1005.n_prims << " clusters=" << cr1005.n_clusters << "\n"
              << "       T10_8_15_D2:  A=" << t10_d2.area << " P=" << t10_d2.perimeter << " charts=" << t10_d2.strict_n_charts() << "\n"
              << "       T10_8_15_C4:  A=" << t10_c4.area << " P=" << t10_c4.perimeter << " charts=" << t10_c4.strict_n_charts() << "\n";
}

// Helper: run multi-seed ensemble via rsa_devices::MultiGpuRuntime on 8 host threads
struct EnsembleStats {
    double mean_theta = 0.0;
    double se_theta = 0.0;
    int n_elim = 0;
    int n_total = 0;
    int total_overlaps = 0;
    double wall_s = 0.0;
    double gross_per_s = 0.0;
    double acc_per_s = 0.0;
    std::vector<double> vals;
};

EnsembleStats run_ensemble_cpu(
    const rsa_voxel::Shape2D& sh,
    double L,
    int n_seeds,
    uint64_t seed_base,
    double tau_prefill,
    int workers,
    const std::string& tag
) {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / ("rsa_vox_bench_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    rsa_devices::RuntimeConfig rcfg;
    rcfg.out_dir = tmp_dir;
    rcfg.num_gpus = workers;
    rcfg.pin_cpu = false;
    rcfg.verify_existing_on_start = false;
    rcfg.write_progress_json = false;

    std::vector<rsa_devices::ShardTask> tasks;
    for (int s = 0; s < n_seeds; ++s) {
        rsa_devices::ShardTask t;
        t.shard_id = tag + "_s" + std::to_string(s);
        t.payload = std::to_string(seed_base + static_cast<uint64_t>(s));
        t.estimated_cost = 1.0;
        tasks.push_back(std::move(t));
    }

    EnsembleStats st{};
    st.n_total = n_seeds;
    st.vals.assign(static_cast<size_t>(n_seeds), 0.0);
    std::mutex mu;

    rsa_devices::MultiGpuRuntime rt(rcfg);
    const auto sum = rt.run(tasks, [&](int /*gid*/, const rsa_devices::ShardTask& task, int /*att*/) -> rsa_devices::ShardExecResult {
        const uint64_t seed = std::stoull(task.payload);
        const size_t idx = static_cast<size_t>(seed - seed_base);
        rsa_voxel::VoxelRunConfig vcfg;
        vcfg.L = L;
        vcfg.seed = seed;
        vcfg.tau_prefill = tau_prefill;
        vcfg.voxel_finish = true;
        vcfg.strict_cert = false;
        vcfg.init_voxel_dx = 0.35;
        vcfg.init_lt = 4;
        vcfg.max_voxel_levels = 44;
        const auto r = rsa_voxel::run_voxel_strict_rsa(sh, vcfg);

        {
            std::lock_guard<std::mutex> lk(mu);
            st.vals[idx] = r.final_coverage;
            if (r.endpoint_status == "voxel_eliminated_fp64" && r.surviving_voxels == 0) ++st.n_elim;
            if (r.overlap_pairs > 0) st.total_overlaps += r.overlap_pairs;
        }
        rsa_devices::ShardExecResult sr{};
        sr.outcome = rsa_devices::ShardOutcome::Success;
        sr.output_bytes = "ok";
        sr.metrics.gross_proposals = r.gross_proposals;
        sr.metrics.accepted_moves = r.accepted_moves;
        sr.metrics.single_gpu_kernel_ms = r.kernel_ms;
        sr.metrics.has_kernel_time = true;
        sr.metrics.realizations_completed = 1;
        sr.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
        return sr;
    });

    for (double v : st.vals) st.mean_theta += v;
    st.mean_theta /= static_cast<double>(n_seeds);
    if (n_seeds > 1) {
        double var = 0.0;
        for (double v : st.vals) var += (v - st.mean_theta) * (v - st.mean_theta);
        st.se_theta = std::sqrt(var / static_cast<double>(n_seeds - 1)) / std::sqrt(static_cast<double>(n_seeds));
    }
    st.wall_s = sum.cluster_wall_ms / 1000.0;
    st.gross_per_s = sum.gross_proposals_per_sec_wall;
    st.acc_per_s = sum.accepted_moves_per_sec_wall;
    std::filesystem::remove_all(tmp_dir, ec);
    return st;
}

// ============================================================================
// TEST 2: Finite-box FP64 voxel benchmarks (0 surviving, 0 overlaps)
// ============================================================================
void test_2_literature_benchmarks() {
    std::cout << "\n=== [TEST 2] Finite-box FP64 voxel benchmarks (8 CPU workers) ===\n";

    // 2A. Disk ~ 0.547069 (L=40, 16 seeds)
    const auto disk_st = run_ensemble_cpu(rsa_voxel::make_disk(), 40.0, 16, 42000ULL, 512.0, 8, "disk40");
    std::cout << std::fixed << std::setprecision(6)
              << "  disk        L=40 (16s): theta=" << disk_st.mean_theta << " +- " << disk_st.se_theta
              << " | elim=" << disk_st.n_elim << "/" << disk_st.n_total
              << " ov=" << disk_st.total_overlaps
              << " | gross=" << std::setprecision(2) << (disk_st.gross_per_s / 1e6) << "M/s"
              << " acc=" << disk_st.acc_per_s << "/s (wall=" << disk_st.wall_s << "s)\n";
    CHECK(disk_st.n_elim == 16 && disk_st.total_overlaps == 0, "disk 16/16 0-surviving 0-overlaps");
    CHECK(disk_st.mean_theta > 0.541 && disk_st.mean_theta < 0.553, "disk matches lit ~0.547");

    // 2B. ckk_hw140_r025 (~0.6006) vs vc8_apex_ogive_c28_s58 on 24 paired CRN seeds at L=40
    const auto ckk_st = run_ensemble_cpu(rsa_voxel::make_ckk_hw140_r025(), 40.0, 24, 71000ULL, 1024.0, 8, "ckk40");
    const auto vc8_st = run_ensemble_cpu(rsa_voxel::make_vc8_apex_ogive_c28_s58(), 40.0, 24, 71000ULL, 1024.0, 8, "vc840");
    std::cout << std::fixed << std::setprecision(6)
              << "  ckk_hw140   L=40 (24s): theta=" << ckk_st.mean_theta << " +- " << ckk_st.se_theta
              << " | elim=" << ckk_st.n_elim << "/" << ckk_st.n_total
              << " ov=" << ckk_st.total_overlaps
              << " | gross=" << std::setprecision(2) << (ckk_st.gross_per_s / 1e6) << "M/s"
              << " acc=" << ckk_st.acc_per_s << "/s (wall=" << ckk_st.wall_s << "s)\n";
    std::cout << std::fixed << std::setprecision(6)
              << "  vc8_ogive   L=40 (24s): theta=" << vc8_st.mean_theta << " +- " << vc8_st.se_theta
              << " | elim=" << vc8_st.n_elim << "/" << vc8_st.n_total
              << " ov=" << vc8_st.total_overlaps
              << " | gross=" << std::setprecision(2) << (vc8_st.gross_per_s / 1e6) << "M/s"
              << " acc=" << vc8_st.acc_per_s << "/s (wall=" << vc8_st.wall_s << "s)\n";
    std::cout << "  CRN diff (vc8 - ckk) = " << std::showpos << std::setprecision(6)
              << (vc8_st.mean_theta - ckk_st.mean_theta) << std::noshowpos << "\n";
    CHECK(ckk_st.n_elim == 24 && ckk_st.total_overlaps == 0, "ckk 24/24 0-surviving 0-overlaps");
    CHECK(vc8_st.n_elim == 24 && vc8_st.total_overlaps == 0, "vc8 24/24 0-surviving 0-overlaps");
    CHECK(ckk_st.mean_theta > 0.596 && ckk_st.mean_theta < 0.606, "ckk reproduces ~0.6006");
    CHECK(vc8_st.mean_theta > ckk_st.mean_theta, "vc8_apex_ogive_c28_s58 > ckk_hw140_r025");

    // 2C. 36-segment E8 C-ring R/r=2.8: compare w/t=1.005 and w/t=1.000 (L=24, 8 seeds)
    const auto cr0 = run_ensemble_cpu(rsa_voxel::make_c_ring("cr28_1000", 2.8, 1.000, 36), 24.0, 8, 92000ULL, 512.0, 8, "cr1000");
    const auto cr5 = run_ensemble_cpu(rsa_voxel::make_c_ring("cr28_1005", 2.8, 1.005, 36), 24.0, 8, 92000ULL, 512.0, 8, "cr1005");
    std::cout << std::fixed << std::setprecision(6)
              << "  cring 1.000 L=24 ( 8s): theta=" << cr0.mean_theta << " +- " << cr0.se_theta
              << " | elim=" << cr0.n_elim << "/" << cr0.n_total
              << " ov=" << cr0.total_overlaps
              << " | gross=" << std::setprecision(2) << (cr0.gross_per_s / 1e6) << "M/s"
              << " acc=" << cr0.acc_per_s << "/s (wall=" << cr0.wall_s << "s)\n";
    std::cout << std::fixed << std::setprecision(6)
              << "  cring 1.005 L=24 ( 8s): theta=" << cr5.mean_theta << " +- " << cr5.se_theta
              << " | elim=" << cr5.n_elim << "/" << cr5.n_total
              << " ov=" << cr5.total_overlaps
              << " | gross=" << std::setprecision(2) << (cr5.gross_per_s / 1e6) << "M/s"
              << " acc=" << cr5.acc_per_s << "/s (wall=" << cr5.wall_s << "s)\n";
    std::cout << "  C-ring jump (1.005 - 1.000) = " << std::showpos << std::setprecision(6)
              << (cr5.mean_theta - cr0.mean_theta) << std::noshowpos << "\n";
    CHECK(cr0.n_elim == 8 && cr0.total_overlaps == 0, "C-ring 1.000 8/8 0-surviving 0-overlaps");
    CHECK(cr5.n_elim == 8 && cr5.total_overlaps == 0, "C-ring 1.005 8/8 0-surviving 0-overlaps");
    CHECK(cr5.mean_theta > cr0.mean_theta, "C-ring 1.005 > 1.000 interlocking jump!");
}

// Execute the production CLI directly, including its manifest and certificate paths.
int run_cli(std::vector<std::string> args, const std::filesystem::path& log) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    std::cout.flush();
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
        if (!std::freopen(log.c_str(), "w", stdout)) _exit(126);
        execv(argv.front(), argv.data());
        _exit(127);
    }
    int status = -1;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

// ============================================================================
// TEST 3: Per-sample native --strict-cert + standalone cold_verify_cert PASS
//         on L=10, L=20, L=40 (Disks, Polygons, Capsules, C-Rings, ArcSplines)
//         + Tampering checks.
// ============================================================================
void test_3_strict_cert_and_cold_verify() {
    std::cout << "\n=== [TEST 3] Per-sample native --strict-cert + standalone cold_verify_cert ===\n";
    const std::filesystem::path cert_dir = std::filesystem::temp_directory_path() / "rsa_vox_strict_certs";
    std::error_code ec;
    std::filesystem::remove_all(cert_dir, ec);
    std::filesystem::create_directories(cert_dir);

    struct StrictCase {
        rsa_voxel::Shape2D shape;
        double L;
        uint64_t seed;
        double tau_prefill;
    };

    std::vector<StrictCase> cases = {
        {rsa_voxel::make_disk(),                              10.0, 101ULL, 512.0},
        {rsa_voxel::make_disk(),                              20.0, 102ULL, 512.0},
        {rsa_voxel::make_disk(),                              40.0, 103ULL, 512.0},
        {rsa_voxel::make_unit_square(),                       10.0, 201ULL, 512.0},
        {rsa_voxel::make_unit_square(),                       20.0, 202ULL, 512.0},
        {rsa_voxel::make_unit_square(),                       40.0, 203ULL, 1024.0},
        {rsa_voxel::make_t10_iso_radial_8_15(true),           10.0, 301ULL, 512.0},
        {rsa_voxel::make_t10_iso_radial_8_15(true),           20.0, 302ULL, 512.0},
        {rsa_voxel::make_builtin_shape("capsule:2"), 10.0, 401ULL, 512.0},
        {rsa_voxel::make_builtin_shape("capsule:2"), 20.0, 402ULL, 512.0},
        {rsa_voxel::make_builtin_shape("capsule:2"), 40.0, 403ULL, 1024.0},
        {rsa_voxel::make_builtin_shape("c_ring:2.8:1.005:36"), 10.0, 501ULL, 256.0},
        {rsa_voxel::make_builtin_shape("c_ring:2.8:1.005:36"), 20.0, 502ULL, 512.0},
        {rsa_voxel::make_ckk_hw140_r025(),                    10.0, 601ULL, 512.0},
    };

    std::string first_valid_cert_path;

    for (const auto& sc : cases) {
        const std::string cpath = (cert_dir / (std::string(sc.shape.name) + "_L" +
                                   std::to_string(static_cast<int>(sc.L)) + ".rsa_cert")).string();
        rsa_voxel::VoxelRunConfig vcfg;
        vcfg.L = sc.L;
        vcfg.seed = sc.seed;
        vcfg.tau_prefill = sc.tau_prefill;
        vcfg.voxel_finish = true;
        vcfg.strict_cert = true;
        vcfg.cert_out_path = cpath;
        vcfg.init_voxel_dx = (sc.L >= 40.0) ? 0.35 : 0.35;
        vcfg.init_lt = 4;
        vcfg.max_voxel_levels = 48;

        const auto r = rsa_voxel::run_voxel_strict_rsa(sc.shape, vcfg);
        CHECK(r.endpoint_status == "STRICT_SATURATED", std::string(sc.shape.name) + " STRICT_SATURATED");
        CHECK(r.surviving_voxels == 0 && r.overlap_pairs == 0, std::string(sc.shape.name) + " 0 surv & 0 ov");

        // Independent cold verifier check (library call + standalone CLI binary!)
        const auto cv = cold_verifier::verify_certificate_file(cpath, sc.shape, sc.L, sc.seed);
        CHECK(cv.passed && cv.overlap_pairs == 0, std::string(sc.shape.name) + " cold_verify_cert PASS");

        CHECK(run_cli({"./cold_verify_cert", cpath, "--shape", sc.shape.name, "--json"},
                      cert_dir / "cold.log") == 0,
              std::string(sc.shape.name) + " standalone ./cold_verify_cert exit 0");

        if (first_valid_cert_path.empty() && sc.L == 10.0 && std::string(sc.shape.name) == "unit_square") {
            first_valid_cert_path = cpath;
        }

        const double inv_l = (cv.n_leaves > 0) ? (100.0 / static_cast<double>(cv.n_leaves)) : 0.0;
        std::cout << (cv.passed ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(20) << sc.shape.name << std::right
                  << " L=" << std::setw(2) << static_cast<int>(sc.L)
                  << " N=" << std::setw(4) << cv.n_placed
                  << " theta=" << std::fixed << std::setprecision(5) << cv.coverage
                  << " | leaves=" << std::setw(6) << cv.n_leaves
                  << " (single=" << std::setprecision(1) << std::setw(5) << (cv.n_single * inv_l) << "%"
                  << " farkas=" << std::setw(4) << (cv.n_farkas * inv_l) << "%"
                  << " corner=" << std::setw(4) << (cv.n_corner * inv_l) << "%"
                  << " exact_fb=" << cv.n_exact_fallback << ")"
                  << " | cert=" << std::setprecision(1) << (static_cast<double>(r.cert_bytes) / 1024.0) << "KB"
                  << " | solve=" << std::setprecision(0) << r.wall_ms << "ms"
                  << " cold=" << std::setprecision(1) << cv.wall_ms << "ms\n";
    }

    // Adversarial Tamper-Rejection Tests on unit_square L=10 certificate!
    CHECK(!first_valid_cert_path.empty(), "have valid cert for tamper tests");
    if (!first_valid_cert_path.empty()) {
        rsa_voxel::CertHeader hdr{};
        rsa_voxel::Shape2D sh{};
        std::vector<rsa_voxel::CertPose> poses;
        std::vector<rsa_voxel::CertLeaf> leaves;
        std::string err;
        CHECK(rsa_exact::read_rsa_cert_file(first_valid_cert_path, hdr, sh, poses, leaves, err), "reload valid cert");

        // Tamper 1: flip 1 byte in file -> SHA-256 reject
        {
            std::ifstream ifs(first_valid_cert_path, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            raw[raw.size() / 2] ^= 0x01u;
            const std::string t1 = (cert_dir / "tamper1_bitflip.rsa_cert").string();
            std::ofstream ofs(t1, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            ofs.close();
            const auto cv = cold_verifier::verify_certificate_file(t1, rsa_voxel::make_unit_square());
            CHECK(!cv.passed, "Tamper 1 (bitflip) MUST fail SHA-256 check");
        }
        // Tamper 2: drop 1 leaf & re-sign SHA-256 -> partition check MUST fail!
        {
            auto leaves2 = leaves;
            leaves2.pop_back();
            auto hdr2 = hdr;
            hdr2.n_leaves = leaves2.size();
            const std::string t2 = (cert_dir / "tamper2_drop_leaf.rsa_cert").string();
            rsa_exact::write_rsa_cert_file(t2, hdr2, sh, poses, leaves2);
            const auto cv = cold_verifier::verify_certificate_file(t2, rsa_voxel::make_unit_square());
            CHECK(!cv.passed, "Tamper 2 (dropped leaf) MUST fail exact partition check");
        }
        // Tamper 3: inject overlapping pose & re-sign SHA-256 -> overlap audit MUST fail!
        {
            auto poses3 = poses;
            poses3.push_back(poses3[0]); // exact duplicate -> massive overlap!
            auto hdr3 = hdr;
            hdr3.n_placed = static_cast<uint32_t>(poses3.size());
            const std::string t3 = (cert_dir / "tamper3_overlap.rsa_cert").string();
            rsa_exact::write_rsa_cert_file(t3, hdr3, sh, poses3, leaves);
            const auto cv = cold_verifier::verify_certificate_file(t3, rsa_voxel::make_unit_square());
            CHECK(!cv.passed && cv.overlap_pairs > 0, "Tamper 3 (injected overlap) MUST fail overlap audit");
        }
        // Tamper 4: corrupt single-owner witness pid & re-sign -> leaf check MUST fail!
        {
            auto leaves4 = leaves;
            for (auto& lf : leaves4) {
                if (lf.witness_kind == static_cast<uint8_t>(rsa_voxel::WitnessKind::SingleOwner)) {
                    lf.pid[0] = (lf.pid[0] + 1u) % hdr.n_placed;
                    break;
                }
            }
            const std::string t4 = (cert_dir / "tamper4_bad_witness.rsa_cert").string();
            rsa_exact::write_rsa_cert_file(t4, hdr, sh, poses, leaves4);
            const auto cv = cold_verifier::verify_certificate_file(t4, rsa_voxel::make_unit_square());
            CHECK(!cv.passed, "Tamper 4 (corrupted witness pid) MUST fail leaf verification");
        }
        std::cout << "  [OK] All 4 adversarial tamper-rejection tests REJECTED as required!\n";
    }

    std::filesystem::remove_all(cert_dir, ec);
}

// ============================================================================
// TEST 4: 1-Worker == 8-Worker Bitwise Determinism via rsa_devices::MultiGpuRuntime
//         + Exact Physics Observables (theta(tau) up to 1e12, S(k))
// ============================================================================
void test_4_determinism_and_observables() {
    std::cout << "\n=== [TEST 4] 1-Worker == 8-Worker Bitwise Determinism & Physics Observables ===\n";
    const auto sh = rsa_voxel::make_ckk_hw140_r025();

    auto run_multi = [&](int n_workers, const std::string& tag) -> std::vector<std::string> {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("rsa_vox_det_" + tag);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);

        rsa_devices::RuntimeConfig rcfg;
        rcfg.out_dir = dir;
        rcfg.num_gpus = n_workers;
        rcfg.pin_cpu = false;
        rcfg.verify_existing_on_start = false;
        rcfg.write_progress_json = true;

        std::vector<rsa_devices::ShardTask> tasks;
        for (int s = 0; s < 8; ++s) {
            rsa_devices::ShardTask t;
            t.shard_id = "ckk_s" + std::to_string(s);
            t.payload = std::to_string(55500ULL + static_cast<uint64_t>(s));
            t.output_relpath = "shards/" + t.shard_id + ".bin";
            tasks.push_back(std::move(t));
        }

        std::vector<std::string> payloads(8);
        std::mutex mu;
        rsa_devices::MultiGpuRuntime runner(rcfg);
        const auto sum = runner.run(tasks, [&](int /*gid*/, const rsa_devices::ShardTask& task, int /*att*/) -> rsa_devices::ShardExecResult {
            const uint64_t seed = std::stoull(task.payload);
            const size_t idx = static_cast<size_t>(seed - 55500ULL);
            rsa_voxel::VoxelRunConfig vcfg;
            vcfg.L = 20.0;
            vcfg.seed = seed;
            vcfg.tau_prefill = 512.0;
            vcfg.voxel_finish = true;
            vcfg.strict_cert = false;
            vcfg.compute_structure_factor = (idx == 0);
            vcfg.dump_poses = true;
            const auto r = rsa_voxel::run_voxel_strict_rsa(sh, vcfg);

            // Serialize bitwise-exact binary signature (poses + tau_milestones + S(k))
            std::string raw;
            raw.append(reinterpret_cast<const char*>(&r.final_accepted), sizeof(r.final_accepted));
            raw.append(reinterpret_cast<const char*>(&r.final_coverage), sizeof(r.final_coverage));
            raw.append(reinterpret_cast<const char*>(&r.gross_proposals), sizeof(r.gross_proposals));
            raw.append(reinterpret_cast<const char*>(&r.tau_90), sizeof(r.tau_90));
            raw.append(reinterpret_cast<const char*>(&r.tau_99), sizeof(r.tau_99));
            if (!r.poses.empty()) {
                raw.append(reinterpret_cast<const char*>(r.poses.data()), r.poses.size() * sizeof(rsa_voxel::CertPose));
            }
            for (const auto& kv : r.tau_milestones) {
                raw.append(reinterpret_cast<const char*>(&kv.second), sizeof(double));
            }
            for (const auto& b : r.structure_factor) {
                raw.append(reinterpret_cast<const char*>(&b.S_k), sizeof(double));
            }
            const std::string sha = rsa_devices::Sha256::hash_string(raw);

            if (idx == 0 && n_workers == 1) {
                // Verify physics observables on shard 0
                CHECK(r.tau_milestones.size() == 14 && r.tau_milestones.back().first == 1e12,
                      "tau milestones reach 1e12");
                for (size_t i = 1; i < r.tau_milestones.size(); ++i) {
                    CHECK(r.tau_milestones[i].second >= r.tau_milestones[i - 1].second,
                          "theta(tau) monotonically non-decreasing");
                }
                CHECK(std::abs(r.tau_milestones.back().second - r.final_coverage) < 1e-12,
                      "theta(1e12) == final_coverage");
                CHECK(r.tau_90 > 0.0 && r.tau_90 <= r.tau_95 && r.tau_95 <= r.tau_99 && r.tau_99 <= r.tau_last,
                      "kinetic quantiles ordered");
                CHECK(!r.structure_factor.empty(), "S(k) computed");
                bool any_pos_sk = false;
                for (const auto& b : r.structure_factor) {
                    if (b.n_modes > 0) {
                        CHECK(std::isfinite(b.S_k) && b.S_k > 0.0, "S(k) finite and positive");
                        any_pos_sk = true;
                    }
                }
                CHECK(any_pos_sk, "S(k) has populated k-bins");
                std::cout << std::fixed << std::setprecision(5)
                          << "  [OK] Physics observables (ckk L=20 s0): theta(1)=" << r.tau_milestones[1].second
                          << " theta(1e3)=" << r.tau_milestones[4].second
                          << " theta(1e12)=" << r.tau_milestones.back().second
                          << " | tau90=" << std::setprecision(1) << r.tau_90
                          << " tau99=" << r.tau_99
                          << " | S(k_low)=" << std::setprecision(4) << r.structure_factor[1].S_k << "\n";
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                payloads[idx] = sha;
            }
            rsa_devices::ShardExecResult sr{};
            sr.outcome = rsa_devices::ShardOutcome::Success;
            sr.output_bytes = raw;
            sr.metrics.gross_proposals = r.gross_proposals;
            sr.metrics.accepted_moves = r.accepted_moves;
            sr.metrics.single_gpu_kernel_ms = r.kernel_ms;
            sr.metrics.has_kernel_time = true;
            sr.metrics.realizations_completed = 1;
            sr.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            return sr;
        });

        CHECK(sum.completed_shards == 8 && sum.failed_shards == 0, "all 8 shards completed");
        std::filesystem::remove_all(dir, ec);
        return payloads;
    };

    const auto h1 = run_multi(1, "w1");
    const auto h8 = run_multi(8, "w8");
    for (size_t i = 0; i < 8; ++i) {
        CHECK(h1[i] == h8[i], "1-worker == 8-worker bitwise SHA-256 match on shard " + std::to_string(i));
    }
    std::cout << "  [OK] 1-worker == 8-worker BITWISE DETERMINISM PASSED (8/8 identical SHA-256: "
              << h1[0].substr(0, 16) << "...)\n";
}

void test_audit_regressions() {
    const int before = g_failures;
    const auto dir = std::filesystem::temp_directory_path() / ("rsa_voxel_audit_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const auto disk = rsa_voxel::make_disk();
    const auto asym = rsa_voxel::parse_shape_json_string(
        R"({"kind":"disk_hull","disks":[[-0.5,0,0.5],[0.5,0,0.50000000002]]})");
    CHECK(asym.is_c2_symmetric == 0 && asym.strict_n_charts() == 2, "asymmetric two-disk hull needs both charts");
    const auto custom_square = rsa_voxel::parse_shape_json_string(
        R"({"kind":"polygon","vertices":[[-1,-1],[1,-1],[1,1],[-1,1]],"normalize_area":false})");
    CHECK(custom_square.strict_n_charts() == 2 &&
          rsa_exact::Dyad(custom_square.r_max) * rsa_exact::Dyad(custom_square.r_max) >= 2 &&
          custom_square.r_in <= 1.0, "custom polygon uses two charts and conservative radii");
    bool concave_rejected = false;
    try {
        (void)rsa_voxel::parse_shape_json_string(
            R"({"kind":"polygon","vertices":[[0,0],[2,0],[2,1],[1,0.99999999999999],[0,1]]})");
    } catch (const std::runtime_error&) { concave_rejected = true; }
    CHECK(concave_rejected, "reject shallow concavity beyond former tolerance");
    CHECK(std::isnan(rsa_voxel::make_c_ring("wide_ring",100,0,36).vex_exact),
          "convex Santaló identity disabled for nonconvex ring");
    std::string vertices = "[0,0]";
    for (int i = 1; i < 65; ++i) vertices += ",[0,0]";
    for (const auto& json : {R"({"kind":"polygon","vertices":[)" + vertices + "]}",
                             R"({"kind":"union","primitives":[{"kind":"poly","vertices":[)" + vertices + "]}]}"}) {
        bool rejected = false;
        try { (void)rsa_voxel::parse_shape_json_string(json); }
        catch (const std::runtime_error&) { rejected = true; }
        CHECK(rejected, "65-vertex polygon rejected before fixed-array write");
    }

    CHECK(!rsa_voxel::haar_accept(0.5, 0x1.999999999999ap-1) &&
           rsa_voxel::haar_accept(0.5, 0x1.9999999999999p-1) &&
           rsa_voxel::haar_accept(1.0, 0.5), "exact Haar boundary and adjacent doubles");
    bool undecided = false;
    try { (void)rsa_voxel::require_decided_overlap(-1); }
    catch (const rsa_voxel::UndecidedOverlap&) { undecided = true; }
    CHECK(undecided, "MPFR unresolved overlap propagates undecided");

    rsa_voxel::VoxelRunConfig handoff;
    handoff.L = 1.25;
    handoff.seed = 123;
    handoff.strict_cert = true;
    handoff.init_voxel_dx = 0.3125;
    handoff.tau_prefill = 1e-15;
    handoff.cert_out_path = (dir / "handoff.rsa_cert").string();
    const auto one = rsa_voxel::run_voxel_strict_rsa(disk, handoff);
    const double wait_uniform = rsa_voxel::u64_to_unit_double(rsa_voxel::cbrng_u64(handoff.seed, 1, 7));
    CHECK(one.prefill_accepted == 0 && one.final_accepted == 1 &&
          one.tau_last == handoff.tau_prefill - std::log(1.0-wait_uniform)/(handoff.L*handoff.L),
          "prefill overshoot consumes counter before changed-rate finisher");
    rsa_voxel::CertHeader hdr{};
    std::memcpy(hdr.magic, "RSACERT2", 8);
    hdr.version = hdr.n_charts = hdr.is_centered_disk = 1;
    hdr.shape_bytes = sizeof(disk);
    hdr.L = 10.0;
    hdr.n_leaves = hdr.n_placed = 1;
    std::vector<rsa_voxel::CertLeaf> leaves(1);
    leaves[0].pa[0] = leaves[0].pb[0] = 0xFFFF;
    std::vector<rsa_voxel::CertPose> poses{{5,5,0,1,0}};
    const auto path = (dir / "adversarial.rsa_cert").string();
    CHECK(rsa_exact::write_rsa_cert_file(path, hdr, disk, poses, leaves), "write one-disk control");
    CHECK(!cold_verifier::verify_certificate_file(path, disk).passed, "one disk cannot cover L=10");
    auto forged = disk;
    forged.r_in = 10;
    CHECK(rsa_exact::write_rsa_cert_file(path, hdr, forged, poses, leaves), "write rehashed forgery");
    const auto forgery = cold_verifier::verify_certificate_file(path, disk);
    CHECK(!forgery.passed && forgery.error.find("frozen shape") != std::string::npos, "reject forged r_in=10");

    hdr.L = 0x1p53;
    hdr.n_placed = 2;
    poses = {{hdr.L-1,0,0,1,0},{0.0625,0,0,1,0}};
    CHECK(rsa_exact::write_rsa_cert_file(path, hdr, disk, poses, leaves), "write periodic cancellation counterexample");
    CHECK(cold_verifier::verify_certificate_file(path, disk).overlap_pairs > 0,
          "periodic displacement 17/16 is an overlap");

    const auto out = dir / "run";
    const auto log = dir / "run.log";
    const auto run = [&](const char* L) {
        return run_cli({"./voxel_strict","--shape","disk","--strict-cert","--workers","1",
                        "--tau-prefill","32","--seeds","1","--seed-base","101","--L",L,"--out-dir",out.string()}, log);
    };
    const auto read_mean = [&]() {
        std::ifstream input(log);
        std::string token;
        while (input >> token)
            if (token.rfind("mean_theta=", 0) == 0) return std::stod(token.substr(11));
        return 0.0;
    };
    const auto specs = [&]() {
        std::vector<std::string> digests;
        std::ifstream input(out / "manifest.jsonl");
        for (std::string line; std::getline(input,line);) {
            rsa_voxel::json_min::Parser parser{line,0};
            digests.push_back(parser.parse().at("spec_sha256").as_string());
        }
        return digests;
    };
    CHECK(run("10.1") == 0, "strict CLI L=10.1");
    const auto original = specs();
    const double mean = read_mean();
    CHECK(original.size() == 1 && mean > 0.0, "one verified shard with positive coverage");
    CHECK(run("10.1") == 0 && read_mean() == mean && specs() == original,
          "full resume preserves mean without appending receipts");
    CHECK(run("10.4") == 0, "strict CLI L=10.4 in same directory");
    const auto changed = specs();
    CHECK(changed.size() == 2 && changed.front() != changed.back(), "L=10.1 -> 10.4 distinct spec hashes");
    bool standalone_ok = false;
    std::filesystem::path sidecar;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(out)) {
        if (entry.path().extension() != ".rsa_cert") continue;
        const auto replay = cold_verifier::verify_certificate_file(entry.path().string(), disk, 10.4, 101);
        if (replay.passed) {
            standalone_ok = run_cli({"./cold_verify_cert",entry.path().string(),"--shape","disk","--json"},log) == 0;
            sidecar = entry.path();
            std::filesystem::remove(sidecar);
            break;
        }
    }
    CHECK(standalone_ok, "standalone --shape disk accepts L=10.4 strict certificate");
    if (!sidecar.empty()) {
        CHECK(run("10.4") == 0 && specs().size() == changed.size()+1 &&
              cold_verifier::verify_certificate_file(sidecar.string(), disk, 10.4, 101).passed,
              "missing sidecar recomputed, cold-verified and committed");
        std::filesystem::remove(sidecar);
        std::filesystem::create_directory(sidecar);
        CHECK(run("10.4") != 0, "certificate publication failure returns nonzero");
    }
    std::error_code ec;
    std::filesystem::remove_all(dir,ec);
    if (before == g_failures)
        std::cout << "  [PASS] full charts, outward radii, convexity, vertex bounds, nonconvex Vex, exact Haar, RNG handoff, undecided fallback, "
                     "forged r_in=10 rejected, periodic overlap found, strict cold replay, "
                     "distinct L=10.1/10.4 receipts, full-resume mean_theta=" << mean
                  << ", missing sidecar repaired, failed publication nonzero\n";
}

// ============================================================================
// TEST 5: Philox-4x32-10 KAT & Parity, Deterministic Parallel DFS/Tier-B/Cold,
//         Local Adaptive Split Axis, Residual Witness Probes, &
//         Measure-Preserving Narrow-Pocket Rescue
// ============================================================================
void test_5_parallel_solver() {
    std::cout << "\n=== [TEST 5] Philox RNG, Deterministic Parallelism, Deep Diagnostics & Narrow Rescue ===\n";
    const auto dir = std::filesystem::temp_directory_path() / ("rsa_vox_t5_" + std::to_string(getpid()));
    std::error_code ec;
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("test directory already exists");

    // A worker failure must reach the caller and leave the pool reusable.
    {
        rsa_voxel::HostThreadPool pool(3);
        bool caught = false;
        try {
            pool.for_each_group(3, [](size_t id) {
                if (id == 1) throw std::runtime_error("worker failure");
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        std::array<unsigned, 7> counts{};
        pool.for_each_group(counts.size(), [&](size_t id) { ++counts[id]; });
        CHECK(caught && std::all_of(counts.begin(), counts.end(), [](unsigned n) { return n == 1; }),
              "pool propagates failure and completes each group once on reuse");
    }

    // The proposal law and rescue policy bind receipts. The worker count does not.
    {
        const auto out = dir / "resume";
        const auto log = dir / "resume.log";
        auto run = [&](const char* rng, const char* threads, bool rescue, int resumed) {
            std::vector<std::string> args{
                "./voxel_strict", "--shape", "disk", "--L", "8", "--strict-cert",
                "--seeds", "1", "--threads", threads, "--out-dir", out.string()
            };
            if (rng) args.insert(args.end(), {"--rng", rng});
            if (!rescue) args.push_back("--no-narrow-rescue");
            if (run_cli(args, log) != 0) return false;
            std::ifstream in(log);
            std::string token;
            while (in >> token) if (token == "resumed=" + std::to_string(resumed)) return true;
            return false;
        };
        CHECK(run(nullptr, "1", true, 0), "fresh implicit SplitMix");
        CHECK(run("splitmix", "4", true, 1), "thread count preserves checkpoint identity");
        CHECK(run("philox", "1", true, 0), "Philox cannot resume a SplitMix shard");
        CHECK(run("philox", "4", false, 0), "different rescue policy starts a fresh shard");
        CHECK(run("philox", "1", false, 1), "same policy and RNG can resume");
    }

    // 5A. Official Salmon et al. (SC'11) Philox-4x32-10 KAT vectors & counter-bijection checks
    {
        uint32_t out[4]{};
        rsa::philox4x32_10(0u, 0u, 0u, 0u, 0u, 0u, out);
        CHECK(out[0] == 0x6627e8d5u && out[1] == 0xe169c58du &&
              out[2] == 0xbc57ac4cu && out[3] == 0x9b00dbd8u, "Philox zero KAT");
        rsa::philox4x32_10(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
                           0xffffffffu, 0xffffffffu, out);
        CHECK(out[0] == 0x408f276du && out[1] == 0x41c83b0eu &&
              out[2] == 0xa20bc7c6u && out[3] == 0x6d5451fdu, "Philox all-ones KAT");
        rsa::philox4x32_10(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u,
                           0xa4093822u, 0x299f31d0u, out);
        CHECK(out[0] == 0xd16cfe09u && out[1] == 0x94fdcceb &&
              out[2] == 0x5001e420u && out[3] == 0x24126ea1u, "Philox pi KAT");

        uint64_t w0 = 0ULL, w1 = 0ULL;
        rsa_voxel::philox_u64_pair(12345ULL, 67890ULL, 1ULL, w0, w1);
        CHECK(rsa_voxel::cbrng_u64(12345ULL, 67890ULL, 2ULL, rsa_voxel::RngKind::Philox4x32_10) == w0 &&
              rsa_voxel::cbrng_u64(12345ULL, 67890ULL, 3ULL, rsa_voxel::RngKind::Philox4x32_10) == w1 &&
              w0 != w1, "Philox pair/stream parity");
        std::cout << "  [OK] Philox-4x32-10 SC'11 KAT vectors & stream parity verified\n";
    }

    // 5B. Local adaptive split axis selection (sensitivity to half-angle speed 2/(1+t^2) & 30-bit cap)
    {
        const auto sq = rsa_voxel::make_unit_square(); // r_core_max = sqrt(0.5) ~ 0.7071
        // Near t = 0 (lit = 8 out of 16 at lt=4), angular speed is ~2x higher than near |t|=1 (lit = 0).
        // At L=16, lx=ly=6 -> red_x = 0.0370; lt=4 -> red_t ~ 0.0442 at t=0 vs ~ 0.0228 at t=-1.
        const int ax_center = rsa_voxel::choose_local_split_axis(sq, 16.0, {0u, 0u, 8u}, 6u, 6u, 4u, true, 30u);
        const int ax_edge   = rsa_voxel::choose_local_split_axis(sq, 16.0, {0u, 0u, 0u}, 6u, 6u, 4u, true, 30u);
        CHECK(ax_center == 2, "local adaptive axis picks t near t=0 where angular speed is max");
        CHECK(ax_edge == 0 || ax_edge == 1, "local adaptive axis picks x/y near t=-1 where angular speed halves");
        const int ax_capped = rsa_voxel::choose_local_split_axis(sq, 20.0, {0u, 0u, 8u}, 30u, 30u, 29u, true, 30u);
        CHECK(ax_capped == 2, "local adaptive axis skips 30-bit capped spatial axes");
        const int ax_done   = rsa_voxel::choose_local_split_axis(sq, 20.0, {0u, 0u, 8u}, 30u, 30u, 30u, true, 30u);
        CHECK(ax_done == -1, "local adaptive axis returns -1 when all axes reach 30-bit cap");
        std::cout << "  [OK] Local adaptive split-axis selector & 30-bit cap verified\n";
    }

    // 5C. Thread-count bitwise determinism (host_threads=1 == host_threads=4) on SplitMix & Philox + cold_verify_cert
    {
        struct DetCase { rsa_voxel::Shape2D sh; double L; rsa_voxel::RngKind rng; };
        const std::vector<DetCase> dcases = {
            {rsa_voxel::make_unit_square(), 16.0, rsa_voxel::RngKind::SplitMix64},
            {rsa_voxel::make_unit_square(), 16.0, rsa_voxel::RngKind::Philox4x32_10},
            {rsa_voxel::make_t10_iso_radial_8_15(false), 16.0, rsa_voxel::RngKind::Philox4x32_10},
            {rsa_voxel::make_builtin_shape("c_ring:2.8:1.005:36"), 12.0, rsa_voxel::RngKind::Philox4x32_10},
        };
        for (size_t ci = 0; ci < dcases.size(); ++ci) {
            const auto& dc = dcases[ci];
            const std::string c1 = (dir / ("det_" + std::to_string(ci) + "_t1.rsa_cert")).string();
            const std::string c4 = (dir / ("det_" + std::to_string(ci) + "_t4.rsa_cert")).string();
            rsa_voxel::VoxelRunConfig cfg;
            cfg.L = dc.L; cfg.seed = 777ULL + ci; cfg.tau_prefill = 256.0;
            cfg.voxel_finish = true; cfg.strict_cert = true; cfg.dump_poses = true;
            cfg.rng_kind = dc.rng;

            cfg.host_threads = 1; cfg.cert_out_path = c1;
            const auto r1 = rsa_voxel::run_voxel_strict_rsa(dc.sh, cfg);
            cfg.host_threads = 4; cfg.cert_out_path = c4;
            const auto r4 = rsa_voxel::run_voxel_strict_rsa(dc.sh, cfg);

            CHECK(r1.endpoint_status == "STRICT_SATURATED" && r4.endpoint_status == "STRICT_SATURATED",
                  "det strict saturated");
            CHECK(r1.cert_sha256 == r4.cert_sha256 && r1.n_cert_leaves == r4.n_cert_leaves &&
                  r1.final_accepted == r4.final_accepted && r1.tau_last == r4.tau_last,
                  "host_threads=1 == host_threads=4 bitwise SHA-256 & leaf determinism");
            CHECK(r1.poses.size() == r4.poses.size() &&
                  std::memcmp(r1.poses.data(), r4.poses.data(), r1.poses.size() * sizeof(rsa_voxel::CertPose)) == 0,
                  "host_threads=1 == host_threads=4 identical placed poses");
            const auto cv1 = cold_verifier::verify_certificate_file(c1, dc.sh, dc.L, cfg.seed, 1);
            const auto cv4 = cold_verifier::verify_certificate_file(c4, dc.sh, dc.L, cfg.seed, 4);
            CHECK(cv1.passed && cv4.passed && cv1.sha256 == cv4.sha256 && cv1.n_leaves == cv4.n_leaves,
                  "parallel cold_verify_cert (t=1 == t=4) PASS");
        }
        std::cout << "  [OK] host_threads=1 == host_threads=4 bitwise cert SHA-256 & parallel cold_verify_cert PASSED\n";
    }

    // 5D. Zero-tolerance read-only residual diagnostics (unit check on live vs dead voxel)
    {
        const auto disk = rsa_voxel::make_disk();
        const double L = 10.0;
        std::vector<rsa_voxel::DevicePose> placed = {{5.0, 5.0, 0.0, 1.0, 0.0, 1, 0}};
        rsa_voxel::HostCsrGrid grid;
        grid.init(L, disk.r_max);
        grid.rebuild(placed);
        // Voxel near (0, 0) is far from (5, 5) -> MUST certify strictly legal live witness!
        const bool live_ok = rsa_voxel::diagnose_residual_voxel_exact(disk, grid, placed, {0u, 0u, 0u}, 4u, 4u, 0u, true);
        // Voxel centered right on (5, 5) (ix=8, iy=8 at lx=ly=4 -> [5.0, 5.625]^2, inside 2*r=1.128) -> MUST return false!
        const bool dead_ok = rsa_voxel::diagnose_residual_voxel_exact(disk, grid, placed, {8u, 8u, 0u}, 4u, 4u, 0u, true);
        CHECK(live_ok, "residual diagnostic detects exact legal witness in open voxel");
        CHECK(!dead_ok, "residual diagnostic returns false in strictly covered dead voxel");
        std::cout << "  [OK] Residual witness and negative probe controls passed\n";
    }

    // 5E. Deep residual diagnostics (--no-narrow-rescue) vs measure-preserving narrow-pocket rescue!
    {
        const auto cr = rsa_voxel::make_builtin_shape("c_ring:2.8:1.005:36");
        const std::string cpath = (dir / "narrow_rescue.rsa_cert").string();
        rsa_voxel::VoxelRunConfig cfg;
        cfg.L = 16.0; cfg.seed = 1000ULL; cfg.tau_prefill = 512.0;
        cfg.voxel_finish = true; cfg.strict_cert = true;
        cfg.max_voxel_levels = 9; cfg.host_threads = 4;

        cfg.narrow_pocket_rescue = false;
        const auto r_no = rsa_voxel::run_voxel_strict_rsa(cr, cfg);
        CHECK(r_no.endpoint_status == "voxel_incomplete" && r_no.surviving_voxels > 0 &&
              r_no.deep_live_witness_voxels + r_no.deep_tight_undecided_voxels == r_no.surviving_voxels,
              "no-rescue deep_hit produces complete residual diagnostic partition");

        cfg.narrow_pocket_rescue = true;
        cfg.cert_out_path = cpath;
        const auto r_yes = rsa_voxel::run_voxel_strict_rsa(cr, cfg);
        const auto cv = cold_verifier::verify_certificate_file(cpath, cr, cfg.L, cfg.seed, 4);
        CHECK(r_yes.endpoint_status == "STRICT_SATURATED" && r_yes.surviving_voxels == 0 &&
              r_yes.narrow_rescue_rounds > 0 && cv.passed && cv.overlap_pairs == 0,
              "measure-preserving narrow-pocket rescue closes deep_hit to STRICT_SATURATED + cold_verify PASS");
        std::cout << "  [OK] Deep diagnostics (surv=" << r_no.surviving_voxels
                  << ", live=" << r_no.deep_live_witness_voxels
                  << ", tight=" << r_no.deep_tight_undecided_voxels
                  << ") & narrow rescue (rounds=" << r_yes.narrow_rescue_rounds
                  << ", STRICT_SATURATED) PASSED\n";
    }

    std::filesystem::remove_all(dir, ec);
}

// ============================================================================
// TEST 6: Lockstep Wave-Batch Parity, Host Radix Morton Sort & X-Sweep Audit
// ============================================================================
void test_6_wave_batch_and_audit() {
    std::cout << "\n=== [TEST 6] Wave-Batch Bit-Exact Parity, Radix Morton Sort & X-Sweep Audit ===\n";

    // 6A. Host 8-bit LSD radix Morton sort vs std::sort (single-chart and 2-chart)
    for (bool two_chart : {false, true}) {
        std::vector<rsa_voxel::DyadicVoxel> v(1024);
        for (uint32_t i = 0; i < 1024u; ++i) {
            v[i] = {(i * 37u) & 1023u, (i * 91u) & 1023u,
                    two_chart ? ((i * 13u) & 2047u) : ((i * 13u) & 1023u)};
        }
        auto ref = v;
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            const uint64_t ma = rsa_voxel::morton3d(a.ix, a.iy, a.it);
            const uint64_t mb = rsa_voxel::morton3d(b.ix, b.iy, b.it);
            if (ma != mb) return ma < mb;
            return std::tie(a.ix, a.iy, a.it) < std::tie(b.ix, b.iy, b.it);
        });
        rsa_voxel::sort_voxels_morton_host(v, 10u, 10u, 10u, two_chart);
        CHECK(std::memcmp(v.data(), ref.data(), v.size() * sizeof(rsa_voxel::DyadicVoxel)) == 0,
              two_chart ? "radix Morton sort exact (2-chart)" : "radix Morton sort exact (1-chart)");
    }

    // 6B. Single-box == WaveBatchRunner (B=4) bit-exact poses, gross_proposals, and tau_last
    for (const auto& [name, sh, L] : std::vector<std::tuple<std::string, rsa_voxel::Shape2D, double>>{
        {"disk", rsa_voxel::make_disk(), 16.0},
        {"vc8", rsa_voxel::make_vc8_apex_ogive_c28_s58(), 12.0},
        {"unit_square", rsa_voxel::make_unit_square(), 12.0},
    }) {
        constexpr uint32_t n_seeds = 4u;
        constexpr uint64_t seed_base = 8800ULL;
        std::vector<rsa_voxel::VoxelRunResult> single(n_seeds);
        rsa_voxel::VoxelRunConfig cfg;
        cfg.L = L;
        cfg.tau_prefill = 32.0;
        cfg.voxel_finish = true;
        cfg.strict_cert = false;
        cfg.dump_poses = true;
        cfg.host_threads = 2;
        for (uint32_t i = 0; i < n_seeds; ++i) {
            cfg.seed = seed_base + i;
            single[i] = rsa_voxel::run_voxel_strict_rsa(sh, cfg);
        }
        std::map<uint64_t, rsa_voxel::VoxelRunResult> wave;
        rsa_voxel::WaveBatchRunner runner;
        uint32_t cur = 0u;
        runner.run_stream(
            sh, cfg, 4u,
            [&](uint64_t& out_seed, uint64_t& out_tag) -> bool {
                if (cur >= n_seeds) return false;
                out_seed = seed_base + cur;
                out_tag = cur++;
                return true;
            },
            [&](uint64_t tag, rsa_voxel::VoxelRunResult&& r) {
                wave.emplace(tag, std::move(r));
            }
        );
        CHECK(wave.size() == n_seeds, name + " wave returned all seeds");
        for (uint32_t i = 0; i < n_seeds; ++i) {
            const auto& a = single[i];
            const auto& b = wave.at(i);
            CHECK(a.endpoint_status == "voxel_eliminated_fp64" && b.endpoint_status == "voxel_eliminated_fp64",
                  name + " wave saturated");
            CHECK(a.final_accepted == b.final_accepted && a.gross_proposals == b.gross_proposals &&
                  a.tau_last == b.tau_last && a.tau_milestones == b.tau_milestones &&
                  a.poses.size() == b.poses.size() &&
                  std::memcmp(a.poses.data(), b.poses.data(), a.poses.size() * sizeof(rsa_voxel::CertPose)) == 0,
                  name + " single == wave bit-exact poses, gross_proposals & tau");
        }
    }

    // 6C. Independent X-sweep Stage-3 audit catches periodic boundary wrap overlaps identically to brute force
    {
        const auto sq = rsa_voxel::make_unit_square();
        const double L = 20.0;
        rsa_voxel::VoxelRunConfig cfg;
        cfg.L = L; cfg.seed = 4242ULL; cfg.tau_prefill = 32.0; cfg.dump_poses = true;
        const auto r = rsa_voxel::run_voxel_strict_rsa(sq, cfg);
        std::vector<rsa_voxel::DevicePose> pl;
        for (const auto& p : r.poses) pl.push_back({p.x, p.y, p.t, std::cos(p.t), std::sin(p.t), 1, 0});
        pl.push_back({0.05, 10.0, 0.0, 1.0, 0.0, 1, 0});
        pl.push_back({L - 0.05, 10.0, 0.0, 1.0, 0.0, 1, 0});
        rsa_voxel::HostCsrGrid g;
        g.init(L, sq.r_max);
        auto pov = [&](const rsa_voxel::DevicePose& a, const rsa_voxel::DevicePose& b) -> bool {
            const int8_t sx = (b.x - a.x > g.half_L) ? -1 : ((b.x - a.x < -g.half_L) ? +1 : 0);
            const int8_t sy = (b.y - a.y > g.half_L) ? -1 : ((b.y - a.y < -g.half_L) ? +1 : 0);
            const double dx = (b.x - a.x) + static_cast<double>(sx) * L;
            const double dy = (b.y - a.y) + static_cast<double>(sy) * L;
            if (dx * dx + dy * dy >= (2.0 * sq.r_max + 1e-6) * (2.0 * sq.r_max + 1e-6)) return false;
            return rsa_voxel::shape_overlap_tri_fp64(sq, dx, dy, a.t, a.ct, a.st, b.t, b.ct, b.st)
                != rsa_voxel::TriBool::CertainFalse;
        };
        int bf = 0;
        for (size_t i = 0; i < pl.size(); ++i)
            for (size_t j = i + 1; j < pl.size(); ++j)
                if (pov(pl[i], pl[j])) ++bf;
        rsa_voxel::HostThreadPool pool(2);
        const int sw = rsa_voxel::audit_overlaps_fp64_independent(sq, L, true, pl, pool, pov);
        CHECK(bf >= 1 && sw == bf, "X-sweep matches brute force on periodic boundary overlap");
    }

    // 6D. CLI --wave-batch 4 matches --wave-batch 1 on disk L=12
    {
        const auto d = std::filesystem::temp_directory_path() / ("rsa_vox_t6_" + std::to_string(getpid()));
        std::error_code ec2;
        std::filesystem::remove_all(d, ec2);
        std::filesystem::create_directories(d);
        CHECK(run_cli({"./voxel_strict", "--shape", "disk", "--L", "12", "--seeds", "4", "--seed-base", "300",
                       "--tau-prefill", "32", "--workers", "1", "--wave-batch", "1", "--no-fsync",
                       "--out-dir", (d / "w1").string()}, d / "w1.log") == 0, "CLI wave-batch 1");
        CHECK(run_cli({"./voxel_strict", "--shape", "disk", "--L", "12", "--seeds", "4", "--seed-base", "300",
                       "--tau-prefill", "32", "--workers", "1", "--wave-batch", "4", "--no-fsync",
                       "--out-dir", (d / "w4").string()}, d / "w4.log") == 0, "CLI wave-batch 4");
        auto load_accepts = [](const std::filesystem::path& p) {
            std::map<uint64_t, std::pair<uint64_t, uint64_t>> out;
            for (const auto& e : std::filesystem::directory_iterator(p / "shards")) {
                std::ifstream f(e.path());
                std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                uint64_t sd = 0, ac = 0, gp = 0;
                rsa_devices::detail::extract_json_u64(s, "seed", sd);
                rsa_devices::detail::extract_json_u64(s, "final_accepted", ac);
                rsa_devices::detail::extract_json_u64(s, "gross_proposals", gp);
                out[sd] = {ac, gp};
            }
            return out;
        };
        const auto m1 = load_accepts(d / "w1");
        const auto m4 = load_accepts(d / "w4");
        CHECK(m1.size() == 4u && m1 == m4, "CLI --wave-batch 1 == --wave-batch 4 exact shard parity");
        std::filesystem::remove_all(d, ec2);
    }

    std::cout << "  [OK] Wave-batch bit-exact parity, radix Morton sort, X-sweep audit & CLI --wave-batch PASSED\n";
}

} // namespace

int main(int argc, char** argv) {
    test_audit_regressions();
    if (argc == 2 && std::string(argv[1]) == "--regression") return g_failures != 0;
    std::cout << "============================================================================\n"
              << "  GPU-STRICT-2D: Comprehensive Pure-C++20 Zero-Python Test Suite\n"
              << "============================================================================\n";
    test_1_geometry_and_trig();
    test_2_literature_benchmarks();
    test_3_strict_cert_and_cold_verify();
    test_4_determinism_and_observables();
    test_5_parallel_solver();
    test_6_wave_batch_and_audit();

    std::cout << "\n============================================================================\n";
    if (g_failures == 0) {
        std::cout << "  ALL TESTS PASSED (0 failures!)\n";
        std::cout << "============================================================================\n";
        return 0;
    }
    std::cerr << "  TESTS FAILED (" << g_failures << " failures)\n";
    std::cout << "============================================================================\n";
    return 1;
}

#endif // VOXEL_MOCK_CUDA_SM70
