#pragma once

// Disk-only three-valued moat coupling on the infinite plane. Disk diameter = 1.


#include "../include/iv_math.cuh"
#include "../include/philox.cuh"
#include "moat_stats.hpp"

#include <cmath>
#include <cstdint>
#if defined(__CUDACC__)
#define MOAT_HD __host__ __device__
#define MOAT_INLINE __forceinline__
#define MOAT_STAGE __noinline__ inline
#else
#define MOAT_HD
#define MOAT_INLINE inline
#define MOAT_STAGE inline
#endif

namespace moat_r2 {

// ============================================================================
// 1. Exact Constants, Guard Parameters & Portable Device Math Helpers
// ============================================================================

constexpr double MOAT_PI      = 3.141592653589793238462643383279502884;
constexpr double MOAT_TWO_PI = 2.0 * MOAT_PI;
constexpr double MOAT_SQRT2   = 1.414213562373095048801688724209698079;

// disk isolation Hardened Guards
constexpr double ETA          = 1e-11;  // Conservative FP guard for 3-val & moat sealing
constexpr double ETA_FIN      = 1e-11;  // Conservative FP guard for exact F_in interval finisher
constexpr double MIN_FIN_SIDE = 1e-10;  // Terminal cell side (NEVER dropped; conservatively bracketed)
constexpr double HASH_CELL    = 0.55;   // diag = 0.7778 < 1 - ETA; offset>=3 min dist = 1.10 > 1 + ETA
constexpr int    MAX_ACTIVE_CELLS = 65536;

// Stage 2A Static Scratch Limits (Zero Malloc in Kernels)
constexpr int DISK_MAX_GRID_SIDE = 72;                         // Supports R_out <= 16.5
constexpr int DISK_MAX_GRID      = DISK_MAX_GRID_SIDE * DISK_MAX_GRID_SIDE; // 5184
constexpr int DISK_MAX_ACC       = 2048;                       // int16_t safe
constexpr int DISK_MAX_UNC       = 32000;                      // int16_t safe (<= 32767)
constexpr int DISK_MAX_BFS_CELLS = 65536;
constexpr int DISK_MAX_TILES     = 16384;                      // Supports R_out <= 18.0 at h >= 0.02
constexpr int DISK_MAX_FIN_NEW   = 512;
constexpr int DISK_MAX_CLUSTERS  = 1024;
constexpr int DISK_MAX_UNB_UNSEAL = 32768;

namespace mmath {

MOAT_HD MOAT_INLINE double min_d(double a, double b) noexcept { return (a < b) ? a : b; }
MOAT_HD MOAT_INLINE double max_d(double a, double b) noexcept { return (a > b) ? a : b; }
MOAT_HD MOAT_INLINE double clamp_d(double x, double lo, double hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
MOAT_HD MOAT_INLINE int min_i(int a, int b) noexcept { return (a < b) ? a : b; }
MOAT_HD MOAT_INLINE int max_i(int a, int b) noexcept { return (a > b) ? a : b; }
MOAT_HD MOAT_INLINE int clamp_i(int x, int lo, int hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
MOAT_HD MOAT_INLINE int abs_i(int x) noexcept { return (x < 0) ? -x : x; }
MOAT_HD MOAT_INLINE double fabs_d(double x) noexcept { return (x < 0.0) ? -x : x; }

MOAT_HD MOAT_INLINE double sqrt_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

MOAT_HD MOAT_INLINE double hypot_d(double x, double y) noexcept {
#if defined(__CUDA_ARCH__)
    return ::hypot(x, y);
#else
    return std::hypot(x, y);
#endif
}

MOAT_HD MOAT_INLINE double floor_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::floor(x);
#else
    return std::floor(x);
#endif
}

MOAT_HD MOAT_INLINE double ceil_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::ceil(x);
#else
    return std::ceil(x);
#endif
}

MOAT_HD MOAT_INLINE double exp_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::exp(x);
#else
    return std::exp(x);
#endif
}

MOAT_HD MOAT_INLINE double log_d(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::log(x);
#else
    return std::log(x);
#endif
}

// max error < 1e-15, zero dependency on platform lgamma, zero static array for CUDA 12.6!).
MOAT_HD MOAT_INLINE double log_factorial_fp64(uint64_t k) noexcept {
    switch (k) {
        case 0ULL:  return 0.0;
        case 1ULL:  return 0.0;
        case 2ULL:  return 0.69314718055994530942;
        case 3ULL:  return 1.79175946922805500081;
        case 4ULL:  return 3.17805383034794561965;
        case 5ULL:  return 4.78749174278204599425;
        case 6ULL:  return 6.57925121201010099506;
        case 7ULL:  return 8.52516136106541430017;
        case 8ULL:  return 10.6046029027452502284;
        case 9ULL:  return 12.8018274800814696112;
        case 10ULL: return 15.1044125730755152952;
        case 11ULL: return 17.5023078458738858393;
        case 12ULL: return 19.9872144956618861495;
        case 13ULL: return 22.5521638531234228856;
        case 14ULL: return 25.1912211827386815001;
        case 15ULL: return 27.8992713838408915661;
        case 16ULL: return 30.6718601060806728038;
        case 17ULL: return 33.5050734501368888840;
        case 18ULL: return 36.3954452080330535762;
        case 19ULL: return 39.3398841871994940362;
        case 20ULL: return 42.3356164607534850297;
        default: break;
    }
    const double n = static_cast<double>(k);
    const double inv = 1.0 / n;
    const double inv2 = inv * inv;
    // 0.5 * ln(2 * pi) = 0.91893853320467274178
    return (n + 0.5) * log_d(n) - n + 0.91893853320467274178
         + inv * ((1.0 / 12.0)
         + inv2 * ((-1.0 / 360.0)
         + inv2 * ((1.0 / 1260.0)
         + inv2 * ((-1.0 / 1680.0)
         + inv2 * (1.0 / 1188.0)))));
}

// Cancellation-free FP64 Poisson log-PMF: -lambda + k*log(lambda) - log(k!)
// Uses exact precomputed log_factorial_fp64 for k <= 20 (zero Stirling truncation)
// and the Stirling deviation identity
//   -lambda*phi((k-lambda)/lambda) - 0.5*log(k) - 0.5*log(2*pi) - S(k)
// for k >= 21 (eliminating catastrophic cancellation at large lambda; |S_rem(21)| < 6e-18).
MOAT_HD MOAT_INLINE double poisson_log_pmf_fp64(uint64_t k, double lambda) noexcept {
    const double kf = static_cast<double>(k);
    if (k <= 20ULL) {
        return (k == 0ULL) ? -lambda : (-lambda + kf * log_d(lambda) - log_factorial_fp64(k));
    }
    const double d = kf - lambda;
    const double r = d / lambda;
    double dev;
    if (fabs_d(r) <= 0.125) {
        // phi(r) = (1 + r)*log(1 + r) - r = sum_{n>=2} (-1)^n * r^n / (n*(n-1))
        const double phi = r * r * (
            (1.0 / 2.0) - r * (
            (1.0 / 6.0) - r * (
            (1.0 / 12.0) - r * (
            (1.0 / 20.0) - r * (
            (1.0 / 30.0) - r * (
            (1.0 / 42.0) - r * (
            (1.0 / 56.0) - r * (
            (1.0 / 72.0) - r * (
            (1.0 / 90.0) - r * (
            (1.0 / 110.0) - r * (
            (1.0 / 132.0) - r * (
            (1.0 / 156.0) - r * (
            (1.0 / 182.0) - r * (
            (1.0 / 210.0) - r * (
            (1.0 / 240.0) - r * (1.0 / 272.0))))))))))))))));
        dev = lambda * phi;
    } else {
        dev = kf * log_d(kf / lambda) - d;
    }
    const double inv = 1.0 / kf;
    const double inv2 = inv * inv;
    const double stirling_tail = inv * ((1.0 / 12.0)
        + inv2 * ((-1.0 / 360.0)
        + inv2 * ((1.0 / 1260.0)
        + inv2 * ((-1.0 / 1680.0)
        + inv2 * (1.0 / 1188.0)))));
    // 0.5 * ln(2 * pi) = 0.91893853320467274178
    return -dev - 0.5 * log_d(kf) - 0.91893853320467274178 - stirling_tail;
}

} // namespace mmath

// ============================================================================
struct Pt2 {
    double x;
    double y;
};

struct MoatRng {
    uint32_t k0 = 0u;
    uint32_t k1 = 0u;
    uint32_t c0 = 0u; // draw_block
    uint32_t c1 = 0u; // stream_tag
    uint32_t c2 = 0u; // seed_id lo
    uint32_t c3 = 0u; // seed_id hi
    uint64_t cached_word = 0ULL;
    // 0: empty, blocks remaining; 1: cached_word valid, blocks remaining;
    // 2: cached_word valid from final block 0xFFFFFFFFu; 3: final block exhausted.
    uint8_t has_cached = 0u;
    bool overflow = false;

    MOAT_HD MOAT_INLINE explicit MoatRng(uint64_t seed) noexcept
        : MoatRng(seed, 0ULL, 0ULL) {}

    MOAT_HD MOAT_INLINE MoatRng(uint64_t seed_base, uint64_t seed_id, uint64_t stream_tag = 0ULL) noexcept
        : k0(static_cast<uint32_t>(seed_base)),
          k1(static_cast<uint32_t>(seed_base >> 32)),
          c0(0u),
          c1(static_cast<uint32_t>(stream_tag)),
          c2(static_cast<uint32_t>(seed_id)),
          c3(static_cast<uint32_t>(seed_id >> 32)),
          cached_word(0ULL),
          has_cached(0u),
          overflow(stream_tag > 0xFFFFFFFFULL) {}

    MOAT_HD MOAT_INLINE uint64_t next_u64() noexcept {
        if (overflow) return 0ULL;
        if (has_cached == 1u) {
            has_cached = 0u;
            return cached_word;
        }
        if (has_cached == 2u) {
            has_cached = 3u;
            return cached_word;
        }
        if (has_cached == 3u) {
            overflow = true;
            return 0ULL;
        }
        uint32_t out[4];
        rsa::philox4x32_10(c0, c1, c2, c3, k0, k1, out);
        const uint64_t w0 = (static_cast<uint64_t>(out[1]) << 32) | static_cast<uint64_t>(out[0]);
        cached_word = (static_cast<uint64_t>(out[3]) << 32) | static_cast<uint64_t>(out[2]);
        if (c0 == 0xFFFFFFFFu) {
            has_cached = 2u;
        } else {
            ++c0;
            has_cached = 1u;
        }
        return w0;
    }

    // Exact dyadic uniform in [0, 1) with 53-bit precision (zero rounding on multiply by 2^-53).
    MOAT_HD MOAT_INLINE double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }

    MOAT_HD MOAT_INLINE Pt2 sample_disk(double R) noexcept {
        const double R2 = R * R;
        while (!overflow) {
            const double x = (2.0 * uniform01() - 1.0) * R;
            const double y = (2.0 * uniform01() - 1.0) * R;
            if (overflow) break;
            if (x * x + y * y < R2) return Pt2{x, y};
        }
        return Pt2{0.0, 0.0};
    }

    // FP64 Poisson sampler: Knuth (lambda < 10) + Hormann (1993) PTRS (lambda >= 10).
    // Completely independent of std::poisson_distribution -> portable CPU & CUDA GPU!
    MOAT_HD MOAT_INLINE uint64_t sample_poisson(double lambda) noexcept {
        if (lambda <= 0.0 || overflow) return 0ULL;
        if (lambda < 10.0) {
            const double L = mmath::exp_d(-lambda);
            uint64_t k = 0ULL;
            double p = 1.0;
            do {
                ++k;
                p *= uniform01();
                if (overflow) return 0ULL;
            } while (p > L);
            return k - 1ULL;
        }

        // Hormann (1993) PTRS (Transformed Rejection with Squeeze)
        const double slam = mmath::sqrt_d(lambda);
        const double b = 0.931 + 2.53 * slam;
        const double a = -0.059 + 0.02483 * b;
        const double invalpha = 1.1239 + 1.1328 / (b - 3.4);
        const double vr = 0.9277 - 3.6224 / (b - 2.0);

        while (!overflow) {
            const double U = uniform01() - 0.5;
            const double V = uniform01();
            if (overflow) return 0ULL;
            const double us = 0.5 - mmath::fabs_d(U);
            if (us <= 0.0) continue;
            const double kf = mmath::floor_d((2.0 * a / us + b) * U + lambda + 0.43);
            if (!(kf >= 0.0 && kf < 0x1p64)) continue;
            const uint64_t k = static_cast<uint64_t>(kf);
            if (us >= 0.07 && V <= vr) return k;
            if (us < 0.013 && V > us) continue;
            if (V <= 0.0) return k;
            const double lhs = mmath::log_d(V * invalpha / (a / (us * us) + b));
            const double rhs = mmath::poisson_log_pmf_fp64(k, lambda);
            if (lhs <= rhs) return k;
        }
        return 0ULL;
    }
};

enum class ArrivalStatus : uint8_t {
    CERTAIN_ACC = 0,
    CERTAIN_REJ = 1,
    UNCERTAIN   = 2
};

enum class PropStatus : uint8_t {
    DEF_BLOCKED = 0,
    CERT_VALID  = 1,
    AMBIGUOUS   = 2
};

// ============================================================================
// 3. STAGE 2A: ULTRA-FAST 2D HARD-DISK R^2 THEOREM 2G MOAT ENGINE
//    (diam = 1, exclusion radius = 1, disk radius = 0.5, area = pi/4)
//    ZERO malloc / ZERO std::vector / 1-slot-per-cell flat `acc_cell`!
// ============================================================================

struct FineCell2D {
    double x;
    double y;
    double side;
};

struct DiskCluster {
    double px;
    double py;
    double d_min;
};

struct FullDiskLimits {
    using BfsIndex = int32_t;
    static constexpr int grid_side = DISK_MAX_GRID_SIDE, acc = DISK_MAX_ACC, unc = DISK_MAX_UNC;
    static constexpr int bfs = DISK_MAX_BFS_CELLS, tiles = DISK_MAX_TILES, active = MAX_ACTIVE_CELLS;
    static constexpr int unsealed = DISK_MAX_UNB_UNSEAL;
};

struct FastDiskLimits {
    using BfsIndex = int16_t;
    static constexpr int grid_side = 48, acc = 512, unc = 4096;
    static constexpr int bfs = 4096, tiles = 3600, active = 2048;
    static constexpr int unsealed = 1; // Only the full specialization computes unsealed bounds.
};
static_assert(FastDiskLimits::bfs <= INT16_MAX);

template<class Limits>
struct UncertainPoints {
    double x[Limits::unc], y[Limits::unc];
    int16_t next[Limits::unc];
};

template<class Limits>
struct DiskPhaseBuffers {
    UncertainPoints<Limits> unc;
    FineCell2D fin_active[Limits::active];
};

// Pass 1 stops at the first failed seal. After a successful coarse BFS has
// visited its last contamination candidate, the finisher can reuse U_eta.
template<>
struct DiskPhaseBuffers<FastDiskLimits> {
    union {
        UncertainPoints<FastDiskLimits> unc;
        FineCell2D fin_active[FastDiskLimits::active];
    };
};

template<class Limits>
struct DiskScratch : DiskPhaseBuffers<Limits> {
    static constexpr int grid = Limits::grid_side * Limits::grid_side;
    double acc_x[Limits::acc], acc_y[Limits::acc];
    int16_t acc_cell[grid], unc_head[grid];
    union {
        struct {
            double bfs_x[Limits::bfs], bfs_y[Limits::bfs];
            typename Limits::BfsIndex bfs_next[Limits::bfs], bfs_queue[Limits::bfs], tile_head[Limits::tiles];
            uint8_t tile_expanded[Limits::tiles];
        } bfs;
        struct {
            union {
                FineCell2D fin_next[Limits::active];
                double fin_cum[Limits::active];
            };
            Pt2 fin_local_acc[Limits::acc], fin_new_acc[DISK_MAX_FIN_NEW];
            DiskCluster clusters[DISK_MAX_CLUSTERS];
        } fin;
        struct {
            int32_t unb_head[grid], unb_next[Limits::unsealed];
            double unb_x[Limits::unsealed], unb_y[Limits::unsealed];
        } unsealed;
        FineCell2D origin_stack[32];
    };
};

using DiskMoatScratch = DiskScratch<FullDiskLimits>;
using DiskMoatFastScratch = DiskScratch<FastDiskLimits>;
static_assert(sizeof(DiskMoatFastScratch) <= 180 * 1024);

// Compute the side in floating point first so unsupported inputs cannot overflow an int cast.
MOAT_HD inline double disk_grid_side(double r_out) noexcept {
    return mmath::ceil_d(2.0 * (r_out + 2.0) * (1.0 / HASH_CELL)) + 2.0;
}

template<class Limits>
struct DiskState {
    DiskScratch<Limits>* sc = nullptr;
    double R_out = 0.0;
    double inner_r2_strict = 0.0; // (R_out - 1 - ETA)^2
    double origin = 0.0;
    double inv_cell = 1.0 / HASH_CELL;
    int nx = 0;

    int acc_count = 0;
    int unc_count = 0;
    uint64_t total_arrivals = 0;
    uint64_t total_rej = 0;
    uint8_t acc_overflow = 0;
    uint8_t unc_overflow = 0;
    uint8_t acc_slot_collision = 0;

    MOAT_HD MOAT_INLINE bool incomplete() const noexcept {
        return nx == 0 || acc_overflow || unc_overflow || acc_slot_collision;
    }

    MOAT_HD MOAT_INLINE void init(DiskScratch<Limits>* scratch, double r_out) noexcept {
        sc = scratch;
        R_out = r_out;
        const double ir = mmath::max_d(0.0, R_out - 1.0 - ETA);
        inner_r2_strict = ir * ir;

        const double half = R_out + 2.0;
        origin = -half;
        inv_cell = 1.0 / HASH_CELL;
        const double side = disk_grid_side(r_out);
        nx = (r_out > 0.0 && side <= Limits::grid_side) ? static_cast<int>(side) : 0;

        const int ncells = nx * nx;
        for (int i = 0; i < ncells; ++i) {
            sc->acc_cell[i] = -1;
            sc->unc_head[i] = -1;
        }
        acc_count = 0;
        unc_count = 0;
        total_arrivals = 0;
        total_rej = 0;
        acc_overflow = 0;
        unc_overflow = 0;
        acc_slot_collision = 0;
    }

    MOAT_HD MOAT_INLINE int gx(double x) const noexcept {
        return mmath::clamp_i(static_cast<int>(mmath::floor_d((x - origin) * inv_cell)), 0, nx - 1);
    }

    MOAT_HD MOAT_INLINE int gy(double y) const noexcept {
        return mmath::clamp_i(static_cast<int>(mmath::floor_d((y - origin) * inv_cell)), 0, nx - 1);
    }

    MOAT_HD MOAT_INLINE int idx(int ix, int iy) const noexcept {
        return iy * nx + ix;
    }

    MOAT_HD MOAT_INLINE void insert_acc(double x, double y) noexcept {
        if (incomplete()) return;
        if (acc_count >= Limits::acc) {
            acc_overflow = 1;
            return;
        }
        const int c = idx(gx(x), gy(y));
        // disk isolation 1-slot-per-cell invariant: cell diag 0.55*sqrt(2) = 0.7778 < 1 + ETA!
        if (sc->acc_cell[c] != -1) {
            acc_slot_collision = 1;
            return;
        }
        const int id = acc_count++;
        sc->acc_x[id] = x;
        sc->acc_y[id] = y;
        sc->acc_cell[c] = static_cast<int16_t>(id);
    }

    MOAT_HD MOAT_INLINE void insert_unc(double x, double y) noexcept {
        if (incomplete()) return;
        if (unc_count >= Limits::unc) {
            unc_overflow = 1;
            return;
        }
        const int id = unc_count++;
        sc->unc.x[id] = x;
        sc->unc.y[id] = y;
        const int c = idx(gx(x), gy(y));
        sc->unc.next[id] = sc->unc_head[c];
        sc->unc_head[c] = static_cast<int16_t>(id);
    }

    MOAT_HD MOAT_INLINE bool has_acc_within(double x, double y, double rad, int range) const noexcept {
        const double rad2 = rad * rad;
        const int cx = gx(x);
        const int cy = gy(y);
        const int y_lo = mmath::max_i(0, cy - range);
        const int y_hi = mmath::min_i(nx - 1, cy + range);
        const int x_lo = mmath::max_i(0, cx - range);
        const int x_hi = mmath::min_i(nx - 1, cx + range);
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            const int row = iy * nx;
            for (int ix = x_lo; ix <= x_hi; ++ix) {
                const int16_t id = sc->acc_cell[row + ix];
                if (id >= 0) {
                    const double dx = x - sc->acc_x[id];
                    const double dy = y - sc->acc_y[id];
                    if (dx * dx + dy * dy < rad2) return true;
                }
            }
        }
        return false;
    }

    // Checks ALL u in U_eta via intrusive linked list unc_head/unc_next.
    // NEVER drops any u in U_eta even if its cell is BLOCKED!
    MOAT_HD MOAT_INLINE bool has_unc_within(double x, double y, double rad, int range) const noexcept {
        const double rad2 = rad * rad;
        const int cx = gx(x);
        const int cy = gy(y);

        // Fast check on own cell first!
        {
            const int16_t head = sc->unc_head[idx(cx, cy)];
            if (head >= 0) {
                if (rad >= HASH_CELL * MOAT_SQRT2 + 1e-9) return true;
                for (int16_t id = head; id >= 0; id = sc->unc.next[id]) {
                    const double dx = x - sc->unc.x[id];
                    const double dy = y - sc->unc.y[id];
                    if (dx * dx + dy * dy < rad2) return true;
                }
            }
        }

        const int y_lo = mmath::max_i(0, cy - range);
        const int y_hi = mmath::min_i(nx - 1, cy + range);
        const int x_lo = mmath::max_i(0, cx - range);
        const int x_hi = mmath::min_i(nx - 1, cx + range);
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            const int row = iy * nx;
            for (int ix = x_lo; ix <= x_hi; ++ix) {
                if (ix == cx && iy == cy) continue;
                for (int16_t id = sc->unc_head[row + ix]; id >= 0; id = sc->unc.next[id]) {
                    const double dx = x - sc->unc.x[id];
                    const double dy = y - sc->unc.y[id];
                    if (dx * dx + dy * dy < rad2) return true;
                }
            }
        }
        return false;
    }

    // Exact disk isolation 3-valued update with conservative FP margins (ETA = 1e-11).
    MOAT_HD MOAT_INLINE ArrivalStatus add_arrival(double x, double y) noexcept {
        if (incomplete()) return ArrivalStatus::UNCERTAIN;
        ++total_arrivals;
        const double d_rej2 = (1.0 - ETA) * (1.0 - ETA);
        const double d_safe2 = (1.0 + ETA) * (1.0 + ETA);

        // 1. Check conflict against earlier CERTAIN_ACC (flat 1-slot 5x5 neighborhood)
        bool acc_near_bdy = false;
        {
            const int cx = gx(x);
            const int cy = gy(y);
            const int x_lo = mmath::max_i(0, cx - 2);
            const int x_hi = mmath::min_i(nx - 1, cx + 2);
            const int y_lo = mmath::max_i(0, cy - 2);
            const int y_hi = mmath::min_i(nx - 1, cy + 2);
            for (int iy = y_lo; iy <= y_hi; ++iy) {
                const int row = iy * nx;
                for (int ix = x_lo; ix <= x_hi; ++ix) {
                    const int16_t id = sc->acc_cell[row + ix];
                    if (id >= 0) {
                        const double dx = x - sc->acc_x[id];
                        const double dy = y - sc->acc_y[id];
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < d_rej2) {
                            ++total_rej;
                            return ArrivalStatus::CERTAIN_REJ;
                        }
                        if (d2 < d_safe2) {
                            acc_near_bdy = true;
                        }
                    }
                }
            }
        }

        // 2. Outer shell ||x|| > R_out - 1 - ETA or within ETA of CERTAIN_ACC boundary -> UNCERTAIN
        if (acc_near_bdy || (x * x + y * y > inner_r2_strict)) {
            insert_unc(x, y);
            return ArrivalStatus::UNCERTAIN;
        }

        // 3. Conflict against earlier UNCERTAIN (conservative radius 1 + ETA)
        if (has_unc_within(x, y, 1.0 + ETA, 2)) {
            insert_unc(x, y);
            return ArrivalStatus::UNCERTAIN;
        }

        // 4. Strictly non-conflicting with exterior, CERTAIN_ACC, and UNCERTAIN -> CERTAIN_ACC!
        insert_acc(x, y);
        return incomplete() ? ArrivalStatus::UNCERTAIN : ArrivalStatus::CERTAIN_ACC;
    }

    // Check if square (cx, cy, side) is strictly covered by some B_1(a), a in CERTAIN_ACC.
    MOAT_HD MOAT_INLINE bool square_strictly_blocked_by_acc(double cx, double cy, double side) const noexcept {
        const double eps = side / MOAT_SQRT2;
        const double r_blk = 1.0 - eps - ETA;
        if (r_blk <= 0.0) return false;
        const double r_blk2 = r_blk * r_blk;
        const int gx0 = gx(cx);
        const int gy0 = gy(cy);
        const int x_lo = mmath::max_i(0, gx0 - 2);
        const int x_hi = mmath::min_i(nx - 1, gx0 + 2);
        const int y_lo = mmath::max_i(0, gy0 - 2);
        const int y_hi = mmath::min_i(nx - 1, gy0 + 2);
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            const int row = iy * nx;
            for (int ix = x_lo; ix <= x_hi; ++ix) {
                const int16_t id = sc->acc_cell[row + ix];
                if (id >= 0) {
                    const double dx = cx - sc->acc_x[id];
                    const double dy = cy - sc->acc_y[id];
                    if (dx * dx + dy * dy <= r_blk2) return true;
                }
            }
        }
        return false;
    }

    MOAT_HD MOAT_INLINE bool origin_certainly_covered() const noexcept {
        const double r2 = (0.5 - ETA) * (0.5 - ETA);
        for (int i = 0; i < acc_count; ++i) {
            const double ax = sc->acc_x[i], ay = sc->acc_y[i];
            if (ax * ax + ay * ay < r2) return true;
        }
        return false;
    }

    // Step 0 explicit scan of EVERY u in U_eta (never filtered by cell blocking!).
    MOAT_HD MOAT_INLINE bool has_uncertain_in_disk(double R) const noexcept {
        if (unc_overflow) return true;
        const double r2 = (R + ETA) * (R + ETA);
        for (int i = 0; i < unc_count; ++i) {
            const double ux = sc->unc.x[i], uy = sc->unc.y[i];
            if (ux * ux + uy * uy < r2) return true;
        }
        return false;
    }

    // Static-stack quadtree permanent-blocking check on B_{0.5}(0) (zero malloc!).
    MOAT_HD MOAT_INLINE bool origin_certainly_blocked_forever() const noexcept {
        if (unc_overflow) return false;
        const double r2 = (0.5 + ETA) * (0.5 + ETA);
        for (int i = 0; i < acc_count; ++i) {
            if (sc->acc_x[i] * sc->acc_x[i] + sc->acc_y[i] * sc->acc_y[i] < r2) return false;
        }
        for (int i = 0; i < unc_count; ++i) {
            if (sc->unc.x[i] * sc->unc.x[i] + sc->unc.y[i] * sc->unc.y[i] < r2) return false;
        }
        // Depth-first quadtree: 4 roots + 3 siblings per level, at most 7 subdivisions.
        int top = 0;
        sc->origin_stack[top++] = {-0.25, -0.25, 0.5};
        sc->origin_stack[top++] = { 0.25, -0.25, 0.5};
        sc->origin_stack[top++] = {-0.25,  0.25, 0.5};
        sc->origin_stack[top++] = { 0.25,  0.25, 0.5};

        const double min_side = 0.004;
        while (top > 0) {
            const FineCell2D n = sc->origin_stack[--top];
            const double eps = n.side / MOAT_SQRT2;
            const double r = mmath::hypot_d(n.x, n.y);
            if (r > 0.5 + eps + ETA) continue;
            if (square_strictly_blocked_by_acc(n.x, n.y, n.side)) continue;
            if (n.side <= min_side || top + 4 > 32) return false;
            const double hs = 0.5 * n.side;
            const double qs = 0.25 * n.side;
            sc->origin_stack[top++] = {n.x - qs, n.y - qs, hs};
            sc->origin_stack[top++] = {n.x + qs, n.y - qs, hs};
            sc->origin_stack[top++] = {n.x - qs, n.y + qs, hs};
            sc->origin_stack[top++] = {n.x + qs, n.y + qs, hs};
        }
        return true;
    }
};

using DiskThreeValState = DiskState<FullDiskLimits>;

struct DiskSealResult {
    bool sealed = false;
    bool target_already_empty = false;
    bool u_in_target = false;
    double h_used = 0.0;
    int f_in_count = 0; // Stored in sc->fin_active[0 .. f_in_count - 1] iff sealed == true
};

// Single-resolution disk isolation moat-sealing test at grid side `h`.
// Uses 3-level hierarchical cell pruning (8h -> 2h -> h) and Lazy Tile-On-Demand Reverse BFS
// on flat static scratch buffers.
// CRITICAL SOUNDNESS INVARIANT:
//   EVERY u in U_eta is ALWAYS checked directly as an explicit CONTAM_SEED vertex
//   in BOTH Step 0 (||u|| < R_in + ETA) AND `is_contam` (never dropped even if its
//   grid cell is marked BLOCKED by A_cert!).
template<class Limits>
MOAT_HD inline DiskSealResult check_disk_moat_seal_single(
    const DiskState<Limits>& st,
    double R_in,
    double h
) noexcept {
    DiskSealResult res{};
    res.h_used = h;
    auto* sc = st.sc;

    if (st.incomplete()) {
        res.sealed = false;
        return res;
    }

    // Step 0: Direct check against ALL u in U_eta (never filtered by cell blocking!).
    if (st.has_uncertain_in_disk(R_in)) {
        res.sealed = false;
        res.u_in_target = true;
        return res;
    }

    // Exact analytic shortcut for R_in == 0.5
    if (R_in == 0.5 && st.origin_certainly_covered()) {
        res.sealed = true;
        res.target_already_empty = true;
        return res;
    }

    const double eps_h = h / MOAT_SQRT2;
    const double R_out = st.R_out;
    const double contam_r_thresh = R_out - 1.0 - eps_h - ETA;
    const double contam_r_thresh2 = (contam_r_thresh > 0.0) ? (contam_r_thresh * contam_r_thresh) : -1.0;
    const double unc_rad = 1.0 + eps_h + ETA;
    const int unc_range = static_cast<int>(mmath::ceil_d(unc_rad / HASH_CELL)) + 1;

    // Direct CONTAM_SEED test against outer shell AND EVERY u in U_eta!
    auto is_contam = [&](double cx, double cy) noexcept -> bool {
        if (contam_r_thresh2 < 0.0 || cx * cx + cy * cy > contam_r_thresh2) {
            return true;
        }
        return st.has_unc_within(cx, cy, unc_rad, unc_range);
    };

    const double s_coarse = 8.0 * h;
    const double s_mid = 2.0 * h;
    const double eps_coarse = s_coarse / MOAT_SQRT2;
    const double eps_mid = s_mid / MOAT_SQRT2;
    const double target_r_hi = R_in + eps_h + ETA;
    const double target_r_hi2 = target_r_hi * target_r_hi;
    const double out_r_hi = R_out + eps_h + ETA;

    int bfs_count = 0;
    int q_tail = 0;

    // Step 1: Scan ONLY coarse cells intersecting B_{R_in}(0) via 3-level pruning (8h -> 2h -> h)
    {
        const int c_lim = static_cast<int>(mmath::ceil_d((R_in + eps_coarse + ETA) / s_coarse)) + 1;
        for (int cy_i = -c_lim; cy_i < c_lim; ++cy_i) {
            const double c_cy = (cy_i + 0.5) * s_coarse;
            for (int cx_i = -c_lim; cx_i < c_lim; ++cx_i) {
                const double c_cx = (cx_i + 0.5) * s_coarse;
                if (mmath::hypot_d(c_cx, c_cy) > R_in + eps_coarse + ETA + 1e-9) continue;
                if (st.square_strictly_blocked_by_acc(c_cx, c_cy, s_coarse)) continue;
                for (int my = 0; my < 4; ++my) {
                    const double m_cy = cy_i * s_coarse + (my + 0.5) * s_mid;
                    for (int mx = 0; mx < 4; ++mx) {
                        const double m_cx = cx_i * s_coarse + (mx + 0.5) * s_mid;
                        if (mmath::hypot_d(m_cx, m_cy) > R_in + eps_mid + ETA + 1e-9) continue;
                        if (st.square_strictly_blocked_by_acc(m_cx, m_cy, s_mid)) continue;
                        for (int fy = 0; fy < 2; ++fy) {
                            const double f_cy = (cy_i * 8 + my * 2 + fy + 0.5) * h;
                            for (int fx = 0; fx < 2; ++fx) {
                                const double f_cx = (cx_i * 8 + mx * 2 + fx + 0.5) * h;
                                const double r2 = f_cx * f_cx + f_cy * f_cy;
                                if (r2 >= target_r_hi2) continue;
                                if (mmath::sqrt_d(r2) > out_r_hi) continue;
                                if (st.square_strictly_blocked_by_acc(f_cx, f_cy, h)) continue;
                                // Fast fail if ANY target cell is contaminated!
                                if (is_contam(f_cx, f_cy)) {
                                    res.sealed = false;
                                    return res;
                                }
                                if (bfs_count >= Limits::bfs) {
                                    res.sealed = false;
                                    return res;
                                }
                                const int id = bfs_count++;
                                sc->bfs.bfs_x[id] = f_cx;
                                sc->bfs.bfs_y[id] = f_cy;
                                sc->bfs.bfs_queue[q_tail++] = id;
                            }
                        }
                    }
                }
            }
        }
    }

    // Every target cell is blocked by a certainly accepted disk.
    if (q_tail == 0) {
        res.sealed = true;
        res.target_already_empty = true;
        return res;
    }

    // Step 2: Lazy Tile-On-Demand Reverse BFS from TARGET on conservative conflict graph
    // Adaptive tile size >= 0.32 so t_nx * t_nx stays well within Limits::tiles for all h.
    const int tile_blocks = mmath::max_i(1, static_cast<int>(mmath::ceil_d(0.32 / s_coarse)));
    const double s_tile = static_cast<double>(tile_blocks) * s_coarse;
    const double inv_tile = 1.0 / s_tile;
    const int t_lim = static_cast<int>(mmath::ceil_d((R_out + s_tile + ETA) * inv_tile)) + 1;
    const int t_nx = 2 * t_lim;
    if (t_nx * t_nx > Limits::tiles) {
        res.sealed = false;
        return res;
    }
    const int n_tiles = t_nx * t_nx;
    for (int i = 0; i < n_tiles; ++i) {
        sc->bfs.tile_expanded[i] = 0;
        sc->bfs.tile_head[i] = -1;
    }

    bool bfs_overflow = false;
    auto expand_tile = [&](int tx_idx, int ty_idx) noexcept {
        const int tidx = ty_idx * t_nx + tx_idx;
        sc->bfs.tile_expanded[tidx] = 1;
        const int tx_world = tx_idx - t_lim;
        const int ty_world = ty_idx - t_lim;
        for (int by = 0; by < tile_blocks; ++by) {
            const int cy_i = ty_world * tile_blocks + by;
            const double c_cy = (cy_i + 0.5) * s_coarse;
            for (int bx = 0; bx < tile_blocks; ++bx) {
                const int cx_i = tx_world * tile_blocks + bx;
                const double c_cx = (cx_i + 0.5) * s_coarse;
                if (mmath::hypot_d(c_cx, c_cy) > R_out + eps_coarse + ETA) continue;
                if (st.square_strictly_blocked_by_acc(c_cx, c_cy, s_coarse)) continue;
                for (int my = 0; my < 4; ++my) {
                    const double m_cy = cy_i * s_coarse + (my + 0.5) * s_mid;
                    for (int mx = 0; mx < 4; ++mx) {
                        const double m_cx = cx_i * s_coarse + (mx + 0.5) * s_mid;
                        if (mmath::hypot_d(m_cx, m_cy) > R_out + eps_mid + ETA) continue;
                        if (st.square_strictly_blocked_by_acc(m_cx, m_cy, s_mid)) continue;
                        for (int fy = 0; fy < 2; ++fy) {
                            const double f_cy = (cy_i * 8 + my * 2 + fy + 0.5) * h;
                            for (int fx = 0; fx < 2; ++fx) {
                                const double f_cx = (cx_i * 8 + mx * 2 + fx + 0.5) * h;
                                const double r2 = f_cx * f_cx + f_cy * f_cy;
                                if (r2 < target_r_hi2) continue; // Already in initial BFS queue
                                if (mmath::sqrt_d(r2) > out_r_hi) continue;
                                if (st.square_strictly_blocked_by_acc(f_cx, f_cy, h)) continue;
                                if (bfs_count >= Limits::bfs) {
                                    bfs_overflow = true;
                                    return;
                                }
                                const int id = bfs_count++;
                                sc->bfs.bfs_x[id] = f_cx;
                                sc->bfs.bfs_y[id] = f_cy;
                                sc->bfs.bfs_next[id] = sc->bfs.tile_head[tidx];
                                sc->bfs.tile_head[tidx] = id;
                            }
                        }
                    }
                }
            }
        }
    };

    const double r_edge = 1.0 + 2.0 * eps_h + ETA;
    const double r_edge2 = r_edge * r_edge;
    const int t_range = static_cast<int>(mmath::ceil_d(r_edge * inv_tile)) + 1;
    const double half_tile_safe = 0.5 * s_tile + 1e-9;

    int q_head = 0;
    while (q_head < q_tail) {
        const int cid = sc->bfs.bfs_queue[q_head++];
        const double cx = sc->bfs.bfs_x[cid];
        const double cy = sc->bfs.bfs_y[cid];

        const int bx0 = mmath::clamp_i(static_cast<int>(mmath::floor_d(cx * inv_tile)) + t_lim, 0, t_nx - 1);
        const int by0 = mmath::clamp_i(static_cast<int>(mmath::floor_d(cy * inv_tile)) + t_lim, 0, t_nx - 1);
        const int by_lo = mmath::max_i(0, by0 - t_range);
        const int by_hi = mmath::min_i(t_nx - 1, by0 + t_range);
        const int bx_lo = mmath::max_i(0, bx0 - t_range);
        const int bx_hi = mmath::min_i(t_nx - 1, bx0 + t_range);

        for (int by = by_lo; by <= by_hi; ++by) {
            const double t_cy = (static_cast<double>(by - t_lim) + 0.5) * s_tile;
            const double dy_min = mmath::max_d(0.0, mmath::fabs_d(cy - t_cy) - half_tile_safe);
            if (dy_min >= r_edge) continue;
            const double dy_max = mmath::fabs_d(cy - t_cy) + 0.5 * s_tile;
            for (int bx = bx_lo; bx <= bx_hi; ++bx) {
                const double t_cx = (static_cast<double>(bx - t_lim) + 0.5) * s_tile;
                const double dx_min = mmath::max_d(0.0, mmath::fabs_d(cx - t_cx) - half_tile_safe);
                if (dx_min * dx_min + dy_min * dy_min >= r_edge2) continue;

                const int tidx = by * t_nx + bx;
                if (!sc->bfs.tile_expanded[tidx]) {
                    expand_tile(bx, by);
                    if (bfs_overflow) {
                        res.sealed = false;
                        return res;
                    }
                }
                if (sc->bfs.tile_head[tidx] == -1) continue;

                const double dx_max = mmath::fabs_d(cx - t_cx) + 0.5 * s_tile;
                if (dx_max * dx_max + dy_max * dy_max < r_edge2) {
                    // Entire tile strictly within r_edge!
                    int32_t nid = sc->bfs.tile_head[tidx];
                    sc->bfs.tile_head[tidx] = -1;
                    while (nid != -1) {
                        const int32_t nxt = sc->bfs.bfs_next[nid];
                        if (is_contam(sc->bfs.bfs_x[nid], sc->bfs.bfs_y[nid])) {
                            res.sealed = false;
                            return res;
                        }
                        sc->bfs.bfs_queue[q_tail++] = nid;
                        nid = nxt;
                    }
                } else {
                    auto* prev_ptr = &sc->bfs.tile_head[tidx];
                    while (*prev_ptr != -1) {
                        const int32_t nid = *prev_ptr;
                        const double dx = cx - sc->bfs.bfs_x[nid];
                        const double dy = cy - sc->bfs.bfs_y[nid];
                        if (dx * dx + dy * dy < r_edge2) {
                            *prev_ptr = sc->bfs.bfs_next[nid];
                            if (is_contam(sc->bfs.bfs_x[nid], sc->bfs.bfs_y[nid])) {
                                res.sealed = false;
                                return res;
                            }
                            sc->bfs.bfs_queue[q_tail++] = nid;
                        } else {
                            prev_ptr = &sc->bfs.bfs_next[nid];
                        }
                    }
                }
            }
        }
    }

    // The target component does not reach any contamination seed.
    if (q_tail > Limits::active) return res;
    res.sealed = true;
    res.f_in_count = q_tail;
    for (int i = 0; i < q_tail; ++i) {
        const int id = sc->bfs.bfs_queue[i];
        sc->fin_active[i] = FineCell2D{sc->bfs.bfs_x[id], sc->bfs.bfs_y[id], h};
    }
    return res;
}

MOAT_HD inline DiskSealResult check_disk_moat_seal_2stage(
    const DiskThreeValState& st,
    double R_in,
    double h_coarse = 0.05,
    double h_fine = 0.02
) noexcept {
    DiskSealResult r1 = check_disk_moat_seal_single(st, R_in, h_coarse);
    if (r1.sealed || r1.u_in_target) return r1;
    return check_disk_moat_seal_single(st, R_in, h_fine);
}

// ============================================================================
// Certified rsa_iv::disk_lens_area_iv Outward-Rounded Disk Coverage
// The lens test uses directed rounding.
// ============================================================================

struct DiskCovInterval {
    double lb = 0.0;
    double ub = 1.0;
    bool had_origin_bdy_ambig = false;
};

// Evaluates exact outward-rounded coverage of B_{R_in - 0.5}(0) by pairwise-disjoint
// disks of radius 0.5 centered at pts[0 .. n_pts - 1], using rsa_iv::disk_lens_area_iv!
MOAT_HD MOAT_STAGE DiskCovInterval exact_disk_coverage_iv(
    const Pt2* pts,
    int n_pts,
    double R_in
) noexcept {
    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;

    if (R_in == 0.5) {
        bool near_bdy = false;
        const Iv r_in_iv = sub(Iv(0.5), Iv(ETA_FIN));
        const Iv r_out_iv = add(Iv(0.5), Iv(ETA_FIN));
        const double r_in2_lo = sqr(r_in_iv).lo;
        const double r_out2_hi = sqr(r_out_iv).hi;
        for (int i = 0; i < n_pts; ++i) {
            const Iv d2 = add(sqr(Iv(pts[i].x)), sqr(Iv(pts[i].y)));
            if (d2.hi < r_in2_lo) return DiskCovInterval{1.0, 1.0, false};
            if (d2.lo < r_out2_hi) near_bdy = true;
        }
        if (near_bdy) return DiskCovInterval{0.0, 1.0, true};
        return DiskCovInterval{0.0, 0.0, false};
    }

    const Iv r_cov = sub(Iv(R_in), Iv(0.5));
    const Iv r_disk(0.5);
    const Iv target_area = mul(PI_IV(), sqr(r_cov));
    const double r_skip = add(r_cov, r_disk).hi;

    Iv covered(0.0, 0.0);
    int n_contrib = 0;
    for (int i = 0; i < n_pts; ++i) {
        const Iv d = hypot_iv(Iv(pts[i].x), Iv(pts[i].y));
        if (d.lo >= r_skip) continue;
        ++n_contrib;
        const Iv lens = disk_lens_area_iv(d, r_cov, r_disk);
        covered = add(covered, lens);
    }
    if (n_contrib == 0) return DiskCovInterval{0.0, 0.0, false};
    const Iv cov = div(covered, target_area);
    return DiskCovInterval{
        mmath::clamp_d(cov.lo, 0.0, 1.0),
        mmath::clamp_d(cov.hi, 0.0, 1.0),
        false
    };
}

// ============================================================================
// Strict Per-Sample Interval Quadtree Finisher on Decoupled F_in (Zero Malloc!)
// ============================================================================

struct DiskFinisherResult {
    int new_acc_count = 0;   // Stored in sc->fin.fin_new_acc[0 .. new_acc_count - 1]
    int undecided_count = 0; // Stored in sc->fin_active[0 .. undecided_count - 1]
    uint64_t proposals = 0;
    bool hit_min_side = false;
    bool hit_boundary_ambiguous = false;
    bool hit_cell_cap = false;
    bool hit_acc_cap = false;
};

// Finishes F_in initially stored in sc->fin_active[0 .. init_active_count - 1].
// NEVER silently drops terminal cells (side <= MIN_FIN_SIDE) or boundary-ambiguous
// proposals: halts immediately and returns ALL surviving cells in sc->fin_active[0..undecided_count-1]!
template<class Limits>
MOAT_HD MOAT_STAGE DiskFinisherResult finish_exact_disk_F_in_interval(
    const DiskState<Limits>& st,
    int init_active_count,
    MoatRng& rng
) noexcept {
    DiskFinisherResult res{};
    if (init_active_count <= 0) return res;
    if (rng.overflow) {
        res.undecided_count = init_active_count;
        return res;
    }
    auto* sc = st.sc;

    // Bounding box of initial f_in_cells to filter local CERTAIN_ACC disks
    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    for (int i = 0; i < init_active_count; ++i) {
        const FineCell2D& c = sc->fin_active[i];
        const double hs = 0.5 * c.side;
        xmin = mmath::min_d(xmin, c.x - hs);
        xmax = mmath::max_d(xmax, c.x + hs);
        ymin = mmath::min_d(ymin, c.y - hs);
        ymax = mmath::max_d(ymax, c.y + hs);
    }

    int local_acc_n = 0;
    for (int i = 0; i < st.acc_count; ++i) {
        const double ax = sc->acc_x[i];
        const double ay = sc->acc_y[i];
        if (ax >= xmin - 1.5 && ax <= xmax + 1.5 && ay >= ymin - 1.5 && ay <= ymax + 1.5) {
            if (local_acc_n < Limits::acc) {
                sc->fin.fin_local_acc[local_acc_n++] = Pt2{ax, ay};
            }
        }
    }

    auto cell_definitely_blocked = [&](double cx, double cy, double side) noexcept -> bool {
        const double r_blk = 1.0 - side / MOAT_SQRT2 - ETA_FIN;
        if (r_blk <= 0.0) return false;
        const double r_blk2 = r_blk * r_blk;
        for (int i = 0; i < local_acc_n; ++i) {
            const double dx = cx - sc->fin.fin_local_acc[i].x;
            const double dy = cy - sc->fin.fin_local_acc[i].y;
            if (dx * dx + dy * dy <= r_blk2) return true;
        }
        return false;
    };

    const double d_blk2 = (1.0 - ETA_FIN) * (1.0 - ETA_FIN);
    const double d_ok2  = (1.0 + ETA_FIN) * (1.0 + ETA_FIN);
    auto classify_proposal = [&](double x, double y) noexcept -> PropStatus {
        bool near_bdy = false;
        for (int i = 0; i < local_acc_n; ++i) {
            const double dx = x - sc->fin.fin_local_acc[i].x;
            const double dy = y - sc->fin.fin_local_acc[i].y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < d_blk2) return PropStatus::DEF_BLOCKED;
            if (d2 < d_ok2) near_bdy = true;
        }
        return near_bdy ? PropStatus::AMBIGUOUS : PropStatus::CERT_VALID;
    };

    // Initial prune in-place
    int active_n = 0;
    for (int i = 0; i < init_active_count; ++i) {
        const FineCell2D c = sc->fin_active[i];
        if (!cell_definitely_blocked(c.x, c.y, c.side)) {
            sc->fin_active[active_n++] = c;
        }
    }

    const double R_out_in = mmath::max_d(0.0, st.R_out - ETA_FIN);
    const double R_out_in2 = R_out_in * R_out_in;
    const double R_out_out2 = (st.R_out + ETA_FIN) * (st.R_out + ETA_FIN);

    while (active_n > 0) {
        double total_a = 0.0;
        for (int i = 0; i < active_n; ++i) {
            total_a += sc->fin_active[i].side * sc->fin_active[i].side;
            sc->fin.fin_cum[i] = total_a;
        }
        if (total_a <= 0.0) {
            res.hit_min_side = true;
            res.undecided_count = active_n;
            return res;
        }

        bool accepted_any = false;
        constexpr int BATCH = 64;
        for (int trial = 0; trial < BATCH; ++trial) {
            if (rng.overflow) {
                res.undecided_count = active_n;
                return res;
            }
            const double u = rng.uniform01() * total_a;
            // Binary search in fin_cum[0 .. active_n - 1]: first cell with fin_cum[i] > u.
            int lo = 0, hi = active_n - 1;
            while (lo < hi) {
                const int mid = lo + ((hi - lo) >> 1);
                if (sc->fin.fin_cum[mid] <= u) lo = mid + 1;
                else hi = mid;
            }
            if (lo >= active_n) lo = active_n - 1;
            const FineCell2D& q = sc->fin_active[lo];
            const double x = q.x + (rng.uniform01() - 0.5) * q.side;
            const double y = q.y + (rng.uniform01() - 0.5) * q.side;
            if (rng.overflow) {
                res.undecided_count = active_n;
                return res;
            }
            ++res.proposals;
            const double r2 = x * x + y * y;
            if (r2 >= R_out_out2) continue;
            if (r2 > R_out_in2) {
                res.hit_boundary_ambiguous = true;
                res.undecided_count = active_n;
                return res;
            }
            const PropStatus ps = classify_proposal(x, y);
            if (ps == PropStatus::AMBIGUOUS) {
                res.hit_boundary_ambiguous = true;
                res.undecided_count = active_n;
                return res;
            }
            if (ps == PropStatus::CERT_VALID) {
                if (st.acc_count + res.new_acc_count >= Limits::acc || res.new_acc_count >= DISK_MAX_FIN_NEW) {
                    res.hit_acc_cap = true;
                    res.undecided_count = active_n;
                    return res;
                }
                sc->fin.fin_local_acc[local_acc_n++] = Pt2{x, y};
                sc->fin.fin_new_acc[res.new_acc_count++] = Pt2{x, y};
                accepted_any = true;
                break;
            }
        }

        int next_n = 0;
        if (accepted_any) {
            for (int i = 0; i < active_n; ++i) {
                const FineCell2D& q = sc->fin_active[i];
                if (!cell_definitely_blocked(q.x, q.y, q.side)) {
                    sc->fin.fin_next[next_n++] = q;
                }
            }
        } else {
            // Check BEFORE subdividing: NEVER drop terminal cells!
            for (int i = 0; i < active_n; ++i) {
                if (sc->fin_active[i].side <= MIN_FIN_SIDE) {
                    res.hit_min_side = true;
                    res.undecided_count = active_n;
                    return res;
                }
            }
            bool overflow = false;
            for (int i = 0; i < active_n && !overflow; ++i) {
                const FineCell2D& q = sc->fin_active[i];
                const double hs = 0.5 * q.side;
                const double qs = 0.25 * q.side;
                const double offs[4][2] = {{-qs, -qs}, {qs, -qs}, {-qs, qs}, {qs, qs}};
                for (int k = 0; k < 4; ++k) {
                    const double nx_c = q.x + offs[k][0];
                    const double ny_c = q.y + offs[k][1];
                    if (mmath::hypot_d(nx_c, ny_c) > st.R_out + hs / MOAT_SQRT2 + ETA_FIN) continue;
                    if (!cell_definitely_blocked(nx_c, ny_c, hs)) {
                        if (next_n >= Limits::active) {
                            overflow = true;
                            break;
                        }
                        sc->fin.fin_next[next_n++] = FineCell2D{nx_c, ny_c, hs};
                    }
                }
            }
            if (overflow) {
                // Keep all pre-subdivision active cells intact as undecided superset!
                res.hit_cell_cap = true;
                res.undecided_count = active_n;
                return res;
            }
        }
        for (int i = 0; i < next_n; ++i) {
            sc->fin_active[i] = sc->fin.fin_next[i];
        }
        active_n = next_n;
    }

    return res;
}

// Certified outward-rounded [LB, UB] coverage on a SEALED disk realization using
// `rsa_iv::disk_lens_area_iv` + certified greedy undecided-cluster upper bound!
template<class Limits>
MOAT_HD MOAT_STAGE DiskCovInterval accepted_disk_coverage_iv(
    const DiskState<Limits>& st,
    int new_acc_count,
    double R_in,
    int* out_center_cnt
) noexcept {
    auto* sc = st.sc;
    const double R_in_keep2 = (R_in + ETA_FIN) * (R_in + ETA_FIN);
    const double R_in2 = R_in * R_in;

    // Reuse fin_local_acc as scratch array for all inner certified disks
    int n_in = 0;
    int center_cnt = 0;
    for (int i = 0; i < st.acc_count; ++i) {
        const double ax = sc->acc_x[i], ay = sc->acc_y[i];
        const double d2 = ax * ax + ay * ay;
        if (d2 < R_in_keep2 && n_in < Limits::acc) sc->fin.fin_local_acc[n_in++] = Pt2{ax, ay};
        if (d2 < R_in2) ++center_cnt;
    }
    for (int i = 0; i < new_acc_count; ++i) {
        const double ax = sc->fin.fin_new_acc[i].x, ay = sc->fin.fin_new_acc[i].y;
        const double d2 = ax * ax + ay * ay;
        if (d2 < R_in_keep2 && n_in < Limits::acc) sc->fin.fin_local_acc[n_in++] = Pt2{ax, ay};
        if (d2 < R_in2) ++center_cnt;
    }
    if (out_center_cnt != nullptr) *out_center_cnt = center_cnt;

    return exact_disk_coverage_iv(sc->fin.fin_local_acc, n_in, R_in);
}

MOAT_HD MOAT_STAGE DiskCovInterval compute_disk_sealed_coverage_iv(
    const DiskThreeValState& st, const DiskFinisherResult& fin, double R_in, int* out_center_cnt = nullptr
) noexcept {
    auto* sc = st.sc;
    DiskCovInterval ci = accepted_disk_coverage_iv(st, fin.new_acc_count, R_in, out_center_cnt);
    if (fin.undecided_count <= 0) return ci;

    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;

    // Filter relevant undecided cells (those that could intersect B_{R_in}(0))
    int n_rel = 0;
    for (int i = 0; i < fin.undecided_count; ++i) {
        const FineCell2D& q = sc->fin_active[i];
        const double eq_hi = div(Iv(q.side), SQRT2_IV()).hi;
        const double r_lo = hypot_iv(Iv(q.x), Iv(q.y)).lo;
        if (r_lo < rsa_iv::detail::add_ru(rsa_iv::detail::add_ru(R_in, eq_hi), ETA_FIN)) {
            ++n_rel;
        }
    }
    if (n_rel == 0) return ci;

    if (R_in == 0.5) {
        ci.ub = 1.0;
        return ci;
    }

    const Iv r_cov = sub(Iv(R_in), Iv(0.5));
    const Iv r_disk(0.5);
    const Iv target_area = mul(PI_IV(), sqr(r_cov));
    const double r_cluster_max = rsa_iv::detail::sub_rd(0.5, ETA_FIN);

    int n_clusters = 0;
    bool oversized = false;
    for (int i = 0; i < fin.undecided_count; ++i) {
        const FineCell2D& q = sc->fin_active[i];
        const double eq_hi = div(Iv(q.side), SQRT2_IV()).hi;
        const double r_lo = hypot_iv(Iv(q.x), Iv(q.y)).lo;
        if (r_lo >= rsa_iv::detail::add_ru(rsa_iv::detail::add_ru(R_in, eq_hi), ETA_FIN)) continue;

        if (eq_hi > r_cluster_max) {
            oversized = true;
            break;
        }
        double q_dmin = rsa_iv::detail::sub_rd(rsa_iv::detail::sub_rd(r_lo, eq_hi), ETA_FIN);
        if (q_dmin < 0.0) q_dmin = 0.0;

        bool placed = false;
        for (int c = 0; c < n_clusters; ++c) {
            const Iv dc = hypot_iv(sub(Iv(q.x), Iv(sc->fin.clusters[c].px)),
                                   sub(Iv(q.y), Iv(sc->fin.clusters[c].py)));
            if (rsa_iv::detail::add_ru(dc.hi, eq_hi) <= r_cluster_max) {
                if (q_dmin < sc->fin.clusters[c].d_min) sc->fin.clusters[c].d_min = q_dmin;
                placed = true;
                break;
            }
        }
        if (!placed) {
            if (n_clusters >= DISK_MAX_CLUSTERS) {
                oversized = true;
                break;
            }
            sc->fin.clusters[n_clusters++] = DiskCluster{q.x, q.y, q_dmin};
        }
    }

    if (oversized) {
        ci.ub = 1.0;
        return ci;
    }

    Iv extra_area(0.0, 0.0);
    for (int c = 0; c < n_clusters; ++c) {
        const Iv a_max = disk_lens_area_iv(Iv(sc->fin.clusters[c].d_min), r_cov, r_disk);
        extra_area = add(extra_area, a_max);
    }
    const Iv extra_frac = div(extra_area, target_area);
    ci.ub = mmath::min_d(1.0, rsa_iv::detail::add_ru(ci.ub, extra_frac.hi));
    return ci;
}

// Certified outward-rounded geometric upper bound on an UNSEALED disk realization (Zero Malloc!).
MOAT_HD inline double compute_disk_unsealed_geom_ub_iv(
    const DiskThreeValState& st,
    double R_in,
    double h_unb = 0.04
) noexcept {
    if (st.incomplete()) return 1.0;
    if (R_in == 0.5) {
        if (st.origin_certainly_covered()) return 1.0;
        if (st.origin_certainly_blocked_forever()) return 0.0;
        return 1.0;
    }

    DiskMoatScratch* sc = st.sc;
    const double r_cov = R_in - 0.5;
    const double eps_u = h_unb / MOAT_SQRT2;
    const double keep_r = mmath::min_d(R_in + 0.25 + eps_u, st.R_out);

    // Collect unblocked cells in B_{keep_r}(0) via 3-level hierarchical pruning
    const double s_coarse = 8.0 * h_unb;
    const double s_mid = 2.0 * h_unb;
    const double eps_coarse = s_coarse / MOAT_SQRT2;
    const double eps_mid = s_mid / MOAT_SQRT2;

    const double u_half = keep_r + 1.5;
    const double u_origin = -u_half;
    const double u_inv = 1.0 / HASH_CELL;
    const int u_nx = mmath::min_i(DISK_MAX_GRID_SIDE,
                                  static_cast<int>(mmath::ceil_d((2.0 * u_half) * u_inv)) + 2);
    for (int i = 0; i < u_nx * u_nx; ++i) sc->unsealed.unb_head[i] = -1;

    int unb_n = 0;
    const int c_lim = static_cast<int>(mmath::ceil_d((keep_r + eps_coarse + ETA) / s_coarse)) + 1;
    for (int cy_i = -c_lim; cy_i < c_lim; ++cy_i) {
        const double c_cy = (cy_i + 0.5) * s_coarse;
        for (int cx_i = -c_lim; cx_i < c_lim; ++cx_i) {
            const double c_cx = (cx_i + 0.5) * s_coarse;
            if (mmath::hypot_d(c_cx, c_cy) > keep_r + eps_coarse + ETA) continue;
            if (st.square_strictly_blocked_by_acc(c_cx, c_cy, s_coarse)) continue;
            for (int my = 0; my < 4; ++my) {
                const double m_cy = cy_i * s_coarse + (my + 0.5) * s_mid;
                for (int mx = 0; mx < 4; ++mx) {
                    const double m_cx = cx_i * s_coarse + (mx + 0.5) * s_mid;
                    if (mmath::hypot_d(m_cx, m_cy) > keep_r + eps_mid + ETA) continue;
                    if (st.square_strictly_blocked_by_acc(m_cx, m_cy, s_mid)) continue;
                    for (int fy = 0; fy < 2; ++fy) {
                        const double f_cy = (cy_i * 8 + my * 2 + fy + 0.5) * h_unb;
                        for (int fx = 0; fx < 2; ++fx) {
                            const double f_cx = (cx_i * 8 + mx * 2 + fx + 0.5) * h_unb;
                            if (mmath::hypot_d(f_cx, f_cy) > keep_r + eps_u + ETA) continue;
                            if (st.square_strictly_blocked_by_acc(f_cx, f_cy, h_unb)) continue;
                            if (unb_n >= DISK_MAX_UNB_UNSEAL) return 1.0;
                            const int id = unb_n++;
                            sc->unsealed.unb_x[id] = f_cx;
                            sc->unsealed.unb_y[id] = f_cy;
                            const int gx = mmath::clamp_i(static_cast<int>(mmath::floor_d((f_cx - u_origin) * u_inv)), 0, u_nx - 1);
                            const int gy = mmath::clamp_i(static_cast<int>(mmath::floor_d((f_cy - u_origin) * u_inv)), 0, u_nx - 1);
                            const int cell = gy * u_nx + gx;
                            sc->unsealed.unb_next[id] = sc->unsealed.unb_head[cell];
                            sc->unsealed.unb_head[cell] = id;
                        }
                    }
                }
            }
        }
    }

    const double h_c = 0.05;
    const double eps_c = h_c / MOAT_SQRT2;
    const double r_in_strict = r_cov - eps_c - ETA;
    if (r_in_strict <= 0.0) return 1.0;

    const double rad_acc = 0.5 + eps_c + ETA;
    const double rad_unc = 0.5 + eps_c + ETA;
    const double rad_unb = 0.5 + eps_c + eps_u + ETA;
    const double rad_unb2 = rad_unb * rad_unb;
    const int range_unb = static_cast<int>(mmath::ceil_d(rad_unb * u_inv)) + 1;

    auto has_unb_within = [&](double x, double y) noexcept -> bool {
        const int gx = mmath::clamp_i(static_cast<int>(mmath::floor_d((x - u_origin) * u_inv)), 0, u_nx - 1);
        const int gy = mmath::clamp_i(static_cast<int>(mmath::floor_d((y - u_origin) * u_inv)), 0, u_nx - 1);
        const int y_lo = mmath::max_i(0, gy - range_unb);
        const int y_hi = mmath::min_i(u_nx - 1, gy + range_unb);
        const int x_lo = mmath::max_i(0, gx - range_unb);
        const int x_hi = mmath::min_i(u_nx - 1, gx + range_unb);
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            const int row = iy * u_nx;
            for (int ix = x_lo; ix <= x_hi; ++ix) {
                for (int32_t id = sc->unsealed.unb_head[row + ix]; id != -1; id = sc->unsealed.unb_next[id]) {
                    const double dx = x - sc->unsealed.unb_x[id];
                    const double dy = y - sc->unsealed.unb_y[id];
                    if (dx * dx + dy * dy < rad_unb2) return true;
                }
            }
        }
        return false;
    };

    const int lim = static_cast<int>(mmath::ceil_d(r_cov / h_c));
    uint64_t perm_cells = 0ULL;
    for (int iy = -lim; iy < lim; ++iy) {
        const double cy = (iy + 0.5) * h_c;
        for (int ix = -lim; ix < lim; ++ix) {
            const double cx = (ix + 0.5) * h_c;
            if (cx * cx + cy * cy > r_in_strict * r_in_strict) continue;
            if (st.has_acc_within(cx, cy, rad_acc, 2)) continue;
            if (st.has_unc_within(cx, cy, rad_unc, 2)) continue;
            if (has_unb_within(cx, cy)) continue;
            ++perm_cells;
        }
    }

    rsa_iv::FpuRoundUpGuard guard;
    using namespace rsa_iv;
    const Iv perm_area = mul(Iv(static_cast<double>(perm_cells)), sqr(Iv(h_c)));
    const Iv target_area = mul(PI_IV(), sqr(sub(Iv(R_in), Iv(0.5))));
    const Iv ub_iv = sub(Iv(1.0), div(perm_area, target_area));
    return mmath::clamp_d(ub_iv.hi, 0.0, 1.0);
}

// End-to-End Stage 2A Single Realization (Zero Arrival Buffer, Zero Sorting, Zero Malloc!)
struct DiskMoatParams {
    double R_in = 3.0;
    double R_out = 9.5;
    double t1 = 24.0;
    double h_coarse = 0.05;
    double h_fine = 0.02;
    uint64_t seed_base = 0xE2B10000ULL;
};

MOAT_HD inline bool valid_disk_params(const DiskMoatParams& p) noexcept {
    rsa_iv::FpuRoundUpGuard guard;
    const double min_out = rsa_iv::detail::add_ru(rsa_iv::detail::add_ru(p.R_in, 1.0), 2.0 * ETA);
    // Bound integer indices used by the 8h tiles and the FP64 Poisson draw.
    const double max_index = 0x1p26 - 1.0;
    return p.R_in >= 0.5 && p.R_out >= min_out && disk_grid_side(p.R_out) <= DISK_MAX_GRID_SIDE &&
           p.t1 > 0.0 && p.t1 <= 1024.0 && MOAT_PI * p.R_out * p.R_out * p.t1 < 0x1p53 &&
           p.h_coarse > 0.0 && p.h_fine > 0.0 && p.h_coarse <= p.R_out && p.h_fine <= p.h_coarse &&
           (p.R_out + 8.0) / p.h_fine <= max_index;
}

constexpr uint8_t NEEDS_SLOW_PATH = 1; // Transient. All published records carry zero flags.

template<bool FastOnly, class Limits>
MOAT_HD MOAT_STAGE void finish_disk_sample_impl(
    uint64_t seed_id, const DiskMoatParams& params, const DiskState<Limits>& st,
    MoatRng& rng, moat_stats::MoatSampleRecord& rec
) noexcept {
    auto* sc = st.sc;
    rec.seed_id = seed_id;
    rec.n_proposals = st.total_arrivals;
    rec.n_acc_phase1 = static_cast<uint64_t>(st.acc_count);
    rec.n_unc_phase1 = static_cast<uint64_t>(st.unc_count);
    rec.acc_overflow = st.acc_overflow;
    rec.unc_overflow = st.unc_overflow;
    rec.acc_slot_collision = st.acc_slot_collision;
    rec.rng_overflow = rng.overflow ? 1 : 0;

    if constexpr (FastOnly) rec.flags = NEEDS_SLOW_PATH;
    if (st.incomplete() || rec.rng_overflow != 0) {
        rec.sealed = 0;
        rec.lb = 0.0;
        rec.ub_geom = 1.0;
        rec.ub_triv = 1.0;
        rec.center_theta = 0.0;
        return; // Default unsealed [0, 1] encloses every continuation.
    }

    // Phase 2: Two-stage disk isolation moat seal check (h_coarse -> h_fine)
    DiskSealResult sr;
    if constexpr (FastOnly) {
        sr = check_disk_moat_seal_single(st, params.R_in, params.h_coarse);
        if (!sr.sealed) return;
    } else {
        sr = check_disk_moat_seal_2stage(st, params.R_in, params.h_coarse, params.h_fine);
    }
    if (sr.sealed) {
        rec.sealed = 1;
        rec.target_empty = sr.target_already_empty ? 1 : 0;
        rec.sealed_coarse = (sr.h_used >= params.h_coarse - 1e-9) ? 1 : 0;
        rec.f_in_cells = static_cast<uint32_t>(sr.f_in_count);

        // Phase 3: Strict Interval Quadtree Finisher on decoupled F_in
        const DiskFinisherResult fin = finish_exact_disk_F_in_interval(st, sr.f_in_count, rng);
        if (rng.overflow) {
            rec.rng_overflow = 1;
            rec.n_proposals += fin.proposals;
            rec.n_acc_finisher = static_cast<uint64_t>(fin.new_acc_count);
            rec.sealed = rec.sealed_coarse = rec.target_empty = 0;
            rec.lb = 0.0;
            rec.ub_geom = 1.0;
            rec.ub_triv = 1.0;
            rec.center_theta = 0.0;
            if constexpr (FastOnly) rec.flags = NEEDS_SLOW_PATH;
            return;
        }
        if constexpr (FastOnly) {
            // All unresolved finishers replay on the full path, including compact overflows.
            if (fin.undecided_count || fin.hit_acc_cap || fin.hit_cell_cap ||
                fin.hit_min_side || fin.hit_boundary_ambiguous) {
                rec.sealed = rec.sealed_coarse = rec.target_empty = 0;
                rec.lb = 0.0;
                rec.ub_geom = 1.0;
                rec.ub_triv = 1.0;
                rec.center_theta = 0.0;
                rec.flags = NEEDS_SLOW_PATH;
                return;
            }
        }
        rec.n_proposals += fin.proposals;
        rec.n_acc_finisher = static_cast<uint64_t>(fin.new_acc_count);
        if (fin.hit_acc_cap) {
            rec.acc_overflow = 1;
            rec.sealed = rec.sealed_coarse = rec.target_empty = 0;
            rec.lb = 0.0;
            rec.ub_geom = 1.0;
            rec.ub_triv = 1.0;
            rec.center_theta = 0.0;
            return;
        }
        rec.hit_min_side = fin.hit_min_side ? 1 : 0;
        rec.hit_cell_cap = fin.hit_cell_cap ? 1 : 0;

        int center_cnt = 0;
        DiskCovInterval ci;
        if constexpr (FastOnly) {
            ci = accepted_disk_coverage_iv(st, fin.new_acc_count, params.R_in, &center_cnt);
        } else {
            ci = compute_disk_sealed_coverage_iv(st, fin, params.R_in, &center_cnt);
        }
        rec.hit_boundary_ambig = (fin.hit_boundary_ambiguous || ci.had_origin_bdy_ambig) ? 1 : 0;
        rec.lb = ci.lb;
        rec.ub_geom = ci.ub;
        rec.ub_triv = ci.ub;
        rec.center_theta = static_cast<double>(center_cnt) / (4.0 * params.R_in * params.R_in);
        if constexpr (FastOnly) rec.flags = 0;
    } else if constexpr (!FastOnly) {
        rec.sealed = 0;
        rec.u_in_target = sr.u_in_target ? 1 : 0;
        // Build inner acc list in fin_local_acc for certified outward LB
        int n_in = 0;
        const double R_in_keep2 = (params.R_in + ETA_FIN) * (params.R_in + ETA_FIN);
        for (int i = 0; i < st.acc_count; ++i) {
            const double ax = sc->acc_x[i], ay = sc->acc_y[i];
            if (ax * ax + ay * ay < R_in_keep2 && n_in < DISK_MAX_ACC) {
                sc->fin.fin_local_acc[n_in++] = Pt2{ax, ay};
            }
        }
        const DiskCovInterval ci_lb = exact_disk_coverage_iv(sc->fin.fin_local_acc, n_in, params.R_in);
        double ub_g = compute_disk_unsealed_geom_ub_iv(st, params.R_in, 0.04);
        if (!(ub_g >= ci_lb.lb)) return;
        rec.lb = ci_lb.lb;
        rec.ub_geom = ub_g;
        rec.ub_triv = 1.0;
        rec.center_theta = 0.0;
    }
}

MOAT_HD inline moat_stats::MoatSampleRecord finish_disk_sample(
    uint64_t seed_id, const DiskMoatParams& params, const DiskThreeValState& st, MoatRng& rng
) noexcept {
    moat_stats::MoatSampleRecord rec{};
    finish_disk_sample_impl<false>(seed_id, params, st, rng, rec);
    return rec;
}

template<bool FastOnly, class Limits>
MOAT_HD inline void run_disk_moat_realization_impl(
    uint64_t seed_id, const DiskMoatParams& params, DiskScratch<Limits>* sc,
    moat_stats::MoatSampleRecord& rec
) noexcept {
    rec = {};
    if (!valid_disk_params(params)) {
        rec.seed_id = seed_id;
        return;
    }
    MoatRng rng(params.seed_base, seed_id, 0ULL);
    DiskState<Limits> st{};
    st.init(sc, params.R_out);
    const uint64_t n = rng.sample_poisson(MOAT_PI * params.R_out * params.R_out * params.t1);
    for (uint64_t k = 0; k < n && !st.incomplete() && !rng.overflow; ++k) {
        const Pt2 p = rng.sample_disk(params.R_out);
        if (rng.overflow) break;
        st.add_arrival(p.x, p.y);
    }
    finish_disk_sample_impl<FastOnly>(seed_id, params, st, rng, rec);
}

MOAT_HD inline moat_stats::MoatSampleRecord run_disk_moat_realization(
    uint64_t seed_id, const DiskMoatParams& params, DiskMoatScratch* sc
) noexcept {
    moat_stats::MoatSampleRecord rec;
    run_disk_moat_realization_impl<false>(seed_id, params, sc, rec);
    return rec;
}

#if defined(__CUDACC__)

__global__ __launch_bounds__(128, 4) void disk_moat_fast_kernel(
    uint64_t start_seed_id, unsigned count, DiskMoatParams params,
    DiskMoatFastScratch* scratch, moat_stats::MoatSampleRecord* out,
    unsigned* slow_indices, unsigned* slow_count
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    run_disk_moat_realization_impl<true>(start_seed_id + i, params, &scratch[i], out[i]);
    if (out[i].flags == NEEDS_SLOW_PATH) slow_indices[atomicAdd(slow_count, 1u)] = i;
}

__global__ void disk_moat_fallback_kernel(
    uint64_t start_seed_id, const unsigned* indices, unsigned count, DiskMoatParams params,
    DiskMoatScratch* scratch, unsigned slots, moat_stats::MoatSampleRecord* out
) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= slots) return;
    for (unsigned j = tid; j < count; j += slots) {
        const unsigned i = indices[j];
        out[i] = run_disk_moat_realization(start_seed_id + i, params, &scratch[tid]);
    }
}
#endif

} // namespace moat_r2
