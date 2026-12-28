#pragma once

// Probe unresolved voxels and compute the structure factor without changing the run.

#if !defined(__CUDA_ARCH__)

#include "../exact_fallback_gmp.hpp"

#include "host_cells.cuh"
#include "proposals.cuh"
#include "run_types.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rsa_voxel {

// Probe a fixed set of poses without inserting any of them. A negative result
// leaves the cell undecided. Only strict mode confirms witnesses with GMP/MPFR.
inline bool diagnose_residual_voxel_exact(
    const Shape2D& sh,
    const HostCsrGrid& grid,
    const std::vector<DevicePose>& placed,
    const DyadicVoxel& dv,
    uint8_t lx, uint8_t ly, uint8_t lt,
    bool half_angle_mode
) {
    const double dx_step = grid.L * std::ldexp(1.0, -static_cast<int>(lx));
    const double dy_step = grid.L * std::ldexp(1.0, -static_cast<int>(ly));
    const double x_lo = static_cast<double>(dv.ix) * dx_step;
    const double y_lo = static_cast<double>(dv.iy) * dy_step;
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const uint32_t cidx = sh.is_centered_disk ? 0u : (dv.it >> lt);
    const uint32_t lit = sh.is_centered_disk ? 0u : (dv.it & mask);
    const int32_t chart_sign = (cidx == 0u) ? +1 : -1;
    const double t_step = sh.is_centered_disk
        ? 0.0
        : (half_angle_mode ? std::ldexp(2.0, -static_cast<int>(lt))
                           : (sh.theta_period * std::ldexp(1.0, -static_cast<int>(lt))));
    const double t_lo = sh.is_centered_disk
        ? 0.0
        : (half_angle_mode ? (-1.0 + static_cast<double>(lit) * t_step)
                           : (static_cast<double>(dv.it) * t_step));

    const CsrGridView gv = grid.view(placed);

    auto test_point_strict_legal = [&](double ux, double uy, double ut) -> bool {
        double x = x_lo + ux * dx_step;
        double y = y_lo + uy * dy_step;
        if (!(x >= 0.0 && x < grid.L && y >= 0.0 && y < grid.L)) return false;
        double t = 0.0, ct = 1.0, st = 0.0;
        if (!sh.is_centered_disk) {
            t = t_lo + ut * t_step;
            if (half_angle_mode) {
                if (t < -1.0 || t > 1.0) return false;
                const double t2 = t * t;
                const double inv = 1.0 / (1.0 + t2);
                ct = static_cast<double>(chart_sign) * (1.0 - t2) * inv;
                st = static_cast<double>(chart_sign) * (2.0 * t) * inv;
            } else {
                if (t < 0.0 || t >= sh.theta_period) return false;
                ct = std::cos(t);
                st = std::sin(t);
            }
        }
        const DevicePose cand{x, y, t, ct, st, chart_sign, 0};

        // Fast Iv/FP64 pre-screen to reject obvious overlaps immediately
        int32_t killer = -1;
        uint8_t status = PROP_REJECTED;
        if (half_angle_mode) {
            rsa_iv::FpuRoundUpGuard guard;
            status = eval_pose_against_grid<true>(sh, gv, cand, killer);
        } else {
            status = eval_pose_against_grid<false>(sh, gv, cand, killer);
        }
        if (status == PROP_REJECTED) return false;

        if (!half_angle_mode) {
            return status == PROP_SURVIVOR;
        }

        // Zero-tolerance exact GMP/MPFR confirmation against ALL periodic images & placed particles!
        const CertPose ca{x, y, t, chart_sign, 0};
        const double cutoff = 2.0 * sh.r_max + 1e-6;
        const double cutoff2 = cutoff * cutoff;
        if (!grid.use_grid) {
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    const double dx = static_cast<double>(sx) * grid.L;
                    const double dy = static_cast<double>(sy) * grid.L;
                    if (dx * dx + dy * dy > cutoff2) continue;
                    if (rsa_exact::exact_poses_overlap_strict(sh, ca, ca, sx, sy, grid.L) != 0) return false;
                }
            }
        }
        for (const auto& p : placed) {
            const CertPose cb{p.x, p.y, p.t, p.chart_sign, 0};
            if (grid.use_grid) {
                const int8_t sx = (p.x - x > grid.half_L) ? -1 : ((p.x - x < -grid.half_L) ? +1 : 0);
                const int8_t sy = (p.y - y > grid.half_L) ? -1 : ((p.y - y < -grid.half_L) ? +1 : 0);
                const double dx = (p.x - x) + static_cast<double>(sx) * grid.L;
                const double dy = (p.y - y) + static_cast<double>(sy) * grid.L;
                if (dx * dx + dy * dy > cutoff2) continue;
                if (rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, grid.L) != 0) return false;
            } else {
                for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                    for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                        const double dx = (p.x - x) + static_cast<double>(sx) * grid.L;
                        const double dy = (p.y - y) + static_cast<double>(sy) * grid.L;
                        if (dx * dx + dy * dy > cutoff2) continue;
                        if (rsa_exact::exact_poses_overlap_strict(sh, ca, cb, sx, sy, grid.L) != 0) return false;
                    }
                }
            }
        }
        return true;
    };

    // 1. Exact dyadic interior stencil: midpoint + {0.25, 0.5, 0.75}^d + {0.125, 0.875}^d
    if (test_point_strict_legal(0.5, 0.5, 0.5)) return true;
    static constexpr double kGrid3[3] = {0.25, 0.5, 0.75};
    const int nt3 = sh.is_centered_disk ? 1 : 3;
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int it = 0; it < nt3; ++it) {
                if (ix == 1 && iy == 1 && (sh.is_centered_disk || it == 1)) continue;
                if (test_point_strict_legal(kGrid3[ix], kGrid3[iy], kGrid3[it])) return true;
            }
        }
    }
    static constexpr double kGrid2[2] = {0.125, 0.875};
    const int nt2 = sh.is_centered_disk ? 1 : 2;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int it = 0; it < nt2; ++it) {
                if (test_point_strict_legal(kGrid2[ix], kGrid2[iy], kGrid2[it])) return true;
            }
        }
    }
    // 2. 64 deterministic Philox interior probe points (read-only witness search)
    const uint64_t diag_seed = (static_cast<uint64_t>(dv.ix) << 32) ^ static_cast<uint64_t>(dv.iy) ^
                               (static_cast<uint64_t>(dv.it) * 0x9e3779b97f4a7c15ULL);
    for (uint64_t k = 0; k < 64ULL; ++k) {
        uint64_t w0 = 0ULL, w1 = 0ULL, w2 = 0ULL, w3 = 0ULL;
        philox_u64_pair(diag_seed, k, 0xD1A60000ULL, w0, w1);
        philox_u64_pair(diag_seed, k, 0xD1A60001ULL, w2, w3);
        (void)w3;
        if (test_point_strict_legal(u64_to_unit_double(w0), u64_to_unit_double(w1), u64_to_unit_double(w2))) {
            return true;
        }
    }
    return false;
}

// Compute radially binned 2D structure factor S(k) on periodic torus [0, L)^2
inline std::vector<StructureFactorBin> compute_structure_factor_2d(
    const std::vector<DevicePose>& placed,
    double L,
    double k_max,
    int n_bins
) {
    std::vector<StructureFactorBin> bins(static_cast<size_t>(std::max(1, n_bins)));
    if (placed.empty() || !(k_max > 0.0) || n_bins <= 0) return bins;
    const double dk_lat = VX_TWO_PI / L;
    const int n_max = static_cast<int>(std::floor(k_max / dk_lat));
    const double bin_w = k_max / static_cast<double>(n_bins);
    const double inv_N = 1.0 / static_cast<double>(placed.size());

    std::vector<double> sum_k(static_cast<size_t>(n_bins), 0.0);
    std::vector<double> sum_S(static_cast<size_t>(n_bins), 0.0);
    std::vector<uint64_t> cnt(static_cast<size_t>(n_bins), 0ULL);

    // Half-plane of reciprocal lattice vectors (nx > 0, or nx == 0 && ny > 0) since S(-k) = S(k)
    for (int nx = 0; nx <= n_max; ++nx) {
        const int ny_start = (nx == 0) ? 1 : -n_max;
        for (int ny = ny_start; ny <= n_max; ++ny) {
            const double kx = dk_lat * static_cast<double>(nx);
            const double ky = dk_lat * static_cast<double>(ny);
            const double kmag = std::hypot(kx, ky);
            if (kmag <= 0.0 || kmag >= k_max) continue;
            const int b = std::min(n_bins - 1, static_cast<int>(kmag / bin_w));
            double re = 0.0, im = 0.0;
            for (const auto& p : placed) {
                const double ph = kx * p.x + ky * p.y;
                re += std::cos(ph);
                im -= std::sin(ph);
            }
            const double sk = (re * re + im * im) * inv_N;
            sum_k[static_cast<size_t>(b)] += kmag;
            sum_S[static_cast<size_t>(b)] += sk;
            cnt[static_cast<size_t>(b)] += 1ULL;
        }
    }
    for (int b = 0; b < n_bins; ++b) {
        const size_t idx = static_cast<size_t>(b);
        bins[idx].n_modes = cnt[idx];
        if (cnt[idx] > 0ULL) {
            bins[idx].k_mean = sum_k[idx] / static_cast<double>(cnt[idx]);
            bins[idx].S_k = sum_S[idx] / static_cast<double>(cnt[idx]);
        } else {
            bins[idx].k_mean = (static_cast<double>(b) + 0.5) * bin_w;
            bins[idx].S_k = 0.0;
        }
    }
    return bins;
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
