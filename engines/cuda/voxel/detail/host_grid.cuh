#pragma once

// Build the initial active set in column order across host workers.

#if !defined(__CUDA_ARCH__)

#include "../voxel_host_threads.hpp"

#include "initial_grid.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rsa_voxel {

inline double init_column_cutoff(const Shape2D& sh, double L, uint8_t lx, bool strict) {
    const double step = std::ldexp(L, -static_cast<int>(lx));
    if (strict) {
        rsa_iv::FpuRoundUpGuard guard;
        const double h = rsa_iv::detail::mul_ru(0.5, step);
        const Iv r = rsa_iv::sub(rsa_iv::mul(Iv(2.0), Iv(sh.r_in)), rsa_iv::hypot_iv(Iv(h), Iv(h)));
        return r.lo > 0.0 ? rsa_iv::sqr(Iv(r.lo)).lo : -1.0;
    }
    const double r = 2.0 * sh.r_in - std::hypot(0.5 * step, 0.5 * step) - sh.geom_guard - 1e-11;
    return r > 0.0 ? r * r : -1.0;
}

inline void init_grid_host(const Shape2D& sh, const CsrGridView& g, uint32_t nx, uint32_t ny,
                           uint32_t nt, uint8_t lx, uint8_t ly, uint8_t lt, bool strict, double cutoff2,
                           std::vector<DyadicVoxel>& active, std::vector<CertLeaf>& leaves,
                           HostThreadPool* pool = nullptr) {
    if (!pool || pool->size() <= 1 || ny < 2u) {
        auto scan = [&]<bool Strict>() {
            for (uint32_t iy = 0; iy < ny; ++iy) {
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    init_column<Strict>(sh, g, ix, iy, lx, ly, lt, nt, cutoff2,
                        [&](DyadicVoxel v) { active.push_back(v); },
                        [&](const CertLeaf& lf) { leaves.push_back(lf); });
                }
            }
        };
        if (strict) {
            rsa_iv::FpuRoundUpGuard guard;
            scan.template operator()<true>();
        } else {
            scan.template operator()<false>();
        }
        return;
    }
    const size_t max_p = static_cast<size_t>(pool->size());
    std::vector<std::vector<DyadicVoxel>> chunk_act(max_p);
    std::vector<std::vector<CertLeaf>> chunk_lf(max_p);
    const size_t used_p = pool->parallel_chunks(ny, 1, [&](size_t cid, size_t y0, size_t y1) {
        auto& la = chunk_act[cid];
        auto& ll = chunk_lf[cid];
        auto scan_rows = [&]<bool Strict>() {
            for (uint32_t iy = static_cast<uint32_t>(y0); iy < static_cast<uint32_t>(y1); ++iy) {
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    init_column<Strict>(sh, g, ix, iy, lx, ly, lt, nt, cutoff2,
                        [&](DyadicVoxel v) { la.push_back(v); },
                        [&](const CertLeaf& lf) { ll.push_back(lf); });
                }
            }
        };
        if (strict) {
            rsa_iv::FpuRoundUpGuard guard;
            scan_rows.template operator()<true>();
        } else {
            scan_rows.template operator()<false>();
        }
    });
    size_t add_a = 0, add_l = 0;
    for (size_t p = 0; p < used_p; ++p) { add_a += chunk_act[p].size(); add_l += chunk_lf[p].size(); }
    active.reserve(active.size() + add_a);
    leaves.reserve(leaves.size() + add_l);
    for (size_t p = 0; p < used_p; ++p) {
        active.insert(active.end(), chunk_act[p].begin(), chunk_act[p].end());
        leaves.insert(leaves.end(), chunk_lf[p].begin(), chunk_lf[p].end());
    }
}

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
