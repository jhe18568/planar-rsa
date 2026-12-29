#pragma once

#if !defined(__CUDA_ARCH__)

#include "grid_view.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rsa_voxel {

// Host CSR grid builder
struct HostCsrGrid {
    double L = 10.0;
    double half_L = 5.0;
    double inv_cell = 1.0;
    int32_t nc = 1;
    int32_t periodic_lim = 1;
    int32_t use_grid = 0;
    std::vector<int32_t> cell_offsets;
    std::vector<int32_t> cell_pids;
    std::vector<int32_t> cur_scratch;

    void init(double box_L, double r_max) {
        L = box_L;
        half_L = 0.5 * L;
        const double min_cell = 2.0 * r_max + 1e-6;
        if (L > 3.5 * min_cell) {
            use_grid = 1;
            nc = static_cast<int32_t>(std::clamp(std::floor(L / min_cell), 3.0, 512.0));
            inv_cell = static_cast<double>(nc) / L;
            periodic_lim = 1;
        } else {
            use_grid = 0;
            nc = 1;
            inv_cell = 1.0 / L;
            const double images = std::ceil((2.0 * r_max + 0.5) / L);
            if (!(images <= INT8_MAX)) throw std::runtime_error("periodic image index exceeds certificate range");
            periodic_lim = std::max<int32_t>(1, static_cast<int32_t>(images));
        }
        cell_offsets.assign(static_cast<size_t>(nc * nc + 1), 0);
        cell_pids.clear();
    }

    void rebuild(const std::vector<DevicePose>& placed) {
        const size_t n = placed.size();
        const size_t ncells = static_cast<size_t>(nc * nc);
        cell_offsets.assign(ncells + 1, 0);
        cell_pids.resize(n);
        if (!use_grid) {
            for (size_t i = 0; i < n; ++i) cell_pids[i] = static_cast<int32_t>(i);
            cell_offsets[1] = static_cast<int32_t>(n);
            return;
        }
        auto cid = [&](double x, double y) noexcept -> int32_t {
            int32_t ix = static_cast<int32_t>(x * inv_cell);
            int32_t iy = static_cast<int32_t>(y * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
            if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
            return iy * nc + ix;
        };
        for (size_t i = 0; i < n; ++i) {
            cell_offsets[static_cast<size_t>(cid(placed[i].x, placed[i].y)) + 1] += 1;
        }
        for (size_t c = 0; c < ncells; ++c) {
            cell_offsets[c + 1] += cell_offsets[c];
        }
        cur_scratch = cell_offsets;
        for (size_t i = 0; i < n; ++i) {
            const int32_t c = cid(placed[i].x, placed[i].y);
            cell_pids[static_cast<size_t>(cur_scratch[static_cast<size_t>(c)]++)] = static_cast<int32_t>(i);
        }
    }

    CsrGridView view(const std::vector<DevicePose>& placed) const noexcept {
        return CsrGridView{
            L, half_L, inv_cell, nc, periodic_lim, use_grid,
            static_cast<int32_t>(placed.size()),
            cell_offsets.data(), cell_pids.data(), placed.data()
        };
    }
};

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
