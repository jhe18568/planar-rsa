#pragma once

#include "contact.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace keyhole_rsa {

// ============================================================================
// Periodic Torus Spatial Hash Grid
// ============================================================================

struct TorusCellList {
    double L = 1.0;
    double half_L = 0.5;
    int nc = 1;
    double cell_size = 1.0;
    double inv_cell = 1.0;
    bool use_grid = true;
    int periodic_lim = 0;
    std::vector<int> head;
    std::vector<int> next;

    void init(double box_L, double r_max_safe, size_t max_particles) {
        if (!(box_L > 0.0 && std::isfinite(box_L))) throw std::runtime_error("box L must be finite and > 0");
        L = box_L;
        half_L = 0.5 * L;
        double min_cell = 2.0 * r_max_safe + 1e-5;
        nc = static_cast<int>(std::floor(L / min_cell));
        if (nc >= 3) {
            use_grid = true;
            periodic_lim = 0;
            cell_size = L / static_cast<double>(nc);
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc) * nc, -1);
            next.reserve(max_particles + 128);
            next.clear();
        } else {
            use_grid = false;
            nc = 1;
            cell_size = L;
            inv_cell = 1.0 / L;
            periodic_lim = static_cast<int>(std::ceil((2.0 * r_max_safe) / L)) + 1;
            head.clear();
            next.clear();
        }
    }

    inline double min_img(double b, double a) const noexcept {
        double d = b - a;
        if (d > half_L) d = (b - L) - a;
        else if (d < -half_L) d = b - (a - L);
        return d;
    }

    inline long double min_img_ld(double b, double a) const noexcept {
        const long double b_ld = static_cast<long double>(b);
        const long double a_ld = static_cast<long double>(a);
        const long double L_ld = static_cast<long double>(L);
        const long double half_L_ld = 0.5L * L_ld;
        long double d = b_ld - a_ld;
        if (d > half_L_ld) d = (b_ld - L_ld) - a_ld;
        else if (d < -half_L_ld) d = b_ld - (a_ld - L_ld);
        return d;
    }

    inline double image_delta(double b, double a, int s) const noexcept {
        return (b + static_cast<double>(s) * L) - a;
    }

    inline long double image_delta_ld(double b, double a, int s) const noexcept {
        return (static_cast<long double>(b) + static_cast<long double>(s) * static_cast<long double>(L))
               - static_cast<long double>(a);
    }

    inline int cell_index(double x, double y) const noexcept {
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
        if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
        return iy * nc + ix;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        if (static_cast<int>(next.size()) <= pid) next.resize(static_cast<size_t>(pid) + 1, -1);
        int c = cell_index(x, y);
        next[pid] = head[c];
        head[c] = pid;
    }

    void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y, double search_r,
        std::vector<int>& out
    ) const {
        out.clear();
        if (!use_grid) {
            out.resize(placed.size());
            std::iota(out.begin(), out.end(), 0);
            return;
        }
        const double r2 = search_r * search_r;
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
        if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
        const int span = std::min(nc / 2, static_cast<int>(std::ceil(search_r * inv_cell)));
        for (int dy_c = -span; dy_c <= span; ++dy_c) {
            int ny = iy + dy_c;
            if (ny < 0) ny += nc; else if (ny >= nc) ny -= nc;
            const int row = ny * nc;
            for (int dx_c = -span; dx_c <= span; ++dx_c) {
                int nx = ix + dx_c;
                if (nx < 0) nx += nc; else if (nx >= nc) nx -= nc;
                for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                    const auto& p = placed[pid];
                    const double dx = min_img(p.x, x);
                    const double dy = min_img(p.y, y);
                    if (dx * dx + dy * dy <= r2) {
                        out.push_back(pid);
                    }
                }
            }
        }
    }

    // Returns: -1 if valid, -2 if candidate overlaps its own periodic image, or pid >= 0 if overlapping placed[pid].
    int find_overlap(
        const KeyholeShape& sh,
        const std::vector<PlacedParticle>& placed,
        const RotatedPose& probe,
        double x, double y
    ) const noexcept {
        const double r2 = sh.r_pair_safe2;
        if (use_grid) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= nc) ix = nc - 1;
            if (iy < 0) iy = 0; else if (iy >= nc) iy = nc - 1;
            for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc; else if (ny >= nc) ny -= nc;
                const int row = ny * nc;
                for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc; else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        const auto& p = placed[pid];
                        const Vec2 shift{min_img(p.x, x), min_img(p.y, y)};
                        if (norm2(shift) > r2) continue;
                        const Vec2L shift_ld{min_img_ld(p.x, x), min_img_ld(p.y, y)};
                        if (shapes_strictly_overlap(sh, probe, p.pose, shift, &shift_ld)) return pid;
                    }
                }
            }
            return -1;
        } else {
            // Check candidate periodic self-images first!
            const long double L_ld = static_cast<long double>(L);
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    const Vec2 shift{static_cast<double>(sx) * L, static_cast<double>(sy) * L};
                    if (norm2(shift) > r2) continue;
                    const Vec2L shift_ld{static_cast<long double>(sx) * L_ld, static_cast<long double>(sy) * L_ld};
                    if (shapes_strictly_overlap(sh, probe, probe, shift, &shift_ld)) return -2;
                }
            }
            const int n = static_cast<int>(placed.size());
            for (int pid = 0; pid < n; ++pid) {
                const auto& p = placed[pid];
                for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                    for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                        const Vec2 shift{image_delta(p.x, x, sx), image_delta(p.y, y, sy)};
                        if (norm2(shift) > r2) continue;
                        const Vec2L shift_ld{image_delta_ld(p.x, x, sx), image_delta_ld(p.y, y, sy)};
                        if (shapes_strictly_overlap(sh, probe, p.pose, shift, &shift_ld)) return pid;
                    }
                }
            }
            return -1;
        }
    }
};

} // namespace keyhole_rsa
