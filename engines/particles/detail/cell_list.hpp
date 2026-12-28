#pragma once

#include "predicates.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace sphero_rsa {

// ============================================================================
// Periodic Torus Spatial Cell List
// ============================================================================

struct TorusCellList {
    double L = 10.0;
    double half_L = 5.0;
    double inv_cell = 1.0;
    int nc = 1;
    bool use_grid = false;
    int periodic_lim = 1;
    std::vector<int> head;
    std::vector<int> next;

    void init(double box_L, double r_max, size_t reserve_n) {
        L = box_L;
        half_L = 0.5 * L;
        double min_cell = 2.0 * r_max + 1e-6;
        if (L > 3.5 * min_cell) {
            use_grid = true;
            nc = std::max(3, static_cast<int>(std::floor(L / min_cell)));
            if (nc > 512) nc = 512;
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc * nc), -1);
            periodic_lim = 1;
        } else {
            use_grid = false;
            nc = 1;
            head.clear();
            periodic_lim = static_cast<int>(std::ceil((2.0 * r_max + 0.5) / L));
        }
        next.clear();
        next.reserve(reserve_n);
    }

    inline int cell_idx(double x, double y) const noexcept {
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix >= nc) ix = nc - 1;
        if (iy >= nc) iy = nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        return iy * nc + ix;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        int c = cell_idx(x, y);
        if (static_cast<int>(next.size()) <= pid) next.resize(pid + 1, -1);
        next[pid] = head[c];
        head[c] = pid;
    }

    inline double min_img(double d) const noexcept {
        if (d > half_L) d -= L;
        else if (d < -half_L) d += L;
        return d;
    }

    // Generic 3-valued overlap check of candidate (x, y, t, ct, st) against all placed particles.
    // Certified Overlap with ANY neighbor immediately returns {Overlap, pid}.
    // If no neighbor certifies Overlap but at least one returns Undecided, returns {Undecided, -1}
    // so the RSA engine NEVER silently converts Undecided into accept or reject!
    template <class Geom>
    TrialEval evaluate_trial(
        const Geom& geom,
        const std::vector<PlacedParticle>& placed,
        double x, double y, double t, double ct, double st
    ) const {
        bool saw_undecided = false;
        if (use_grid) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        const auto& p = placed[pid];
                        double dx = min_img(p.x - x);
                        double dy = min_img(p.y - y);
                        const PairVerdict v = geom.collide_pair(dx, dy, t, ct, st, p.theta, p.ct, p.st);
                        if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, pid};
                        if (v == PairVerdict::Undecided) saw_undecided = true;
                    }
                }
            }
            return {saw_undecided ? PairVerdict::Undecided : PairVerdict::Disjoint, -1};
        }
        // Small-box exact multi-image fallback (including self-image overlap!)
        for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
            for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                if (sx != 0 || sy != 0) {
                    const PairVerdict v = geom.collide_pair(sx * L, sy * L, t, ct, st, t, ct, st);
                    if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, -2};
                    if (v == PairVerdict::Undecided) saw_undecided = true;
                }
            }
        }
        const int n = static_cast<int>(placed.size());
        for (int pid = 0; pid < n; ++pid) {
            const auto& p = placed[pid];
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    double dx = (p.x - x) + sx * L;
                    double dy = (p.y - y) + sy * L;
                    const PairVerdict v = geom.collide_pair(dx, dy, t, ct, st, p.theta, p.ct, p.st);
                    if (v == PairVerdict::Overlap) return {PairVerdict::Overlap, pid};
                    if (v == PairVerdict::Undecided) saw_undecided = true;
                }
            }
        }
        return {saw_undecided ? PairVerdict::Undecided : PairVerdict::Disjoint, -1};
    }

    // Convenience wrapper for ShapeDef
    int find_overlap(
        const ShapeDef& sh,
        const std::vector<PlacedParticle>& placed,
        double x, double y, double t, double ct, double st
    ) const noexcept {
        const TrialEval ev = evaluate_trial(ShapeDefGeom{sh}, placed, x, y, t, ct, st);
        return (ev.verdict == PairVerdict::Overlap) ? ev.killer_pid : -1;
    }

    // Gather all neighbor particle indices within radius `search_r` of (x, y)
    void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y,
        double search_r,
        std::vector<int>& out_ids
    ) const {
        out_ids.clear();
        double sr2 = search_r * search_r;
        if (use_grid && search_r < half_L - 1e-6) {
            int rad_cells = std::max(1, static_cast<int>(std::ceil(search_r * inv_cell)));
            if (2 * rad_cells + 1 >= nc) {
                const int n = static_cast<int>(placed.size());
                for (int pid = 0; pid < n; ++pid) {
                    double dx = min_img(placed[pid].x - x);
                    double dy = min_img(placed[pid].y - y);
                    if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                }
                return;
            }
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -rad_cells; dy_c <= rad_cells; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -rad_cells; dx_c <= rad_cells; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        double dx = min_img(placed[pid].x - x);
                        double dy = min_img(placed[pid].y - y);
                        if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                    }
                }
            }
        } else {
            const int n = static_cast<int>(placed.size());
            out_ids.reserve(n);
            for (int pid = 0; pid < n; ++pid) out_ids.push_back(pid);
        }
    }
};

} // namespace sphero_rsa
