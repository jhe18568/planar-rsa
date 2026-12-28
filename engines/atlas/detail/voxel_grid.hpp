#pragma once

// Build the initial grid and refine coverage proofs for groups of live voxels.

#include "voxel_cover.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace nonconvex_rsa {

struct ProofBox {
    Voxel center;
    std::array<double, 3> half;
};

inline double pose_coordinate(const Voxel& v, int axis) {
    if (axis == 0) return v.xc;
    if (axis == 1) return v.yc;
    return v.tc;
}

inline int longest_axis(const std::array<double,3>& half, double lever) {
    const int spatial = half[0] >= half[1] ? 0 : 1;
    return lever * half[2] > half[spatial] ? 2 : spatial;
}

struct LocalCover {
    const UnionShape& sh;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& placed;
    const double base_guard;
    std::vector<int> neighbors;
    std::vector<double> deltas, cluster_deltas;
    RotatedTemplate probe;
    uint64_t cached_tc_bits = ~0ULL;
    bool has_cached_tc = false;

    LocalCover(const UnionShape& shape, const TorusCellList& cells,
               const std::vector<PlacedParticle>& particles, double guard)
        : sh(shape), grid(cells), placed(particles), base_guard(guard) {}

    bool prove(const ProofBox& box, int& budget, int depth = 0) {
        if (budget <= 0) return false;
        --budget;
        const Voxel& v = box.center;
        const auto [hx, hy, ht] = box.half;
        // Enclose the displacement from rounding each private split center, in
        // addition to the error already carried by the global subdivision.
        const double guard = base_guard + depth * roundoff(grid.L + TWO_PI*sh.r_core_max);
        const double reach = 2*sh.r_max + std::hypot(hx, hy);
        if (!std::isfinite(guard) || !std::isfinite(reach + roundoff(reach))) return false;
        grid.gather_neighbors(placed, v.xc, v.yc, reach + roundoff(reach), neighbors);
        if (!sh.is_centered_disk) {
            if (!cover_rotation_bound(v.tc)) return false;
            std::erase_if(neighbors, [&](int pid) {
                return !cover_rotation_bound(placed[pid].theta, &placed[pid]);
            });
        }
        if (neighbors.empty()) return false;
        const uint64_t tc_bits = std::bit_cast<uint64_t>(v.tc);
        if (!has_cached_tc || tc_bits != cached_tc_bits) {
            build_rotated_template(sh, std::cos(v.tc), std::sin(v.tc), probe);
            cached_tc_bits = tc_bits;
            has_cached_tc = true;
        }
        const double col = fill_delta_safe_array(sh, hx, hy, ht, deltas, cluster_deltas, guard);
        int hint = -1;
        if (check_voxel_killed_by_list(sh, grid, placed, neighbors, probe, v.xc, v.yc,
                deltas.data(), cluster_deltas.data(), col, hint)) return true;
        if (multi_owner_covers_voxel(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (corner_owner_covers(sh, grid, placed, neighbors, probe, v, hx, hy, ht, guard))
            return true;
        if (budget < 2 || depth >= 12) return false;
        const int axis = longest_axis(box.half, sh.r_core_max);
        ProofBox child = box;
        const double step = child.half[axis] *= 0.5;
        const double center = pose_coordinate(v, axis);
        if (!(step > 0 && center-step < center && center+step > center)) return false;
        double& coordinate = axis == 0 ? child.center.xc : axis == 1 ? child.center.yc : child.center.tc;
        coordinate = center - step;
        if (!prove(child, budget, depth+1)) return false;
        coordinate = center + step;
        return prove(child, budget, depth+1);
    }
};

// Neighboring live voxels often trace the same contact surface. Try a proof
// on their enclosing box first. An unresolved group splits by the spread of
// its centers. Only its original full-size voxels can enter the next sampler.
inline void prune_dead_groups(std::vector<Voxel>& active, std::array<double,3> half,
                              LocalCover& prover, SimResult& result) {
    result.cover_checks += active.size();
    // The sorting and marking workspace is bounded even when the caller has
    // millions of equal-volume voxels. Compaction preserves survivor order.
    const size_t tile_size = std::min<size_t>(active.size(), 65536);
    std::vector<size_t> indices(tile_size);
    std::vector<uint8_t> covered(tile_size);
    size_t base = 0;
    auto visit = [&](auto&& self, size_t start, size_t end) -> void {
        std::array<double,3> lo, hi, mid, radius, spread;
        for (int axis=0; axis<3; ++axis) {
            lo[axis] = hi[axis] = pose_coordinate(active[indices[start]], axis);
        }
        for (size_t k=start+1; k<end; ++k) {
            const auto& v = active[indices[k]];
            for (int axis=0; axis<3; ++axis) {
                double x = pose_coordinate(v, axis);
                lo[axis] = std::min(lo[axis], x);
                hi[axis] = std::max(hi[axis], x);
            }
        }
        for (int axis=0; axis<3; ++axis) {
            mid[axis] = std::midpoint(lo[axis], hi[axis]);
            spread[axis] = std::max(mid[axis]-lo[axis], hi[axis]-mid[axis]);
            double w = spread[axis] + half[axis];
            radius[axis] = w + roundoff(w);
        }
        int axis = longest_axis(spread, prover.sh.r_core_max);
        const bool one = end-start == 1;
        if (one || (spread[axis] * (axis==2 ? prover.sh.r_core_max : 1) <= prover.sh.r_max/2)) {
            // The budget limits proof effort only. A failed or unfinished
            // leaf stays in active; no private child is ever sampled.
            int budget = one ? 31 : 1;
            if (prover.prove({{mid[0],mid[1],mid[2]},radius}, budget)) {
                for (size_t k=start; k<end; ++k) covered[indices[k]-base] = 1;
                return;
            }
        }
        if (one) return;
        const size_t pivot = start + (end-start)/2;
        std::nth_element(indices.begin()+start, indices.begin()+pivot, indices.begin()+end,
            [&](size_t a, size_t b) {
                return pose_coordinate(active[a],axis) < pose_coordinate(active[b],axis);
            });
        self(self, start, pivot);
        self(self, pivot, end);
    };
    size_t kept = 0;
    for (; base<active.size(); base+=tile_size) {
        const size_t count = std::min(tile_size, active.size()-base);
        std::iota(indices.begin(), indices.begin()+count, base);
        std::fill_n(covered.begin(), count, uint8_t{0});
        visit(visit, 0, count);
        for (size_t i=0; i<count; ++i) {
            if (!covered[i]) active[kept++] = active[base+i];
        }
    }
    result.covered_voxels += active.size()-kept;
    active.resize(kept);
}

// A voxel certified dead during prefill stays dead after later insertions.
// Reuse the initial finisher grid so its proof serves both the ordinary
// prefill lookup and the first uniform active set. RNG draws are untouched.
struct InitialVoxelGrid {
    int nx, nt;
    double dx, dt, inv_dx, inv_dt;
    std::vector<uint32_t> masks;
    std::vector<RotatedTemplate> templates;

    InitialVoxelGrid(const UnionShape& sh, const SimTask& task)
        : nx(task.voxel_finish ? std::max(4, static_cast<int>(std::ceil(task.L / std::max(.05,task.init_voxel_dx)))) : 1),
          nt(task.voxel_finish && !sh.is_centered_disk
                ? std::max(8, static_cast<int>(std::round(task.init_voxel_nt*(sh.theta_period/TWO_PI)))) : 1),
          dx(task.L/nx), dt(sh.theta_period/nt), inv_dx(nx/task.L), inv_dt(nt/sh.theta_period) {}

    bool can_cache() const { return nt<=32 && nx<=1024; }

    bool excludes(double x, double y, double theta) const {
        if (masks.empty()) return false;
        const int ix = std::min(nx-1, static_cast<int>(x*inv_dx));
        const int iy = std::min(nx-1, static_cast<int>(y*inv_dx));
        const int it = std::min(nt-1, static_cast<int>(theta*inv_dt));
        return (masks[iy*nx+ix] & (uint32_t{1} << it)) != 0;
    }

    void scan(const UnionShape& sh, const TorusCellList& grid, const std::vector<PlacedParticle>& placed,
              double guard, std::vector<Voxel>* live) {
        if (!live) masks.assign(static_cast<size_t>(nx)*nx, 0);
        if (templates.empty()) {
            templates.resize(nt);
            for (int it=0; it<nt; ++it) {
                const double tc = (it+.5)*dt;
                build_rotated_template(sh,std::cos(tc),std::sin(tc),templates[it]);
            }
        }
        const uint32_t all_angles = nt>=32 ? UINT32_MAX : (uint32_t{1}<<nt)-1;
        std::vector<double> deltas, cluster_deltas;
        const double col = fill_delta_safe_array(sh, dx/2, dx/2, dt/2, deltas, cluster_deltas, guard);
        const double min_delta = deltas.empty() ? 0.0 : *std::min_element(deltas.begin(), deltas.end());
        const double col_r = (col > 0.0) ? std::sqrt(col) : 0.0;
        const double reach = sh.extreme_scale
            ? (2*sh.r_max + std::hypot(dx/2,dx/2))
            : std::max(std::max(0.0, 2.0 * sh.r_max - min_delta) + sh.geom_guard, col_r);
        std::vector<int> nbs;
        for (int iy=0; iy<nx; ++iy) for (int ix=0; ix<nx; ++ix) {
            const size_t index = static_cast<size_t>(iy)*nx+ix;
            const uint32_t known = masks.empty() ? 0 : masks[index];
            if (known==all_angles) continue;
            const double xc=(ix+.5)*dx, yc=(iy+.5)*dx;
            grid.gather_neighbors(placed,xc,yc,reach+roundoff(reach),nbs);
            if (grid.use_grid && col>0 && std::any_of(nbs.begin(), nbs.end(), [&](int pid) {
                return norm2({grid.min_img(placed[pid].x,xc),grid.min_img(placed[pid].y,yc)}) < col;
            })) {
                if (!live) masks[index]=all_angles;
                continue;
            }
            int hint=nbs.empty() ? -1 : nbs.front();
            for (int it=0; it<nt; ++it) {
                const uint32_t bit = masks.empty() ? 0 : uint32_t{1}<<it;
                if (known & bit) continue;
                if (check_voxel_killed_by_list(sh,grid,placed,nbs,templates[it],xc,yc,deltas.data(),
                                               cluster_deltas.data(),-1,hint)) {
                    if (!live) masks[index] |= bit;
                } else if (live) {
                    live->push_back({xc,yc,(it+.5)*dt});
                }
            }
        }
    }
};

} // namespace nonconvex_rsa
