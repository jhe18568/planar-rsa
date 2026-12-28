#pragma once

#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

// ============================================================================
// Exact Dyadic Partition Completeness Verifier (3D Binary Trie — Zero Gaps/Overlaps!)
// ============================================================================

struct DyadicBoxKey {
    uint32_t ix, iy, it;
    uint8_t lx, ly, lt;
};

// Verify that `leaves` form a 100% disjoint, complete partition of a single dyadic root
// (root_ix, root_iy, root_lx, root_ly) x chart (chart_idx in {0, 1}, lt = 0)!
// Uses exact rational dyadic volume sum + pairwise spatial-angular non-overlap via sorted intervals!
void verify_dyadic_tile_partition(
    uint32_t root_ix, uint32_t root_iy, uint8_t root_lx, uint8_t root_ly,
    int n_charts,
    const std::vector<DyadicBoxKey>& leaves
) {
    // Check each leaf belongs to root tile & compute exact dyadic volume per chart in fmpq
    std::array<Q, 2> vol{Q(0), Q(0)};
    struct Rect3 {
        uint64_t x0, x1, y0, y1, t0, t1;
    };
    std::array<std::vector<Rect3>, 2> rects;
    uint8_t max_lx = root_lx, max_ly = root_ly, max_lt = 0;

    for (const auto& l : leaves) {
        require(l.lx >= root_lx && l.ly >= root_ly, "leaf coarser than root tile");
        require((l.ix >> (l.lx - root_lx)) == root_ix && (l.iy >> (l.ly - root_ly)) == root_iy,
                "leaf outside root tile");
        const uint32_t cidx = (n_charts == 1) ? 0u : (l.it >> l.lt);
        require(cidx < static_cast<uint32_t>(n_charts), "invalid chart index in leaf");
        if (l.lx > max_lx) max_lx = l.lx;
        if (l.ly > max_ly) max_ly = l.ly;
        if (l.lt > max_lt) max_lt = l.lt;

        // Exact dyadic weight = 2^{-((lx-root_lx) + (ly-root_ly) + lt)}
        const uint32_t exp = uint32_t(l.lx - root_lx) + uint32_t(l.ly - root_ly) + uint32_t(l.lt);
        fmpq_t w; fmpq_init(w);
        fmpz_one(fmpq_numref(w));
        fmpz_one(fmpq_denref(w));
        fmpz_mul_2exp(fmpq_denref(w), fmpq_denref(w), exp);
        fmpq_add(vol[cidx].v, vol[cidx].v, w);
        fmpq_clear(w);
    }

    for (int c = 0; c < n_charts; ++c) {
        require(vol[c] == Q(1), "dyadic partition volume sum != 1 (gap or overlap!)");
    }

    // Exact non-overlap check: scale local coordinates to integer grid [0, 2^span_x] x [0, 2^span_y] x [0, 2^max_lt]
    // and sweep-line verify ZERO interior overlaps!
    const uint32_t sx_bits = max_lx - root_lx;
    const uint32_t sy_bits = max_ly - root_ly;
    require(sx_bits <= 30 && sy_bits <= 30 && max_lt <= 30, "dyadic leaf span exceeds 30 bits");
    for (const auto& l : leaves) {
        const uint32_t cidx = (n_charts == 1) ? 0u : (l.it >> l.lt);
        const uint32_t lix = l.ix - (root_ix << (l.lx - root_lx));
        const uint32_t liy = l.iy - (root_iy << (l.ly - root_ly));
        const uint32_t lit = (n_charts == 1) ? 0u : (l.it & ((l.lt == 0u) ? 0u : ((1u << l.lt) - 1u)));
        const uint64_t x0 = uint64_t(lix) << (max_lx - l.lx);
        const uint64_t x1 = uint64_t(lix + 1u) << (max_lx - l.lx);
        const uint64_t y0 = uint64_t(liy) << (max_ly - l.ly);
        const uint64_t y1 = uint64_t(liy + 1u) << (max_ly - l.ly);
        const uint64_t t0 = (n_charts == 1) ? 0ULL : (uint64_t(lit) << (max_lt - l.lt));
        const uint64_t t1 = (n_charts == 1) ? 1ULL : (uint64_t(lit + 1u) << (max_lt - l.lt));
        rects[cidx].push_back({x0, x1, y0, y1, t0, t1});
    }

    for (int c = 0; c < n_charts; ++c) {
        auto& rv = rects[c];
        std::sort(rv.begin(), rv.end(), [](const Rect3& a, const Rect3& b) {
            if (a.x0 != b.x0) return a.x0 < b.x0;
            if (a.y0 != b.y0) return a.y0 < b.y0;
            return a.t0 < b.t0;
        });
        for (size_t i = 0; i < rv.size(); ++i) {
            for (size_t j = i + 1; j < rv.size() && rv[j].x0 < rv[i].x1; ++j) {
                if (rv[j].y0 < rv[i].y1 && rv[i].y0 < rv[j].y1 &&
                    rv[j].t0 < rv[i].t1 && rv[i].t0 < rv[j].t1) {
                    throw std::runtime_error("dyadic partition contains overlapping leaves!");
                }
            }
        }
    }
}

} // namespace
