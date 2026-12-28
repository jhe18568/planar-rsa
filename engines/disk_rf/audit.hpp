#pragma once

#include "arc_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace disk_rf {

struct DiskPose {
    double x = 0.0;
    double y = 0.0;
};

struct OverlapAudit {
    int overlap_pairs = 0;
    int undecided_pairs = 0;
    double max_pair_pd = 0.0;
    double min_pair_clearance = 0.0;
};

struct OverlapAuditScratch {
    std::vector<int> count;
    std::vector<int> offset;
    std::vector<int> cell_of;
    std::vector<DiskPose> sorted;
};

// ============================================================================
// Independent Periodic Overlap Audit
// ============================================================================
// Rebuilds a fresh spatial grid completely independently from the final poses,
// checks every unordered close periodic pair (including self-image overlap for
// small L <= D), and computes overlap_pairs, max_pair_pd, and min_pair_clearance.
// Interior cells use branchless direct subtraction without wrap.
inline OverlapAudit audit_overlaps_independent(
    const std::vector<DiskPose>& poses,
    double L,
    double D,
    double D2,
    OverlapAuditScratch* scratch = nullptr
) {
    OverlapAudit res;
    const int n = static_cast<int>(poses.size());
    if (n == 0) {
        res.min_pair_clearance = std::numeric_limits<double>::infinity();
        return res;
    }

    const double half_L = 0.5 * L;
    const double cutoff = 1.01 * D;
    const int k = (L > 3.5 * cutoff && n >= 64)
        ? static_cast<int>(std::min(static_cast<double>(std::max(64, n)), L / cutoff))
        : 0;

    bool coords_valid = true;
    for (const auto& p : poses) {
        if (!(p.x >= 0.0 && p.x <= L && p.y >= 0.0 && p.y <= L)) {
            coords_valid = false;
            break;
        }
    }

    double min_d2 = std::numeric_limits<double>::infinity();
    double max_pd = -1e9;
    int ov = 0;
    int und = 0;

    if (k >= 4 && coords_valid) {
        OverlapAuditScratch local_scratch;
        OverlapAuditScratch& sc = scratch ? *scratch : local_scratch;
        const int ncells = k * k;
        sc.count.assign(static_cast<size_t>(ncells) + 1, 0);
        sc.cell_of.resize(static_cast<size_t>(n));
        sc.sorted.resize(static_cast<size_t>(n));

        const double scale = static_cast<double>(k) / L;
        int* __restrict cnt = sc.count.data();
        int* __restrict cof = sc.cell_of.data();
        const DiskPose* __restrict src = poses.data();

        for (int i = 0; i < n; ++i) {
            int ix = static_cast<int>(src[i].x * scale);
            int iy = static_cast<int>(src[i].y * scale);
            if (ix >= k) ix = k - 1;
            if (iy >= k) iy = k - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            const int c = iy * k + ix;
            cof[i] = c;
            ++cnt[c + 1];
        }
        for (int c = 0; c < ncells; ++c) {
            cnt[c + 1] += cnt[c];
        }
        sc.offset.assign(sc.count.begin(), sc.count.end());
        int* __restrict off = sc.offset.data();
        DiskPose* __restrict dst = sc.sorted.data();
        for (int i = 0; i < n; ++i) {
            dst[off[cof[i]]++] = src[i];
        }

        auto check_direct = [&](const DiskPose& a, const DiskPose& b) noexcept {
            const double dx = b.x - a.x;
            const double dy = b.y - a.y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < D2) {
                const double pd = D - std::sqrt(d2);
                if (pd > 1e-11) ++ov;
                else ++und;
                if (pd > max_pd) max_pd = pd;
            }
        };

        auto check_periodic = [&](const DiskPose& a, const DiskPose& b) noexcept {
            double dx = b.x - a.x;
            if (dx > half_L) dx -= L;
            else if (dx < -half_L) dx += L;
            double dy = b.y - a.y;
            if (dy > half_L) dy -= L;
            else if (dy < -half_L) dy += L;
            const double d2 = dx * dx + dy * dy;
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < D2) {
                const double pd = D - std::sqrt(d2);
                if (pd > 1e-11) ++ov;
                else ++und;
                if (pd > max_pd) max_pd = pd;
            }
        };

        // Fast interior rows (iy in [0, k-2], ix in [1, k-2]): all 4 forward neighbors
        // (+1,0), (-1,+1), (0,+1), (+1,+1) are strictly interior => zero wraparound.
        for (int iy = 0; iy < k - 1; ++iy) {
            const int row = iy * k;
            const int row_next = (iy + 1) * k;
            for (int ix = 1; ix < k - 1; ++ix) {
                const int c = row + ix;
                const int b0 = cnt[c], e0 = cnt[c + 1];
                if (b0 == e0) continue;
                for (int i = b0; i < e0; ++i) {
                    const DiskPose a = dst[i];
                    for (int j = i + 1; j < e0; ++j) check_direct(a, dst[j]);
                    // Neighbor (+1, 0)
                    for (int j = cnt[c + 1], ej = cnt[c + 2]; j < ej; ++j) check_direct(a, dst[j]);
                    // Contiguous neighbors (-1,+1), (0,+1), (+1,+1) span [cnt[row_next+ix-1], cnt[row_next+ix+2]).
                    for (int j = cnt[row_next + ix - 1], ej = cnt[row_next + ix + 2]; j < ej; ++j) {
                        check_direct(a, dst[j]);
                    }
                }
            }
        }

        // Border cells: ix == 0, ix == k-1, or iy == k-1 (exact periodic wrap)
        const int dx4[4] = {1, -1, 0, 1};
        const int dy4[4] = {0,  1, 1, 1};
        auto visit_border = [&](int ix, int iy) {
            const int c = iy * k + ix;
            const int b0 = cnt[c], e0 = cnt[c + 1];
            if (b0 == e0) return;
            for (int i = b0; i < e0; ++i) {
                const DiskPose a = dst[i];
                for (int j = i + 1; j < e0; ++j) check_periodic(a, dst[j]);
            }
            for (int dir = 0; dir < 4; ++dir) {
                int nx = ix + dx4[dir];
                if (nx < 0) nx += k;
                else if (nx >= k) nx -= k;
                int ny = iy + dy4[dir];
                if (ny >= k) ny -= k;
                const int nc = ny * k + nx;
                for (int i = b0; i < e0; ++i) {
                    const DiskPose a = dst[i];
                    for (int j = cnt[nc], ej = cnt[nc + 1]; j < ej; ++j) {
                        check_periodic(a, dst[j]);
                    }
                }
            }
        };
        for (int iy = 0; iy < k - 1; ++iy) {
            visit_border(0, iy);
            visit_border(k - 1, iy);
        }
        for (int ix = 0; ix < k; ++ix) {
            visit_border(ix, k - 1);
        }
    } else {
        // Small-box exact multi-image scan (including self-image overlap!)
        const int plim = std::max(1, static_cast<int>(std::ceil((D + 0.5) / L)) + 1);
        for (int i = 0; i < n; ++i) {
            const auto& a = poses[static_cast<size_t>(i)];
            for (int j = i; j < n; ++j) {
                const auto& b = poses[static_cast<size_t>(j)];
                for (int sx = -plim; sx <= plim; ++sx) {
                    for (int sy = -plim; sy <= plim; ++sy) {
                        if (i == j && sx == 0 && sy == 0) continue;
                        const double dx = (b.x - a.x) + sx * L;
                        const double dy = (b.y - a.y) + sy * L;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < min_d2) min_d2 = d2;
                        if (d2 < D2) {
                            const double pd = D - std::sqrt(d2);
                            if (pd > 1e-11) ++ov;
                            else ++und;
                            if (pd > max_pd) max_pd = pd;
                        }
                    }
                }
            }
        }
    }

    res.overlap_pairs = ov;
    res.undecided_pairs = und;
    res.max_pair_pd = (max_pd < -1e8) ? 0.0 : max_pd;
    res.min_pair_clearance = std::isfinite(min_d2) ? (std::sqrt(min_d2) - D) : std::numeric_limits<double>::infinity();
    return res;
}

// ============================================================================
// Independent Exact Saturation Auditor in long double
// ============================================================================
struct SaturationAudit {
    bool saturated = false;
    int uncovered_vertices = 0;
    int isolated_disks = 0;
    double min_hole_clearance = 0.0;
};

inline SaturationAudit audit_saturation_independent_ld(
    const std::vector<DiskPose>& poses,
    double L_d,
    double D_d
) {
    using ld = long double;
    SaturationAudit out;
    const int n = static_cast<int>(poses.size());
    const ld L = static_cast<ld>(L_d);
    const ld half_L = 0.5L * L;
    const ld D = static_cast<ld>(D_d);
    const ld D2 = D * D;
    const ld twoD = 2.0L * D;
    const ld fourD2 = 4.0L * D2;

    if (L <= D) {
        out.saturated = (n == 0);
        out.min_hole_clearance = static_cast<double>(D - L);
        return out;
    }
    if (n == 0) {
        out.saturated = false;
        out.min_hole_clearance = -L_d;
        return out;
    }

    const bool use_grid = (L > 6.5L * D && n >= 32);
    const int G = use_grid ? std::max(3, static_cast<int>(std::floor(L / (2.02L * D)))) : 1;

    // Independent CSR spatial grid rebuilt from `poses` (eliminates pointer-chasing)
    std::vector<int> count, offset;
    std::vector<std::pair<ld, ld>> sorted_xy;
    std::vector<int> sorted_cell;
    if (use_grid) {
        const int ncells = G * G;
        count.assign(static_cast<size_t>(ncells) + 1, 0);
        sorted_cell.resize(static_cast<size_t>(n));
        sorted_xy.resize(static_cast<size_t>(n));
        const double scale = static_cast<double>(G) / L_d;
        for (int i = 0; i < n; ++i) {
            int ix = std::min(G - 1, std::max(0, static_cast<int>(poses[i].x * scale)));
            int iy = std::min(G - 1, std::max(0, static_cast<int>(poses[i].y * scale)));
            int c = iy * G + ix;
            sorted_cell[static_cast<size_t>(i)] = c;
            ++count[static_cast<size_t>(c) + 1];
        }
        for (int c = 0; c < ncells; ++c) count[static_cast<size_t>(c) + 1] += count[static_cast<size_t>(c)];
        offset = count;
        for (int i = 0; i < n; ++i) {
            int dst = offset[static_cast<size_t>(sorted_cell[static_cast<size_t>(i)])]++;
            sorted_xy[static_cast<size_t>(dst)] = {static_cast<ld>(poses[i].x), static_cast<ld>(poses[i].y)};
        }
    }

    const int plim = use_grid ? 0 : (static_cast<int>(std::ceil((2.0L * D + 0.5L) / L)) + 1);
    ld worst_burial = std::numeric_limits<ld>::infinity();
    int uncov = 0;
    int isol = 0;

    struct NbInfo {
        ld dx, dy;
        int id; // sorted index (used to deduplicate unordered pairs via id > i in grid mode)
    };
    std::vector<NbInfo> nbs;
    nbs.reserve(64);

    for (int i = 0; i < n; ++i) {
        const ld xi = use_grid ? sorted_xy[static_cast<size_t>(i)].first : static_cast<ld>(poses[i].x);
        const ld yi = use_grid ? sorted_xy[static_cast<size_t>(i)].second : static_cast<ld>(poses[i].y);
        nbs.clear();

        if (use_grid) {
            int ix0 = std::min(G - 1, std::max(0, static_cast<int>(static_cast<double>(xi) / L_d * G)));
            int iy0 = std::min(G - 1, std::max(0, static_cast<int>(static_cast<double>(yi) / L_d * G)));
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = iy0 + dy;
                if (ny < 0) ny += G; else if (ny >= G) ny -= G;
                const int row = ny * G;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = ix0 + dx;
                    if (nx < 0) nx += G; else if (nx >= G) nx -= G;
                    const int c = row + nx;
                    for (int j = count[static_cast<size_t>(c)], ej = count[static_cast<size_t>(c) + 1]; j < ej; ++j) {
                        if (j == i) continue;
                        ld ddx = sorted_xy[static_cast<size_t>(j)].first - xi;
                        if (ddx > half_L) ddx -= L; else if (ddx < -half_L) ddx += L;
                        ld ddy = sorted_xy[static_cast<size_t>(j)].second - yi;
                        if (ddy > half_L) ddy -= L; else if (ddy < -half_L) ddy += L;
                        if (ddx * ddx + ddy * ddy < fourD2) {
                            nbs.push_back(NbInfo{ddx, ddy, j});
                        }
                    }
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                for (int sx = -plim; sx <= plim; ++sx) {
                    for (int sy = -plim; sy <= plim; ++sy) {
                        if (j == i && sx == 0 && sy == 0) continue;
                        ld ddx = static_cast<ld>(poses[j].x) - xi + sx * L;
                        ld ddy = static_cast<ld>(poses[j].y) - yi + sy * L;
                        if (ddx * ddx + ddy * ddy < fourD2) {
                            nbs.push_back(NbInfo{ddx, ddy, j});
                        }
                    }
                }
            }
        }

        if (nbs.empty()) {
            ++isol;
            worst_burial = std::min(worst_burial, -D);
            continue;
        }

        const size_t m = nbs.size();
        for (size_t a = 0; a < m; ++a) {
            // In single-image grid mode, check each unordered intersecting pair (i, j) ONCE (j > i).
            // Notice ALL neighbors within 2*D of i (including both j < i and j > i) are still in `nbs`
            // for testing coverage of the intersection vertices, because any disk covering a vertex
            // on circle i has distance < D from the vertex => distance < 2*D from disk i.
            if (use_grid && nbs[a].id < i) continue;
            const ld dx = nbs[a].dx, dy = nbs[a].dy;
            const ld r2 = dx * dx + dy * dy;
            if (r2 <= 0.0L || r2 >= fourD2) continue;
            const ld rem = fourD2 - r2;
            if (rem <= 0.0L) continue;
            const ld hp = 0.5L * std::sqrt(rem / r2);
            const ld mx = 0.5L * dx, my = 0.5L * dy;
            const ld px[2] = {mx - hp * dy, mx + hp * dy};
            const ld py[2] = {my + hp * dx, my - hp * dx};

            for (int s = 0; s < 2; ++s) {
                // Find the closest covering neighbor using long double
                ld min_d2 = std::numeric_limits<ld>::infinity();
                const ld vx = px[s], vy = py[s];
                for (size_t b = 0; b < m; ++b) {
                    if (b == a) continue;
                    const ld ex = vx - nbs[b].dx;
                    const ld ey = vy - nbs[b].dy;
                    const ld d2 = ex * ex + ey * ey;
                    if (d2 < min_d2) min_d2 = d2;
                }
                const ld best_burial = std::isfinite(static_cast<double>(min_d2))
                    ? (D - std::sqrt(min_d2))
                    : -std::numeric_limits<ld>::infinity();
                if (best_burial < worst_burial) worst_burial = best_burial;
                if (best_burial <= 0.0L) ++uncov;
            }
        }
    }

    out.isolated_disks = isol;
    out.uncovered_vertices = uncov;
    out.min_hole_clearance = std::isfinite(static_cast<double>(worst_burial))
        ? static_cast<double>(worst_burial)
        : -static_cast<double>(twoD);
    out.saturated = (isol == 0 && uncov == 0 && worst_burial > 0.0L);
    return out;
}

} // namespace disk_rf
