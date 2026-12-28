#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>

namespace planar_rsa::detail {

// Rebuild from the final poses independently of the sampler's insertion grid.
// Each caller keeps its own minimum-image calculation and contact predicate.
// Use only in the single-image regime. A nonpositive or nonfinite squared
// cutoff requests the full scan (e.g. Atlas with extreme scale ratios).
template<class Particles, class Visit>
void periodic_candidates(const Particles& poses, double side, double cutoff2, Visit visit) {
    const int n = static_cast<int>(poses.size());
    auto full_scan = [&] {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                visit(poses[i], poses[j]);
    };
    if (n < 64 || !std::isnormal(side) || side <= 0 ||
        !std::isnormal(cutoff2) || cutoff2 <= 0)
        return full_scan();

    // Cap the number of cells at n, including sparse, unfinished runs.
    // Make each cell strictly wider than the cutoff, leaving generous slack
    // for rounding at a bin edge. For >= 3 bins the wrapped neighbors differ.
    const int k = static_cast<int>(std::min(std::sqrt(double(n)),
                                           side / (1.01 * std::sqrt(cutoff2))));
    if (k < 3) return full_scan();
    for (const auto& p : poses)
        if (!(p.x >= 0 && p.x <= side && p.y >= 0 && p.y <= side))
            return full_scan();

    std::vector<int> head(k * k, -1), next(n);
    const auto bin = [k, side](double x) {
        return std::min(k - 1, static_cast<int>((x / side) * k));
    };
    for (int j = 0; j < n; ++j) {
        const auto& p = poses[j];
        const int x = bin(p.x), y = bin(p.y);
        // Only earlier poses are in the index. Each unordered pair appears
        // at most once, in the same argument order as the original audit.
        for (int v : {y ? y - 1 : k - 1, y, y + 1 < k ? y + 1 : 0})
            for (int u : {x ? x - 1 : k - 1, x, x + 1 < k ? x + 1 : 0})
                for (int i = head[v * k + u]; i != -1; i = next[i])
                    visit(poses[i], p);
        next[j] = head[y * k + x];
        head[y * k + x] = j;
    }
}
} // namespace planar_rsa::detail
