#pragma once

// Each local search visits the central cell and its eight neighbors.
// Relative coordinates on the periodic images avoid recomputing the
// wrapping offset for each query. The greatest insertion index tracks
// changes since the last search. Small boxes need explicit image checks.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rf {

class PeriodicNeighborGrid {
public:
    struct Neighbor {
        double x;    // periodic image x on the query cell's chart
        double y;    // periodic image y on the query cell's chart
        int32_t pid;
        int32_t slot;
    };

    static constexpr int kCellDX[9] = {0, -1, 1, 0, 0, -1, 1, -1, 1};
    static constexpr int kCellDY[9] = {0, 0, 0, -1, 1, -1, -1, 1, 1};

    void init(double L, double search_cutoff, size_t est_particles) {
        L_ = L;
        half_L_ = 0.5 * L;
        cutoff_ = search_cutoff;
        if (L_ >= 4.0 * search_cutoff) {
            single_image_ = true;
            nc_ = std::max(4, std::min(256, static_cast<int>(std::floor(L_ / search_cutoff))));
            inv_cell_ = static_cast<double>(nc_) / L_;
            plim_ = 0;
            const size_t n_cells = static_cast<size_t>(nc_) * static_cast<size_t>(nc_);
            neighborhoods_.assign(n_cells, {});
            cell_max_pid_.assign(n_cells, -1);
            for (auto& v : neighborhoods_) v.reserve(24);
            (void)est_particles;
        } else {
            single_image_ = false;
            nc_ = 1;
            inv_cell_ = 1.0 / L_;
            plim_ = std::max(1, static_cast<int>(std::ceil((search_cutoff + 0.5) / L_)) + 1);
            neighborhoods_.clear();
            cell_max_pid_.assign(1, -1);
        }
    }

    inline bool single_image() const noexcept { return single_image_; }
    inline int nc() const noexcept { return nc_; }
    inline int periodic_lim() const noexcept { return plim_; }
    inline double L() const noexcept { return L_; }
    inline double half_L() const noexcept { return half_L_; }

    inline double min_img(double b, double a) const noexcept {
        const double d = b - a;
        if (d > half_L_) return (b - L_) - a;
        if (d < -half_L_) return b + (L_ - a);
        return d;
    }

    inline double image_delta(double b, double a, int s) const noexcept {
        if (s == -1) return (b - L_) - a;
        if (s == 1) return b + (L_ - a);
        return (b - a) + static_cast<double>(s) * L_;
    }

    inline int cell_index(double x, double y) const noexcept {
        if (!single_image_) return 0;
        int ix = static_cast<int>(x * inv_cell_);
        int iy = static_cast<int>(y * inv_cell_);
        if (ix >= nc_) ix = nc_ - 1; else if (ix < 0) ix = 0;
        if (iy >= nc_) iy = nc_ - 1; else if (iy < 0) iy = 0;
        return iy * nc_ + ix;
    }

    // Map query coordinate onto cell (qx, qy)'s Sterbenz chart:
    // Last cell (nc-1) shifts coords in [L/2, L] by -L so differences across the seam are exact.
    inline double query_coord(double q, int q_bin) const noexcept {
        return (q_bin == nc_ - 1) ? (q - L_) : q;
    }

    inline void query_cell_and_coords(double x, double y, int& out_cell, double& out_qx, double& out_qy) const noexcept {
        int ix = static_cast<int>(x * inv_cell_);
        int iy = static_cast<int>(y * inv_cell_);
        if (ix >= nc_) ix = nc_ - 1; else if (ix < 0) ix = 0;
        if (iy >= nc_) iy = nc_ - 1; else if (iy < 0) iy = 0;
        out_cell = iy * nc_ + ix;
        out_qx = (ix == nc_ - 1) ? (x - L_) : x;
        out_qy = (iy == nc_ - 1) ? (y - L_) : y;
    }

    inline int32_t cell_max_pid(int cell) const noexcept {
        return cell_max_pid_[static_cast<size_t>(cell)];
    }

    inline const std::vector<Neighbor>& cell_neighbors(int cell) const noexcept {
        return neighborhoods_[static_cast<size_t>(cell)];
    }

    inline void insert(int32_t pid, double x, double y) {
        if (!single_image_) {
            cell_max_pid_[0] = pid;
            return;
        }
        int ix = static_cast<int>(x * inv_cell_);
        int iy = static_cast<int>(y * inv_cell_);
        if (ix >= nc_) ix = nc_ - 1; else if (ix < 0) ix = 0;
        if (iy >= nc_) iy = nc_ - 1; else if (iy < 0) iy = 0;

        auto chart_coord = [this](double v, int from, int query) noexcept -> double {
            return ((query == nc_ - 1 && from != 0) || (query == 0 && from == nc_ - 1))
                ? (v - L_) : v;
        };

        for (int slot = 0; slot < 9; ++slot) {
            int qx = ix - kCellDX[slot];
            if (qx < 0) qx += nc_; else if (qx >= nc_) qx -= nc_;
            int qy = iy - kCellDY[slot];
            if (qy < 0) qy += nc_; else if (qy >= nc_) qy -= nc_;
            const size_t qcell = static_cast<size_t>(qy * nc_ + qx);
            cell_max_pid_[qcell] = pid;
            auto& vec = neighborhoods_[qcell];
            // Keep slot groups ordered 0..8, newest pids first inside each slot for fast fresh kills.
            auto pos = std::lower_bound(vec.begin(), vec.end(), slot,
                [](const Neighbor& n, int s) noexcept { return n.slot < s; });
            vec.insert(pos, Neighbor{chart_coord(x, ix, qx), chart_coord(y, iy, qy), pid, slot});
        }
    }

    // Gather all neighbor pids within `search_r` of (xc, yc) into `out` (reusing buffer).
    template <class PlacedPose>
    inline void gather_neighbors(
        const std::vector<PlacedPose>& placed,
        double xc, double yc,
        double search_r,
        std::vector<int>& out
    ) const {
        out.clear();
        if (single_image_) {
            int cell = 0;
            double qx = 0.0, qy = 0.0;
            query_cell_and_coords(xc, yc, cell, qx, qy);
            const double sr2 = search_r * search_r;
            for (const auto& nb : neighborhoods_[static_cast<size_t>(cell)]) {
                const double dx = nb.x - qx;
                const double dy = nb.y - qy;
                if (dx * dx + dy * dy < sr2) out.push_back(nb.pid);
            }
        } else {
            const int n = static_cast<int>(placed.size());
            out.resize(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = i;
        }
    }

private:
    double L_ = 1.0;
    double half_L_ = 0.5;
    double cutoff_ = 1.0;
    double inv_cell_ = 1.0;
    int nc_ = 1;
    int plim_ = 1;
    bool single_image_ = true;

    std::vector<std::vector<Neighbor>> neighborhoods_;
    std::vector<int32_t> cell_max_pid_;
};

} // namespace rf
