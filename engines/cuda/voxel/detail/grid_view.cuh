#pragma once

#include "geometry_math.cuh"

#include <cstdint>

namespace rsa_voxel {

// ============================================================================
// Device-Friendly Periodic CSR Cell List View & Pose Representation
// ============================================================================

struct DevicePose {
    double x;
    double y;
    double t;           // half-angle t in [-1, 1] (strict mode) OR theta in [0, theta_period) (FP64 mode)
    double ct;          // cos(theta)
    double st;          // sin(theta)
    int32_t chart_sign; // +1 or -1
    int32_t pad;
};

struct CsrGridView {
    double L;
    double half_L;
    double inv_cell;
    int32_t nc;
    int32_t periodic_lim;
    int32_t use_grid;
    int32_t n_placed;
    const int32_t* cell_offsets; // size nc*nc + 1
    const int32_t* cell_pids;    // size n_placed
    const DevicePose* placed;

    VX_HD VX_INLINE int32_t cell_coord(double v) const noexcept {
        int32_t c = static_cast<int32_t>(v * inv_cell);
        if (c < 0) c = 0;
        if (c >= nc) c = nc - 1;
        return c;
    }

    VX_HD VX_INLINE int8_t min_img_shift(double pb, double pa) const noexcept {
        const double d = pb - pa;
        if (d > half_L) return -1;
        if (d < -half_L) return +1;
        return 0;
    }

    VX_HD VX_INLINE double shifted_delta(double pb, double pa, int8_t s) const noexcept {
        if (s == 0) return pb - pa;
        return (pb - pa) + static_cast<double>(s) * L;
    }
};

} // namespace rsa_voxel
