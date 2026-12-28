#pragma once

#include "geometry_math.cuh"

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

namespace rsa_voxel {

// ============================================================================
// Basic 2D Vector & Tri-State Logic Types
// ============================================================================

struct Vec2 {
    double x;
    double y;
};

VX_HD VX_INLINE Vec2 v2_add(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
VX_HD VX_INLINE Vec2 v2_sub(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
VX_HD VX_INLINE Vec2 v2_scale(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
VX_HD VX_INLINE double v2_dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
VX_HD VX_INLINE double v2_cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
VX_HD VX_INLINE double v2_norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
VX_HD VX_INLINE Vec2 v2_rot(Vec2 a, double ct, double st) noexcept {
    return {a.x * ct - a.y * st, a.x * st + a.y * ct};
}

VX_HD VX_INLINE double vx_sqrt(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(x);
#else
    return std::sqrt(x);
#endif
}

VX_HD VX_INLINE double vx_wrap_0_2pi(double a) noexcept {
    const double q = a * (1.0 / VX_TWO_PI);
    const double k = (q >= 0.0) ? static_cast<double>(static_cast<long long>(q))
                                : static_cast<double>(static_cast<long long>(q) - 1LL);
    double r = a - k * VX_TWO_PI;
    if (r < 0.0) r += VX_TWO_PI;
    if (r >= VX_TWO_PI) r -= VX_TWO_PI;
    if (r < 0.0 || r >= VX_TWO_PI) r = 0.0;
    return r;
}

enum class TriBool : int8_t {
    CertainFalse = 0,
    CertainTrue = 1,
    Ambiguous = 2,
};

// ============================================================================
// Unified Compact Shape2D Struct (< 32 KB, Fits in __constant__ Memory!)
// ============================================================================

enum class ShapeMode : uint8_t {
    ArcSpline = 0,
    PrimitiveUnion = 1,
};

enum class PrimKind : uint8_t {
    Disk = 0,
    Capsule = 1,
    Poly = 2,
};

struct Shape2D {
    // Metadata header
    ShapeMode mode;
    uint8_t all_disks;
    uint8_t all_capsules;
    uint8_t is_centered_disk;
    uint8_t use_clusters;
    uint8_t is_disk_hull;
    uint8_t is_c2_symmetric;
    uint8_t is_c4_symmetric;

    int32_t n_arcs;        // Mode A: M <= 64
    int32_t n_prims;       // Mode B: m <= 160
    int32_t n_clusters;    // Mode B: G <= 48
    int32_t n_poly_verts;  // Mode B: <= 256

    double area;
    double perimeter;
    double vex_exact;
    double r_max;
    double r_core_max;
    double r_in;
    double theta_period;
    double geom_guard;
    double squared_guard;
    double arc_junction_eps;

    char name[64];

    // Mode A: Exact Gauss-Map Convex Arc-Spline (M <= 64)
    double arc_cx[MAX_ARCS];
    double arc_cy[MAX_ARCS];
    double arc_rad[MAX_ARCS];
    double arc_ang[MAX_ARCS + 1]; // arc_ang[0]=0, arc_ang[M]=2*pi, span <= pi/2
    double arc_ux[MAX_ARCS + 1];  // cos(arc_ang[i])
    double arc_uy[MAX_ARCS + 1];  // sin(arc_ang[i])

    // Mode B: Primitive Union (stored directly in spatial cluster order!)
    uint8_t prim_kind[MAX_PRIMS];
    uint16_t prim_voff[MAX_PRIMS];
    uint16_t prim_nv[MAX_PRIMS];

    double prim_r[MAX_PRIMS];
    double prim_br[MAX_PRIMS];
    double prim_rin[MAX_PRIMS];
    double prim_rcore[MAX_PRIMS];
    double prim_bcx[MAX_PRIMS];
    double prim_bcy[MAX_PRIMS];

    // Direct endpoints for Disk (x0,y0) and Capsule ((x0,y0)-(x1,y1))
    double prim_x0[MAX_PRIMS];
    double prim_y0[MAX_PRIMS];
    double prim_x1[MAX_PRIMS];
    double prim_y1[MAX_PRIMS];

    // Packed CCW vertices and unit outward edge normals for Poly primitives
    double poly_vx[MAX_POLY_VERTS_TOTAL];
    double poly_vy[MAX_POLY_VERTS_TOTAL];
    double poly_nx[MAX_POLY_VERTS_TOTAL];
    double poly_ny[MAX_POLY_VERTS_TOTAL];

    // 2-level spatial clusters (4-5 primitives/cluster)
    double cl_cx[MAX_CLUSTERS];
    double cl_cy[MAX_CLUSTERS];
    double cl_R[MAX_CLUSTERS];
    uint16_t cl_start[MAX_CLUSTERS];
    uint16_t cl_count[MAX_CLUSTERS];

    VX_HD VX_INLINE int32_t strict_n_charts() const noexcept {
        if (is_centered_disk) return 1;
        return is_c2_symmetric ? 1 : 2;
    }
};

static_assert(sizeof(Shape2D) <= 32768, "Shape2D must fit comfortably inside 32 KB __constant__ memory!");

} // namespace rsa_voxel
