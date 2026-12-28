#pragma once

// Particle geometry, approximation reports and solver capacity checks.

#include <iomanip>
#include <ios>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rsa_input {

inline constexpr double kPi = std::numbers::pi_v<double>;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kHalfPi = 0.5 * kPi;
inline constexpr double kMaxArcSpan = kHalfPi - 1e-4;

// Compile-time capacities of existing solver cores (do not silently truncate).
inline constexpr int kParticlesMaxCompiledArcs = 128;
inline constexpr int kAtlasMaxSinglePolyVerts = 64;
inline constexpr int kVoxelMaxCompiledArcs = 64;
inline constexpr int kVoxelMaxSinglePolyVerts = 64;
inline constexpr int kVoxelMaxPrims = 160;
inline constexpr int kVoxelMaxPolyVertsTotal = 256;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Arc {
    double cx = 0.0;
    double cy = 0.0;
    double r = 0.0;
    double a0 = 0.0;
    double a1 = 0.0;
};

struct Disk {
    double x = 0.0;
    double y = 0.0;
    double r = 0.0;
};

struct Capsule {
    Vec2 p0{};
    Vec2 p1{};
    double r = 0.0;
};

enum class PrimKind {
    Disk,
    Capsule,
    Poly,
};

struct Primitive {
    PrimKind kind = PrimKind::Disk;
    double x0 = 0.0;
    double y0 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;
    double r = 0.0;
    std::vector<Vec2> vertices;

    static Primitive disk(double x, double y, double r) {
        Primitive p;
        p.kind = PrimKind::Disk;
        p.x0 = x;
        p.y0 = y;
        p.r = r;
        return p;
    }

    static Primitive capsule(Vec2 a, Vec2 b, double r) {
        Primitive p;
        p.kind = PrimKind::Capsule;
        p.x0 = a.x;
        p.y0 = a.y;
        p.x1 = b.x;
        p.y1 = b.y;
        p.r = r;
        return p;
    }

    static Primitive poly(std::vector<Vec2> verts, double r = 0.0) {
        Primitive p;
        p.kind = PrimKind::Poly;
        p.vertices = std::move(verts);
        p.r = r;
        return p;
    }
};

struct FourierMode {
    int k = 2;
    double cos_coeff = 0.0;
    double sin_coeff = 0.0;
};

struct VarCurvTriangleParams {
    double psi_side = 0.271;
    double r_base = 0.50;
    double r_tip = 0.58;
    double L_side = 1.87;
    double delta_side = 0.04;
    double delta_base_mid = 0.22;
    double d_tip0 = 0.45;
    double r_tip_cap = 0.28;
};

inline VarCurvTriangleParams vc8_params() noexcept {
    return VarCurvTriangleParams{};
}

inline VarCurvTriangleParams w2a_params() noexcept {
    return VarCurvTriangleParams{0.271, 0.50, 0.44, 1.87, 0.04, 0.22, 0.0, -1.0};
}

enum class GeometryKind {
    Disk,
    Ellipse,
    Polygon,
    Spheropolygon,
    DiskHull,
    ArcSpline,
    PrimitiveUnion,
    PolarFourier,
};

enum class CurveTarget {
    Polygon,
    ArcSpline,
};

enum class JsonTarget {
    Particles,
    Atlas,
    VoxelStrict,
};

struct ApproxReport {
    bool exact_input = true;
    bool has_certified_bound = false;
    std::string method = "exact_native";
    int n_samples = 0;
    int n_pieces = 0;
    int n_raw_arcs = 0;
    int n_compiled_arcs = 0;
    int total_poly_verts = 0;
    double ref_area = std::numeric_limits<double>::quiet_NaN();
    double raw_area = std::numeric_limits<double>::quiet_NaN();
    double area_rel_diff = 0.0;
    double perimeter_rel_diff = 0.0;
    double hausdorff_raw = 0.0;
    double hausdorff_norm = 0.0;
    double hausdorff_raw_bound = std::numeric_limits<double>::quiet_NaN();
    double hausdorff_norm_bound = std::numeric_limits<double>::quiet_NaN();
    std::string note;

    std::string summary() const {
        std::ostringstream os;
        os << method;
        if (exact_input) {
            os << " (exact input, zero curve discretization";
            if (n_raw_arcs > 0) os << ", raw_arcs=" << n_raw_arcs << ", compiled_arcs=" << n_compiled_arcs;
            if (n_pieces > 0) os << ", pieces=" << n_pieces << ", total_verts=" << total_poly_verts;
            os << ")";
            return os.str();
        }
        os << std::scientific << std::setprecision(3)
           << " (n=" << n_samples
           << ", area_rel_diff=" << area_rel_diff
           << ", dH_norm=" << hausdorff_norm;
        if (has_certified_bound) {
            os << " <= certified_bound=" << hausdorff_norm_bound;
        } else {
            os << " [empirical finer-grid check only; NO formal bound for arbitrary callable]";
        }
        if (n_pieces > 1) os << ", pieces=" << n_pieces << ", total_verts=" << total_poly_verts;
        if (n_compiled_arcs > 0) os << ", compiled_arcs=" << n_compiled_arcs;
        os << ")";
        return os.str();
    }
};

struct ParticleGeometry {
    std::string id;
    GeometryKind kind = GeometryKind::Disk;
    double ellipse_ar = 1.0;
    std::vector<Vec2> vertices;
    double rounding_r = 0.0;
    std::vector<Disk> disks;
    std::vector<Arc> arcs;
    std::vector<Primitive> primitives;
    double fourier_a0 = 1.0;
    std::vector<FourierMode> fourier_modes;
    bool fourier_normalize_area = true;
    bool is_convex = true;
    int verified_dyadic_symmetry = 1;     // 0=disk, 4=bit-exact C4, 2=bit-exact C2, 1=none verified
    int verified_continuous_symmetry = 1; // 0=disk, algebraic GCD of Fourier modes, or 1 if unknown
    double raw_area = 0.0;
    Vec2 raw_centroid{};
    double norm_perimeter = 0.0;
    double norm_r_max = 0.0;
    ApproxReport report;

    double verified_atlas_theta_period() const noexcept {
        if (verified_dyadic_symmetry == 4) return kHalfPi;
        if (verified_dyadic_symmetry == 2) return kPi;
        return kTwoPi;
    }

    int split_polygon_pieces(int max_piece_verts = kAtlasMaxSinglePolyVerts) const noexcept {
        if (kind != GeometryKind::Polygon) return 0;
        const int n = static_cast<int>(vertices.size());
        if (n <= max_piece_verts) return 1;
        const int step = max_piece_verts - 2;
        return (n - 2 + step - 1) / step;
    }

    int split_polygon_total_verts(int max_piece_verts = kAtlasMaxSinglePolyVerts) const noexcept {
        if (kind != GeometryKind::Polygon) return 0;
        const int n = static_cast<int>(vertices.size());
        const int p = split_polygon_pieces(max_piece_verts);
        return n + 2 * (p - 1);
    }

    bool fits_particles_cpu() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
            case GeometryKind::Ellipse:
            case GeometryKind::PolarFourier:
                return true;
            case GeometryKind::Polygon:
            case GeometryKind::Spheropolygon:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
                return report.n_compiled_arcs > 0 && report.n_compiled_arcs <= kParticlesMaxCompiledArcs;
            case GeometryKind::PrimitiveUnion:
                return false;
        }
        return false;
    }

    bool fits_atlas_cpu() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
            case GeometryKind::Polygon:
                return true;
            case GeometryKind::Spheropolygon:
                return static_cast<int>(vertices.size()) <= kAtlasMaxSinglePolyVerts;
            case GeometryKind::PrimitiveUnion: {
                for (const auto& p : primitives) {
                    if (p.kind == PrimKind::Poly &&
                        static_cast<int>(p.vertices.size()) > kAtlasMaxSinglePolyVerts) {
                        return false;
                    }
                }
                return !primitives.empty();
            }
            case GeometryKind::Ellipse:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
            case GeometryKind::PolarFourier:
                return false;
        }
        return false;
    }

    bool fits_voxel_cuda() const noexcept {
        switch (kind) {
            case GeometryKind::Disk:
                return true;
            case GeometryKind::Ellipse:
            case GeometryKind::PolarFourier:
                return false;
            case GeometryKind::Polygon:
                return split_polygon_pieces(kVoxelMaxSinglePolyVerts) <= kVoxelMaxPrims &&
                       split_polygon_total_verts(kVoxelMaxSinglePolyVerts) <= kVoxelMaxPolyVertsTotal;
            case GeometryKind::Spheropolygon:
            case GeometryKind::DiskHull:
            case GeometryKind::ArcSpline:
                return report.n_compiled_arcs > 0 && report.n_compiled_arcs <= kVoxelMaxCompiledArcs;
            case GeometryKind::PrimitiveUnion: {
                if (primitives.empty() || static_cast<int>(primitives.size()) > kVoxelMaxPrims) return false;
                int tot_v = 0;
                for (const auto& p : primitives) {
                    if (p.kind == PrimKind::Poly) {
                        const int nv = static_cast<int>(p.vertices.size());
                        if (nv < 3 || nv > kVoxelMaxSinglePolyVerts) return false;
                        tot_v += nv;
                    }
                }
                return tot_v <= kVoxelMaxPolyVertsTotal;
            }
        }
        return false;
    }
};

} // namespace rsa_input
