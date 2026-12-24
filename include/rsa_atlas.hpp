#pragma once

// Thin adapter from rsa_input::ParticleGeometry -> nonconvex_rsa::UnionShape (CPU Atlas core).
// Include only when compiling against CPU Atlas (-std=c++20 -fopenmp, Boost headers).

#include "rsa_input.hpp"
#include "../engines/atlas/atlas.hpp"

#include <stdexcept>
#include <vector>

namespace rsa_input {

inline nonconvex_rsa::UnionShape to_atlas_shape(
    const ParticleGeometry& g,
    bool normalize_area = true,
    double requested_period = nonconvex_rsa::TWO_PI
) {
    if (!g.fits_atlas_cpu()) {
        if (g.kind == GeometryKind::PolarFourier) {
            throw std::invalid_argument(
                "continuous PolarFourier geometry '" + g.id +
                "' is not supported natively in CPU Atlas (never silently polygonized); "
                "use rsa_particles.hpp run_particles_task() / to_particles_fourier_geom()");
        }
        throw std::invalid_argument(
            "geometry '" + g.id + "' cannot be represented directly in CPU Atlas (use rsa_particles.hpp or rsa_voxel.hpp)");
    }

    auto convert_prim = [](const Primitive& src) -> nonconvex_rsa::Primitive {
        nonconvex_rsa::Primitive dst;
        dst.r = src.r;
        if (src.kind == PrimKind::Disk) {
            dst.kind = nonconvex_rsa::PrimKind::Disk;
            dst.nv = 1;
            dst.v[0] = {src.x0, src.y0};
        } else if (src.kind == PrimKind::Capsule) {
            dst.kind = nonconvex_rsa::PrimKind::Capsule;
            dst.nv = 2;
            dst.v[0] = {src.x0, src.y0};
            dst.v[1] = {src.x1, src.y1};
        } else {
            if (static_cast<int>(src.vertices.size()) > nonconvex_rsa::MAX_POLY_VERTS) {
                throw std::invalid_argument("Atlas poly piece exceeds MAX_POLY_VERTS=64");
            }
            dst.kind = nonconvex_rsa::PrimKind::Poly;
            dst.nv = static_cast<int>(src.vertices.size());
            for (int i = 0; i < dst.nv; ++i) {
                dst.v[static_cast<size_t>(i)] = {src.vertices[static_cast<size_t>(i)].x,
                                                 src.vertices[static_cast<size_t>(i)].y};
            }
        }
        return dst;
    };

    nonconvex_rsa::UnionShape sh;
    sh.id = g.id;
    if (g.kind == GeometryKind::Disk) {
        sh.prims.push_back(convert_prim(Primitive::disk(0.0, 0.0, 1.0 / std::sqrt(kPi))));
    } else if (g.kind == GeometryKind::Polygon) {
        const bool want_sym = (requested_period < nonconvex_rsa::TWO_PI - 1e-9 &&
                               g.verified_dyadic_symmetry >= 2 &&
                               static_cast<int>(g.vertices.size()) > kAtlasMaxSinglePolyVerts);
        const auto pcs = want_sym
            ? split_convex_polygon_symmetric_to_primitives(
                  g.vertices, g.verified_dyadic_symmetry, kAtlasMaxSinglePolyVerts)
            : split_convex_polygon_to_primitives(g.vertices, kAtlasMaxSinglePolyVerts);
        sh.prims.reserve(pcs.size());
        for (const auto& pc : pcs) sh.prims.push_back(convert_prim(pc));
    } else if (g.kind == GeometryKind::Spheropolygon) {
        sh.prims.push_back(convert_prim(Primitive::poly(g.vertices, g.rounding_r)));
    } else if (g.kind == GeometryKind::PrimitiveUnion) {
        sh.prims.reserve(g.primitives.size());
        for (const auto& p : g.primitives) sh.prims.push_back(convert_prim(p));
    } else {
        throw std::invalid_argument("unsupported geometry kind for nonconvex_rsa::UnionShape");
    }

    sh.compile(normalize_area, 0.0, requested_period);
    return sh;
}

// Opt-in symmetry-folding helper: passes g.verified_atlas_theta_period() ONLY when exact
// C4 or C2 dyadic symmetry was verified bit-identically on the actual compiled geometry.
inline nonconvex_rsa::UnionShape to_atlas_shape_folded(
    const ParticleGeometry& g,
    bool normalize_area = true
) {
    return to_atlas_shape(g, normalize_area, g.verified_atlas_theta_period());
}

using AtlasVoxelStrategy = nonconvex_rsa::VoxelStrategy;

// Convenience native runner: compiles `g` into an Atlas UnionShape (preserving full 2*pi
// unless requested_period is explicitly set) and executes `task` with the requested
// Stage 2 strategy (default VoxelStrategy::Standard; explicit opt-in GlobalClock/G/M
// automatically falls back to Standard outside the certified domain and records the reason).
inline nonconvex_rsa::SimResult run_atlas_task(
    const ParticleGeometry& g,
    nonconvex_rsa::SimTask task,
    bool normalize_area = true,
    double requested_period = nonconvex_rsa::TWO_PI
) {
    const auto sh = to_atlas_shape(g, normalize_area, requested_period);
    if (task.shape_id.empty()) task.shape_id = sh.id;
    if (task.label.empty()) task.label = sh.id;
    return nonconvex_rsa::run_single_task(sh, task);
}

} // namespace rsa_input
