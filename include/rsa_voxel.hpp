#pragma once

// Thin adapter from rsa_input::ParticleGeometry -> rsa_voxel::Shape2D (dual CPU/CUDA strict voxel core).
// Compiles cleanly with g++ (-std=c++20 -frounding-math -fno-fast-math -pthread -lgmp -lmpfr)
// and nvcc (-std=c++20 --fmad=false -lgmp -lmpfr -lpthread).

#include "rsa_input.hpp"
#include "../engines/cuda/voxel/voxel_strict_kernels.cuh"

#include <array>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rsa_input {

inline rsa_voxel::Shape2D to_voxel_shape2d(
    const ParticleGeometry& g,
    bool normalize_area = true,
    double requested_period = rsa_voxel::VX_TWO_PI
) {
    if (!g.fits_voxel_cuda()) {
        std::ostringstream msg;
        msg << "geometry '" << g.id << "' exceeds voxel_strict Shape2D limits";
        if (g.kind == GeometryKind::Polygon) {
            msg << " (fan-split polygon needs " << g.split_polygon_total_verts(kVoxelMaxSinglePolyVerts)
                << " total verts > MAX_POLY_VERTS_TOTAL=" << kVoxelMaxPolyVertsTotal
                << "; max split convex polygon for voxel_strict is n=248 -> 254 verts, "
                << "or use CurveTarget::ArcSpline <= " << kVoxelMaxCompiledArcs
                << " arcs; CPU Atlas supports arbitrary polygon size)";
        } else if (g.kind == GeometryKind::Ellipse) {
            msg << " (exact Perram-Wertheim ellipse is CPU particles only)";
        } else if (g.kind == GeometryKind::PolarFourier) {
            msg << " (continuous PolarFourier is CPU-only via rsa_particles.hpp; never silently polygonized for CUDA)";
        }
        throw std::invalid_argument(msg.str());
    }

    auto convert_prim = [](const Primitive& src) -> rsa_voxel::detail_host::HostPrim {
        rsa_voxel::detail_host::HostPrim dst;
        dst.r = src.r;
        if (src.kind == PrimKind::Disk) {
            dst.kind = rsa_voxel::PrimKind::Disk;
            dst.nv = 1;
            dst.v[0] = {src.x0, src.y0};
        } else if (src.kind == PrimKind::Capsule) {
            dst.kind = rsa_voxel::PrimKind::Capsule;
            dst.nv = 2;
            dst.v[0] = {src.x0, src.y0};
            dst.v[1] = {src.x1, src.y1};
        } else {
            dst.kind = rsa_voxel::PrimKind::Poly;
            dst.nv = static_cast<int>(src.vertices.size());
            for (int i = 0; i < dst.nv; ++i) {
                dst.v[static_cast<size_t>(i)] = {src.vertices[static_cast<size_t>(i)].x,
                                                 src.vertices[static_cast<size_t>(i)].y};
            }
        }
        return dst;
    };

    switch (g.kind) {
        case GeometryKind::Disk:
            return rsa_voxel::make_disk(g.id);
        case GeometryKind::Polygon: {
            const auto pcs = split_convex_polygon_to_primitives(g.vertices, kVoxelMaxSinglePolyVerts);
            std::vector<rsa_voxel::detail_host::HostPrim> prims;
            prims.reserve(pcs.size());
            for (const auto& pc : pcs) prims.push_back(convert_prim(pc));
            return rsa_voxel::detail_host::compile_primitive_union(
                g.id, std::move(prims), normalize_area, requested_period);
        }
        case GeometryKind::Spheropolygon: {
            std::vector<rsa_voxel::Vec2> verts;
            verts.reserve(g.vertices.size());
            for (const auto& v : g.vertices) verts.push_back({v.x, v.y});
            return rsa_voxel::make_spheropolygon_arc(g.id, verts, g.rounding_r);
        }
        case GeometryKind::DiskHull: {
            std::vector<std::array<double, 3>> disks;
            disks.reserve(g.disks.size());
            for (const auto& d : g.disks) disks.push_back({d.x, d.y, d.r});
            return rsa_voxel::detail_host::build_disk_hull_arc_shape(g.id, disks, requested_period);
        }
        case GeometryKind::ArcSpline: {
            std::vector<rsa_voxel::detail_host::RawArc> raw;
            raw.reserve(g.arcs.size());
            for (const auto& a : g.arcs) raw.push_back({a.cx, a.cy, a.r, a.a0, a.a1});
            return rsa_voxel::detail_host::finalize_arc_body(
                g.id, std::move(raw), false, requested_period, normalize_area);
        }
        case GeometryKind::PrimitiveUnion: {
            std::vector<rsa_voxel::detail_host::HostPrim> prims;
            prims.reserve(g.primitives.size());
            for (const auto& p : g.primitives) prims.push_back(convert_prim(p));
            return rsa_voxel::detail_host::compile_primitive_union(
                g.id, std::move(prims), normalize_area, requested_period);
        }
        case GeometryKind::Ellipse:
        case GeometryKind::PolarFourier:
            break;
    }
    throw std::invalid_argument("unsupported geometry kind for rsa_voxel::Shape2D");
}

} // namespace rsa_input
