#pragma once

// Serialize validated shapes and batches for each solver.

#include "json_format.hpp"
#include "builders.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsa_input {

inline std::string to_shape_json(
    const ParticleGeometry& g,
    JsonTarget target,
    bool normalize_polygon_or_union = false,
    bool emit_verified_theta_period = false
) {
    auto write_verts = [](const std::vector<Vec2>& vs, std::string& out) {
        out.push_back('[');
        for (size_t i = 0; i < vs.size(); ++i) {
            if (i) out.push_back(',');
            out.push_back('[');
            detail::append_double_json(vs[i].x, out);
            out.push_back(',');
            detail::append_double_json(vs[i].y, out);
            out.push_back(']');
        }
        out.push_back(']');
    };

    auto write_prims = [&](const std::vector<Primitive>& prims, std::string& out) {
        out.push_back('[');
        for (size_t i = 0; i < prims.size(); ++i) {
            if (i) out.push_back(',');
            const auto& p = prims[i];
            out.push_back('{');
            if (p.kind == PrimKind::Disk) {
                out += "\"kind\":\"disk\",\"x\":";
                detail::append_double_json(p.x0, out);
                out += ",\"y\":";
                detail::append_double_json(p.y0, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            } else if (p.kind == PrimKind::Capsule) {
                out += "\"kind\":\"capsule\",\"x0\":";
                detail::append_double_json(p.x0, out);
                out += ",\"y0\":";
                detail::append_double_json(p.y0, out);
                out += ",\"x1\":";
                detail::append_double_json(p.x1, out);
                out += ",\"y1\":";
                detail::append_double_json(p.y1, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            } else {
                out += "\"kind\":\"poly\",\"vertices\":";
                write_verts(p.vertices, out);
                out += ",\"r\":";
                detail::append_double_json(p.r, out);
            }
            out.push_back('}');
        }
        out.push_back(']');
    };

    std::string out;
    out.reserve(4096);
    out += "{\"id\":";
    detail::append_escaped_string(g.id, out);

    if (target == JsonTarget::Particles) {
        if (!g.fits_particles_cpu()) {
            throw std::invalid_argument("geometry '" + g.id + "' does not fit CPU particles backend (use Atlas)");
        }
        if (g.kind == GeometryKind::Disk) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[[0,0,1]]";
        } else if (g.kind == GeometryKind::Ellipse) {
            out += ",\"kind\":\"ellipse\",\"ar\":";
            detail::append_double_json(g.ellipse_ar, out);
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            out += ",\"kind\":\"polygon\",\"vertices\":";
            write_verts(vs, out);
        } else if (g.kind == GeometryKind::Spheropolygon) {
            out += ",\"kind\":\"spheropolygon\",\"radius\":";
            detail::append_double_json(g.rounding_r, out);
            out += ",\"vertices\":";
            write_verts(g.vertices, out);
        } else if (g.kind == GeometryKind::DiskHull) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[";
            for (size_t i = 0; i < g.disks.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.disks[i].x, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].y, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].r, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::ArcSpline) {
            out += ",\"kind\":\"arc_spline\",\"arcs\":[";
            for (size_t i = 0; i < g.arcs.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.arcs[i].cx, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].cy, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].r, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a0, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a1, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::PolarFourier) {
            out += ",\"kind\":\"polar_fourier\",\"a0\":";
            detail::append_double_json(g.fourier_a0, out);
            out += ",\"modes\":[";
            for (size_t i = 0; i < g.fourier_modes.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                out += std::to_string(g.fourier_modes[i].k);
                out.push_back(',');
                detail::append_double_json(g.fourier_modes[i].cos_coeff, out);
                out.push_back(',');
                detail::append_double_json(g.fourier_modes[i].sin_coeff, out);
                out.push_back(']');
            }
            out += "],\"normalize_area\":";
            out += g.fourier_normalize_area ? "true" : "false";
        }
    } else if (target == JsonTarget::Atlas) {
        if (!g.fits_atlas_cpu()) {
            if (g.kind == GeometryKind::PolarFourier) {
                throw std::invalid_argument(
                    "continuous PolarFourier geometry '" + g.id +
                    "' is not supported natively in CPU Atlas; use JsonTarget::Particles "
                    "(never silently polygonized)");
            }
            throw std::invalid_argument("geometry '" + g.id + "' does not fit CPU Atlas backend");
        }
        std::vector<Primitive> prims;
        if (g.kind == GeometryKind::Disk) {
            prims.push_back(Primitive::disk(0.0, 0.0, 1.0 / std::sqrt(kPi)));
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            if (emit_verified_theta_period && g.verified_dyadic_symmetry >= 2 &&
                static_cast<int>(vs.size()) > kAtlasMaxSinglePolyVerts) {
                prims = split_convex_polygon_symmetric_to_primitives(
                    vs, g.verified_dyadic_symmetry, kAtlasMaxSinglePolyVerts);
            } else {
                prims = split_convex_polygon_to_primitives(vs, kAtlasMaxSinglePolyVerts);
            }
        } else if (g.kind == GeometryKind::Spheropolygon) {
            prims.push_back(Primitive::poly(g.vertices, g.rounding_r));
        } else {
            prims = g.primitives;
            if (normalize_polygon_or_union && g.raw_area > 0.0 && !g.is_convex) {
                const double sc = 1.0 / std::sqrt(g.raw_area);
                for (auto& p : prims) {
                    if (p.kind == PrimKind::Poly) {
                        for (auto& v : p.vertices) {
                            v.x = (v.x - g.raw_centroid.x) * sc;
                            v.y = (v.y - g.raw_centroid.y) * sc;
                        }
                        p.r *= sc;
                    }
                }
            }
        }
        out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
        write_prims(prims, out);
        if (emit_verified_theta_period && g.verified_dyadic_symmetry >= 2 &&
            detail::detect_exact_dyadic_symmetry_prims(prims) >= g.verified_dyadic_symmetry) {
            out += ",\"theta_period\":";
            detail::append_double_json(g.verified_atlas_theta_period(), out);
        }
    } else {
        // VoxelStrict (host CPU / CUDA Shape2D JSON)
        if (!g.fits_voxel_cuda()) {
            std::ostringstream msg;
            if (g.kind == GeometryKind::PolarFourier) {
                msg << "continuous PolarFourier geometry '" << g.id
                    << "' is CPU-only (use JsonTarget::Particles; never silently polygonized for CUDA)";
                throw std::invalid_argument(msg.str());
            }
            msg << "geometry '" << g.id << "' exceeds voxel_strict CUDA/Shape2D limits";
            if (g.kind == GeometryKind::Polygon) {
                msg << " (fan-split polygon needs " << g.split_polygon_total_verts(kVoxelMaxSinglePolyVerts)
                    << " total verts > " << kVoxelMaxPolyVertsTotal
                    << "; max split convex polygon for voxel_strict is n=248 -> 254 verts, "
                    << "or use CurveTarget::ArcSpline <= " << kVoxelMaxCompiledArcs << " arcs)";
            }
            throw std::invalid_argument(msg.str());
        }
        if (g.kind == GeometryKind::Disk) {
            out += ",\"kind\":\"disk\"";
        } else if (g.kind == GeometryKind::Polygon) {
            const auto vs = normalize_polygon_or_union
                ? detail::normalize_poly(g.vertices, g.raw_area, g.raw_centroid)
                : g.vertices;
            if (static_cast<int>(vs.size()) <= kVoxelMaxSinglePolyVerts) {
                out += ",\"kind\":\"polygon\",\"normalize_area\":true,\"vertices\":";
                write_verts(vs, out);
            } else {
                const auto prims = split_convex_polygon_to_primitives(vs, kVoxelMaxSinglePolyVerts);
                out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
                write_prims(prims, out);
            }
        } else if (g.kind == GeometryKind::Spheropolygon) {
            out += ",\"kind\":\"spheropolygon\",\"radius\":";
            detail::append_double_json(g.rounding_r, out);
            out += ",\"vertices\":";
            write_verts(g.vertices, out);
        } else if (g.kind == GeometryKind::DiskHull) {
            out += ",\"kind\":\"disk_hull\",\"disks\":[";
            for (size_t i = 0; i < g.disks.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.disks[i].x, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].y, out);
                out.push_back(',');
                detail::append_double_json(g.disks[i].r, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::ArcSpline) {
            out += ",\"kind\":\"arc_spline\",\"normalize_area\":true,\"arcs\":[";
            for (size_t i = 0; i < g.arcs.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('[');
                detail::append_double_json(g.arcs[i].cx, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].cy, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].r, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a0, out);
                out.push_back(',');
                detail::append_double_json(g.arcs[i].a1, out);
                out.push_back(']');
            }
            out.push_back(']');
        } else if (g.kind == GeometryKind::PrimitiveUnion) {
            auto prims = g.primitives;
            if (normalize_polygon_or_union && g.raw_area > 0.0 && !g.is_convex) {
                const double sc = 1.0 / std::sqrt(g.raw_area);
                for (auto& p : prims) {
                    if (p.kind == PrimKind::Poly) {
                        for (auto& v : p.vertices) {
                            v.x = (v.x - g.raw_centroid.x) * sc;
                            v.y = (v.y - g.raw_centroid.y) * sc;
                        }
                        p.r *= sc;
                    }
                }
            }
            out += ",\"kind\":\"union\",\"normalize_area\":true,\"primitives\":";
            write_prims(prims, out);
        }
    }

    out.push_back('}');
    return out;
}

inline std::string to_batch_json(
    const ParticleGeometry& g,
    JsonTarget target,
    double L,
    const std::vector<uint64_t>& seeds,
    double tau_prefill = 32.0,
    bool dump_poses = false,
    bool normalize = false,
    bool emit_verified_theta_period = false
) {
    if (target == JsonTarget::VoxelStrict) {
        throw std::invalid_argument("voxel_strict takes a single-shape JSON via --shape-json, not run-batch");
    }
    std::string out = "{\"shapes\":[";
    out += to_shape_json(g, target, normalize, emit_verified_theta_period);
    out += "],\"tasks\":[";
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (i) out.push_back(',');
        out += "{\"label\":";
        detail::append_escaped_string(g.id + "_s" + std::to_string(seeds[i]), out);
        out += ",\"shape_id\":";
        detail::append_escaped_string(g.id, out);
        out += ",\"L\":";
        detail::append_double_json(L, out);
        out += ",\"seed\":";
        out += std::to_string(seeds[i]);
        out += ",\"tau_prefill\":";
        detail::append_double_json(tau_prefill, out);
        out += ",\"voxel_finish\":true,\"verify_overlap\":true,\"dump_poses\":";
        out += dump_poses ? "true" : "false";
        out.push_back('}');
    }
    out += "]}\n";
    return out;
}

inline void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write file: " + path);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs) throw std::runtime_error("write failed: " + path);
}

} // namespace rsa_input
