#pragma once

#include "naive_serial_rsa.hpp"
#ifndef ATLAS_HEADER
#include "../../engines/atlas/atlas.hpp"
#else
#include ATLAS_HEADER
#endif

// Only the inputs and proposal stream are shared with the serial oracle.
namespace replay {
using namespace nonconvex_rsa;

inline UnionShape compile_shape_from_naive(const naive_rsa::Shape& sh, bool normalize = true) {
    UnionShape out;
    out.id = sh.id;
    if (sh.id == "arrow") {
        for (const auto& v : sh.prims) {
            Primitive p;
            p.kind = PrimKind::Poly;
            p.nv = static_cast<int>(v.v.size());
            p.r = 0.0;
            for (int j = 0; j < p.nv; ++j) {
                p.v[j] = {static_cast<double>(v.v[j].x), static_cast<double>(v.v[j].y)};
            }
            out.prims.push_back(p);
        }
    } else if (sh.id == "c_ring16") {
        for (const auto& v : sh.prims) {
            Primitive p;
            p.kind = PrimKind::Capsule;
            p.nv = 2;
            p.r = static_cast<double>(v.r);
            p.v[0] = {static_cast<double>(v.p0.x), static_cast<double>(v.p0.y)};
            p.v[1] = {static_cast<double>(v.p1.x), static_cast<double>(v.p1.y)};
            out.prims.push_back(p);
        }
    } else if (sh.id == "disk" || sh.id == "dimer") {
        for (double x : (sh.id == "disk" ? std::vector<double>{0.0} : std::vector<double>{-0.6, 0.6})) {
            Primitive p;
            p.kind = PrimKind::Disk;
            p.nv = 1;
            p.v[0] = {x, 0.0};
            p.r = 1.0;
            out.prims.push_back(p);
        }
    } else {
        throw std::invalid_argument("unknown replay fixture " + sh.id);
    }
    out.compile(normalize);
    if (out.theta_period != TWO_PI) throw std::runtime_error("unexpected period for " + sh.id);
    return out;
}

// Sync naive_rsa::Shape to exact compiled Atlas primitives (for compiled-vertex arrow/c_ring16 replay)
inline naive_rsa::Shape sync_naive_to_atlas(const naive_rsa::Shape& orig, const UnionShape& a) {
    naive_rsa::Shape sh = orig;
    sh.prims.clear();
    for (const auto& p : a.prims) {
        naive_rsa::Prim np;
        if (p.kind == PrimKind::Disk) {
            np.kind = naive_rsa::PrimKind::Disk;
            np.r = p.r;
            np.c = {p.v[0].x, p.v[0].y};
        } else if (p.kind == PrimKind::Capsule) {
            np.kind = naive_rsa::PrimKind::Capsule;
            np.r = p.r;
            np.p0 = {p.v[0].x, p.v[0].y};
            np.p1 = {p.v[1].x, p.v[1].y};
        } else {
            np.kind = naive_rsa::PrimKind::Poly;
            np.r = p.r;
            for (int j = 0; j < p.nv; ++j) np.v.push_back({p.v[j].x, p.v[j].y});
        }
        sh.prims.push_back(std::move(np));
    }
    sh.theta_period = naive_rsa::TWO_PI_LD;
    sh.finalize();
    return sh;
}

// Use the same lazy overlap search and insertion as the Atlas prefill.
inline std::vector<naive_rsa::DecisionRecord> atlas(
    const UnionShape& shape, double side, const std::vector<naive_rsa::Proposal>& tape,
    bool lazy = true) {
    using naive_rsa::Decision;
    std::vector<naive_rsa::DecisionRecord> result;
    result.reserve(tape.size());
    TorusCellList grid;
    std::vector<PlacedParticle> placed;
    placed.reserve(static_cast<size_t>(side * side) + 1);
    grid.init(side, shape.r_max, placed.capacity());
    RotatedTemplate probe;
    if (shape.is_centered_disk) build_rotated_template(shape, 1, 0, probe);
    for (const auto& p : tape) {
        double ct = 1, st = 0;
        bool built = shape.is_centered_disk;
        if (!lazy && !built) {
            ct = std::cos(p.theta);
            st = std::sin(p.theta);
            build_rotated_template(shape, ct, st, probe);
            built = true;
        }
        const int hit = lazy
            ? grid.find_overlap_lazy(shape, placed, probe, p.x, p.y, p.theta, ct, st, built)
            : grid.find_overlap(shape, placed, probe, p.x, p.y);
        result.push_back({p.idx, p.has_timestamp, p.timestamp, p.x, p.y, p.theta,
                          hit == -1 ? Decision::ACCEPT : Decision::REJECT});
        if (hit != -1) continue;
        if (!built) {
            ct = std::cos(p.theta);
            st = std::sin(p.theta);
            build_rotated_template(shape, ct, st, probe);
        }
        PlacedParticle particle;
        particle.x = p.x;
        particle.y = p.y;
        particle.theta = p.theta;
        particle.ct = ct;
        particle.st = st;
        particle.rot_tpl = probe;
        grid.insert(static_cast<int>(placed.size()), p.x, p.y);
        placed.push_back(std::move(particle));
    }
    return result;
}
} // namespace replay
