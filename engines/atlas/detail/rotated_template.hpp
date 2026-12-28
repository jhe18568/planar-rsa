#pragma once

#include "union_shape.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nonconvex_rsa {

// ============================================================================
// Compact Cache-Friendly Rotated Template & Placed Particle Cache
// ============================================================================

struct RotCapsule {
    Vec2 v0{}, v1{}, e{}, bc{};
    double inv_ee=0.0, inv_len=0.0;
    void cache_edge() noexcept {
        e=v1-v0;
        const double ee=norm2(e);
        inv_ee=ee==0.0 ? 0.0 : 1.0/ee;
        inv_len=std::sqrt(inv_ee);
    }
};

struct RotPrimMeta {
    PrimKind kind = PrimKind::Disk;
    uint16_t v_off = 0;
    uint16_t n_off = 0;
    uint16_t nv = 0;
    double r = 0.0;
    double br = 0.0;
    double r_in_bc = 0.0;
    Vec2 bc{};
};

// Rotated-only offsets of a shape at angle theta (for cheap translation shifts)
struct RotatedTemplate {
    std::vector<double> rx;        // for pure disks (in cluster_order)
    std::vector<double> ry;
    std::vector<RotCapsule> caps;  // for pure capsules (in cluster_order)
    std::vector<RotPrimMeta> meta; // for general shapes (in cluster_order)
    std::vector<Vec2> verts;       // packed vertices for general shapes
    std::vector<Vec2> norms;       // packed normals for general shapes
    std::vector<Vec2> cl_c;        // rotated cluster centers (when sh.use_clusters)
};

inline void build_rotated_template(const UnionShape& sh, double ct, double st, RotatedTemplate& tpl) {
    const size_t m = sh.prims.size();
    if (sh.use_clusters) {
        const size_t G = sh.clusters.size();
        tpl.cl_c.resize(G);
        for (size_t g = 0; g < G; ++g) {
            tpl.cl_c[g] = rot(sh.clusters[g].c, ct, st);
        }
    }
    if (sh.all_disks) {
        tpl.rx.resize(m);
        tpl.ry.resize(m);
        const double* dcx = sh.d_cx.data();
        const double* dcy = sh.d_cy.data();
        double* trx = tpl.rx.data();
        double* try_ = tpl.ry.data();
        for (size_t i = 0; i < m; ++i) {
            trx[i] = dcx[i] * ct - dcy[i] * st;
            try_[i] = dcx[i] * st + dcy[i] * ct;
        }
    } else if (sh.all_capsules) {
        tpl.caps.resize(m);
        for (size_t i = 0; i < m; ++i) {
            auto& rc = tpl.caps[i];
            rc.v0 = rot(sh.c_v0[i], ct, st);
            rc.v1 = rot(sh.c_v1[i], ct, st);
            rc.cache_edge();
            rc.bc = rot(sh.c_bc[i], ct, st);
        }
    } else {
        tpl.meta.resize(m);
        tpl.verts.resize(sh.total_verts);
        tpl.norms.resize(sh.total_norms);
        uint16_t v_cur = 0;
        uint16_t n_cur = 0;
        for (size_t i = 0; i < m; ++i) {
            const auto& sp = sh.prims[sh.cluster_order[i]];
            auto& wm = tpl.meta[i];
            wm.kind = sp.kind;
            wm.v_off = v_cur;
            wm.n_off = n_cur;
            wm.nv = static_cast<uint16_t>(sp.nv);
            wm.r = sp.r;
            wm.br = sp.br;
            wm.r_in_bc = sp.r_in_bc;
            wm.bc = rot(sp.bc, ct, st);
            for (int k = 0; k < sp.nv; ++k) {
                tpl.verts[v_cur++] = rot(sp.v[k], ct, st);
            }
            if (sp.kind == PrimKind::Poly) {
                for (int k = 0; k < sp.nv; ++k) {
                    tpl.norms[n_cur++] = rot(sp.n[k], ct, st);
                }
            } else if (sp.kind == PrimKind::Capsule) {
                tpl.norms[n_cur++] = rot(sp.n[0], ct, st);
                tpl.norms[n_cur++] = rot(sp.n[1], ct, st);
            }
        }
    }
}

struct PlacedParticle {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double ct = 1.0;
    double st = 0.0;
    uint8_t species = 0; // 0 = primary / L, 1 = mirror / R (unused in monodisperse mode)
    // Cached rotated offsets (world coords = (x, y) + offset; keeping relative offsets
    // avoids periodic-image shifting bugs because we shift the whole particle by (dx, dy)!)
    RotatedTemplate rot_tpl;
};

} // namespace nonconvex_rsa
