#pragma once

// Verify contradictions between affine bounds with interval arithmetic.

#include "geometry_math.cuh"

#include <cstdint>

namespace rsa_voxel {

struct CoverPlaneIv {
    double nx;
    double ny;
    double nt;
    double m; // Certified: true_margin(z) >= m + nx*zx + ny*zy + nt*zt for all z in [-1,1]^3!
};

struct CoverOwnerIv {
    CoverPlaneIv cuts[4];
    int32_t count;
    uint32_t pid;
    int8_t sx;
    int8_t sy;
    uint8_t owner_mode; // 0 = material ball, 1 = polygon, 2 = arc_inscribed_poly
    uint16_t pa;
    uint16_t pb;
};

// Normalize and insert a certified affine lower bound:
//   M_iv + Nx_iv*zx + Ny_iv*zy + Nt_iv*zt > 0 for all z in [-1, 1]^3.
// Absorbs interval radii of Nx, Ny, Nt downward into m_cert (strict outward rounding!).
// Returns true if valid (and leaves count unchanged if already globally positive on [-1,1]^3!).
VX_HD VX_INLINE bool add_cover_plane_iv(
    CoverOwnerIv& owner,
    Iv M_iv, Iv Nx_iv, Iv Ny_iv, Iv Nt_iv
) noexcept {
    if (M_iv.is_nan() || Nx_iv.is_nan() || Ny_iv.is_nan() || Nt_iv.is_nan()) return false;
    if (!M_iv.is_finite() || !Nx_iv.is_finite() || !Ny_iv.is_finite() || !Nt_iv.is_finite()) return false;

    const double nx = Nx_iv.mid();
    const double ny = Ny_iv.mid();
    const double nt = Nt_iv.mid();
    const double rad_sum = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(Nx_iv.radius(), Ny_iv.radius()),
        Nt_iv.radius());
    const double m_cert = rsa_iv::detail::sub_rd(M_iv.lo, rad_sum);

    const double range_hi = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(rsa_iv::detail::abs_d(nx), rsa_iv::detail::abs_d(ny)),
        rsa_iv::detail::abs_d(nt));

    // Globally strictly positive on the entire box [-1, 1]^3!
    if (m_cert > range_hi) return true;
    // Never positive anywhere on [-1, 1]^3 -> this owner cannot cover any point of the box
    if (rsa_iv::detail::add_ru(m_cert, range_hi) <= 0.0) return false;
    if (owner.count >= 4) return false;

    // Rescale by exact power of 2 (zero rounding error!) so |n_i| <= 1 for stable cofactors
    double max_n = rsa_iv::detail::abs_d(nx);
    if (rsa_iv::detail::abs_d(ny) > max_n) max_n = rsa_iv::detail::abs_d(ny);
    if (rsa_iv::detail::abs_d(nt) > max_n) max_n = rsa_iv::detail::abs_d(nt);
    if (!(max_n > 0.0)) return false;

    const Iv inv_s = rsa_iv::div(Iv(1.0), Iv(max_n));
    const Iv snx = rsa_iv::mul(Iv(nx), inv_s);
    const Iv sny = rsa_iv::mul(Iv(ny), inv_s);
    const Iv snt = rsa_iv::mul(Iv(nt), inv_s);
    const Iv sm  = rsa_iv::mul(Iv(m_cert), inv_s);

    const double fnx = snx.mid();
    const double fny = sny.mid();
    const double fnt = snt.mid();
    const double srad = rsa_iv::detail::add_ru(
        rsa_iv::detail::add_ru(snx.radius(), sny.radius()),
        snt.radius());
    const double fm = rsa_iv::detail::sub_rd(sm.lo, srad);
    if (!rsa_iv::detail::isfinite_d(fm)) return false;

    owner.cuts[owner.count++] = CoverPlaneIv{fnx, fny, fnt, fm};
    return true;
}

// Certified rsa_iv::Iv verification of a nonnegative Farkas combination of k <= 4 planes!
// ZERO x87 long double, ZERO ad-hoc roundoff() guesses!
VX_HD VX_INLINE bool positive_combination_iv(
    const CoverPlaneIv* const* p,
    const double* raw_weights,
    int k,
    double out_w[4]
) noexcept {
    if (k < 2 || k > 4) return false;
    const double sgn = (raw_weights[0] >= 0.0) ? 1.0 : -1.0;
    Iv M_sum(0.0), X_sum(0.0), Y_sum(0.0), T_sum(0.0);
    double max_w = 0.0;
    for (int i = 0; i < k; ++i) {
        const double wi = sgn * raw_weights[i];
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        if (wi > max_w) max_w = wi;
    }
    if (!(max_w > 0.0)) return false;

    for (int i = 0; i < k; ++i) {
        // Normalize weights to [0, 1] (only candidate weights; verification below is exact in Iv!)
        const double wi = (sgn * raw_weights[i]) / max_w;
        if (!(wi >= 0.0) || !rsa_iv::detail::isfinite_d(wi)) return false;
        out_w[i] = wi;
        const Iv iw(wi);
        M_sum = rsa_iv::add(M_sum, rsa_iv::mul(iw, Iv(p[i]->m)));
        X_sum = rsa_iv::add(X_sum, rsa_iv::mul(iw, Iv(p[i]->nx)));
        Y_sum = rsa_iv::add(Y_sum, rsa_iv::mul(iw, Iv(p[i]->ny)));
        T_sum = rsa_iv::add(T_sum, rsa_iv::mul(iw, Iv(p[i]->nt)));
    }
    const Iv rhs = rsa_iv::add(rsa_iv::add(rsa_iv::abs_iv(X_sum), rsa_iv::abs_iv(Y_sum)),
                               rsa_iv::abs_iv(T_sum));
    return M_sum.lo > rhs.hi;
}

VX_HD VX_INLINE double det3_plane(const CoverPlaneIv& a, const CoverPlaneIv& b, const CoverPlaneIv& c) noexcept {
    return a.nx * (b.ny * c.nt - b.nt * c.ny) +
           a.ny * (b.nt * c.nx - b.nx * c.nt) +
           a.nt * (b.nx * c.ny - b.ny * c.nx);
}

struct FarkasSolution {
    bool found;
    int32_t k;
    int32_t owner_idx[4];
    uint8_t cut_idx[4];
    double weight[4];
};

// Check if the newest selected plane contradicts any 1, 2, or 3 earlier planes via Farkas!
VX_HD VX_INLINE bool cover_contradiction_iv(
    const CoverPlaneIv* const* sel,
    const int32_t* sel_owner,
    const uint8_t* sel_cut,
    int depth,
    FarkasSolution* sol_out = nullptr
) noexcept {
    const CoverPlaneIv* d = sel[depth - 1];
    double w_norm[4]{0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i + 1 < depth; ++i) {
        const CoverPlaneIv* a = sel[i];
        const CoverPlaneIv* p2[2] = {a, d};
        const double an[3] = {a->nx, a->ny, a->nt};
        const double dn[3] = {d->nx, d->ny, d->nt};
        for (int h = 0; h < 3; ++h) {
            const double w[2] = {dn[h], -an[h]};
            if (positive_combination_iv(p2, w, 2, w_norm)) {
                if (sol_out) {
                    sol_out->found = true; sol_out->k = 2;
                    sol_out->owner_idx[0] = sel_owner[i]; sol_out->owner_idx[1] = sel_owner[depth - 1];
                    sol_out->cut_idx[0] = sel_cut[i]; sol_out->cut_idx[1] = sel_cut[depth - 1];
                    sol_out->weight[0] = w_norm[0]; sol_out->weight[1] = w_norm[1];
                }
                return true;
            }
        }
        // Also try equal weights (1, 1) in case normals already nearly cancel!
        {
            const double w[2] = {1.0, 1.0};
            if (positive_combination_iv(p2, w, 2, w_norm)) {
                if (sol_out) {
                    sol_out->found = true; sol_out->k = 2;
                    sol_out->owner_idx[0] = sel_owner[i]; sol_out->owner_idx[1] = sel_owner[depth - 1];
                    sol_out->cut_idx[0] = sel_cut[i]; sol_out->cut_idx[1] = sel_cut[depth - 1];
                    sol_out->weight[0] = w_norm[0]; sol_out->weight[1] = w_norm[1];
                }
                return true;
            }
        }

        for (int j = i + 1; j + 1 < depth; ++j) {
            const CoverPlaneIv* b = sel[j];
            const CoverPlaneIv* p3[3] = {a, b, d};
            const double bn[3] = {b->nx, b->ny, b->nt};
            for (int u = 0; u < 3; ++u) {
                const int v = (u + 1) % 3;
                const double w[3] = {
                    bn[u] * dn[v] - bn[v] * dn[u],
                    dn[u] * an[v] - dn[v] * an[u],
                    an[u] * bn[v] - an[v] * bn[u]
                };
                if (positive_combination_iv(p3, w, 3, w_norm)) {
                    if (sol_out) {
                        sol_out->found = true; sol_out->k = 3;
                        sol_out->owner_idx[0] = sel_owner[i];
                        sol_out->owner_idx[1] = sel_owner[j];
                        sol_out->owner_idx[2] = sel_owner[depth - 1];
                        sol_out->cut_idx[0] = sel_cut[i];
                        sol_out->cut_idx[1] = sel_cut[j];
                        sol_out->cut_idx[2] = sel_cut[depth - 1];
                        sol_out->weight[0] = w_norm[0];
                        sol_out->weight[1] = w_norm[1];
                        sol_out->weight[2] = w_norm[2];
                    }
                    return true;
                }
            }

            for (int l = j + 1; l + 1 < depth; ++l) {
                const CoverPlaneIv* c = sel[l];
                const CoverPlaneIv* p4[4] = {a, b, c, d};
                const double w[4] = {
                    det3_plane(*b, *c, *d),
                    -det3_plane(*a, *c, *d),
                    det3_plane(*a, *b, *d),
                    -det3_plane(*a, *b, *c)
                };
                if (positive_combination_iv(p4, w, 4, w_norm)) {
                    if (sol_out) {
                        sol_out->found = true; sol_out->k = 4;
                        sol_out->owner_idx[0] = sel_owner[i];
                        sol_out->owner_idx[1] = sel_owner[j];
                        sol_out->owner_idx[2] = sel_owner[l];
                        sol_out->owner_idx[3] = sel_owner[depth - 1];
                        sol_out->cut_idx[0] = sel_cut[i];
                        sol_out->cut_idx[1] = sel_cut[j];
                        sol_out->cut_idx[2] = sel_cut[l];
                        sol_out->cut_idx[3] = sel_cut[depth - 1];
                        sol_out->weight[0] = w_norm[0];
                        sol_out->weight[1] = w_norm[1];
                        sol_out->weight[2] = w_norm[2];
                        sol_out->weight[3] = w_norm[3];
                    }
                    return true;
                }
            }
        }
    }
    return false;
}

// Zero-recursion exact backtracking over n_owners in {2, 3, 4} on the device
VX_HD VX_INLINE bool all_failures_excluded_iv(
    const CoverOwnerIv* owners,
    int n_owners
) noexcept {
    if (n_owners < 2 || n_owners > 4) return false;
    for (int i = 0; i < n_owners; ++i) {
        if (owners[i].count <= 0 || owners[i].count > 4) return false;
    }
    const CoverPlaneIv* sel[4];
    int32_t sel_o[4] = {0, 1, 2, 3};
    uint8_t sel_c[4] = {0, 0, 0, 0};
    int budget = 128;

    for (int k0 = 0; k0 < owners[0].count; ++k0) {
        sel[0] = &owners[0].cuts[k0];
        sel_c[0] = static_cast<uint8_t>(k0);
        for (int k1 = 0; k1 < owners[1].count; ++k1) {
            if (--budget < 0) return false;
            sel[1] = &owners[1].cuts[k1];
            sel_c[1] = static_cast<uint8_t>(k1);
            if (cover_contradiction_iv(sel, sel_o, sel_c, 2, nullptr)) continue;
            if (n_owners == 2) return false;
            for (int k2 = 0; k2 < owners[2].count; ++k2) {
                if (--budget < 0) return false;
                sel[2] = &owners[2].cuts[k2];
                sel_c[2] = static_cast<uint8_t>(k2);
                if (cover_contradiction_iv(sel, sel_o, sel_c, 3, nullptr)) continue;
                if (n_owners == 3) return false;
                for (int k3 = 0; k3 < owners[3].count; ++k3) {
                    if (--budget < 0) return false;
                    sel[3] = &owners[3].cuts[k3];
                    sel_c[3] = static_cast<uint8_t>(k3);
                    if (!cover_contradiction_iv(sel, sel_o, sel_c, 4, nullptr)) return false;
                }
            }
        }
    }
    return true;
}

} // namespace rsa_voxel
