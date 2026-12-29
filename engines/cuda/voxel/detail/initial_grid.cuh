#pragma once

#include "single_owner.cuh"

#include <cstdint>

namespace rsa_voxel {

// Scan columns in the original CSR/image order. A whole-column witness covers
// every orientation in its chart, so emit it only once.
template<bool Strict, ShapeDispatch Kind = ShapeDispatch::Any, class Keep, class Kill>
VX_HD inline void init_column(const Shape2D& sh, const CsrGridView& g, uint32_t ix, uint32_t iy,
                              uint8_t lx, uint8_t ly, uint8_t lt, uint32_t nt, double cutoff2,
                              Keep keep, Kill kill) {
    if (cutoff2 > 0.0) {
        double cx, cy;
        if constexpr (Strict) {
            const auto box = voxel_to_box_iv({ix, iy, 0}, lx, ly, 0, g.L, sh.theta_period, true, true);
            cx = box.x.mid(); cy = box.y.mid();
        } else {
            const double step = g.L * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
            cx = (static_cast<double>(ix) + 0.5) * step;
            cy = (static_cast<double>(iy) + 0.5) * step;
        }
        auto covered = [&](int32_t pid, int8_t sx, int8_t sy) {
            const DevicePose& p = g.placed[pid];
            if constexpr (Strict) {
                const Iv dx = rsa_iv::add(rsa_iv::sub(Iv(p.x), Iv(cx)), rsa_iv::mul(Iv(sx), Iv(g.L)));
                const Iv dy = rsa_iv::add(rsa_iv::sub(Iv(p.y), Iv(cy)), rsa_iv::mul(Iv(sy), Iv(g.L)));
                if (!(rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy)).hi < cutoff2)) return false;
                for (uint32_t c = 0; c < (nt >> lt); ++c) {
                    CertLeaf lf{};
                    lf.ix = ix; lf.iy = iy; lf.it = c;
                    lf.lx = lx; lf.ly = ly; lf.lt = 0;
                    lf.witness_kind = static_cast<uint8_t>(WitnessKind::SingleOwner);
                    lf.k = 1; lf.pid[0] = static_cast<uint32_t>(pid);
                    lf.sx[0] = sx; lf.sy[0] = sy;
                    lf.pa[0] = 0xFFFFu; lf.pb[0] = 0xFFFFu;
                    kill(lf);
                }
                return true;
            } else {
                const double dx = g.shifted_delta(p.x, cx, sx);
                const double dy = g.shifted_delta(p.y, cy, sy);
                return dx * dx + dy * dy < cutoff2;
            }
        };
        if (g.use_grid) {
            const int32_t ix0 = g.cell_coord(cx), iy0 = g.cell_coord(cy);
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t row = ((iy0 + dy + g.nc) % g.nc) * g.nc;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t cell = row + (ix0 + dx + g.nc) % g.nc;
                    for (int32_t j = g.cell_offsets[cell]; j < g.cell_offsets[cell + 1]; ++j) {
                        const int32_t pid = g.cell_pids[j];
                        if (covered(pid, g.min_img_shift(g.placed[pid].x, cx),
                                         g.min_img_shift(g.placed[pid].y, cy))) return;
                    }
                }
            }
        } else {
            for (int32_t pid = 0; pid < g.n_placed; ++pid) {
                for (int32_t sx = -g.periodic_lim; sx <= g.periodic_lim; ++sx) {
                    for (int32_t sy = -g.periodic_lim; sy <= g.periodic_lim; ++sy) {
                        if (covered(pid, static_cast<int8_t>(sx), static_cast<int8_t>(sy))) return;
                    }
                }
            }
        }
    }
    for (uint32_t it = 0; it < nt; ++it) {
        const DyadicVoxel v{ix, iy, it};
        if constexpr (Strict) {
            CertLeaf lf{};
            if (tier_a_single_owner_kill_iv(sh, g, v, lx, ly, lt, true, 0, lf)) kill(lf);
            else keep(v);
        } else if (!tier_a_single_owner_kill_fp64<Kind>(sh, g, v, lx, ly, lt, 0)) {
            keep(v);
        }
    }
}

} // namespace rsa_voxel
