#pragma once

#include "shape_contact.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nonconvex_rsa {

// ============================================================================
// Periodic Torus Cell List
// ============================================================================

struct TorusCellList {
    double L = 1.0;
    double half_L = 0.5;
    double inv_cell = 1.0;
    int nc = 1;
    bool use_grid = true;
    int periodic_lim = 0;
    std::vector<int> head;
    std::vector<int> next;
    // Proposals vastly outnumber insertions. Cache the nine neighboring
    // cells in their existing visit order, with their periodic image centers.
    struct Neighbor { double x, y; int pid, slot; };
    std::vector<std::vector<Neighbor>> neighborhoods;

    void init(double box_L, double r_max, size_t max_particles_hint) {
        L = box_L;
        half_L = 0.5 * L;
        double diam = 2.0 * r_max;
        const double cell_sz = diam * 1.02;
        if (L >= 3.0 * cell_sz) {
            use_grid = true;
            nc = static_cast<int>(std::clamp(std::floor(L / cell_sz), 3.0, 256.0));
            inv_cell = static_cast<double>(nc) / L;
            head.assign(static_cast<size_t>(nc * nc), -1);
            if (nc >= 4) neighborhoods.resize(head.size());
            next.clear();
            next.reserve(max_particles_hint);
            periodic_lim = 0;
        } else {
            use_grid = false;
            nc = 1;
            inv_cell = 1.0 / L;
            head.clear();
            next.clear();
            // Centers lie in one fundamental box, so |k| > diam/L+1
            // cannot give an intersecting image. The bound is dimensionless.
            const double images = std::ceil(diam / L);
            if (!(images < std::numeric_limits<int>::max()-1))
                throw std::runtime_error("Periodic image count exceeds index range");
            periodic_lim = static_cast<int>(images) + 1;
        }
    }

    inline double min_img(double b, double a) const noexcept {
        const double d = b - a;
        if (d > half_L) return (b - L) - a;
        if (d < -half_L) return b + (L - a);
        return d;
    }

    inline double image_delta(double b, double a, int image) const noexcept {
        if (image == -1) return (b - L) - a;
        if (image == 1) return b + (L - a);
        return (b - a) + image * L;
    }

    inline void insert(int pid, double x, double y) {
        if (!use_grid) return;
        int ix = static_cast<int>(x * inv_cell);
        int iy = static_cast<int>(y * inv_cell);
        if (ix >= nc) ix = nc - 1;
        if (iy >= nc) iy = nc - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        int cell = iy * nc + ix;
        if (static_cast<int>(next.size()) <= pid) next.resize(pid + 1, -1);
        next[pid] = head[cell];
        head[cell] = pid;
        if (nc < 4) return;
        for (int slot = 0; slot < 9; ++slot) {
            const int qx = (ix - kCellDX[slot] + nc) % nc;
            const int qy = (iy - kCellDY[slot] + nc) % nc;
            // The last column/row uses a chart centered at the periodic seam.
            // Coordinates shifted by -L lie in [L/2,L] before subtraction,
            // so the cached difference is exact by Sterbenz's lemma.
            auto center = [&](double v, int from, int query) {
                return ((query == nc - 1 && from != 0) || (query == 0 && from == nc - 1))
                    ? v - L : v;
            };
            auto& neighbors = neighborhoods[qy * nc + qx];
            auto pos = std::lower_bound(neighbors.begin(), neighbors.end(), slot,
                [](const Neighbor& n, int value) { return n.slot < value; });
            neighbors.insert(pos, {center(x,ix,qx), center(y,iy,qy), pid, slot});
        }
    }

    inline int find_overlap(
        const UnionShape& sh,
        const std::vector<PlacedParticle>& placed,
        const RotatedTemplate& probe_tpl,
        double x, double y
    ) const noexcept {
        if (use_grid) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -1; dy_c <= 1; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -1; dx_c <= 1; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        const auto& p = placed[pid];
                        double dx = min_img(p.x, x);
                        double dy = min_img(p.y, y);
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
            }
            return -1;
        } else {
            const int n = static_cast<int>(placed.size());
            for (int pid = 0; pid < n; ++pid) {
                const auto& p = placed[pid];
                for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                    for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                        double dx = image_delta(p.x, x, sx);
                        double dy = image_delta(p.y, y, sy);
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
            }
            // Also check self-overlap with periodic images on tiny boxes!
            PlacedParticle self_p;
            self_p.x = x; self_p.y = y; self_p.rot_tpl = probe_tpl;
            for (int sx = -periodic_lim; sx <= periodic_lim; ++sx) {
                for (int sy = -periodic_lim; sy <= periodic_lim; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (shapes_overlap(sh, probe_tpl, self_p, {{sx*L,sy*L}, {x,y}, &self_p, L})) return -2;
                }
            }
            return -1;
        }
    }

    // Center-first 3x3 cell visit order: cell (0,0) catches ~70% of overlaps on iteration 0!
    static constexpr int kCellDX[9] = {0, -1, 1, 0, 0, -1, 1, -1, 1};
    static constexpr int kCellDY[9] = {0, 0, 0, -1, 1, -1, -1, 1, 1};

    // Helper: on-demand rotation of a single cluster gA for all_disks / all_capsules
    static inline void build_cluster_slot(
        const UnionShape& sh, double ct, double st, size_t gA, RotatedTemplate& tpl
    ) noexcept {
        const auto& cl = sh.clusters[gA];
        const size_t end = cl.start + cl.count;
        if (sh.all_disks) {
            const double* dcx = sh.d_cx.data();
            const double* dcy = sh.d_cy.data();
            double* trx = tpl.rx.data();
            double* try_ = tpl.ry.data();
            for (size_t i = cl.start; i < end; ++i) {
                trx[i] = dcx[i] * ct - dcy[i] * st;
                try_[i] = dcx[i] * st + dcy[i] * ct;
            }
        } else {
            RotCapsule* dst = tpl.caps.data();
            for (size_t i = cl.start; i < end; ++i) {
                dst[i].v0 = rot(sh.c_v0[i], ct, st);
                dst[i].v1 = rot(sh.c_v1[i], ct, st);
                dst[i].cache_edge();
                dst[i].bc = rot(sh.c_bc[i], ct, st);
            }
        }
    }

    // Overlap check with on-demand lazy cluster rotation (rotates ONLY colliding clusters!)
    static inline bool shapes_overlap_lazy_clusters(
        const UnionShape& sh,
        RotatedTemplate& probe_tpl,
        double ct, double st,
        uint32_t& built_mask,
        const PlacedParticle& pb,
        const PoseShift& shift_b
    ) noexcept {
    const double dx = shift_b.x, dy = shift_b.y;
        const size_t G = sh.clusters.size();
        const Vec2* ca = probe_tpl.cl_c.data();
        const Vec2* cb = pb.rot_tpl.cl_c.data();
        if (sh.all_disks) {
            const double* ax = probe_tpl.rx.data();
            const double* ay = probe_tpl.ry.data();
            const double* bx = pb.rot_tpl.rx.data();
            const double* by = pb.rot_tpl.ry.data();
            const double* dr = sh.d_r.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const uint32_t bit = 1u << gA;
                    if (!(built_mask & bit)) {
                        build_cluster_slot(sh, ct, st, gA, probe_tpl);
                        built_mask |= bit;
                    }
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        const double pax = ax[a], pay = ay[a], ra = dr[a];
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (disk_gt({pax,pay},{bx[b],by[b]},shift_b,ra,dr[b],0,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        } else {
            const RotCapsule* ca_p = probe_tpl.caps.data();
            const RotCapsule* cb_p = pb.rot_tpl.caps.data();
            const uint8_t* cisd = sh.c_is_disk.data();
            const double* cr = sh.c_r.data();
            const double* cbr = sh.c_br.data();
            for (size_t gA = 0; gA < G; ++gA) {
                const auto& clA = sh.clusters[gA];
                const double cax = ca[gA].x, cay = ca[gA].y, rA = clA.R;
                for (size_t gB = 0; gB < G; ++gB) {
                    const auto& clB = sh.clusters[gB];
                    double cdx = (cb[gB].x + dx) - cax;
                    double cdy = (cb[gB].y + dy) - cay;
                    double cR = rA + clB.R;
                    if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                    const uint32_t bit = 1u << gA;
                    if (!(built_mask & bit)) {
                        build_cluster_slot(sh, ct, st, gA, probe_tpl);
                        built_mask |= bit;
                    }
                    const size_t a_end = clA.start + clA.count;
                    const size_t b_end = clB.start + clB.count;
                    for (size_t a = clA.start; a < a_end; ++a) {
                        for (size_t b = clB.start; b < b_end; ++b) {
                            if (cap_gt(ca_p[a],cb_p[b],cisd[a],cisd[b],cr[a],cr[b],
                                       cbr[a],cbr[b],shift_b,0,sh.geom_guard,sh.squared_guard)) return true;
                        }
                    }
                }
            }
            return false;
        }
    }

    // Lazy overlap search:
    //  - When r_in > 0: checks 3x3 center distances first (r_in instant reject, 0 cos/sin!)
    //  - When r_in == 0: center-first 3x3 scan with immediate early exit on first overlap!
    //  - For multi-primitive clustered Disk/Capsule shapes: rotates ONLY colliding clusters on demand!
    inline int find_overlap_lazy(
        const UnionShape& sh,
        const std::vector<PlacedParticle>& placed,
        RotatedTemplate& probe_tpl,
        double x, double y, double th,
        double& out_ct, double& out_st,
        bool& tpl_built
    ) const noexcept {
        if (sh.extreme_scale) {
            if (!tpl_built) {
                out_ct=std::cos(th); out_st=std::sin(th);
                build_rotated_template(sh,out_ct,out_st,probe_tpl);
                tpl_built=true;
            }
            return find_overlap(sh,placed,probe_tpl,x,y);
        }
        if (nc >= 4) {
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;

            const auto& neighborhood = neighborhoods[iy*nc + ix];
            const double probe_x = ix == nc-1 ? x-L : x;
            const double probe_y = iy == nc-1 ? y-L : y;
            const double r2max = 4.0 * sh.r_max * sh.r_max;
            const bool lazy_cl = (sh.use_clusters && (sh.all_disks || sh.all_capsules) &&
                                  sh.clusters.size() <= 32 && !sh.is_centered_disk);

            if (sh.r_in > 0.0) {
                const double r2in = 4.0 * sh.r_in * sh.r_in;
                int cands[64];
                double cdx[64];
                double cdy[64];
                int n_cands = 0;
                bool overflow = false;

                for (const auto& neighbor : neighborhood) {
                    const int pid = neighbor.pid;
                    const double dx = neighbor.x - probe_x;
                    const double dy = neighbor.y - probe_y;
                    double d2 = dx * dx + dy * dy;
                    if (d2 >= r2max) continue;
                    if (d2 < r2in) return pid; // Guaranteed overlap without cos/sin/rotation!
                    if (n_cands < 64) {
                        cands[n_cands] = pid;
                        cdx[n_cands] = dx;
                        cdy[n_cands] = dy;
                        ++n_cands;
                    } else {
                        overflow = true;
                    }
                }
                if (n_cands == 0 && !overflow) return -1;
                if (lazy_cl && !tpl_built && !overflow) {
                    out_ct = std::cos(th);
                    out_st = std::sin(th);
                    const size_t G = sh.clusters.size();
                    const size_t m = sh.prims.size();
                    probe_tpl.cl_c.resize(G);
                    for (size_t g = 0; g < G; ++g) probe_tpl.cl_c[g] = rot(sh.clusters[g].c, out_ct, out_st);
                    if (sh.all_disks) { probe_tpl.rx.resize(m); probe_tpl.ry.resize(m); }
                    else { probe_tpl.caps.resize(m); }
                    uint32_t built_mask = 0;
                    for (int i = 0; i < n_cands; ++i) {
                        if (shapes_overlap_lazy_clusters(
                                sh, probe_tpl, out_ct, out_st, built_mask, placed[cands[i]], {{cdx[i],cdy[i]}, {x,y}, &placed[cands[i]], L})) {
                            return cands[i];
                        }
                    }
                    // Accepted! Complete any remaining unbuilt clusters before returning -1.
                    for (size_t g = 0; g < G; ++g) {
                        if (!(built_mask & (1u << g))) build_cluster_slot(sh, out_ct, out_st, g, probe_tpl);
                    }
                    tpl_built = true;
                    return -1;
                }
                if (!tpl_built) {
                    if (!sh.is_centered_disk) {
                        out_ct = std::cos(th);
                        out_st = std::sin(th);
                        build_rotated_template(sh, out_ct, out_st, probe_tpl);
                    }
                    tpl_built = true;
                }
                for (int i = 0; i < n_cands; ++i) {
                    if (shapes_overlap(sh, probe_tpl, placed[cands[i]], {{cdx[i],cdy[i]}, {x,y}, &placed[cands[i]], L})) {
                        return cands[i];
                    }
                }
                if (!overflow) return -1;
                return find_overlap(sh, placed, probe_tpl, x, y);
            } else {
                // r_in == 0 (frames, C-rings, annuli, ring+satellite): center-first immediate early exit!
                bool cl_inited = false;
                uint32_t built_mask = 0;
                for (const auto& neighbor : neighborhood) {
                    const int pid = neighbor.pid;
                    const auto& p = placed[pid];
                    const double dx = neighbor.x - probe_x;
                    const double dy = neighbor.y - probe_y;
                    if (dx * dx + dy * dy >= r2max) continue;
                    if (lazy_cl && !tpl_built) {
                        if (!cl_inited) {
                            out_ct = std::cos(th);
                            out_st = std::sin(th);
                            const size_t G = sh.clusters.size();
                            const size_t m = sh.prims.size();
                            probe_tpl.cl_c.resize(G);
                            for (size_t g = 0; g < G; ++g) probe_tpl.cl_c[g] = rot(sh.clusters[g].c, out_ct, out_st);
                            if (sh.all_disks) { probe_tpl.rx.resize(m); probe_tpl.ry.resize(m); }
                            else { probe_tpl.caps.resize(m); }
                            cl_inited = true;
                        }
                        if (shapes_overlap_lazy_clusters(
                                sh, probe_tpl, out_ct, out_st, built_mask, p, {{dx,dy}, {x,y}, &p, L})) {
                            return pid;
                        }
                    } else {
                        if (!tpl_built) {
                            if (!sh.is_centered_disk) {
                                out_ct = std::cos(th);
                                out_st = std::sin(th);
                                build_rotated_template(sh, out_ct, out_st, probe_tpl);
                            }
                            tpl_built = true;
                        }
                        if (shapes_overlap(sh, probe_tpl, p, {{dx,dy}, {x,y}, &p, L})) return pid;
                    }
                }
                if (cl_inited) {
                    const size_t G = sh.clusters.size();
                    for (size_t g = 0; g < G; ++g) {
                        if (!(built_mask & (1u << g))) build_cluster_slot(sh, out_ct, out_st, g, probe_tpl);
                    }
                    tpl_built = true;
                }
                return -1;
            }
        } else {
            if (!tpl_built) {
                if (!sh.is_centered_disk) {
                    out_ct = std::cos(th);
                    out_st = std::sin(th);
                    build_rotated_template(sh, out_ct, out_st, probe_tpl);
                }
                tpl_built = true;
            }
            return find_overlap(sh, placed, probe_tpl, x, y);
        }
    }

    inline void gather_neighbors(
        const std::vector<PlacedParticle>& placed,
        double x, double y, double search_r,
        std::vector<int>& out_ids
    ) const {
        out_ids.clear();
        if (use_grid) {
            double sr2 = search_r * search_r;
            int rad_cells = static_cast<int>(std::ceil(search_r * inv_cell));
            if (2 * rad_cells + 1 >= nc) {
                const int n = static_cast<int>(placed.size());
                for (int pid = 0; pid < n; ++pid) {
                    double dx = min_img(placed[pid].x, x);
                    double dy = min_img(placed[pid].y, y);
                    if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                }
                return;
            }
            int ix = static_cast<int>(x * inv_cell);
            int iy = static_cast<int>(y * inv_cell);
            if (ix >= nc) ix = nc - 1;
            if (iy >= nc) iy = nc - 1;
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            for (int dy_c = -rad_cells; dy_c <= rad_cells; ++dy_c) {
                int ny = iy + dy_c;
                if (ny < 0) ny += nc;
                else if (ny >= nc) ny -= nc;
                int row = ny * nc;
                for (int dx_c = -rad_cells; dx_c <= rad_cells; ++dx_c) {
                    int nx = ix + dx_c;
                    if (nx < 0) nx += nc;
                    else if (nx >= nc) nx -= nc;
                    for (int pid = head[row + nx]; pid != -1; pid = next[pid]) {
                        double dx = min_img(placed[pid].x, x);
                        double dy = min_img(placed[pid].y, y);
                        if (dx * dx + dy * dy <= sr2) out_ids.push_back(pid);
                    }
                }
            }
        } else {
            const int n = static_cast<int>(placed.size());
            out_ids.reserve(n);
            for (int pid = 0; pid < n; ++pid) out_ids.push_back(pid);
        }
    }
};

} // namespace nonconvex_rsa
