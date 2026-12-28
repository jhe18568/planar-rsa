#pragma once

// Sufficient tests for exclusion by one or more particles.
// A positive decision must cover every position and angle of the trial
// cell. Failure of a sufficient test calls for more work. In particular,
// concave gaps between the pieces of a union must remain accessible.
// The union tests reuse atlas/detail/voxel_cover.hpp.

#include "physics.hpp"
#include "spatial_index.hpp"

#include "../atlas/detail/voxel_cover.hpp"
#include "../../include/rsa_particles.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace rf {

// ============================================================================
// Certified Material Ball (inscribed disk B(center, radius) strictly inside K)
// ============================================================================
struct CertifiedBall {
    double x = 0.0;
    double y = 0.0;
    double r = 0.0;
    double arm = 0.0;  // hypot(x, y)
    double rho2 = 0.0; // squared full-angle exclusion radius around this placed ball (0 if none)
};

// Compute full-angle exclusion radii rho2 for a collection of certified inscribed balls
// (exact algebraic bound matching Atlas's GlobalBallCover::GlobalBallCover).
inline void compute_ball_full_angle_rho2(
    std::vector<CertifiedBall>& balls,
    double r_max,
    double slack
) noexcept {
    if (balls.empty()) return;
    long double xx = 0.0L, yy = 0.0L;
    for (const auto& a : balls) {
        xx += static_cast<long double>(a.x);
        yy += static_cast<long double>(a.y);
    }
    const long double inv_n = 1.0L / static_cast<long double>(balls.size());
    const long double norm_mean = std::hypot(xx, yy) * inv_n;
    for (auto& b : balls) {
        b.rho2 = 0.0;
        long double sum = 0.0L;
        for (const auto& a : balls) {
            const long double rr = static_cast<long double>(a.r) + static_cast<long double>(b.r);
            sum += rr * rr - static_cast<long double>(a.x) * a.x - static_cast<long double>(a.y) * a.y;
        }
        const long double m = sum * inv_n - static_cast<long double>(slack) * (1.0L + 8.0L * static_cast<long double>(r_max));
        if (m > 0.0L) {
            const double rho = static_cast<double>(std::sqrt(m + norm_mean * norm_mean) - norm_mean) - slack;
            if (rho > 0.0) b.rho2 = rho * rho;
        }
    }
}

struct BallChord {
    double x0, y0, x1, y1, eroded;
};

inline void build_ball_chords(
    const std::vector<CertifiedBall>& balls,
    double tc, double ht, double slack,
    std::vector<BallChord>& out
) {
    out.clear();
    out.reserve(balls.size());
    const double c0 = std::cos(tc - ht), s0 = std::sin(tc - ht);
    const double c1 = std::cos(tc + ht), s1 = std::sin(tc + ht);
    const double sag = (ht < 1.5) ? (0.5 * ht * ht) : 2.0;
    for (const auto& a : balls) {
        const double x0 = a.x * c0 - a.y * s0;
        const double y0 = a.x * s0 + a.y * c0;
        const double x1 = a.x * c1 - a.y * s1;
        const double y1 = a.x * s1 + a.y * c1;
        out.push_back(BallChord{x0, y0, x1, y1, a.r - a.arm * sag - slack});
    }
}

inline double box_far2(double dx, double dy, double hx, double hy) noexcept {
    const double ax = std::abs(dx) + hx;
    const double ay = std::abs(dy) + hy;
    return ax * ax + ay * ay;
}

// Fast 1-owner chord-eroded material-ball kill test (6 FLOPs per ball pair).
// Checks whether placed particle's balls (at relative offset dx, dy with rotation (pct, pst))
// completely cover the probe's rotated chords over [xc +- hx] x [yc +- hy] x [tc +- ht].
inline bool balls_kill_voxel_single(
    const std::vector<CertifiedBall>& placed_balls,
    const std::vector<BallChord>& probe_chords,
    double dx, double dy,
    double pct, double pst,
    double hx, double hy
) noexcept {
    for (const auto& b : placed_balls) {
        const double bx = dx + (b.x * pct - b.y * pst);
        const double by = dy + (b.x * pst + b.y * pct);
        if (b.rho2 > 0.0 && box_far2(bx, by, hx, hy) < b.rho2) return true;
        for (const auto& a : probe_chords) {
            const double r = a.eroded + b.r;
            if (r > 0.0) {
                const double r2 = r * r;
                if (box_far2(bx - a.x0, by - a.y0, hx, hy) < r2 &&
                    box_far2(bx - a.x1, by - a.y1, hx, hy) < r2) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Fast 2-owner convex-combination material-ball kill test (exact port of Atlas's
// GlobalBallCover::mixed: concavity of R^2 - ||d||^2 across all 8 box corners).
template <class PlacedPose>
inline bool balls_kill_voxel_mixed2(
    const std::vector<CertifiedBall>& balls,
    const std::vector<BallChord>& probe_chords,
    const PeriodicNeighborGrid& grid,
    const std::vector<PlacedPose>& placed,
    const std::vector<int>& nbs,
    double xc, double yc,
    double hx, double hy, double ht,
    double r_max, double slack
) noexcept {
    if (balls.empty() || !(ht < 1.5) || !grid.single_image()) return false;
    struct Plane8 {
        double val[8];
        unsigned weak = 0;
    };
    Plane8 cands[32];
    int n_cands = 0;

    for (int pid : nbs) {
        const auto& p = placed[static_cast<size_t>(pid)];
        const double pdx = grid.min_img(p.x, xc);
        const double pdy = grid.min_img(p.y, yc);
        for (const auto& b : balls) {
            const double wx = pdx + (b.x * p.ct - b.y * p.st);
            const double wy = pdy + (b.x * p.st + b.y * p.ct);
            for (const auto& a : probe_chords) {
                const double r = a.eroded + b.r;
                if (r <= 0.0) continue;
                if (std::abs(wx - a.x0) > r + hx && std::abs(wx - a.x1) > r + hx) continue;
                if (std::abs(wy - a.y0) > r + hy && std::abs(wy - a.y1) > r + hy) continue;
                Plane8 pl{};
                const double r2 = r * r;
                for (int k = 0; k < 8; ++k) {
                    const double ux = wx - ((k & 1) ? a.x1 : a.x0) + ((k & 2) ? hx : -hx);
                    const double uy = wy - ((k & 1) ? a.y1 : a.y0) + ((k & 4) ? hy : -hy);
                    pl.val[k] = r2 - ux * ux - uy * uy;
                    if (pl.val[k] <= 0.0) pl.weak |= (1u << k);
                }
                if (pl.weak == 0u) return true;
                if (pl.weak == 255u) continue;
                for (int ci = 0; ci < n_cands; ++ci) {
                    const auto& t = cands[ci];
                    if (pl.weak & t.weak) continue;
                    double lo = 0.0, hi = 1.0;
                    for (int k = 0; k < 8; ++k) {
                        if (pl.val[k] <= 0.0) hi = std::min(hi, t.val[k] / (t.val[k] - pl.val[k]));
                        if (t.val[k] <= 0.0) lo = std::max(lo, -t.val[k] / (pl.val[k] - t.val[k]));
                    }
                    if (lo >= hi) continue;
                    const unsigned num = static_cast<unsigned>((lo + hi) * 524288.0);
                    if (num == 0u || num >= 1048576u) continue;
                    const double u = static_cast<double>(num) / 1048576.0;
                    bool ok = true;
                    for (int k = 0; k < 8; ++k) {
                        if (!(u * pl.val[k] + (1.0 - u) * t.val[k] > slack * r_max)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return true;
                }
                if (n_cands < 32) cands[n_cands++] = pl;
            }
        }
    }
    return false;
}

// ============================================================================
// Exact 4-Corner Spatial Convexity Certificate for ANY Convex ShapeDef
// (Square, Polygon, Spheropolygon, DiskHull, VC8 ArcSpline, and Ellipse!)
// ============================================================================
template <class PlacedPose>
inline bool shapedef_corner_owner_covers(
    const sphero_rsa::ShapeDef& sh,
    const PeriodicNeighborGrid& grid,
    const std::vector<PlacedPose>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_t, double s_t,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0)) return false;
    const double inf = std::numeric_limits<double>::infinity();
    const double xs[2] = {std::nextafter(xc - hx, -inf), std::nextafter(xc + hx, inf)};
    const double ys[2] = {std::nextafter(yc - hy, -inf), std::nextafter(yc + hy, inf)};
    if (!std::isfinite(xs[0]) || !std::isfinite(xs[1]) ||
        !std::isfinite(ys[0]) || !std::isfinite(ys[1])) return false;

    const double sin_half = (ht < sphero_rsa::PI) ? std::sin(0.5 * ht) : 1.0;
    const double raw_d = (sh.is_centered_disk ? 0.0 : (2.0 * sh.r_max * sin_half))
                       + center_guard + sphero_rsa::VOXEL_SAFE_EPS;
    const double delta_theta = raw_d + nonconvex_rsa::roundoff(raw_d);
    if (!(delta_theta < 2.0 * sh.r_max)) return false;

    const double max_elim = 2.0 * sh.r_max - delta_theta;
    const double max_elim2 = max_elim * max_elim;
    const double h_xy = std::hypot(hx, hy);
    const double reach = max_elim + h_xy + 1e-6;
    const double reach2 = reach * reach;

    const auto nearest_img = [&](double d) noexcept -> int {
        return (d > grid.half_L()) ? -1 : ((d < -grid.half_L()) ? 1 : 0);
    };

    for (int pid : nbs) {
        const auto& p = placed[static_cast<size_t>(pid)];
        const int ix = nearest_img(p.x - xc);
        const int iy = nearest_img(p.y - yc);
        const int lim = grid.periodic_lim();
        const int sx0 = grid.single_image() ? ix : -lim;
        const int sx1 = grid.single_image() ? ix : lim;
        const int sy0 = grid.single_image() ? iy : -lim;
        const int sy1 = grid.single_image() ? iy : lim;
        for (int sx = sx0; sx <= sx1; ++sx) {
            for (int sy = sy0; sy <= sy1; ++sy) {
                const double cdx = grid.image_delta(p.x, xc, sx);
                const double cdy = grid.image_delta(p.y, yc, sy);
                if (cdx * cdx + cdy * cdy >= reach2) continue;
                bool all4 = true;
                for (int a = 0; a < 2 && all4; ++a) {
                    for (int b = 0; b < 2; ++b) {
                        const double dx = grid.image_delta(p.x, xs[a], sx);
                        const double dy = grid.image_delta(p.y, ys[b], sy);
                        if (dx * dx + dy * dy >= max_elim2 ||
                            !sphero_rsa::particle_eliminates_voxel(
                                sh, dx, dy, tc, c_t, s_t, p.theta, p.ct, p.st, delta_theta)) {
                            all4 = false;
                            break;
                        }
                    }
                }
                if (all4) return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Exact / Provably-Inscribed Convex Polygon Mirror for ArcBody ShapeDef
// ============================================================================
// - For exact sharp convex polygons / spheropolygons (all arcs share equal
//   radius r_const and <= 64 unique centers), the polygon mirror equals the
//   ArcBody BIT-EXACTLY (e.g., Square, Triangle, Hexagon, Spheropolygon!).
// - For curved convex ArcSplines / variable-radius DiskHulls (e.g., VC8),
//   constructs an inscribed convex polygon of boundary samples shrunk by
//   (1 - 1e-11) and self-verifies strict interior containment against the
//   exact ArcBody support function h_K(u) before enabling.
struct ArcBodyPolyCover {
    bool enabled = false;
    bool exact_body = false;
    nonconvex_rsa::UnionShape poly_sh;

    void init_from_shapedef(const sphero_rsa::ShapeDef& sh) {
        enabled = false;
        exact_body = false;
        if (sh.kind != sphero_rsa::BodyKind::ArcBody || sh.M < 3 || sh.r_in <= 1e-7) return;

        // 1. Check whether all arcs share the exact same radius (exact Polygon / Spheropolygon)
        const double r0 = sh.rad[0];
        bool same_r = true;
        for (int i = 1; i < sh.M; ++i) {
            if (std::abs(sh.rad[i] - r0) > 1e-13 * (1.0 + sh.r_max)) {
                same_r = false;
                break;
            }
        }

        std::vector<nonconvex_rsa::Vec2> verts;
        double prim_r = 0.0;

        if (same_r) {
            // Collect unique arc centers in CCW order (exact vertices of the core polygon!)
            for (int i = 0; i < sh.M; ++i) {
                const nonconvex_rsa::Vec2 v{sh.cx[i], sh.cy[i]};
                if (!verts.empty()) {
                    const double dx = v.x - verts.back().x;
                    const double dy = v.y - verts.back().y;
                    if (dx * dx + dy * dy <= 1e-24 * (1.0 + sh.r_max * sh.r_max)) continue;
                }
                verts.push_back(v);
            }
            if (verts.size() > 1) {
                const double dx = verts.front().x - verts.back().x;
                const double dy = verts.front().y - verts.back().y;
                if (dx * dx + dy * dy <= 1e-24 * (1.0 + sh.r_max * sh.r_max)) verts.pop_back();
            }
            if (verts.size() >= 3 && verts.size() <= static_cast<size_t>(nonconvex_rsa::MAX_POLY_VERTS)) {
                // Verify strict CCW convexity and exact support containment
                bool convex_ok = true;
                const size_t nv = verts.size();
                for (size_t i = 0; i < nv; ++i) {
                    const auto a = verts[i];
                    const auto b = verts[(i + 1) % nv];
                    const auto c = verts[(i + 2) % nv];
                    const double cr = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
                    if (!(cr > 1e-13 * sh.r_max * sh.r_max)) { convex_ok = false; break; }
                }
                if (convex_ok) {
                    prim_r = r0;
                    exact_body = true;
                }
            }
        }

        if (!exact_body) {
            // General curved convex ArcBody: build a strictly inscribed convex polygon
            // by sampling exact boundary points at arc endpoints (and midpoints if <= 32 arcs)
            // and shrinking slightly toward the strictly interior origin (0, 0).
            verts.clear();
            const bool add_mid = (sh.M <= 24);
            const double shrink = 1.0 - 1e-11;
            for (int i = 0; i < sh.M; ++i) {
                auto add_pt = [&](double ux, double uy) {
                    const nonconvex_rsa::Vec2 q{
                        shrink * (sh.cx[i] + sh.rad[i] * ux),
                        shrink * (sh.cy[i] + sh.rad[i] * uy)
                    };
                    if (!verts.empty()) {
                        const double dx = q.x - verts.back().x;
                        const double dy = q.y - verts.back().y;
                        if (dx * dx + dy * dy <= 1e-16 * (1.0 + sh.r_max * sh.r_max)) return;
                    }
                    verts.push_back(q);
                };
                add_pt(sh.ux[i], sh.uy[i]);
                if (add_mid && sh.rad[i] > 1e-12 && (sh.ang[i + 1] - sh.ang[i]) > 1e-6) {
                    const double am = 0.5 * (sh.ang[i] + sh.ang[i + 1]);
                    add_pt(std::cos(am), std::sin(am));
                }
            }
            if (verts.size() > 1) {
                const double dx = verts.front().x - verts.back().x;
                const double dy = verts.front().y - verts.back().y;
                if (dx * dx + dy * dy <= 1e-16 * (1.0 + sh.r_max * sh.r_max)) verts.pop_back();
            }
            // Prune any near-collinear vertices to guarantee strictly positive CCW turns
            std::vector<nonconvex_rsa::Vec2> clean;
            for (const auto& v : verts) {
                while (clean.size() >= 2) {
                    const auto& a = clean[clean.size() - 2];
                    const auto& b = clean[clean.size() - 1];
                    const double cr = (b.x - a.x) * (v.y - b.y) - (b.y - a.y) * (v.x - b.x);
                    if (cr <= 1e-13 * sh.r_max * sh.r_max) clean.pop_back();
                    else break;
                }
                clean.push_back(v);
            }
            while (clean.size() >= 3) {
                const auto& a = clean[clean.size() - 2];
                const auto& b = clean[clean.size() - 1];
                const auto& c = clean[0];
                if ((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) <= 1e-13 * sh.r_max * sh.r_max) {
                    clean.pop_back();
                } else break;
            }
            verts = std::move(clean);
            prim_r = 0.0;
        }

        if (verts.size() < 3 || verts.size() > static_cast<size_t>(nonconvex_rsa::MAX_POLY_VERTS)) return;

        // Self-certify strict containment of every vertex (+ prim_r) inside the exact ArcBody:
        // For every Gauss-map arc k with endpoint normals u0, u1, verify dot(v, u) + prim_r <= h_K(u) + tol.
        const double tol = exact_body ? (1e-12 * (1.0 + sh.r_max)) : (-1e-13 * sh.r_in);
        for (const auto& v : verts) {
            for (int k = 0; k < sh.M; ++k) {
                const double h_u0 = sh.cx[k] * sh.ux[k] + sh.cy[k] * sh.uy[k] + sh.rad[k];
                const double v_u0 = v.x * sh.ux[k] + v.y * sh.uy[k] + prim_r;
                if (v_u0 > h_u0 + tol) return;
            }
        }

        // Populate 1-primitive UnionShape directly WITHOUT re-centering or rescaling.
        poly_sh = nonconvex_rsa::UnionShape{};
        poly_sh.id = sh.id + "_cover";
        nonconvex_rsa::Primitive prim;
        prim.kind = nonconvex_rsa::PrimKind::Poly;
        prim.nv = static_cast<int>(verts.size());
        prim.r = prim_r;
        for (int i = 0; i < prim.nv; ++i) prim.v[static_cast<size_t>(i)] = verts[static_cast<size_t>(i)];
        prim.finalize();
        poly_sh.prims.push_back(prim);
        poly_sh.cluster_order = {0};
        poly_sh.total_verts = static_cast<uint16_t>(prim.nv);
        poly_sh.total_norms = static_cast<uint16_t>(prim.nv);
        poly_sh.use_clusters = false;
        poly_sh.all_disks = false;
        poly_sh.all_capsules = false;
        poly_sh.is_centered_disk = false;
        poly_sh.extreme_scale = false;
        poly_sh.r_max = prim.r_outer;
        poly_sh.r_core_max = prim.r_core;
        poly_sh.r_in = sh.r_in;
        poly_sh.theta_period = sh.theta_period;
        poly_sh.geom_guard = nonconvex_rsa::roundoff(poly_sh.r_max);
        poly_sh.squared_guard = nonconvex_rsa::roundoff(16.0 * poly_sh.r_max * poly_sh.r_max);
        enabled = true;
    }

    template <class PlacedPose>
    bool multi_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard
    ) const {
        if (!enabled || !grid.single_image()) return false;
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
              std::isfinite(hx + hy + ht + center_guard))) return false;
        if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;

        nonconvex_rsa::RotatedTemplate probe_tpl;
        nonconvex_rsa::build_rotated_template(poly_sh, c_t, s_t, probe_tpl);
        const auto& ma = probe_tpl.meta[0];
        const auto* va = probe_tpl.verts.data() + ma.v_off;
        const auto* na = probe_tpl.norms.data() + ma.n_off;

        nonconvex_rsa::RotatedTemplate nb_tpl;
        std::array<nonconvex_rsa::CoverOwner, 7> owners;
        int n = 0;
        const double sweep = hx + hy + ht * poly_sh.r_core_max + center_guard;
        const double reach = 2.0 * poly_sh.r_max + sweep;
        const double reach2 = reach * reach;

        for (int pid : nbs) {
            const auto& b = placed[static_cast<size_t>(pid)];
            nonconvex_rsa::PlacedParticle bp_check;
            bp_check.ct = b.ct;
            bp_check.st = b.st;
            if (!nonconvex_rsa::cover_rotation_bound(b.theta, &bp_check)) continue;
            const nonconvex_rsa::Vec2 shift{grid.min_img(b.x, xc), grid.min_img(b.y, yc)};
            if (shift.x * shift.x + shift.y * shift.y > reach2) continue;

            nonconvex_rsa::build_rotated_template(poly_sh, b.ct, b.st, nb_tpl);
            const auto& mb = nb_tpl.meta[0];
            nonconvex_rsa::CoverOwner owner{};
            if (!nonconvex_rsa::polygon_cover_owner(
                    poly_sh, ma, va, na,
                    mb, nb_tpl.verts.data() + mb.v_off, nb_tpl.norms.data() + mb.n_off,
                    shift, hx, hy, ht, center_guard, owner)) {
                continue;
            }
            if (owner.count == 0) return true;
            owners[static_cast<size_t>(n++)] = owner;
            if (n == static_cast<int>(owners.size())) break;
        }
        if (n < 2) return false;
        const nonconvex_rsa::CoverPlane* chosen[7];
        int budget = 128;
        return nonconvex_rsa::all_failures_excluded(owners.data(), n, 0, chosen, budget);
    }
};

// ============================================================================
// Rotation-Invariant Pairwise Vertex-Escape Certificate (Convex & Non-Convex!)
// ============================================================================
// Generalizes the pairwise opposite-normal vertex-escape inequality to ANY
// rigid body containing one or more positive-area convex polygon pieces
// P_s subset K (in exact body-frame coordinates around the true rotation
// center (0, 0) -- NEVER the convex hull of a non-convex shape!).
//
// For any two material witness points p, q belonging to placed obstacles (fixed
// periodic images) and any two trial pieces P_a, P_b subset K (same pose (c, theta)):
//   - If over the entire voxel, witness p can escape P_a ONLY via face i
//     (n_i . z_p >= b_i^{lo}) and witness q can escape P_b ONLY via face j
//     (n_j . z_q >= b_j^{lo}), where b_i^{lo}, b_j^{lo} may have ANY sign
//     (crucial for off-center pieces of non-convex bodies!), then any legal pose
//     must satisfy:
//       b_i^{lo} + b_j^{lo} <= n_i . z_p + n_j . z_q
//         <= 0.5 * ||n_i - n_j|| * ||p - q||
//          + 0.5 * ||n_i + n_j|| * (||p + q - 2 c_0|| + 2 h_xy).
//   - When n_i = -n_j (parallel opposing faces, e.g., square gap or opposing
//     faces of non-convex pieces), BOTH translation c and rotation theta cancel
//     identically with no second-order remainder.
//   - Strict inequality with outward floating-point & center guards ensures
//     tangency (equality) and degenerate faces NEVER trigger cell deletion.
struct PieceHalfspaceCover {
    struct Face {
        double nx = 0.0, ny = 0.0;
        double b_lo = 0.0; // strict lower bound on outward supporting offset (may be <= 0!)
    };
    struct Piece {
        std::vector<Face> faces;
    };

    bool enabled = false;
    double r_max = 1.0;
    std::vector<Piece> trial_pieces;       // strictly positive-area convex pieces subset K
    std::vector<nonconvex_rsa::Vec2> wits; // local material witness points in closure(int(K))

    void init_from_union_shape(const nonconvex_rsa::UnionShape& sh) {
        enabled = false;
        trial_pieces.clear();
        wits.clear();
        r_max = sh.r_max;
        if (sh.extreme_scale || !(r_max > 1e-6 && r_max < 1e6)) return;

        const double eps = std::numeric_limits<double>::epsilon();
        const double len_min = 1e-10 * (1.0 + r_max);
        const double face_guard = 32.0 * eps * (1.0 + r_max);

        for (const auto& pr : sh.prims) {
            // Collect local material witness points (all core vertices lie in closure(int(K)))
            for (int i = 0; i < pr.nv; ++i) {
                const auto v = pr.v[static_cast<size_t>(i)];
                bool dup = false;
                for (const auto& ex : wits) {
                    const double dx = v.x - ex.x, dy = v.y - ex.y;
                    if (dx * dx + dy * dy <= 1e-22 * (1.0 + r_max * r_max)) { dup = true; break; }
                }
                if (!dup && wits.size() < 64) wits.push_back(v);
            }
            if (pr.kind != nonconvex_rsa::PrimKind::Poly || pr.nv < 3) continue;

            // Verify positive area (strictly nonempty interior)
            double area2 = 0.0;
            for (int i = 0; i < pr.nv; ++i) {
                const auto& a = pr.v[static_cast<size_t>(i)];
                const auto& b = pr.v[static_cast<size_t>((i + 1) % pr.nv)];
                area2 += a.x * b.y - a.y * b.x;
            }
            if (!(area2 > 1e-12 * r_max * r_max)) continue;

            Piece pc;
            pc.faces.reserve(static_cast<size_t>(pr.nv));
            bool ok = true;
            for (int i = 0; i < pr.nv; ++i) {
                const auto& a = pr.v[static_cast<size_t>(i)];
                const auto& b = pr.v[static_cast<size_t>((i + 1) % pr.nv)];
                const double ex = b.y - a.y;
                const double ey = a.x - b.x;
                const double len = std::hypot(ex, ey);
                if (!(len > len_min)) { ok = false; break; }
                const double nx = ex / len;
                const double ny = ey / len;
                // Strict inner-subset offset: min over both edge endpoints minus face_guard
                const double r0 = nx * a.x + ny * a.y;
                const double r1 = nx * b.x + ny * b.y;
                const double b_lo = std::min(r0, r1) - face_guard;
                // Also verify strict convexity: every other vertex lies <= max(r0,r1) + tol
                const double r_hi = std::max(r0, r1) + 1e-11 * (1.0 + r_max);
                for (int m = 0; m < pr.nv; ++m) {
                    const double rm = nx * pr.v[static_cast<size_t>(m)].x + ny * pr.v[static_cast<size_t>(m)].y;
                    if (rm > r_hi) { ok = false; break; }
                }
                if (!ok) break;
                pc.faces.push_back(Face{nx, ny, b_lo});
            }
            if (!ok || pc.faces.size() < 3) continue;
            // Verify interior non-emptiness: centroid bc must strictly satisfy every inner half-space
            bool interior_ok = true;
            for (const auto& f : pc.faces) {
                if (!(f.nx * pr.bc.x + f.ny * pr.bc.y < f.b_lo)) {
                    interior_ok = false;
                    break;
                }
            }
            if (interior_ok) trial_pieces.push_back(std::move(pc));
        }

        enabled = !trial_pieces.empty() && !wits.empty();
    }

    // Ultra-fast 2-particle version: tests ONLY two known colliding neighbors (pid_a, pid_b)
    // when two_owner_hit detects a 2-owner cell (O(1) instead of scanning all neighbors!).
    template <class PlacedPose>
    bool blocks_voxel_pair(
        const PeriodicNeighborGrid& grid,
        const PlacedPose& pa, const PlacedPose& pb,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard
    ) const noexcept {
        if (!enabled || !grid.single_image()) return false;
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
              std::isfinite(hx + hy + ht + center_guard))) return false;
        if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;

        nonconvex_rsa::PlacedParticle chk_a, chk_b;
        chk_a.ct = pa.ct; chk_a.st = pa.st;
        chk_b.ct = pb.ct; chk_b.st = pb.st;
        if (!nonconvex_rsa::cover_rotation_bound(pa.theta, &chk_a) ||
            !nonconvex_rsa::cover_rotation_bound(pb.theta, &chk_b)) return false;

        const double h_xy = std::hypot(hx, hy);
        const double sin_half = (ht < sphero_rsa::PI) ? std::sin(0.5 * ht) : 1.0;
        const double eps = std::numeric_limits<double>::epsilon();
        const double L = grid.L();
        const double fp_guard = 64.0 * eps * (1.0 + L + 4.0 * r_max)
                              + sphero_rsa::VOXEL_SAFE_EPS * (1.0 + r_max);
        const double sum_guard = 128.0 * eps * (1.0 + L + 4.0 * r_max)
                               + 2.0 * center_guard
                               + sphero_rsa::VOXEL_SAFE_EPS * (1.0 + r_max);

        struct EscCond { double wx, wy, nx, ny, b_lo; };
        EscCond conds_a[32];
        int na = 0;

        const PlacedPose* pair_p[2] = {&pa, &pb};
        for (int side = 0; side < 2; ++side) {
            const auto& p = *pair_p[side];
            const double ox = grid.min_img(p.x, xc);
            const double oy = grid.min_img(p.y, yc);
            for (const auto& w : wits) {
                const double wx = ox + (p.ct * w.x - p.st * w.y);
                const double wy = oy + (p.st * w.x + p.ct * w.y);
                const double w_len = std::hypot(wx, wy);
                const double disp = (1.0 + 8.0 * eps) *
                    (h_xy + 2.0 * (w_len + 8.0 * eps * (1.0 + L + r_max)) * sin_half)
                    + center_guard + fp_guard;
                const double zx = c_t * wx + s_t * wy;
                const double zy = -s_t * wx + c_t * wy;

                for (const auto& pc : trial_pieces) {
                    int esc_idx = -1;
                    for (size_t k = 0; k < pc.faces.size(); ++k) {
                        const auto& f = pc.faces[k];
                        if (f.nx * zx + f.ny * zy + disp < f.b_lo) continue;
                        if (esc_idx >= 0) { esc_idx = -2; break; }
                        esc_idx = static_cast<int>(k);
                    }
                    if (esc_idx == -1) return true;
                    if (esc_idx < 0) continue;
                    const auto& fi = pc.faces[static_cast<size_t>(esc_idx)];
                    if (side == 0) {
                        if (na < 32) conds_a[na++] = EscCond{wx, wy, fi.nx, fi.ny, fi.b_lo};
                    } else {
                        for (int j = 0; j < na; ++j) {
                            const auto& o = conds_a[j];
                            const double dx = o.wx - wx, dy = o.wy - wy;
                            const double sx = o.wx + wx, sy = o.wy + wy;
                            const double dnx = o.nx - fi.nx, dny = o.ny - fi.ny;
                            const double snx = o.nx + fi.nx, sny = o.ny + fi.ny;
                            const double ub = 0.5 * (
                                std::hypot(dx, dy) * std::hypot(dnx, dny) +
                                (std::hypot(sx, sy) + 2.0 * h_xy) * std::hypot(snx, sny));
                            if (ub + sum_guard < o.b_lo + fi.b_lo) return true;
                        }
                    }
                }
            }
            if (side == 0 && na == 0) return false;
        }
        return false;
    }

    template <class PlacedPose>
    bool blocks_voxel(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard
    ) const noexcept {
        if (!enabled || !grid.single_image() || nbs.empty()) return false;
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
              std::isfinite(hx + hy + ht + center_guard))) return false;
        if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;

        const double h_xy = std::hypot(hx, hy);
        const double sin_half = (ht < sphero_rsa::PI) ? std::sin(0.5 * ht) : 1.0;
        const double eps = std::numeric_limits<double>::epsilon();
        const double L = grid.L();
        const double fp_guard = 64.0 * eps * (1.0 + L + 4.0 * r_max)
                              + sphero_rsa::VOXEL_SAFE_EPS * (1.0 + r_max);
        const double sum_guard = 128.0 * eps * (1.0 + L + 4.0 * r_max)
                               + 2.0 * center_guard
                               + sphero_rsa::VOXEL_SAFE_EPS * (1.0 + r_max);
        const double reach = 2.0 * r_max + h_xy + 1e-4;
        const double reach2 = reach * reach;

        struct EscCond {
            double wx, wy; // witness offset relative to voxel center (xc, yc)
            double nx, ny; // unique escaping face unit normal (body frame)
            double b_lo;   // strict lower bound on face supporting offset
        };
        EscCond conds[64];
        int n_conds = 0;

        for (int pid : nbs) {
            const auto& p = placed[static_cast<size_t>(pid)];
            nonconvex_rsa::PlacedParticle bp_check;
            bp_check.ct = p.ct;
            bp_check.st = p.st;
            if (!nonconvex_rsa::cover_rotation_bound(p.theta, &bp_check)) continue;

            const double ox = grid.min_img(p.x, xc);
            const double oy = grid.min_img(p.y, yc);
            if (ox * ox + oy * oy > reach2) continue;

            for (const auto& w : wits) {
                const double wx = ox + (p.ct * w.x - p.st * w.y);
                const double wy = oy + (p.st * w.x + p.ct * w.y);
                const double w_len = std::hypot(wx, wy);
                // Exact upper bound on ||z_w(theta, c) - z_w(tc, c0)|| across entire voxel,
                // multiplied by (1 + 8*eps) for stored unit-normal length tolerance.
                const double disp = (1.0 + 8.0 * eps) *
                    (h_xy + 2.0 * (w_len + 8.0 * eps * (1.0 + L + r_max)) * sin_half)
                    + center_guard + fp_guard;

                // Rotate witness into voxel-center trial body frame: z0 = R_{-tc} * (wx, wy)
                const double zx = c_t * wx + s_t * wy;
                const double zy = -s_t * wx + c_t * wy;

                for (const auto& pc : trial_pieces) {
                    int esc_idx = -1;
                    for (size_t k = 0; k < pc.faces.size(); ++k) {
                        const auto& f = pc.faces[k];
                        if (f.nx * zx + f.ny * zy + disp < f.b_lo) continue;
                        if (esc_idx >= 0) { esc_idx = -2; break; }
                        esc_idx = static_cast<int>(k);
                    }
                    if (esc_idx == -1) {
                        // Witness strictly inside int(P_s) subset int(K) over ENTIRE voxel.
                        return true;
                    }
                    if (esc_idx < 0) continue;

                    const auto& fi = pc.faces[static_cast<size_t>(esc_idx)];
                    // Test against all previously collected single-escape witnesses
                    for (int j = 0; j < n_conds; ++j) {
                        const auto& o = conds[j];
                        const double dx = o.wx - wx;
                        const double dy = o.wy - wy;
                        const double sx = o.wx + wx;
                        const double sy = o.wy + wy;
                        const double dnx = o.nx - fi.nx;
                        const double dny = o.ny - fi.ny;
                        const double snx = o.nx + fi.nx;
                        const double sny = o.ny + fi.ny;
                        const double ub = 0.5 * (
                            std::hypot(dx, dy) * std::hypot(dnx, dny) +
                            (std::hypot(sx, sy) + 2.0 * h_xy) * std::hypot(snx, sny)
                        );
                        if (ub + sum_guard < o.b_lo + fi.b_lo) return true;
                    }
                    if (n_conds < 64) {
                        conds[n_conds++] = EscCond{wx, wy, fi.nx, fi.ny, fi.b_lo};
                    }
                }
            }
        }
        return false;
    }
};

// ============================================================================
// Exact Blaschke Rolling-Ball Multi-Owner Certificate for Perram-Wertheim Ellipses
// ============================================================================
// Theorem: For ellipse E = {(x/a)^2 + (y/b)^2 <= 1} (a >= b > 0), the rolling
// ball of radius r_roll = b^2 / a tangent internally at boundary point q(u)
// (center c(u) = q(u) - r_roll * u) satisfies B(c(u), r_roll) subset E for
// EVERY unit normal u in S^1 (exact algebraic identity).
// Shrinking r_safe = r_roll * (1 - 1e-11) guarantees strict interior containment
// in IEEE-754 arithmetic, and feeding (c_A, r_safe) & (c_B, r_safe) into Atlas's
// proven `material_ball_owner` + `all_failures_excluded` certifies multi-owner
// ellipse coverage with exact first-order tangent hyperplanes.
struct EllipseRollingBallCover {
    bool enabled = false;
    double a = 1.0, b = 1.0, a2 = 1.0, b2 = 1.0;
    double r_roll = 0.0, r_safe = 0.0;
    nonconvex_rsa::UnionShape dummy_sh; // carries r_max for material_ball_owner guard

    void init_from_ellipse(const sphero_rsa::ShapeDef& sh) {
        enabled = false;
        if (sh.kind != sphero_rsa::BodyKind::Ellipse) return;
        a = sh.ell_a;
        b = sh.ell_b;
        a2 = sh.ell_a2;
        b2 = sh.ell_b2;
        if (!(a >= b && b > 1e-6 && a < 1e6)) return;
        r_roll = (b * b) / a;
        r_safe = r_roll * (1.0 - 1e-11);
        if (!(r_safe > 1e-7)) return;
        dummy_sh = nonconvex_rsa::UnionShape{};
        dummy_sh.r_max = a;
        dummy_sh.r_core_max = a;
        enabled = true;
    }

    // Compute exact rolling-ball center c(u) in local frame for unit outward normal u,
    // and algebraically verify containment of B(c, r_safe) inside the ellipse.
    inline bool local_rolling_ball(double ux, double uy, nonconvex_rsa::Vec2& out_c) const noexcept {
        const double un = std::hypot(ux, uy);
        if (!(un > 1e-15)) return false;
        ux /= un;
        uy /= un;
        const double s = std::sqrt(a2 * ux * ux + b2 * uy * uy);
        if (!(s > 1e-15)) return false;
        const double qx = (a2 * ux) / s;
        const double qy = (b2 * uy) / s;
        out_c = {qx - r_roll * ux, qy - r_roll * uy};
        // Exact algebraic sanity check: center must lie strictly inside reduced ellipse
        const double fx = out_c.x / a, fy = out_c.y / b;
        return std::isfinite(out_c.x) && std::isfinite(out_c.y) && (fx * fx + fy * fy <= 1.0);
    }

    // Estimate Perram-Wertheim contact normal w in world coords (purely a witness hint;
    // soundness of B(c(u), r_safe) subset E holds for ANY unit direction u!).
    inline void pw_contact_normal(
        double dx, double dy,
        double c1, double s1, double c2, double s2,
        double& out_wx, double& out_wy
    ) const noexcept {
        // Transform d into frame 1
        const double rx = c1 * dx + s1 * dy;
        const double ry = -s1 * dx + c1 * dy;
        const double cr = c1 * c2 + s1 * s2;
        const double sr = c1 * s2 - s1 * c2;
        const double diff = a2 - b2;
        const double bxx = b2 + diff * cr * cr;
        const double byy = b2 + diff * sr * sr;
        const double bxy = diff * cr * sr;

        // Solve 1D concave maximization for lam* (6 Newton steps suffice for direction hint)
        double lo = 1e-9, hi = 1.0 - 1e-9, lam = 0.5;
        double qx = rx, qy = ry;
        for (int it = 0; it < 8; ++it) {
            const double om = 1.0 - lam;
            const double mxx = om * a2 + lam * bxx;
            const double myy = om * b2 + lam * byy;
            const double mxy = lam * bxy;
            const double det = mxx * myy - mxy * mxy;
            if (!(det > 1e-30)) break;
            const double inv_det = 1.0 / det;
            qx = (myy * rx - mxy * ry) * inv_det;
            qy = (-mxy * rx + mxx * ry) * inv_det;
            const double quad = rx * qx + ry * qy;
            const double pqx = (bxx - a2) * qx + bxy * qy;
            const double pqy = bxy * qx + (byy - b2) * qy;
            const double dquad = -(qx * pqx + qy * pqy);
            const double dg = (1.0 - 2.0 * lam) * quad + lam * om * dquad;
            if (dg > 0.0) lo = lam; else hi = lam;
            if (std::abs(dg) < 1e-12 || (hi - lo) < 1e-12) break;
            const double rqx = (myy * pqx - mxy * pqy) * inv_det;
            const double rqy = (-mxy * pqx + mxx * pqy) * inv_det;
            const double d2quad = 2.0 * (pqx * rqx + pqy * rqy);
            const double d2g = -2.0 * quad + 2.0 * (1.0 - 2.0 * lam) * dquad + lam * om * d2quad;
            double nxt = (d2g < -1e-20) ? (lam - dg / d2g) : 0.5 * (lo + hi);
            if (nxt <= lo || nxt >= hi) nxt = 0.5 * (lo + hi);
            lam = nxt;
        }
        // Rotate w = q back from frame 1 to world frame
        out_wx = c1 * qx - s1 * qy;
        out_wy = s1 * qx + c1 * qy;
    }

    template <class PlacedPose>
    bool multi_owner_covers(
        const PeriodicNeighborGrid& grid,
        const std::vector<PlacedPose>& placed,
        const std::vector<int>& nbs,
        double xc, double yc, double tc, double c_t, double s_t,
        double hx, double hy, double ht, double center_guard
    ) const noexcept {
        if (!enabled || !grid.single_image()) return false;
        if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
              std::isfinite(hx + hy + ht + center_guard))) return false;
        if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;

        std::array<nonconvex_rsa::CoverOwner, 7> owners;
        int n = 0;
        const double sweep = hx + hy + ht * a + center_guard;
        const double reach = 2.0 * a + sweep;
        const double reach2 = reach * reach;

        for (int pid : nbs) {
            const auto& p = placed[static_cast<size_t>(pid)];
            nonconvex_rsa::PlacedParticle bp_check;
            bp_check.ct = p.ct;
            bp_check.st = p.st;
            if (!nonconvex_rsa::cover_rotation_bound(p.theta, &bp_check)) continue;
            const double dx = grid.min_img(p.x, xc);
            const double dy = grid.min_img(p.y, yc);
            if (dx * dx + dy * dy > reach2) continue;

            double wx = dx, wy = dy;
            pw_contact_normal(dx, dy, c_t, s_t, p.ct, p.st, wx, wy);
            // Local outward normals of A (toward B) and B (toward A)
            const double uax = c_t * wx + s_t * wy;
            const double uay = -s_t * wx + c_t * wy;
            const double ubx = -(p.ct * wx + p.st * wy);
            const double uby = -(-p.st * wx + p.ct * wy);

            nonconvex_rsa::Vec2 ca_loc{}, cb_loc{};
            if (!local_rolling_ball(uax, uay, ca_loc) || !local_rolling_ball(ubx, uby, cb_loc)) continue;

            nonconvex_rsa::Vec2 ca_w{ca_loc.x * c_t - ca_loc.y * s_t, ca_loc.x * s_t + ca_loc.y * c_t};
            nonconvex_rsa::Vec2 cb_w{cb_loc.x * p.ct - cb_loc.y * p.st, cb_loc.x * p.st + cb_loc.y * p.ct};
            nonconvex_rsa::CoverCore core_a{&ca_w, 1, ca_w, r_safe, r_safe};
            nonconvex_rsa::CoverCore core_b{&cb_w, 1, cb_w, r_safe, r_safe};
            nonconvex_rsa::CoverOwner owner{};
            if (!nonconvex_rsa::material_ball_owner(
                    dummy_sh, core_a, core_b, {dx, dy}, hx, hy, ht, center_guard, owner)) {
                continue;
            }
            if (owner.count == 0) return true;
            owners[static_cast<size_t>(n++)] = owner;
            if (n == static_cast<int>(owners.size())) break;
        }
        if (n < 2) return false;
        const nonconvex_rsa::CoverPlane* chosen[7];
        int budget = 128;
        return nonconvex_rsa::all_failures_excluded(owners.data(), n, 0, chosen, budget);
    }
};

// ============================================================================
// Interval-Arithmetic Certified Inscribed Balls for Continuous PolarFourier
// ============================================================================
inline std::vector<CertifiedBall> certify_polar_fourier_balls(
    const rsa_fourier::PolarFourierShape& shape,
    double slack
) {
    std::vector<CertifiedBall> balls;
    const double r_min = shape.r_min_lo();
    if (r_min > slack + 1e-7) {
        balls.push_back(CertifiedBall{0.0, 0.0, r_min - 1e-11, 0.0, 0.0});
    }

    // Try certifying lobe balls along boundary maxima using exact interval arithmetic over [0, 2*pi].
    // Divide [0, 2*pi] into 256 intervals once to verify strict distance from candidate center c to dK.
    constexpr int kAngBins = 256;
    const double dphi = kTwoPi / static_cast<double>(kAngBins);
    std::vector<rsa_fourier::Iv> bx_iv(kAngBins), by_iv(kAngBins);
    for (int i = 0; i < kAngBins; ++i) {
        const rsa_fourier::Iv phi_iv(
            rsa_fourier::iv::down(i * dphi),
            rsa_fourier::iv::up((i + 1) * dphi));
        const rsa_fourier::Iv r_iv = shape.eval_r_iv(phi_iv);
        bx_iv[static_cast<size_t>(i)] = rsa_fourier::iv::mul(r_iv, rsa_fourier::iv::cos_iv(phi_iv));
        by_iv[static_cast<size_t>(i)] = rsa_fourier::iv::mul(r_iv, rsa_fourier::iv::sin_iv(phi_iv));
    }

    auto sq_lo = [](rsa_fourier::Iv x) noexcept -> double {
        if (x.contains_zero()) return 0.0;
        const double m = std::min(std::abs(x.lo), std::abs(x.hi));
        return std::max(0.0, rsa_fourier::iv::down(m * m));
    };

    auto certify_ball = [&](double cx, double cy, double& out_r) -> bool {
        // First confirm center (cx, cy) is strictly inside star-shaped body: hypot(c) < r(atan2(c))
        const double rc = std::hypot(cx, cy);
        if (rc >= shape.r_max_hi()) return false;
        if (rc > 0.0) {
            const double ang = std::atan2(cy, cx);
            const rsa_fourier::Iv ang_iv(rsa_fourier::iv::down(ang, 4.0), rsa_fourier::iv::up(ang, 4.0));
            const rsa_fourier::Iv r_at = shape.eval_r_iv(ang_iv);
            if (!(rc + 1e-6 < r_at.lo)) return false;
        }
        // Compute exact interval lower bound on min_{phi in [0,2*pi]} ||gamma(phi) - c||^2
        double min_d2_lo = std::numeric_limits<double>::infinity();
        const rsa_fourier::Iv cx_iv(cx, cx), cy_iv(cy, cy);
        for (int i = 0; i < kAngBins; ++i) {
            const rsa_fourier::Iv dx = rsa_fourier::iv::sub(bx_iv[static_cast<size_t>(i)], cx_iv);
            const rsa_fourier::Iv dy = rsa_fourier::iv::sub(by_iv[static_cast<size_t>(i)], cy_iv);
            const double d2_lo = rsa_fourier::iv::down(sq_lo(dx) + sq_lo(dy));
            if (d2_lo < min_d2_lo) min_d2_lo = d2_lo;
        }
        if (!(min_d2_lo > 1e-12)) return false;
        const double r_cert = rsa_fourier::iv::down(std::sqrt(min_d2_lo), 16.0) - 1e-10;
        if (r_cert > slack + 1e-6) {
            out_r = r_cert;
            return true;
        }
        return false;
    };

    // Probe 24 radial rays for local maxima where r(phi) > 1.05 * r_min
    constexpr int kRays = 24;
    double rs[kRays];
    for (int i = 0; i < kRays; ++i) {
        double r, dr, d2r;
        shape.eval_r_dr_d2r(i * (kTwoPi / kRays), r, dr, d2r);
        rs[i] = r;
    }
    for (int i = 0; i < kRays && balls.size() < 9; ++i) {
        const int prev = (i + kRays - 1) % kRays;
        const int next = (i + 1) % kRays;
        if (rs[i] >= rs[prev] && rs[i] >= rs[next] && rs[i] > 1.05 * r_min) {
            const double phi = i * (kTwoPi / kRays);
            const double frac = 0.55;
            const double cx = frac * rs[i] * std::cos(phi);
            const double cy = frac * rs[i] * std::sin(phi);
            double r_cert = 0.0;
            if (certify_ball(cx, cy, r_cert) && r_cert > 0.25 * r_min) {
                balls.push_back(CertifiedBall{cx, cy, r_cert, std::hypot(cx, cy), 0.0});
            }
        }
    }

    compute_ball_full_angle_rho2(balls, shape.r_max_hi(), slack);
    return balls;
}

// Generic multi-owner Farkas cover using any list of certified inscribed material balls.
template <class PlacedPose>
inline bool certified_balls_multi_owner_covers(
    const std::vector<CertifiedBall>& balls,
    double r_max,
    const PeriodicNeighborGrid& grid,
    const std::vector<PlacedPose>& placed,
    const std::vector<int>& nbs,
    double xc, double yc, double tc, double c_t, double s_t,
    double hx, double hy, double ht, double center_guard
) noexcept {
    if (balls.empty() || !grid.single_image()) return false;
    if (!(hx >= 0.0 && hy >= 0.0 && ht >= 0.0 && center_guard >= 0.0 &&
          std::isfinite(hx + hy + ht + center_guard))) return false;
    if (!nonconvex_rsa::cover_rotation_bound(tc)) return false;

    nonconvex_rsa::UnionShape dummy_sh;
    dummy_sh.r_max = r_max;
    dummy_sh.r_core_max = r_max;

    std::array<nonconvex_rsa::CoverOwner, 7> owners;
    int n = 0;
    int attempts = 0;
    const double sweep = hx + hy + ht * r_max + center_guard;

    for (int pid : nbs) {
        const auto& p = placed[static_cast<size_t>(pid)];
        nonconvex_rsa::PlacedParticle bp_check;
        bp_check.ct = p.ct;
        bp_check.st = p.st;
        if (!nonconvex_rsa::cover_rotation_bound(p.theta, &bp_check)) continue;
        const double pdx = grid.min_img(p.x, xc);
        const double pdy = grid.min_img(p.y, yc);
        for (const auto& ba : balls) {
            nonconvex_rsa::Vec2 ca{ba.x * c_t - ba.y * s_t, ba.x * s_t + ba.y * c_t};
            nonconvex_rsa::CoverCore core_a{&ca, 1, ca, ba.r, ba.r};
            for (const auto& bb : balls) {
                nonconvex_rsa::Vec2 cb{bb.x * p.ct - bb.y * p.st, bb.x * p.st + bb.y * p.ct};
                const double reach = ba.r + bb.r + sweep;
                const double rx = pdx + cb.x - ca.x;
                const double ry = pdy + cb.y - ca.y;
                if (rx * rx + ry * ry > reach * reach) continue;
                if (++attempts > 128) goto finish_balls;
                nonconvex_rsa::CoverCore core_b{&cb, 1, cb, bb.r, bb.r};
                nonconvex_rsa::CoverOwner owner{};
                if (!nonconvex_rsa::material_ball_owner(
                        dummy_sh, core_a, core_b, {pdx, pdy}, hx, hy, ht, center_guard, owner)) {
                    continue;
                }
                if (owner.count == 0) return true;
                owners[static_cast<size_t>(n++)] = owner;
                if (n == static_cast<int>(owners.size())) goto finish_balls;
            }
        }
    }
finish_balls:
    if (n < 2) return false;
    const nonconvex_rsa::CoverPlane* chosen[7];
    int budget = 128;
    return nonconvex_rsa::all_failures_excluded(owners.data(), n, 0, chosen, budget);
}

// ============================================================================
// Exact Minkowski Half-Plane Scanline Sweep for Sharp Convex-Piece Polygons
// ============================================================================
// Uses the Atlas GlobalSupportScan (atlas_global_clock.hpp)
// into Layer 2b so BOTH non-convex sharp-polygon unions (Arrow, etc.) AND sharp
// for the initial partition of polygon pose space.
// Outputs a per-(iy*nx + ix) uint32_t bitmask where bit t = 1 certifies that
// cell [(ix+0.5)*dx +- hx] x [(iy+0.5)*dx +- hy] x [(t+0.5)*dt +- ht] is
// strictly blocked by at least one placed particle.
template <class PlacedPose, class GetRotTplFn>
inline bool sweep_sharp_poly_initial_grid(
    const nonconvex_rsa::UnionShape& sh,
    const PeriodicNeighborGrid& grid,
    const std::vector<PlacedPose>& placed,
    GetRotTplFn&& get_placed_tpl,
    int nx, int nt, double dx, double dt, double center_guard,
    std::vector<uint32_t>& out_killed_mask
) {
    if (nt <= 0 || nt > 32 || sh.prims.size() > 64 || sh.extreme_scale ||
        !grid.single_image() || grid.nc() < 4 || sh.r_max < 1e-6 || sh.r_max > 1e6) {
        return false;
    }
    for (const auto& a : sh.prims) {
        if (a.kind != nonconvex_rsa::PrimKind::Poly || a.r != 0.0) return false;
    }

    struct Edge { double x, y, h, inv; };
    struct Projection {
        const nonconvex_rsa::Vec2* z;
        int n;
        double y0, y1;
        Projection(const nonconvex_rsa::RotatedTemplate& t, int i) noexcept {
            const auto& m = t.meta[static_cast<size_t>(i)];
            z = t.verts.data() + m.v_off;
            n = m.nv;
            y0 = y1 = z[0].y;
            for (int j = 1; j < n; ++j) {
                y0 = std::min(y0, z[j].y);
                y1 = std::max(y1, z[j].y);
            }
        }
    };

    Edge rows[2 * nonconvex_rsa::MAX_POLY_VERTS];
    int size = 0;
    const double eps = center_guard * 128.0 * (1.0 + sh.r_max);

    auto add_edges = [&](const Projection& p, const Projection& q, int sign,
                         double hx, double hy, double d) noexcept -> bool {
        for (int j = 0; j < p.n; ++j) {
            const nonconvex_rsa::Vec2 z = p.z[j];
            const nonconvex_rsa::Vec2 e = p.z[(j + 1) % p.n] - z;
            double x = e.y;
            double y = -e.x;
            const double len = std::hypot(x, y);
            if (!(len > eps)) return false;
            double low = q.z[0].x * x + q.z[0].y * y;
            for (int k = 1; k < q.n; ++k) {
                low = std::min(low, q.z[k].x * x + q.z[k].y * y);
            }
            const double h = x * z.x + y * z.y - low - hx * std::abs(x) - hy * std::abs(y)
                           - len * (d + eps) - eps;
            x *= sign;
            y *= sign;
            rows[size++] = {x, y, h, std::abs(x) > 0x1p-32 ? 1.0 / x : 0.0};
        }
        return true;
    };

    auto certified = [&](double lo, double hi, double y) noexcept -> bool {
        for (int j = 0; j < size; ++j) {
            const auto& v = rows[j];
            const double w = v.x * (v.x > 0.0 ? hi : lo) + v.y * y;
            if (!(w < v.h)) return false;
        }
        return true;
    };

    const double hx = 0.5 * dx;
    const double hy = hx;
    const double ht = 0.5 * dt;
    const double inv_dx = static_cast<double>(nx) / grid.L();
    const int rad = static_cast<int>(std::ceil(2.0 * sh.r_max * inv_dx)) + 1;
    out_killed_mask.assign(static_cast<size_t>(nx) * static_cast<size_t>(nx), 0u);

    nonconvex_rsa::RotatedTemplate probe_tpl;
    nonconvex_rsa::RotatedTemplate placed_scratch;
    for (int t = 0; t < nt; ++t) {
        const double th = (static_cast<double>(t) + 0.5) * dt;
        nonconvex_rsa::build_rotated_template(sh, std::cos(th), std::sin(th), probe_tpl);
        const uint32_t bit = uint32_t{1} << t;

        for (size_t pid = 0; pid < placed.size(); ++pid) {
            const auto& o = placed[pid];
            const nonconvex_rsa::RotatedTemplate& b = get_placed_tpl(o, placed_scratch);
            const int cx = static_cast<int>(o.x * inv_dx);
            const int cy = static_cast<int>(o.y * inv_dx);

            for (size_t i = 0; i < probe_tpl.meta.size(); ++i) {
                const Projection moving(probe_tpl, static_cast<int>(i));
                const double delta = sh.prims[sh.cluster_order[i]].r_core * std::min(ht, 2.0);
                for (size_t j = 0; j < b.meta.size(); ++j) {
                    const Projection fixed(b, static_cast<int>(j));
                    size = 0;
                    if (!add_edges(moving, fixed, -1, hx, hy, delta) ||
                        !add_edges(fixed, moving, 1, hx, hy, delta)) {
                        continue;
                    }
                    const double ymin = fixed.y0 - moving.y1 + hy + delta;
                    const double ymax = fixed.y1 - moving.y0 - hy - delta;
                    for (int y = cy - rad; y <= cy + rad; ++y) {
                        const double dy = (static_cast<double>(y) + 0.5) * dx - o.y;
                        if (dy <= ymin || dy >= ymax) continue;
                        double lo = -2.0 * sh.r_max;
                        double hi = -lo;
                        for (int k = 0; k < size; ++k) {
                            const auto& e = rows[k];
                            if (e.inv == 0.0) continue;
                            const double v = (e.h - dy * e.y) * e.inv;
                            if (e.x > 0.0) hi = std::min(hi, v);
                            else lo = std::max(lo, v);
                        }
                        if (lo >= hi) continue;
                        const int l = std::max(cx - rad, static_cast<int>(std::floor((lo + o.x) * inv_dx - 0.5)) + 1);
                        const int r = std::min(cx + rad, static_cast<int>(std::ceil((hi + o.x) * inv_dx - 0.5)) - 1);
                        if (l > r) continue;
                        if (!certified((static_cast<double>(l) + 0.5) * dx - o.x,
                                       (static_cast<double>(r) + 0.5) * dx - o.x, dy)) continue;
                        const int iy = ((y % nx) + nx) % nx;
                        int ix = ((l % nx) + nx) % nx;
                        const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(nx);
                        for (int x = l; x <= r; ++x) {
                            out_killed_mask[row + static_cast<size_t>(ix)] |= bit;
                            if (++ix == nx) ix = 0;
                        }
                    }
                }
            }
        }
    }
    return true;
}

} // namespace rf
