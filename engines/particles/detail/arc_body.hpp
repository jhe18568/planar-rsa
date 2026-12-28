#pragma once

#include "limits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sphero_rsa {

// ============================================================================
// 2D Geometry Primitives & ConvexArcBody
// ============================================================================

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline Vec2 operator*(Vec2 a, double s) noexcept { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y); }

inline double wrap_angle_0_2pi(double a) noexcept {
    double r = std::fmod(a, TWO_PI);
    if (r < 0.0) r += TWO_PI;
    if (r >= TWO_PI) r = 0.0;
    return r;
}

struct ArcPiece {
    double cx = 0.0;
    double cy = 0.0;
    double R = 0.0;        // >= 0 (0 = sharp vertex, >0 = circular arc)
    double a0 = 0.0;       // start normal angle in [0, 2*pi)
    double a1 = 0.0;       // end normal angle in (0, 2*pi], with a1 - a0 <= pi/2
    double u0x = 1.0, u0y = 0.0; // (cos a0, sin a0)
    double u1x = 1.0, u1y = 0.0; // (cos a1, sin a1)
};

enum class BodyKind {
    ArcBody,
    Ellipse
};

struct ShapeDef {
    std::string id;
    BodyKind kind = BodyKind::ArcBody;
    double area = 1.0;
    double perimeter = 0.0;
    double vex_exact = 4.0;
    double r_max = 1.0;        // exact circumradius around centroid (0,0)
    double r_in = 0.5;         // exact inradius around centroid (0,0)
    double theta_period = TWO_PI; // provably exact rotational period (2*pi by default)
    bool is_centered_disk = false; // true iff exact disk centered at (0,0)

    // For ArcBody: M pieces partitioning [0, 2*pi] starting strictly at a0=0, ending at a1=2*pi
    // Every piece has angular width <= pi/2 + 1e-12.
    static constexpr int MAX_ARCS = 128;
    std::vector<ArcPiece> arcs;
    // Fast flat arrays for hot collision / PD loop
    int M = 0;
    std::array<double, MAX_ARCS> cx{};
    std::array<double, MAX_ARCS> cy{};
    std::array<double, MAX_ARCS> rad{};
    std::array<double, MAX_ARCS + 1> ang{}; // ang[0] = 0, ang[M] = TWO_PI
    std::array<double, MAX_ARCS + 1> ux{};
    std::array<double, MAX_ARCS + 1> uy{};

    // For Ellipse: semiaxes a >= b, pi * a * b = 1
    double ell_a = 1.0;
    double ell_b = 1.0;
    double ell_a2 = 1.0;
    double ell_b2 = 1.0;
};

struct RawArc {
    double cx, cy, R;
    double a0, a1; // a1 > a0, continuous range covering 2*pi total
};

// Compute exact area, centroid, perimeter of a closed cyclic list of RawArcs
// (where arc i ends at b_i = c_i + R_i u(a1_i) and connects via straight segment to a_{i+1} = c_{i+1} + R_{i+1} u(a0_{i+1})).
inline void compute_arc_body_moments(
    const std::vector<RawArc>& raw,
    double& out_area,
    Vec2& out_centroid,
    double& out_perim
) {
    double A = 0.0;
    double Mx = 0.0;
    double My = 0.0;
    double P = 0.0;
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& ar = raw[i];
        const auto& nxt = raw[(i + 1) % n];
        double da = ar.a1 - ar.a0;
        if (da < -1e-12) throw std::runtime_error("Invalid negative arc span");
        if (da < 0.0) da = 0.0;

        Vec2 p0{ar.cx + ar.R * std::cos(ar.a0), ar.cy + ar.R * std::sin(ar.a0)};
        Vec2 p1{ar.cx + ar.R * std::cos(ar.a1), ar.cy + ar.R * std::sin(ar.a1)};
        Vec2 q0{nxt.cx + nxt.R * std::cos(nxt.a0), nxt.cy + nxt.R * std::sin(nxt.a0)};

        // 1. Arc triangle (0, p0, p1) + circular cap (split if da > pi to keep cap formula simple)
        if (da > 1e-15 && ar.R > 0.0) {
            int splits = std::max(1, static_cast<int>(std::ceil(da / (0.5 * PI))));
            double step = da / splits;
            for (int s = 0; s < splits; ++s) {
                double t0 = ar.a0 + s * step;
                double t1 = ar.a0 + (s + 1) * step;
                double dt = t1 - t0;
                Vec2 s0{ar.cx + ar.R * std::cos(t0), ar.cy + ar.R * std::sin(t0)};
                Vec2 s1{ar.cx + ar.R * std::cos(t1), ar.cy + ar.R * std::sin(t1)};
                double cr = cross(s0, s1);
                A += 0.5 * cr;
                Mx += (1.0 / 6.0) * cr * (s0.x + s1.x);
                My += (1.0 / 6.0) * cr * (s0.y + s1.y);

                double a_cap = 0.5 * ar.R * ar.R * (dt - std::sin(dt));
                double sh = std::sin(0.5 * dt);
                double m_rad = (2.0 / 3.0) * ar.R * ar.R * ar.R * sh * sh * sh;
                double mid = 0.5 * (t0 + t1);
                A += a_cap;
                Mx += a_cap * ar.cx + m_rad * std::cos(mid);
                My += a_cap * ar.cy + m_rad * std::sin(mid);
                P += ar.R * dt;
            }
        } else {
            double cr = cross(p0, p1);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p0.x + p1.x);
            My += (1.0 / 6.0) * cr * (p0.y + p1.y);
        }

        // 2. Straight connecting segment p1 -> q0
        double seg_len = norm(q0 - p1);
        if (seg_len > 1e-15) {
            double cr = cross(p1, q0);
            A += 0.5 * cr;
            Mx += (1.0 / 6.0) * cr * (p1.x + q0.x);
            My += (1.0 / 6.0) * cr * (p1.y + q0.y);
            P += seg_len;
        }
    }
    if (A <= 1e-14) throw std::runtime_error("Degenerate non-positive body area");
    out_area = A;
    out_centroid = {Mx / A, My / A};
    out_perim = P;
}

// Exact zero-tolerance rotational symmetry proof directly on a compiled ArcBody.
// In binary64, non-circular finite arc sets can be bit-exact invariant only under C2 (-x,-y) or C4 (-y,x).
inline bool arc_body_exact_symmetry(const ShapeDef& sh, int order) noexcept {
    if (sh.kind != BodyKind::ArcBody || sh.M <= 0) return false;
    if (sh.is_centered_disk) return order >= 2;
    if (order != 2 && order != 4) return false;
    if (sh.M < order || (sh.M % order) != 0) return false;
    const int q = sh.M / order;
    for (int i = 0; i < sh.M; ++i) {
        const int j = (i + q) % sh.M;
        if (sh.rad[j] != sh.rad[i]) return false;
        if (order == 4) {
            if (sh.cx[j] != -sh.cy[i] || sh.cy[j] != sh.cx[i]) return false;
            if (sh.ux[j] != -sh.uy[i] || sh.uy[j] != sh.ux[i]) return false;
        } else {
            if (sh.cx[j] != -sh.cx[i] || sh.cy[j] != -sh.cy[i]) return false;
            if (sh.ux[j] != -sh.ux[i] || sh.uy[j] != -sh.uy[i]) return false;
        }
    }
    return true;
}

// Re-partition cyclic RawArcs cleanly onto [0, 2*pi] with ang[0]=0, ang[M]=2*pi,
// every piece span <= pi/2, normalized to unit area & centered at origin.
inline ShapeDef finalize_arc_body(
    const std::string& id,
    std::vector<RawArc> raw,
    double requested_period = TWO_PI,
    int exact_origin_sym_order = 0
) {
    if (raw.empty()) throw std::runtime_error("Empty arc list for " + id);

    // Exact single-disk fast path (known centroid & unit-area radius, zero numerical drift)
    const bool single_full_disk = (raw.size() == 1 && raw[0].R > 0.0 &&
                                   std::abs((raw[0].a1 - raw[0].a0) - TWO_PI) <= 1e-13);
    double A1 = 1.0, P1 = 0.0;
    Vec2 C1{0.0, 0.0};
    if (single_full_disk) {
        const double r_unit = 1.0 / std::sqrt(PI);
        raw[0] = {0.0, 0.0, r_unit, 0.0, TWO_PI};
        A1 = 1.0;
        P1 = TWO_PI * r_unit;
    } else {
        // Compute exact area & centroid, then center and scale to exact area = 1.0.
        // If exact C2/C4 symmetry around (0,0) was proven on input disks, preserve exact origin (0,0).
        double A0 = 0.0, P0 = 0.0;
        Vec2 C0{};
        compute_arc_body_moments(raw, A0, C0, P0);
        if (exact_origin_sym_order >= 2) {
            C0 = {0.0, 0.0};
        }
        double sc = 1.0 / std::sqrt(A0);
        for (auto& ar : raw) {
            ar.cx = (ar.cx - C0.x) * sc;
            ar.cy = (ar.cy - C0.y) * sc;
            ar.R *= sc;
        }

        // Re-verify unit area & centroid after scaling
        compute_arc_body_moments(raw, A1, C1, P1);
        if (std::abs(A1 - 1.0) > 1e-11 || (exact_origin_sym_order < 2 && norm(C1) > 1e-11)) {
            // One Newton polish step if needed (preserving exact origin when centrally symmetric)
            if (exact_origin_sym_order >= 2) C1 = {0.0, 0.0};
            double sc2 = 1.0 / std::sqrt(A1);
            for (auto& ar : raw) {
                ar.cx = (ar.cx - C1.x) * sc2;
                ar.cy = (ar.cy - C1.y) * sc2;
                ar.R *= sc2;
            }
            compute_arc_body_moments(raw, A1, C1, P1);
        }
    }

    // Validate requested rotational period (if < 2*pi) up front so exact symmetric sector
    // compilation can be applied only when explicitly requested and provably exact.
    int req_order = 1;
    if (requested_period != TWO_PI) {
        const double order_d = std::round(TWO_PI / requested_period);
        if (!(requested_period > 0.0 && std::isfinite(order_d) && order_d >= 2.0 &&
              order_d <= 0x1p53 && requested_period == TWO_PI / order_d)) {
            throw std::runtime_error("Invalid finite-order theta_period for " + id);
        }
        if (order_d == 4.0) req_order = 4;
        else if (order_d == 2.0) req_order = 2;
        else req_order = -1; // only exact centered disks admit arbitrary finite order
    }

    // Map every RawArc onto [0, 2*pi], splitting any arc that straddles 0/2*pi
    // and splitting any arc with span > pi/2 so EVERY piece has span <= pi/2.
    struct Piece0 {
        double cx, cy, R, a0, a1;
    };
    std::vector<Piece0> pieces;
    for (const auto& ar : raw) {
        double a0 = ar.a0;
        double a1 = ar.a1;
        while (a0 < 0.0) { a0 += TWO_PI; a1 += TWO_PI; }
        while (a0 >= TWO_PI) { a0 -= TWO_PI; a1 -= TWO_PI; }
        if (a1 - a0 <= 1e-13) continue;
        if (a1 <= TWO_PI + 1e-13) {
            pieces.push_back({ar.cx, ar.cy, ar.R, a0, std::min(a1, TWO_PI)});
        } else {
            if (TWO_PI - a0 > 1e-13) {
                pieces.push_back({ar.cx, ar.cy, ar.R, a0, TWO_PI});
            }
            double rem = a1 - TWO_PI;
            while (rem > TWO_PI) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, TWO_PI});
                rem -= TWO_PI;
            }
            if (rem > 1e-13) {
                pieces.push_back({ar.cx, ar.cy, ar.R, 0.0, rem});
            }
        }
    }

    std::sort(pieces.begin(), pieces.end(), [](const Piece0& p, const Piece0& q) {
        return p.a0 < q.a0;
    });

    // Snap adjacent endpoints cleanly and verify complete [0, 2*pi] coverage
    if (pieces.empty()) throw std::runtime_error("No pieces after normalization for " + id);
    pieces.front().a0 = 0.0;
    pieces.back().a1 = TWO_PI;
    for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        double gap = pieces[i + 1].a0 - pieces[i].a1;
        if (std::abs(gap) > 1e-7) {
            throw std::runtime_error("Gauss-map gap in " + id + ": " + std::to_string(gap));
        }
        double mid = 0.5 * (pieces[i].a1 + pieces[i + 1].a0);
        pieces[i].a1 = mid;
        pieces[i + 1].a0 = mid;
    }

    // Subdivide any piece with span > pi/2 - 1e-4 (keep strictly < pi/2 for clean cone test).
    // If exact C4/C2 folding is requested AND proven on input disks around origin, slice the
    // fundamental sector [0, 2*pi/req_order] and replicate the remaining sectors by exact
    // signed swap (-cy, cx) or negation (-cx, -cy) so the compiled ShapeDef is bit-exact symmetric.
    std::vector<ArcPiece> final_arcs;
    constexpr double MAX_SPAN = 0.5 * PI - 1e-4;
    if (!single_full_disk && (req_order == 4 || req_order == 2) &&
        exact_origin_sym_order >= 2 && (exact_origin_sym_order % req_order == 0)) {
        const double sector_end = (req_order == 4) ? HALF_PI : PI;
        std::vector<ArcPiece> base;
        for (const auto& p : pieces) {
            if (p.a0 >= sector_end - 1e-13) break;
            const double seg_a0 = std::max(0.0, p.a0);
            const double seg_a1 = std::min(sector_end, p.a1);
            const double span = seg_a1 - seg_a0;
            if (span <= 1e-13) continue;
            int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
            for (int k = 0; k < nsub; ++k) {
                double t0 = (k == 0) ? seg_a0 : (seg_a0 + span * k / nsub);
                double t1 = (k + 1 == nsub) ? seg_a1 : (seg_a0 + span * (k + 1) / nsub);
                ArcPiece ap;
                ap.cx = p.cx;
                ap.cy = p.cy;
                ap.R = p.R;
                ap.a0 = t0;
                ap.a1 = t1;
                ap.u0x = (t0 == 0.0) ? 1.0 : std::cos(t0);
                ap.u0y = (t0 == 0.0) ? 0.0 : std::sin(t0);
                if (t1 == sector_end) {
                    ap.u1x = (req_order == 4) ? 0.0 : -1.0;
                    ap.u1y = (req_order == 4) ? 1.0 : 0.0;
                } else {
                    ap.u1x = std::cos(t1);
                    ap.u1y = std::sin(t1);
                }
                base.push_back(ap);
            }
        }
        if (!base.empty()) {
            base.front().a0 = 0.0;
            base.front().u0x = 1.0;
            base.front().u0y = 0.0;
            base.back().a1 = sector_end;
            base.back().u1x = (req_order == 4) ? 0.0 : -1.0;
            base.back().u1y = (req_order == 4) ? 1.0 : 0.0;
            final_arcs.reserve(base.size() * static_cast<size_t>(req_order));
            for (int s = 0; s < req_order; ++s) {
                const double a_off = s * sector_end;
                for (const auto& b : base) {
                    ArcPiece ap = b;
                    double cx_r = b.cx, cy_r = b.cy;
                    double u0x_r = b.u0x, u0y_r = b.u0y;
                    double u1x_r = b.u1x, u1y_r = b.u1y;
                    if (req_order == 4) {
                        for (int r = 0; r < s; ++r) {
                            double nx = -cy_r, ny = cx_r; cx_r = nx; cy_r = ny;
                            nx = -u0y_r; ny = u0x_r; u0x_r = nx; u0y_r = ny;
                            nx = -u1y_r; ny = u1x_r; u1x_r = nx; u1y_r = ny;
                        }
                    } else if (s == 1) {
                        cx_r = -cx_r; cy_r = -cy_r;
                        u0x_r = -u0x_r; u0y_r = -u0y_r;
                        u1x_r = -u1x_r; u1y_r = -u1y_r;
                    }
                    ap.cx = cx_r;
                    ap.cy = cy_r;
                    ap.a0 = b.a0 + a_off;
                    ap.a1 = (s + 1 == req_order && &b == &base.back()) ? TWO_PI : (b.a1 + a_off);
                    ap.u0x = u0x_r;
                    ap.u0y = u0y_r;
                    ap.u1x = u1x_r;
                    ap.u1y = u1y_r;
                    final_arcs.push_back(ap);
                }
            }
        }
    } else {
        for (const auto& p : pieces) {
            double span = p.a1 - p.a0;
            if (span <= 1e-13) continue;
            int nsub = std::max(1, static_cast<int>(std::ceil(span / MAX_SPAN)));
            for (int k = 0; k < nsub; ++k) {
                double t0 = (k == 0) ? p.a0 : (p.a0 + span * k / nsub);
                double t1 = (k + 1 == nsub) ? p.a1 : (p.a0 + span * (k + 1) / nsub);
                ArcPiece ap;
                ap.cx = p.cx;
                ap.cy = p.cy;
                ap.R = p.R;
                ap.a0 = t0;
                ap.a1 = t1;
                ap.u0x = std::cos(t0);
                ap.u0y = std::sin(t0);
                ap.u1x = std::cos(t1);
                ap.u1y = std::sin(t1);
                final_arcs.push_back(ap);
            }
        }
    }
    if (final_arcs.empty() || static_cast<int>(final_arcs.size()) > ShapeDef::MAX_ARCS) {
        throw std::runtime_error("Arc count out of bounds (" + std::to_string(final_arcs.size()) + ") for " + id);
    }

    // Verify continuity of support function h(u) across every junction!
    const int M = static_cast<int>(final_arcs.size());
    for (int i = 0; i < M; ++i) {
        const auto& a = final_arcs[i];
        const auto& b = final_arcs[(i + 1) % M];
        Vec2 u{a.u1x, a.u1y};
        double h1 = u.x * a.cx + u.y * a.cy + a.R;
        double h2 = u.x * b.cx + u.y * b.cy + b.R;
        if (std::abs(h1 - h2) > 1e-6) {
            throw std::runtime_error(
                "Support function discontinuity in " + id + " at junction " +
                std::to_string(i) + ": diff=" + std::to_string(std::abs(h1 - h2))
            );
        }
    }

    ShapeDef sh;
    sh.id = id;
    sh.kind = BodyKind::ArcBody;
    sh.area = A1;
    sh.perimeter = P1;
    sh.vex_exact = 2.0 * A1 + (P1 * P1) / TWO_PI;
    sh.arcs = final_arcs;
    sh.M = M;
    bool all_centered_disk = (M > 0 && final_arcs[0].R > 0.0);
    for (int i = 0; i < M; ++i) {
        sh.cx[i] = final_arcs[i].cx;
        sh.cy[i] = final_arcs[i].cy;
        sh.rad[i] = final_arcs[i].R;
        sh.ang[i] = final_arcs[i].a0;
        sh.ux[i] = final_arcs[i].u0x;
        sh.uy[i] = final_arcs[i].u0y;
        if (!(sh.cx[i] == 0.0 && sh.cy[i] == 0.0 && sh.rad[i] == sh.rad[0])) {
            all_centered_disk = false;
        }
    }
    sh.ang[M] = TWO_PI;
    sh.ux[M] = 1.0;
    sh.uy[M] = 0.0;
    sh.is_centered_disk = all_centered_disk;

    // Exact r_max and r_in about centroid (0,0)
    double rmax = 0.0;
    double rin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < M; ++i) {
        const auto& a = final_arcs[i];
        Vec2 c{a.cx, a.cy};
        Vec2 u0{a.u0x, a.u0y};
        Vec2 u1{a.u1x, a.u1y};

        // Boundary endpoints
        Vec2 p0 = c + a.R * u0;
        Vec2 p1 = c + a.R * u1;
        rmax = std::max(rmax, std::max(norm(p0), norm(p1)));

        // Interior max of ||c + R u|| along arc: direction u = c / ||c||
        double cn = norm(c);
        if (cn > 1e-14) {
            if (cross(u0, c) > 0.0 && cross(c, u1) > 0.0) {
                rmax = std::max(rmax, cn + a.R);
            }
        } else {
            rmax = std::max(rmax, a.R);
        }

        // Exact inradius = min_{u in S^1} h_K(u)
        double h0 = dot(u0, c) + a.R;
        double h1 = dot(u1, c) + a.R;
        rin = std::min(rin, std::min(h0, h1));
        if (cn > 1e-14) {
            // min of u.c + R is at u = -c/||c||
            if (cross(c, u0) > 0.0 && cross(u1, c) > 0.0) {
                rin = std::min(rin, a.R - cn);
            }
        }
    }
    sh.r_max = rmax;
    sh.r_in = std::max(0.0, rin);

    // Exact rotational period policy (zero tolerance, unified with Atlas/VoxelStrict):
    // Keep full [0, 2*pi) by default; fold ONLY when explicitly requested AND proven
    // bit-exact on the actual compiled ShapeDef (exact centered disk, or exact C4/C2).
    sh.theta_period = TWO_PI;
    if (requested_period != TWO_PI) {
        if (sh.is_centered_disk) {
            sh.theta_period = requested_period;
        } else if ((req_order == 4 && arc_body_exact_symmetry(sh, 4)) ||
                   (req_order == 2 && arc_body_exact_symmetry(sh, 2))) {
            sh.theta_period = requested_period;
        } else {
            throw std::runtime_error(
                "Shape " + id + " lacks exact compiled rotational symmetry for requested theta_period");
        }
    }

    return sh;
}

} // namespace sphero_rsa
