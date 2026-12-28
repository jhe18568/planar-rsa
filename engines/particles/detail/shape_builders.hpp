#pragma once

// Build disk hulls and ellipses from native parameters.

#include "arc_body.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sphero_rsa {

// Build exact ConvexArcBody from unequal-radius k-disk convex hull: conv(U_i B_{r_i}(v_i)).
// Handles arbitrary k >= 1, r_i >= 0, redundant disks, collinear disks, and multi-appearance disks!
inline ShapeDef build_disk_hull_shape(
    const std::string& id,
    const std::vector<std::array<double, 3>>& input_disks,
    double requested_period = TWO_PI
) {
    if (input_disks.empty()) throw std::runtime_error("Empty disk list for " + id);

    // 1. Prune strictly contained / duplicate disks
    struct Disk { double x, y, r; };
    std::vector<Disk> disks;
    for (const auto& d : input_disks) {
        if (d[2] < -1e-12) throw std::runtime_error("Negative disk radius in " + id);
        disks.push_back({d[0], d[1], std::max(0.0, d[2])});
    }
    std::vector<bool> keep(disks.size(), true);
    for (size_t i = 0; i < disks.size(); ++i) {
        if (!keep[i]) continue;
        for (size_t j = 0; j < disks.size(); ++j) {
            if (i == j || !keep[j]) continue;
            double dist = std::hypot(disks[i].x - disks[j].x, disks[i].y - disks[j].y);
            if (dist + disks[i].r <= disks[j].r + 1e-12) {
                if (dist < 1e-12 && std::abs(disks[i].r - disks[j].r) < 1e-12 && i < j) {
                    continue; // keep lower index on exact tie
                }
                keep[i] = false;
                break;
            }
        }
    }
    std::vector<Disk> active;
    for (size_t i = 0; i < disks.size(); ++i) {
        if (keep[i]) active.push_back(disks[i]);
    }
    if (active.empty()) throw std::runtime_error("All disks pruned in " + id);

    // Single disk case (exact circle)
    if (active.size() == 1) {
        if (!(active[0].r > 0.0)) throw std::runtime_error("Degenerate zero-radius single disk in " + id);
        std::vector<RawArc> raw = {{active[0].x, active[0].y, active[0].r, 0.0, TWO_PI}};
        return finalize_arc_body(id, std::move(raw), requested_period);
    }

    // Check bit-exact (tol = 0.0) C4 / C2 symmetry of active disks around bounding-box midpoint
    double lo_x = active[0].x, hi_x = active[0].x, lo_y = active[0].y, hi_y = active[0].y;
    for (const auto& d : active) {
        lo_x = std::min(lo_x, d.x); hi_x = std::max(hi_x, d.x);
        lo_y = std::min(lo_y, d.y); hi_y = std::max(hi_y, d.y);
    }
    const Vec2 bmid{std::midpoint(lo_x, hi_x), std::midpoint(lo_y, hi_y)};
    auto disks_exact_rot = [&](int order) -> bool {
        for (const auto& d : active) {
            const double dx = d.x - bmid.x;
            const double dy = d.y - bmid.y;
            const double rx = (order == 4) ? (bmid.x - dy) : (bmid.x - dx);
            const double ry = (order == 4) ? (bmid.y + dx) : (bmid.y - dy);
            bool found = false;
            for (const auto& q : active) {
                if (q.x == rx && q.y == ry && q.r == d.r) { found = true; break; }
            }
            if (!found) return false;
        }
        return true;
    };
    int exact_sym = 0;
    if (disks_exact_rot(4)) exact_sym = 4;
    else if (disks_exact_rot(2)) exact_sym = 2;
    if (exact_sym >= 2 && (bmid.x != 0.0 || bmid.y != 0.0)) {
        for (auto& d : active) {
            d.x -= bmid.x;
            d.y -= bmid.y;
        }
    }

    // 2. Find ALL supporting directed outer common bitangent edges (i -> j)
    struct BitangentEdge {
        int from;
        int to;
        double psi; // outward normal angle in [0, 2*pi)
    };
    std::vector<BitangentEdge> edges;
    const int n = static_cast<int>(active.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = active[j].x - active[i].x;
            double dy = active[j].y - active[i].y;
            double L = std::hypot(dx, dy);
            double dr = active[i].r - active[j].r;
            if (L <= std::abs(dr) + 1e-12) continue;

            double ex = dx / L, ey = dy / L;
            double epx = ey, epy = -ex; // right-hand normal of (i -> j)
            double c = dr / L;
            double s = std::sqrt(std::max(0.0, 1.0 - c * c));
            double nx = c * ex + s * epx;
            double ny = c * ey + s * epy;
            // CCW boundary tangent along outer bitangent: t = (-ny, nx)
            double tx = -ny, ty = nx;

            double H = nx * active[i].x + ny * active[i].y + active[i].r;
            // Check supporting property against ALL disks
            bool supporting = true;
            double ti_proj = tx * (active[i].x + active[i].r * nx) + ty * (active[i].y + active[i].r * ny);
            double tj_proj = tx * (active[j].x + active[j].r * nx) + ty * (active[j].y + active[j].r * ny);
            if (tj_proj < ti_proj - 1e-11) {
                supporting = false;
            }
            for (int m = 0; m < n && supporting; ++m) {
                if (m == i || m == j) continue;
                double hm = nx * active[m].x + ny * active[m].y + active[m].r;
                if (hm > H + 1e-10) {
                    supporting = false;
                } else if (hm >= H - 1e-10) {
                    // Co-tangent disk on the same outer tangent line: keep ONLY maximal span [i -> j]
                    double tm_proj = tx * (active[m].x + active[m].r * nx) + ty * (active[m].y + active[m].r * ny);
                    if (tm_proj < ti_proj - 1e-10 || tm_proj > tj_proj + 1e-10) {
                        supporting = false;
                    }
                }
            }
            if (supporting) {
                double psi = wrap_angle_0_2pi(std::atan2(ny, nx));
                edges.push_back({i, j, psi});
            }
        }
    }

    if (edges.size() < 2) {
        throw std::runtime_error("Failed to build disk convex hull bitangents for " + id);
    }

    // Sort supporting edges by outward normal angle psi in [0, 2*pi)
    std::sort(edges.begin(), edges.end(), [](const BitangentEdge& a, const BitangentEdge& b) {
        return a.psi < b.psi;
    });

    // Deduplicate near-identical angles (in case of exact co-tangency ties)
    std::vector<BitangentEdge> clean_edges;
    for (const auto& e : edges) {
        if (!clean_edges.empty() && std::abs(e.psi - clean_edges.back().psi) < 1e-9) {
            continue;
        }
        clean_edges.push_back(e);
    }
    if (clean_edges.size() >= 2 && (TWO_PI - clean_edges.back().psi + clean_edges.front().psi) < 1e-9) {
        clean_edges.pop_back();
    }

    // Build closed cycle of RawArcs: between edge q-1 (normal psi_{q-1}) and edge q (normal psi_q),
    // disk d = edge[q].from owns the arc [psi_{q-1}, psi_q]!
    const size_t E = clean_edges.size();
    std::vector<RawArc> raw;
    raw.reserve(E);
    for (size_t q = 0; q < E; ++q) {
        const auto& prev = clean_edges[(q + E - 1) % E];
        const auto& curr = clean_edges[q];
        if (prev.to != curr.from) {
            throw std::runtime_error(
                "Disk hull topology mismatch in " + id + ": prev.to=" +
                std::to_string(prev.to) + " vs curr.from=" + std::to_string(curr.from)
            );
        }
        double a0 = prev.psi;
        double a1 = curr.psi;
        if (a1 <= a0 + 1e-12) a1 += TWO_PI;
        const auto& dk = active[curr.from];
        raw.push_back({dk.x, dk.y, dk.r, a0, a1});
    }

    return finalize_arc_body(id, std::move(raw), requested_period, exact_sym);
}

inline ShapeDef build_ellipse_shape(
    const std::string& id,
    double ar,
    std::optional<double> requested_period = std::nullopt
) {
    if (!std::isfinite(ar) || ar <= 0.0) throw std::runtime_error("Invalid ellipse AR");
    if (ar < 1.0) ar = 1.0 / ar;
    // Exact unit area: pi * a * b = 1, a / b = ar => b = 1/sqrt(pi * ar), a = ar * b
    double b = 1.0 / std::sqrt(PI * ar);
    double a = ar * b;
    ShapeDef sh;
    sh.id = id;
    sh.kind = BodyKind::Ellipse;
    sh.area = 1.0;
    sh.ell_a = a;
    sh.ell_b = b;
    sh.ell_a2 = a * a;
    sh.ell_b2 = b * b;
    sh.r_max = a;
    sh.r_in = b;
    // Ramanujan exact-to-1e-10 perimeter for reporting
    double h = ((a - b) * (a - b)) / ((a + b) * (a + b));
    sh.perimeter = PI * (a + b) * (1.0 + 3.0 * h / (10.0 + std::sqrt(4.0 - 3.0 * h)));
    sh.vex_exact = 2.0 + (sh.perimeter * sh.perimeter) / TWO_PI;
    // Exact circle ONLY when ar == 1.0 (never fold ar = 1 + eps as a disk!).
    // Non-circular ellipse has algebraically exact C2 symmetry (period PI).
    sh.is_centered_disk = (ar == 1.0);
    if (!requested_period.has_value()) {
        sh.theta_period = sh.is_centered_disk ? TWO_PI : PI;
    } else {
        const double rp = *requested_period;
        if (!std::isfinite(rp) || !(rp > 0.0)) {
            throw std::runtime_error("Invalid non-positive or non-finite theta_period for ellipse " + id);
        }
        if (rp == TWO_PI) {
            sh.theta_period = TWO_PI;
        } else if (rp == PI) {
            sh.theta_period = PI;
        } else if (sh.is_centered_disk) {
            const double order_d = std::round(TWO_PI / rp);
            if (!(std::isfinite(order_d) && order_d >= 2.0 && order_d <= 0x1p53 &&
                  rp == TWO_PI / order_d)) {
                throw std::runtime_error("Invalid finite-order theta_period for circular ellipse " + id);
            }
            sh.theta_period = TWO_PI / order_d;
        } else {
            throw std::runtime_error("Non-circular ellipse " + id + " only admits exact theta_period PI or TWO_PI");
        }
    }
    return sh;
}

} // namespace sphero_rsa
