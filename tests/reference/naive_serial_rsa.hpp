#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// Naive Serial Reference RSA Oracle (Pure Gold-Standard Specification)
// ============================================================================
//
// Purpose:
//   Implements the simplest, most transparent possible serial Random Sequential
//   Adsorption (RSA) process on a 2D periodic torus [0, L)^2 from an empty field:
//     - Fixed geometry, periodic boundary conditions, empty initial state.
//     - Uniform independent continuous (x, y, theta) proposals (either read from
//       an explicit fixed proposal tape or generated and dumped to a tape).
//     - Strict first-come-first-served irreversible adsorption: each proposal is
//       tested against ALL previously accepted particles and ALL required periodic
//       images (sx, sy) in [-lim, lim]^2.
//     - ZERO voxel elimination, ZERO spatial cell-list / neighbor pruning,
//       ZERO speculative parallelism, ZERO rejection skipping / Poisson jumping.
//     - Every rejected proposal is counted honestly.
//     - Finite-prefix stop NEVER claims saturation (saturated = false).
//
// Independent Collision Oracle:
//   Implemented completely from first principles in extended precision (long double,
//   80-bit IEEE extended on x86-64) without sharing any collision code with
//   production solvers (no SAT, no GJK, no rotating calipers, no cluster culling):
//     - Disk: exact Euclidean center distance - (r_a + r_b).
//     - Disk-Union (e.g. dimer, rotating non-convex disk clusters): all primitive pairs.
//     - Capsule-Union (e.g. c_ring16): exact segment-segment incidence + 4 endpoint-
//       to-segment distances in long double, minus (r_a + r_b).
//     - Convex-Polygon Union (e.g. arrow/custom_polygon, f4, arbitrary rotating
//       non-convex union of convex polygons with optional Minkowski rounding r >= 0):
//       direct vertex-in-polygon half-plane test + brute-force edge-edge intersection
//       + brute-force vertex-to-edge Euclidean distance in long double.
//   Every query returns a tri-state ContactVerdict:
//     - DISJOINT  : certified strictly separated (clearance > +eps_guard)
//     - OVERLAP   : certified strictly overlapping (clearance < -eps_guard, or interior)
//     - UNDECIDED : within [-eps_guard, +eps_guard] of tangency; never silently guessed.
//
// Boundary Note:
//   Curved arc-spline bodies (e.g. vc8) and exact Perram-Wertheim ellipses are
//   outside this independent polygon/disk/capsule oracle; if replayed via external
//   predicates, they must be labeled "sampling_only_borrowed_predicate" and left to
//   the geometry line for independent exact contact certification.

namespace naive_rsa {

using ld = long double;

constexpr ld PI_LD = 3.141592653589793238462643383279502884197169L;
constexpr ld TWO_PI_LD = 2.0L * PI_LD;

struct Vec2LD {
    ld x = 0.0L;
    ld y = 0.0L;
};

inline Vec2LD operator+(Vec2LD a, Vec2LD b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2LD operator-(Vec2LD a, Vec2LD b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2LD operator*(ld s, Vec2LD a) noexcept { return {s * a.x, s * a.y}; }
inline ld dot(Vec2LD a, Vec2LD b) noexcept { return a.x * b.x + a.y * b.y; }
inline ld cross(Vec2LD a, Vec2LD b) noexcept { return a.x * b.y - a.y * b.x; }
inline ld norm2(Vec2LD a) noexcept { return a.x * a.x + a.y * a.y; }
inline ld norm(Vec2LD a) noexcept { return std::hypot(a.x, a.y); }

inline Vec2LD rot(Vec2LD p, ld ct, ld st) noexcept {
    return {ct * p.x - st * p.y, st * p.x + ct * p.y};
}

enum class PrimKind { Disk, Capsule, Poly };

struct Prim {
    PrimKind kind = PrimKind::Disk;
    ld r = 0.0L;             // Disk radius, capsule radius, or polygon Minkowski rounding radius
    Vec2LD c{0.0L, 0.0L};    // Disk center
    Vec2LD p0{0.0L, 0.0L};   // Capsule endpoint 0
    Vec2LD p1{0.0L, 0.0L};   // Capsule endpoint 1
    std::vector<Vec2LD> v;   // CCW convex polygon vertices (for PrimKind::Poly)
};

struct Shape {
    std::string id;
    std::string oracle_mode = "independent_exact_ld";
    ld theta_period = TWO_PI_LD;
    ld area = 1.0L;
    ld r_max = 0.0L;
    std::vector<Prim> prims;

    void finalize() {
        r_max = 0.0L;
        for (auto& p : prims) {
            if (p.kind == PrimKind::Disk) {
                r_max = std::max(r_max, norm(p.c) + p.r);
            } else if (p.kind == PrimKind::Capsule) {
                r_max = std::max(r_max, std::max(norm(p.p0), norm(p.p1)) + p.r);
            } else {
                // Ensure CCW vertex orientation for every convex polygon primitive
                if (p.v.size() < 3) throw std::runtime_error("Polygon primitive must have >= 3 vertices");
                ld signed_area2 = 0.0L;
                for (size_t i = 0; i < p.v.size(); ++i) {
                    const auto& a = p.v[i];
                    const auto& b = p.v[(i + 1) % p.v.size()];
                    signed_area2 += cross(a, b);
                }
                if (signed_area2 < 0.0L) std::reverse(p.v.begin(), p.v.end());
                for (const auto& q : p.v) {
                    r_max = std::max(r_max, norm(q) + p.r);
                }
            }
        }
        if (!(r_max > 0.0L)) throw std::runtime_error("Shape has non-positive r_max: " + id);
    }
};

// ============================================================================
// Independent Exact Geometry Primitives in long double (Zero Shared Code)
// ============================================================================

inline ld dist_point_segment(Vec2LD p, Vec2LD a, Vec2LD b) noexcept {
    const Vec2LD ab = b - a;
    const ld ab2 = norm2(ab);
    if (ab2 == 0.0L) return norm(p - a);
    ld t = dot(p - a, ab) / ab2;
    if (t < 0.0L) t = 0.0L;
    else if (t > 1.0L) t = 1.0L;
    const Vec2LD proj = a + t * ab;
    return norm(p - proj);
}

// Check if closed segments [a0, a1] and [b0, b1] intersect, and return exact
// Euclidean distance between them (0 if intersecting).
// Also flags strict proper crossing (interior crossing) for polygon overlap.
inline ld dist_segment_segment(Vec2LD a0, Vec2LD a1, Vec2LD b0, Vec2LD b1, bool& proper_cross) noexcept {
    proper_cross = false;
    const Vec2LD da = a1 - a0;
    const Vec2LD db = b1 - b0;
    const ld o1 = cross(da, b0 - a0);
    const ld o2 = cross(da, b1 - a0);
    const ld o3 = cross(db, a0 - b0);
    const ld o4 = cross(db, a1 - b0);

    // Strictly opposite signs on both sides => guaranteed proper interior crossing
    if (((o1 > 0.0L && o2 < 0.0L) || (o1 < 0.0L && o2 > 0.0L)) &&
        ((o3 > 0.0L && o4 < 0.0L) || (o3 < 0.0L && o4 > 0.0L))) {
        proper_cross = true;
        return 0.0L;
    }
    // Endpoint touching or collinear overlap is captured exactly by endpoint-to-segment distance == 0
    ld d = dist_point_segment(a0, b0, b1);
    d = std::min(d, dist_point_segment(a1, b0, b1));
    d = std::min(d, dist_point_segment(b0, a0, a1));
    d = std::min(d, dist_point_segment(b1, a0, a1));
    return d;
}

// Signed distance from point p to CCW convex polygon V:
//   - If strictly inside all half-planes: returns -min_edge_dist < 0
//   - If on boundary or outside: returns +min_edge_dist >= 0
inline ld signed_dist_point_convexpoly(Vec2LD p, const std::vector<Vec2LD>& V) noexcept {
    const size_t n = V.size();
    bool strictly_inside = true;
    ld min_in_dist = std::numeric_limits<ld>::infinity();
    ld min_edge_dist = std::numeric_limits<ld>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const Vec2LD a = V[i];
        const Vec2LD b = V[(i + 1) % n];
        const Vec2LD e = b - a;
        const ld len = norm(e);
        const ld cr = cross(e, p - a);
        // For CCW polygon, interior points satisfy cross(e, p - a) > 0
        if (cr <= 0.0L) {
            strictly_inside = false;
        } else if (len > 0.0L) {
            min_in_dist = std::min(min_in_dist, cr / len);
        }
        min_edge_dist = std::min(min_edge_dist, dist_point_segment(p, a, b));
    }
    return strictly_inside ? -min_in_dist : min_edge_dist;
}

enum class ContactVerdict : uint8_t {
    DISJOINT = 0,
    OVERLAP = 1,
    UNDECIDED = 2
};

struct ContactResult {
    ContactVerdict verdict = ContactVerdict::DISJOINT;
    // Signed clearance > 0 means separated; < 0 means overlapping (lower bound on penetration depth for intersecting polys).
    ld clearance = std::numeric_limits<ld>::infinity();
};

// Transform primitive into world space for pose (x, y, theta) + shift (ox, oy)
struct WorldPrim {
    PrimKind kind = PrimKind::Disk;
    ld r = 0.0L;
    Vec2LD c{}, p0{}, p1{};
    std::vector<Vec2LD> v;
};

inline WorldPrim transform_prim(const Prim& p, ld x, ld y, ld ct, ld st) {
    WorldPrim wp;
    wp.kind = p.kind;
    wp.r = p.r;
    const Vec2LD t{x, y};
    if (p.kind == PrimKind::Disk) {
        wp.c = rot(p.c, ct, st) + t;
    } else if (p.kind == PrimKind::Capsule) {
        wp.p0 = rot(p.p0, ct, st) + t;
        wp.p1 = rot(p.p1, ct, st) + t;
    } else {
        wp.v.resize(p.v.size());
        for (size_t i = 0; i < p.v.size(); ++i) {
            wp.v[i] = rot(p.v[i], ct, st) + t;
        }
    }
    return wp;
}

// Exact signed clearance between two world-space primitives (independent of SAT/GJK/calipers).
// For non-intersecting cores: returns exact Euclidean core distance - (r_a + r_b).
// For intersecting cores: returns strictly negative clearance (if rounded, <= -(r_a+r_b); if unrounded,
// computes interior depth or guaranteed negative value via strict interior sample point!).
inline ContactResult prim_contact(const WorldPrim& a, const WorldPrim& b, ld eps_guard) {
    const ld rsum = a.r + b.r;

    // 1. Disk - Disk
    if (a.kind == PrimKind::Disk && b.kind == PrimKind::Disk) {
        const ld cl = norm(a.c - b.c) - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // 2. Disk - Capsule (symmetric)
    if ((a.kind == PrimKind::Disk && b.kind == PrimKind::Capsule) ||
        (a.kind == PrimKind::Capsule && b.kind == PrimKind::Disk)) {
        const WorldPrim& dk = (a.kind == PrimKind::Disk) ? a : b;
        const WorldPrim& cp = (a.kind == PrimKind::Capsule) ? a : b;
        const ld cl = dist_point_segment(dk.c, cp.p0, cp.p1) - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // 3. Capsule - Capsule
    if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Capsule) {
        bool pc = false;
        const ld d = dist_segment_segment(a.p0, a.p1, b.p0, b.p1, pc);
        const ld cl = d - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // 4. Disk - Poly (symmetric)
    if ((a.kind == PrimKind::Disk && b.kind == PrimKind::Poly) ||
        (a.kind == PrimKind::Poly && b.kind == PrimKind::Disk)) {
        const WorldPrim& dk = (a.kind == PrimKind::Disk) ? a : b;
        const WorldPrim& py = (a.kind == PrimKind::Poly) ? a : b;
        const ld cl = signed_dist_point_convexpoly(dk.c, py.v) - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // 5. Capsule - Poly (symmetric)
    if ((a.kind == PrimKind::Capsule && b.kind == PrimKind::Poly) ||
        (a.kind == PrimKind::Poly && b.kind == PrimKind::Capsule)) {
        const WorldPrim& cp = (a.kind == PrimKind::Capsule) ? a : b;
        const WorldPrim& py = (a.kind == PrimKind::Poly) ? a : b;
        ld sd0 = signed_dist_point_convexpoly(cp.p0, py.v);
        ld sd1 = signed_dist_point_convexpoly(cp.p1, py.v);
        ld min_sd = std::min(sd0, sd1);
        ld min_d = std::numeric_limits<ld>::infinity();
        bool any_proper_cross = false;
        const size_t nv = py.v.size();
        for (size_t i = 0; i < nv; ++i) {
            bool pc = false;
            ld d = dist_segment_segment(cp.p0, cp.p1, py.v[i], py.v[(i + 1) % nv], pc);
            if (pc) any_proper_cross = true;
            min_d = std::min(min_d, d);
        }
        // If segment intersects polygon core:
        if (min_sd < 0.0L) {
            ld cl = min_sd - rsum;
            if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
            return {ContactVerdict::UNDECIDED, cl};
        }
        if (any_proper_cross) {
            // Segment strictly crosses polygon interior: find interior midpoint for depth lower bound
            ld cl = -rsum;
            // Even when rsum == 0, proper edge crossing means strict interior overlap!
            // Sample crossing points to measure strict interior depth
            std::vector<ld> ts;
            const Vec2LD seg = cp.p1 - cp.p0;
            for (size_t i = 0; i < nv; ++i) {
                const Vec2LD e = py.v[(i + 1) % nv] - py.v[i];
                const ld den = cross(seg, e);
                if (std::fabs(den) > 1e-30L) {
                    const ld t = cross(py.v[i] - cp.p0, e) / den;
                    const ld u = cross(py.v[i] - cp.p0, seg) / den;
                    if (t >= 0.0L && t <= 1.0L && u >= 0.0L && u <= 1.0L) ts.push_back(t);
                }
            }
            if (ts.size() >= 2) {
                std::sort(ts.begin(), ts.end());
                ld tm = 0.5L * (ts.front() + ts.back());
                ld sdm = signed_dist_point_convexpoly(cp.p0 + tm * seg, py.v);
                cl = std::min(cl, sdm - rsum);
            }
            if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
            return {ContactVerdict::UNDECIDED, cl};
        }
        const ld cl = min_d - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // 6. Poly - Poly (completely independent of SAT/GJK/calipers!)
    // Exact convex polygon intersection check via:
    //   (a) All vertices of A tested against B's interior, and B against A's interior
    //   (b) All edge-edge pairs tested for exact segment distance & proper crossing
    //   (c) Centroid of the intersection polygon (Sutherland-Hodgman clip in long double)
    //       to certify strict interior area / penetration depth whenever cores touch or cross!
    const size_t na = a.v.size(), nb = b.v.size();
    ld best_neg = 0.0L; // most negative signed interior depth found
    for (const auto& pa : a.v) {
        ld sd = signed_dist_point_convexpoly(pa, b.v);
        if (sd < best_neg) best_neg = sd;
    }
    for (const auto& pb : b.v) {
        ld sd = signed_dist_point_convexpoly(pb, a.v);
        if (sd < best_neg) best_neg = sd;
    }
    ld min_core_dist = std::numeric_limits<ld>::infinity();
    bool any_proper_cross = false;
    for (size_t i = 0; i < na; ++i) {
        const Vec2LD a0 = a.v[i], a1 = a.v[(i + 1) % na];
        for (size_t j = 0; j < nb; ++j) {
            const Vec2LD b0 = b.v[j], b1 = b.v[(j + 1) % nb];
            bool pc = false;
            ld d = dist_segment_segment(a0, a1, b0, b1, pc);
            if (pc) any_proper_cross = true;
            if (d < min_core_dist) min_core_dist = d;
        }
    }

    // If cores are strictly separated beyond guard (and neither contains the other)
    if (best_neg == 0.0L && !any_proper_cross && min_core_dist > 0.0L) {
        const ld cl = min_core_dist - rsum;
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }

    // Cores touch or overlap (or have vertex inside): clip A against B (Sutherland-Hodgman in long double)
    // to find an exact interior witness point of A cap B and its exact distance to both boundaries!
    std::vector<Vec2LD> poly = a.v;
    for (size_t j = 0; j < nb && !poly.empty(); ++j) {
        const Vec2LD b0 = b.v[j], b1 = b.v[(j + 1) % nb];
        const Vec2LD e = b1 - b0;
        std::vector<Vec2LD> nxt;
        for (size_t k = 0; k < poly.size(); ++k) {
            const Vec2LD s = poly[k];
            const Vec2LD t = poly[(k + 1) % poly.size()];
            const ld cs = cross(e, s - b0);
            const ld ct = cross(e, t - b0);
            if (cs >= 0.0L) nxt.push_back(s);
            if ((cs > 0.0L && ct < 0.0L) || (cs < 0.0L && ct > 0.0L)) {
                const ld alpha = cs / (cs - ct);
                nxt.push_back(s + alpha * (t - s));
            }
        }
        poly.swap(nxt);
    }

    ld depth_witness = -best_neg; // >= 0
    if (poly.size() >= 3) {
        Vec2LD cen{0.0L, 0.0L};
        for (const auto& q : poly) { cen.x += q.x; cen.y += q.y; }
        cen.x /= static_cast<ld>(poly.size());
        cen.y /= static_cast<ld>(poly.size());
        const ld sda = signed_dist_point_convexpoly(cen, a.v);
        const ld sdb = signed_dist_point_convexpoly(cen, b.v);
        if (sda < 0.0L && sdb < 0.0L) {
            // Certified strict interior witness point! Depth >= min(|sda|, |sdb|) > 0.
            // True Minkowski penetration depth is at least 2 * inradius of (A cap B) >= inradius!
            depth_witness = std::max(depth_witness, std::min(-sda, -sdb));
        }
    }

    if (depth_witness > 0.0L) {
        const ld cl = -(depth_witness + rsum);
        if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
        return {ContactVerdict::UNDECIDED, cl};
    }
    // Cores touch only at boundary (0 interior depth):
    const ld cl = min_core_dist - rsum;
    if (cl < -eps_guard) return {ContactVerdict::OVERLAP, cl};
    if (cl > eps_guard) return {ContactVerdict::DISJOINT, cl};
    return {ContactVerdict::UNDECIDED, cl};
}

// ============================================================================
// Naive Serial RSA Engine & Tape Structures
// ============================================================================

struct Proposal {
    uint64_t idx = 0;
    bool has_timestamp = false;
    double timestamp = 0.0;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
};

struct AcceptedParticle {
    uint64_t proposal_idx = 0;
    bool has_timestamp = false;
    double timestamp = 0.0;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    std::vector<WorldPrim> base_prims; // at shift (0, 0)
};

enum class Decision : uint8_t {
    ACCEPT = 0,
    REJECT = 1,
    UNDECIDED = 2
};

inline const char* decision_str(Decision d) noexcept {
    switch (d) {
        case Decision::ACCEPT: return "ACCEPT";
        case Decision::REJECT: return "REJECT";
        case Decision::UNDECIDED: return "UNDECIDED";
    }
    return "UNKNOWN";
}

struct DecisionRecord {
    uint64_t idx = 0;
    bool has_timestamp = false;
    double timestamp = 0.0;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    Decision decision = Decision::ACCEPT;
    int64_t blocker_pid = -1;     // index in accepted[] (0-based), or -1 if ACCEPT
    int64_t blocker_prop_idx = -1;// original proposal idx of blocker, or -1
    int blocker_sx = 0;
    int blocker_sy = 0;
    double clearance = 0.0;
};

struct RunResult {
    std::string shape_id;
    std::string oracle_mode;
    double L = 0.0;
    double eps_guard = 1e-11;
    bool saturated = false; // ALWAYS false for finite-prefix naive RSA!
    std::string stop_reason = "finite_prefix_stop";
    uint64_t n_proposals = 0;
    uint64_t n_accepted = 0;
    uint64_t n_rejected = 0;
    uint64_t n_undecided = 0;
    uint64_t total_pair_image_checks = 0;
    int periodic_lim = 1;
    std::vector<AcceptedParticle> accepted;
    std::vector<DecisionRecord> decisions;
};

inline std::vector<WorldPrim> build_world_prims(const Shape& sh, ld x, ld y, ld theta) {
    const ld ct = std::cos(theta);
    const ld st = std::sin(theta);
    std::vector<WorldPrim> out;
    out.reserve(sh.prims.size());
    for (const auto& p : sh.prims) out.push_back(transform_prim(p, x, y, ct, st));
    return out;
}

inline WorldPrim shift_world_prim(const WorldPrim& wp, ld sx, ld sy) {
    WorldPrim out = wp;
    out.c.x += sx; out.c.y += sy;
    out.p0.x += sx; out.p0.y += sy;
    out.p1.x += sx; out.p1.y += sy;
    for (auto& q : out.v) { q.x += sx; q.y += sy; }
    return out;
}

// Check single pair (probe_prims vs placed_prims shifted by (ox, oy)) across ALL primitive pairs.
inline ContactResult shapes_contact_exact(
    const std::vector<WorldPrim>& pa,
    const std::vector<WorldPrim>& pb_base,
    ld ox, ld oy,
    ld eps_guard
) {
    ContactResult worst{ContactVerdict::DISJOINT, std::numeric_limits<ld>::infinity()};
    for (const auto& a : pa) {
        for (const auto& b0 : pb_base) {
            WorldPrim b = (ox == 0.0L && oy == 0.0L) ? b0 : shift_world_prim(b0, ox, oy);
            ContactResult r = prim_contact(a, b, eps_guard);
            if (r.clearance < worst.clearance) worst.clearance = r.clearance;
            if (r.verdict == ContactVerdict::OVERLAP) {
                return {ContactVerdict::OVERLAP, r.clearance};
            }
            if (r.verdict == ContactVerdict::UNDECIDED) {
                worst.verdict = ContactVerdict::UNDECIDED;
            }
        }
    }
    return worst;
}

// Pure naive serial RSA on an explicit proposal tape.
// Tests every proposal against EVERY accepted particle (0..n_acc-1) and EVERY
// periodic image (sx, sy) in [-lim, lim]^2. Also tests self-overlap against
// periodic copies of itself when L <= 2*r_max (non-zero (sx, sy))!
inline RunResult run_naive_serial_rsa(
    const Shape& sh,
    double L_double,
    const std::vector<Proposal>& tape,
    double eps_guard_d = 1e-11,
    bool stop_on_undecided = true
) {
    if (!(L_double > 0.0) || !std::isfinite(L_double))
        throw std::runtime_error("Box size L must be finite and positive");
    const ld L = static_cast<ld>(L_double);
    const ld eps_guard = static_cast<ld>(eps_guard_d);
    // Conservative periodic image range: covers all images where shifted centers can come within 2*r_max
    // Since x, y in [0, L), |x_b - x_a| < L, so |(x_b + sx*L) - x_a| < 2*r_max requires |sx| <= ceil(2*r_max/L) + 1.
    const int lim = std::max(1, static_cast<int>(std::ceil((2.0L * sh.r_max) / L)) + 1);

    RunResult res;
    res.shape_id = sh.id;
    res.oracle_mode = sh.oracle_mode;
    res.L = L_double;
    res.eps_guard = eps_guard_d;
    res.saturated = false;
    res.stop_reason = "finite_prefix_stop";
    res.periodic_lim = lim;
    res.decisions.reserve(tape.size());

    for (const auto& prop : tape) {
        if (prop.x < 0.0 || prop.x >= L_double || prop.y < 0.0 || prop.y >= L_double) {
            throw std::runtime_error("Proposal coordinates out of [0, L) at idx=" + std::to_string(prop.idx));
        }
        ++res.n_proposals;
        auto probe_prims = build_world_prims(sh, static_cast<ld>(prop.x), static_cast<ld>(prop.y), static_cast<ld>(prop.theta));

        DecisionRecord rec;
        rec.idx = prop.idx;
        rec.has_timestamp = prop.has_timestamp;
        rec.timestamp = prop.timestamp;
        rec.x = prop.x;
        rec.y = prop.y;
        rec.theta = prop.theta;
        rec.decision = Decision::ACCEPT;
        rec.blocker_pid = -1;
        rec.blocker_prop_idx = -1;

        ld min_cl = std::numeric_limits<ld>::infinity();
        bool found_overlap = false;
        bool found_undecided = false;
        int64_t undec_pid = -1, undec_pidx = -1;
        int undec_sx = 0, undec_sy = 0;
        ld undec_cl = 0.0L;

        // Check self-overlap with own non-zero periodic images (matters when L <= 2*r_max)
        for (int sx = -lim; sx <= lim && !found_overlap; ++sx) {
            for (int sy = -lim; sy <= lim && !found_overlap; ++sy) {
                if (sx == 0 && sy == 0) continue;
                ++res.total_pair_image_checks;
                ContactResult r = shapes_contact_exact(probe_prims, probe_prims,
                                                       static_cast<ld>(sx) * L, static_cast<ld>(sy) * L, eps_guard);
                if (r.clearance < min_cl) min_cl = r.clearance;
                if (r.verdict == ContactVerdict::OVERLAP) {
                    found_overlap = true;
                    rec.decision = Decision::REJECT;
                    rec.blocker_pid = -2; // self periodic image overlap
                    rec.blocker_prop_idx = static_cast<int64_t>(prop.idx);
                    rec.blocker_sx = sx;
                    rec.blocker_sy = sy;
                    rec.clearance = static_cast<double>(r.clearance);
                } else if (r.verdict == ContactVerdict::UNDECIDED && !found_undecided) {
                    found_undecided = true;
                    undec_pid = -2;
                    undec_pidx = static_cast<int64_t>(prop.idx);
                    undec_sx = sx; undec_sy = sy;
                    undec_cl = r.clearance;
                }
            }
        }

        // Check against EVERY already-accepted particle in strict acceptance order 0..N-1
        for (size_t j = 0; j < res.accepted.size() && !found_overlap; ++j) {
            const auto& acc = res.accepted[j];
            for (int sx = -lim; sx <= lim && !found_overlap; ++sx) {
                for (int sy = -lim; sy <= lim && !found_overlap; ++sy) {
                    ++res.total_pair_image_checks;
                    ContactResult r = shapes_contact_exact(probe_prims, acc.base_prims,
                                                           static_cast<ld>(sx) * L, static_cast<ld>(sy) * L, eps_guard);
                    if (r.clearance < min_cl) min_cl = r.clearance;
                    if (r.verdict == ContactVerdict::OVERLAP) {
                        found_overlap = true;
                        rec.decision = Decision::REJECT;
                        rec.blocker_pid = static_cast<int64_t>(j);
                        rec.blocker_prop_idx = static_cast<int64_t>(acc.proposal_idx);
                        rec.blocker_sx = sx;
                        rec.blocker_sy = sy;
                        rec.clearance = static_cast<double>(r.clearance);
                    } else if (r.verdict == ContactVerdict::UNDECIDED && !found_undecided) {
                        found_undecided = true;
                        undec_pid = static_cast<int64_t>(j);
                        undec_pidx = static_cast<int64_t>(acc.proposal_idx);
                        undec_sx = sx; undec_sy = sy;
                        undec_cl = r.clearance;
                    }
                }
            }
        }

        if (found_overlap) {
            ++res.n_rejected;
            res.decisions.push_back(rec);
        } else if (found_undecided) {
            ++res.n_undecided;
            rec.decision = Decision::UNDECIDED;
            rec.blocker_pid = undec_pid;
            rec.blocker_prop_idx = undec_pidx;
            rec.blocker_sx = undec_sx;
            rec.blocker_sy = undec_sy;
            rec.clearance = static_cast<double>(undec_cl);
            res.decisions.push_back(rec);
            if (stop_on_undecided) {
                res.stop_reason = "stopped_on_undecided_contact";
                break;
            }
        } else {
            rec.decision = Decision::ACCEPT;
            rec.clearance = std::isfinite(static_cast<double>(min_cl)) ? static_cast<double>(min_cl) : 1e300;
            ++res.n_accepted;
            res.decisions.push_back(rec);
            res.accepted.push_back({prop.idx, prop.has_timestamp, prop.timestamp,
                                    prop.x, prop.y, prop.theta, std::move(probe_prims)});
        }
    }
    return res;
}

// ============================================================================
// Fixed Proposal Tape Generation & I/O (TSV with exact 17-digit IEEE-754)
// ============================================================================

inline double u01_from_u64(uint64_t u) noexcept {
    // Exact 53-bit uniform double in [0, 1)
    return static_cast<double>(u >> 11) * (1.0 / 9007199254740992.0);
}

inline std::vector<Proposal> generate_uniform_tape(
    double L, double theta_period, uint64_t n_proposals, uint64_t seed, bool with_timestamps
) {
    std::mt19937_64 rng(seed);
    std::vector<Proposal> tape;
    tape.reserve(n_proposals);
    double t = 0.0;
    const double inv_area = 1.0 / (L * L);
    for (uint64_t i = 0; i < n_proposals; ++i) {
        Proposal p;
        p.idx = i;
        p.has_timestamp = with_timestamps;
        if (with_timestamps) {
            double u = 1.0 - u01_from_u64(rng());
            t += -std::log(u) * inv_area;
            p.timestamp = t;
        }
        p.x = u01_from_u64(rng()) * L;
        p.y = u01_from_u64(rng()) * L;
        p.theta = u01_from_u64(rng()) * theta_period;
        tape.push_back(p);
    }
    return tape;
}

inline void write_tape(const std::string& path, const std::vector<Proposal>& tape) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open tape for writing: " + path);
    const bool ts = !tape.empty() && tape[0].has_timestamp;
    if (ts) out << "# idx\ttimestamp\tx\ty\ttheta\n";
    else out << "# idx\tx\ty\ttheta\n";
    out << std::setprecision(17);
    for (const auto& p : tape) {
        out << p.idx << '\t';
        if (ts) out << p.timestamp << '\t';
        out << p.x << '\t' << p.y << '\t' << p.theta << '\n';
    }
}

inline std::vector<Proposal> read_tape(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open tape for reading: " + path);
    std::vector<Proposal> tape;
    std::string line;
    bool has_ts = false;
    bool format_detected = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.find("timestamp") != std::string::npos) { has_ts = true; format_detected = true; }
            continue;
        }
        for (char& ch : line) if (ch == ',') ch = ' ';
        std::istringstream iss(line);
        std::vector<std::string> toks;
        std::string tok;
        while (iss >> tok) toks.push_back(tok);
        if (toks.size() < 4) continue;
        if (!format_detected) {
            has_ts = (toks.size() >= 5);
            format_detected = true;
        }
        Proposal p;
        p.idx = std::stoull(toks[0]);
        p.has_timestamp = has_ts;
        if (has_ts) {
            p.timestamp = std::stod(toks[1]);
            p.x = std::stod(toks[2]);
            p.y = std::stod(toks[3]);
            p.theta = std::stod(toks[4]);
        } else {
            p.x = std::stod(toks[1]);
            p.y = std::stod(toks[2]);
            p.theta = std::stod(toks[3]);
        }
        tape.push_back(p);
    }
    return tape;
}

inline void write_decisions(const std::string& path, const std::vector<DecisionRecord>& recs) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open decisions file: " + path);
    out << "# idx\ttimestamp\tx\ty\ttheta\tdecision\tblocker_pid\tblocker_prop_idx\tsx\tsy\tclearance\n";
    out << std::setprecision(17);
    for (const auto& r : recs) {
        out << r.idx << '\t'
            << (r.has_timestamp ? std::to_string(r.timestamp) : "-") << '\t'
            << r.x << '\t' << r.y << '\t' << r.theta << '\t'
            << decision_str(r.decision) << '\t'
            << r.blocker_pid << '\t' << r.blocker_prop_idx << '\t'
            << r.blocker_sx << '\t' << r.blocker_sy << '\t'
            << r.clearance << '\n';
    }
}

inline void write_accepted(const std::string& path, const std::vector<AcceptedParticle>& acc) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open accepted poses file: " + path);
    out << "# pid\tproposal_idx\ttimestamp\tx\ty\ttheta\n";
    out << std::setprecision(17);
    for (size_t i = 0; i < acc.size(); ++i) {
        const auto& a = acc[i];
        out << i << '\t' << a.proposal_idx << '\t'
            << (a.has_timestamp ? std::to_string(a.timestamp) : "-") << '\t'
            << a.x << '\t' << a.y << '\t' << a.theta << '\n';
    }
}

inline void write_summary_json(const std::string& path, const RunResult& res) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open summary JSON: " + path);
    out << std::setprecision(17);
    out << "{\n"
        << "  \"shape_id\": \"" << res.shape_id << "\",\n"
        << "  \"oracle_mode\": \"" << res.oracle_mode << "\",\n"
        << "  \"L\": " << res.L << ",\n"
        << "  \"eps_guard\": " << res.eps_guard << ",\n"
        << "  \"saturated\": false,\n"
        << "  \"stop_reason\": \"" << res.stop_reason << "\",\n"
        << "  \"periodic_lim\": " << res.periodic_lim << ",\n"
        << "  \"n_proposals\": " << res.n_proposals << ",\n"
        << "  \"n_accepted\": " << res.n_accepted << ",\n"
        << "  \"n_rejected\": " << res.n_rejected << ",\n"
        << "  \"n_undecided\": " << res.n_undecided << ",\n"
        << "  \"total_pair_image_checks\": " << res.total_pair_image_checks << "\n"
        << "}\n";
}

// ============================================================================
// Built-in Canonical Reference Shapes (100% Independent Geometry)
// ============================================================================

inline Shape make_unit_disk() {
    Shape sh;
    sh.id = "disk";
    sh.theta_period = TWO_PI_LD;
    sh.area = 1.0L;
    Prim p;
    p.kind = PrimKind::Disk;
    p.r = 1.0L / std::sqrt(PI_LD);
    p.c = {0.0L, 0.0L};
    sh.prims.push_back(p);
    sh.finalize();
    return sh;
}

inline Shape make_unit_dimer() {
    // Two disks of radius r at (-0.6*r, 0) and (+0.6*r, 0), normalized to unit area
    // Matching atlas dimer: x = +-0.6, r = 1.0 -> overlap lens area = 2*r^2*acos(0.6) - 2*0.6*0.8*r^2
    const ld r0 = 1.0L, d = 1.2L;
    const ld lens = 2.0L * r0 * r0 * std::acos(d / (2.0L * r0)) - 0.5L * d * std::sqrt(4.0L * r0 * r0 - d * d);
    const ld raw_area = 2.0L * PI_LD * r0 * r0 - lens;
    const ld sc = 1.0L / std::sqrt(raw_area);
    Shape sh;
    sh.id = "dimer";
    sh.theta_period = PI_LD;
    sh.area = 1.0L;
    sh.prims.push_back({PrimKind::Disk, r0 * sc, {-0.6L * sc, 0.0L}, {}, {}, {}});
    sh.prims.push_back({PrimKind::Disk, r0 * sc, {+0.6L * sc, 0.0L}, {}, {}, {}});
    sh.finalize();
    return sh;
}

inline Shape make_nonconvex_arrow() {
    // Exact rotating non-convex dart/arrow union of 2 convex polygons
    Shape sh;
    sh.id = "arrow";
    sh.theta_period = TWO_PI_LD;
    sh.area = 1.0L;
    Prim p1;
    p1.kind = PrimKind::Poly;
    p1.r = 0.0L;
    p1.v = {
        {0.16984155512168936L,  0.9367898880786056L},
        {-0.7359800721939873L, -0.5351702563093688L},
        {0.16984155512168936L, -0.6483979597238283L},
        {0.28306925853614895L,  0.030968260762929148L}
    };
    Prim p2;
    p2.kind = PrimKind::Poly;
    p2.r = 0.0L;
    p2.v = {
        {0.16984155512168936L,  0.9367898880786056L},
        {0.28306925853614895L,  0.030968260762929148L},
        {0.7359800721939873L,  -0.19548714606598996L}
    };
    sh.prims.push_back(p1);
    sh.prims.push_back(p2);
    sh.finalize();
    return sh;
}

inline Shape make_c_ring16(bool normalize_scale = false, ld scale_override = 1.0L) {
    // Exact 16-capsule non-convex C-ring (radius 1, gap 90 deg, capsule r=0.14)
    Shape sh;
    sh.id = "c_ring16";
    sh.theta_period = TWO_PI_LD;
    const ld sc = normalize_scale ? scale_override : 1.0L;
    for (int i = 0; i < 16; ++i) {
        const ld a0 = 0.25L * PI_LD + (1.5L * PI_LD) * static_cast<ld>(i) / 16.0L;
        const ld a1 = 0.25L * PI_LD + (1.5L * PI_LD) * static_cast<ld>(i + 1) / 16.0L;
        Prim p;
        p.kind = PrimKind::Capsule;
        p.r = 0.14L * sc;
        p.p0 = {sc * std::cos(a0), sc * std::sin(a0)};
        p.p1 = {sc * std::cos(a1), sc * std::sin(a1)};
        sh.prims.push_back(p);
    }
    sh.finalize();
    return sh;
}

// First-divergence locator between two decision streams (must correspond to the same tape!)
struct DivergenceReport {
    bool identical = true;
    size_t compared = 0;
    size_t first_idx_pos = 0;
    DecisionRecord ref_rec{};
    DecisionRecord cand_rec{};
    std::string reason;
};

inline DivergenceReport find_first_divergence(
    const std::vector<DecisionRecord>& ref,
    const std::vector<DecisionRecord>& cand
) {
    DivergenceReport rep;
    const size_t n = std::min(ref.size(), cand.size());
    rep.compared = n;
    for (size_t i = 0; i < n; ++i) {
        if (ref[i].idx != cand[i].idx) {
            rep.identical = false;
            rep.first_idx_pos = i;
            rep.ref_rec = ref[i];
            rep.cand_rec = cand[i];
            rep.reason = "proposal_idx_mismatch";
            return rep;
        }
        if (ref[i].decision != cand[i].decision) {
            rep.identical = false;
            rep.first_idx_pos = i;
            rep.ref_rec = ref[i];
            rep.cand_rec = cand[i];
            rep.reason = "decision_mismatch";
            return rep;
        }
    }
    if (ref.size() != cand.size()) {
        rep.identical = false;
        rep.first_idx_pos = n;
        rep.reason = "length_mismatch";
    }
    return rep;
}

} // namespace naive_rsa
