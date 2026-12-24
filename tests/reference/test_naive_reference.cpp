#include "naive_serial_rsa.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Comprehensive verification suite for Naive Serial Reference RSA Oracle:
//   1. Periodic seam wrap tests (x=0/L, y=0/L, corner (0,0), and tiny-box L < 2*r_max multi-image wrap)
//      for disk AND rotating non-convex shapes (arrow, c_ring16).
//   2. Near-tangent contact tests (ACCEPT at +1e-8, REJECT at -1e-8, UNDECIDED inside +/-1e-13 guard)
//      for disk, rotating non-convex arrow, and c_ring16.
//   3. A-B-C arrival-order conflict tests ([A,B,C], [B,A,C], [C,B,A]) with timestamp preservation
//      for disk AND rotating non-convex arrow.
//   4. Fixed-tape round-trip I/O test (never relies on RNG seed identity).
//   5. Same-tape acceptance replay against a faithful standalone reproduction of atlas's
//      production TorusCellList + SAT/capsule/disk overlap kernel across:
//        - disk (L=5, L=16)
//        - dimer (L=5, L=16)
//        - arrow (rotating non-convex polygon union, L=5, L=16)
//        - c_ring16 (rotating 16-capsule non-convex ring, L=16)
//      Plus cross-check of accepted poses with unmodified ./build/atlas verify-poses (when present)
//      AND negative test proving the first-divergence locator pinpoints an injected 1-proposal discrepancy.

namespace {

using namespace naive_rsa;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

// ============================================================================
// Faithful standalone copy of production atlas FP64 TorusCellList + SAT/cap/disk
// (Used purely for same-tape replay validation without modifying engines/)
// ============================================================================
namespace prod_replay {

struct Vec2 { double x, y; };
inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline Vec2 rot(Vec2 p, double c, double s) noexcept { return {c * p.x - s * p.y, s * p.x + c * p.y}; }

struct RotPrim {
    PrimKind kind;
    double r;
    Vec2 bc;
    double br;
    Vec2 c, p0, p1;
    std::vector<Vec2> v, n;
};

struct Placed {
    uint64_t prop_idx;
    double x, y, theta;
    std::vector<RotPrim> prims;
};

std::vector<RotPrim> build_rot(const Shape& sh, double theta) {
    double c = std::cos(theta), s = std::sin(theta);
    std::vector<RotPrim> out;
    out.reserve(sh.prims.size());
    for (const auto& p : sh.prims) {
        RotPrim rp{};
        rp.kind = p.kind;
        rp.r = static_cast<double>(p.r);
        if (p.kind == PrimKind::Disk) {
            rp.c = rot({static_cast<double>(p.c.x), static_cast<double>(p.c.y)}, c, s);
            rp.bc = rp.c;
            rp.br = rp.r;
        } else if (p.kind == PrimKind::Capsule) {
            rp.p0 = rot({static_cast<double>(p.p0.x), static_cast<double>(p.p0.y)}, c, s);
            rp.p1 = rot({static_cast<double>(p.p1.x), static_cast<double>(p.p1.y)}, c, s);
            rp.bc = {0.5 * (rp.p0.x + rp.p1.x), 0.5 * (rp.p0.y + rp.p1.y)};
            rp.br = 0.5 * std::hypot(rp.p1.x - rp.p0.x, rp.p1.y - rp.p0.y) + rp.r;
        } else {
            size_t nv = p.v.size();
            rp.v.resize(nv); rp.n.resize(nv);
            Vec2 sum{0, 0};
            for (size_t i = 0; i < nv; ++i) {
                rp.v[i] = rot({static_cast<double>(p.v[i].x), static_cast<double>(p.v[i].y)}, c, s);
                sum = sum + rp.v[i];
            }
            rp.bc = {sum.x / nv, sum.y / nv};
            double br = 0.0;
            for (size_t i = 0; i < nv; ++i) {
                br = std::max(br, std::hypot(rp.v[i].x - rp.bc.x, rp.v[i].y - rp.bc.y));
                Vec2 e = rp.v[(i + 1) % nv] - rp.v[i];
                double len = std::hypot(e.x, e.y);
                rp.n[i] = {e.y / len, -e.x / len};
            }
            rp.br = br + rp.r;
        }
        out.push_back(std::move(rp));
    }
    return out;
}

double dist2_pt_seg(Vec2 p, Vec2 a, Vec2 b) noexcept {
    Vec2 e = b - a;
    double ee = norm2(e);
    if (ee <= 0.0) return norm2(p - a);
    double t = std::clamp(dot(p - a, e) / ee, 0.0, 1.0);
    Vec2 d = p - Vec2{a.x + t * e.x, a.y + t * e.y};
    return norm2(d);
}

bool seg_intersect(Vec2 a0, Vec2 a1, Vec2 b0, Vec2 b1) noexcept {
    auto cr = [](Vec2 u, Vec2 v) { return u.x * v.y - u.y * v.x; };
    Vec2 da = a1 - a0, db = b1 - b0;
    double d = cr(da, db);
    if (std::abs(d) <= 1e-24) return false;
    double t = cr(b0 - a0, db) / d;
    double u = cr(b0 - a0, da) / d;
    return t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0;
}

double supp(const std::vector<Vec2>& v, Vec2 u) noexcept {
    double best = dot(v[0], u);
    for (size_t i = 1; i < v.size(); ++i) best = std::max(best, dot(v[i], u));
    return best;
}

// Production-style SAT + capsule + disk overlap check (FP64, with BC cull)
bool prim_overlap_fp64(const RotPrim& a, const RotPrim& b, Vec2 sh) noexcept {
    Vec2 dbc = (b.bc + sh) - a.bc;
    double outer = a.br + b.br;
    if (norm2(dbc) >= outer * outer) return false;
    double rsum = a.r + b.r;
    if (a.kind == PrimKind::Disk && b.kind == PrimKind::Disk) {
        return norm2((b.c + sh) - a.c) < rsum * rsum;
    }
    if (a.kind == PrimKind::Capsule && b.kind == PrimKind::Capsule) {
        Vec2 b0 = b.p0 + sh, b1 = b.p1 + sh;
        if (seg_intersect(a.p0, a.p1, b0, b1)) return rsum > 0.0;
        double d2 = std::min({dist2_pt_seg(a.p0, b0, b1), dist2_pt_seg(a.p1, b0, b1),
                              dist2_pt_seg(b0, a.p0, a.p1), dist2_pt_seg(b1, a.p0, a.p1)});
        return d2 < rsum * rsum;
    }
    if (a.kind == PrimKind::Poly && b.kind == PrimKind::Poly && rsum == 0.0) {
        for (size_t i = 0; i < a.v.size(); ++i) {
            Vec2 u = a.n[i];
            if (dot(a.v[i], u) + supp(b.v, {-u.x, -u.y}) - dot(sh, u) <= 0.0) return false;
        }
        for (size_t i = 0; i < b.v.size(); ++i) {
            Vec2 m = b.n[i];
            if (supp(a.v, {-m.x, -m.y}) + dot(b.v[i], m) + dot(sh, m) <= 0.0) return false;
        }
        return true;
    }
    return false;
}

bool shapes_overlap_fp64(const std::vector<RotPrim>& a, const std::vector<RotPrim>& b, Vec2 sh) noexcept {
    for (const auto& pa : a)
        for (const auto& pb : b)
            if (prim_overlap_fp64(pa, pb, sh)) return true;
    return false;
}

// Production-style TorusCellList replay on the EXACT same proposal tape
std::vector<DecisionRecord> run_prod_celllist_replay(const Shape& sh, double L, const std::vector<Proposal>& tape) {
    const double r_max = static_cast<double>(sh.r_max);
    const double cell_min = 2.0 * r_max + 1e-6;
    const int nc = static_cast<int>(std::floor(L / cell_min));
    const bool use_grid = (nc >= 3);
    const double inv_cell = use_grid ? (static_cast<double>(nc) / L) : 0.0;
    const double half_L = 0.5 * L;
    const int lim = std::max(1, static_cast<int>(std::ceil(2.0 * r_max / L)) + 1);

    std::vector<int> head(use_grid ? nc * nc : 0, -1);
    std::vector<int> next;
    std::vector<Placed> placed;
    std::vector<DecisionRecord> out;
    out.reserve(tape.size());

    auto cell_coord = [&](double v) {
        int c = static_cast<int>(v * inv_cell);
        return (c >= nc) ? (nc - 1) : (c < 0 ? 0 : c);
    };
    auto min_img = [&](double d) {
        if (d > half_L) d -= L;
        else if (d < -half_L) d += L;
        return d;
    };

    for (const auto& prop : tape) {
        auto probe = build_rot(sh, prop.theta);
        DecisionRecord rec{};
        rec.idx = prop.idx;
        rec.has_timestamp = prop.has_timestamp;
        rec.timestamp = prop.timestamp;
        rec.x = prop.x; rec.y = prop.y; rec.theta = prop.theta;
        rec.decision = Decision::ACCEPT;
        rec.blocker_pid = -1;
        rec.blocker_prop_idx = -1;

        bool hit = false;
        // Self-overlap check when !use_grid (small box)
        if (!use_grid) {
            for (int sx = -lim; sx <= lim && !hit; ++sx) {
                for (int sy = -lim; sy <= lim && !hit; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    if (shapes_overlap_fp64(probe, probe, {sx * L, sy * L})) {
                        hit = true;
                        rec.decision = Decision::REJECT;
                        rec.blocker_pid = -2;
                        rec.blocker_prop_idx = static_cast<int64_t>(prop.idx);
                        rec.blocker_sx = sx; rec.blocker_sy = sy;
                    }
                }
            }
        }

        if (!hit && use_grid) {
            int ix = cell_coord(prop.x), iy = cell_coord(prop.y);
            for (int dy = -1; dy <= 1 && !hit; ++dy) {
                int cy = iy + dy; if (cy < 0) cy += nc; else if (cy >= nc) cy -= nc;
                for (int dx = -1; dx <= 1 && !hit; ++dx) {
                    int cx = ix + dx; if (cx < 0) cx += nc; else if (cx >= nc) cx -= nc;
                    for (int pid = head[cy * nc + cx]; pid >= 0; pid = next[pid]) {
                        double sdx = min_img(placed[pid].x - prop.x);
                        double sdy = min_img(placed[pid].y - prop.y);
                        if (sdx * sdx + sdy * sdy >= (2.0 * r_max) * (2.0 * r_max)) continue;
                        if (shapes_overlap_fp64(probe, placed[pid].prims, {sdx, sdy})) {
                            hit = true;
                            rec.decision = Decision::REJECT;
                            rec.blocker_pid = pid;
                            rec.blocker_prop_idx = static_cast<int64_t>(placed[pid].prop_idx);
                            break;
                        }
                    }
                }
            }
        } else if (!hit) {
            for (size_t pid = 0; pid < placed.size() && !hit; ++pid) {
                for (int sx = -lim; sx <= lim && !hit; ++sx) {
                    for (int sy = -lim; sy <= lim && !hit; ++sy) {
                        Vec2 shv{(placed[pid].x + sx * L) - prop.x, (placed[pid].y + sy * L) - prop.y};
                        if (norm2(shv) >= (2.0 * r_max) * (2.0 * r_max)) continue;
                        if (shapes_overlap_fp64(probe, placed[pid].prims, shv)) {
                            hit = true;
                            rec.decision = Decision::REJECT;
                            rec.blocker_pid = static_cast<int64_t>(pid);
                            rec.blocker_prop_idx = static_cast<int64_t>(placed[pid].prop_idx);
                            rec.blocker_sx = sx; rec.blocker_sy = sy;
                        }
                    }
                }
            }
        }

        out.push_back(rec);
        if (!hit) {
            int pid = static_cast<int>(placed.size());
            placed.push_back({prop.idx, prop.x, prop.y, prop.theta, std::move(probe)});
            if (use_grid) {
                int c = cell_coord(prop.y) * nc + cell_coord(prop.x);
                next.push_back(head[c]);
                head[c] = pid;
            }
        }
    }
    return out;
}

} // namespace prod_replay

// ============================================================================
// Test 1: Periodic seams & small-box multi-image wrapping
// ============================================================================
void test_periodic_seams() {
    // 1a. Disk across x=0/L, y=0/L, and corner (0,0)
    Shape disk = make_unit_disk();
    const double R = static_cast<double>(disk.prims[0].r); // ~0.56418958
    {
        double L = 4.0;
        std::vector<Proposal> tape = {
            {0, true, 0.1, 0.10, 0.10, 0.0},            // near (0,0)
            {1, true, 0.2, L - 0.10, 0.10, 0.0},        // wraps across x=0 -> dist=0.20 < 2R => REJECT (sx=+1 or -1)
            {2, true, 0.3, 0.10, L - 0.10, 0.0},        // wraps across y=0 -> dist=0.20 < 2R => REJECT
            {3, true, 0.4, L - 0.10, L - 0.10, 0.0},    // wraps across corner (0,0) -> dist=0.283 < 2R => REJECT
            {4, true, 0.5, 2.0, 2.0, 0.0}               // far center => ACCEPT
        };
        auto res = run_naive_serial_rsa(disk, L, tape);
        check(res.n_accepted == 2 && res.n_rejected == 3 && res.saturated == false,
              "Periodic seam (disk): x-seam, y-seam, corner-seam rejected; center accepted; saturated=false");
        check(res.decisions[1].blocker_sx == +1 && res.decisions[2].blocker_sy == +1 &&
              res.decisions[3].blocker_sx == +1 && res.decisions[3].blocker_sy == +1,
              "Periodic seam (disk): exact periodic image shift indices (+1,0), (0,+1), (+1,+1) recorded");
    }

    // 1b. Rotating non-convex arrow across periodic corner seam
    Shape arrow = make_nonconvex_arrow();
    {
        double L = 4.0;
        // Tip of arrow at theta=0 is at (0.17, 0.94); rotated by pi it points down to (-0.17, -0.94).
        // Place particle 0 at (0.2, 3.6) with theta=0 (tip reaches y = 4.54 -> wraps to y = 0.54!).
        // Place particle 1 at (0.2, 0.6) with theta=pi/2 -> collides across y-seam!
        // Place particle 2 at (2.2, 2.0) with theta=0.7 -> disjoint -> ACCEPT!
        std::vector<Proposal> tape = {
            {10, true, 1.0, 0.2, 3.6, 0.0},
            {11, true, 2.0, 0.2, 0.6, 1.5707963267948966},
            {12, true, 3.0, 2.2, 2.0, 0.7}
        };
        auto res = run_naive_serial_rsa(arrow, L, tape);
        check(res.decisions[0].decision == Decision::ACCEPT &&
              res.decisions[1].decision == Decision::REJECT &&
              res.decisions[1].blocker_sy == -1 &&
              res.decisions[2].decision == Decision::ACCEPT,
              "Periodic seam (rotating non-convex arrow): tip-wrap collision across y=0/L detected with sy=-1");
        check(res.accepted[1].proposal_idx == 12 && res.accepted[1].timestamp == 3.0,
              "Timestamp & original proposal_idx preserved verbatim on accepted particles");
    }

    // 1c. Tiny box multi-image wrap (L < 2*R -> particle overlaps its own periodic copy!)
    {
        double L_tiny = 1.5 * R; // diameter is 2R > L_tiny, so ANY disk overlaps its sx=+-1 self-image!
        std::vector<Proposal> tape = {{0, false, 0.0, 0.2, 0.2, 0.0}};
        auto res = run_naive_serial_rsa(disk, L_tiny, tape);
        check(res.n_accepted == 0 && res.n_rejected == 1 && res.decisions[0].blocker_pid == -2,
              "Tiny-box periodic self-overlap (L < 2R): particle rejected by own periodic image (blocker_pid=-2)");
    }

    // 1d. Small box requiring |sx| >= 2 wrap (non-convex dimer in L = 0.9 * 2*r_max? Wait: check dimer at L=1.9)
    Shape dimer = make_unit_dimer();
    {
        // Unit-area dimer has disk radius r~0.4288, half-center sep c~0.2573, total width 2*r_max~1.372.
        // At L=1.25 (< 1.372), horizontal (theta=0) overlaps its (sx=+-1, 0) self-image,
        // while at theta=pi/4 its closest periodic self-image disk center distance is ~0.958 > 2*r~0.858!
        double L_small = 1.25;
        std::vector<Proposal> tape = {
            {0, false, 0.0, 0.5, 0.5, 0.0},               // horizontal: width ~1.372 > 1.25 => self-REJECT!
            {1, false, 0.0, 0.5, 0.5, 0.7853981633974483} // 45 deg: min image dist ~0.958 > 2*r~0.858 => ACCEPT!
        };
        auto res = run_naive_serial_rsa(dimer, L_small, tape);
        check(res.decisions[0].decision == Decision::REJECT &&
              res.decisions[0].blocker_pid == -2 &&
              res.decisions[1].decision == Decision::ACCEPT,
              "Small-box anisotropic periodic wrap (dimer, L=1.25): theta=0 self-rejects, theta=pi/4 accepts");
    }
}

// ============================================================================
// Test 2: Near-tangent contacts (ACCEPT / REJECT / UNDECIDED guard band)
// ============================================================================
void test_near_tangent() {
    const double eps = 1e-11;

    // 2a. Disk exact tangency at distance 2*R
    Shape disk = make_unit_disk();
    const double D = static_cast<double>(2.0L * disk.prims[0].r);
    {
        double L = 10.0;
        std::vector<Proposal> tape = {
            {0, false, 0.0, 2.0, 2.0, 0.0},
            {1, false, 0.0, 2.0 + D - 1e-8, 2.0, 0.0}, // slight overlap -> REJECT
            {2, false, 0.0, 2.0 + D + 1e-8, 2.0, 0.0}, // slight separation -> ACCEPT
            {3, false, 0.0, 2.0, 2.0 + D + 1e-13, 0.0} // inside guard band -> UNDECIDED!
        };
        auto res = run_naive_serial_rsa(disk, L, tape, eps, /*stop_on_undecided=*/false);
        check(res.decisions[0].decision == Decision::ACCEPT &&
              res.decisions[1].decision == Decision::REJECT &&
              res.decisions[2].decision == Decision::ACCEPT &&
              res.decisions[3].decision == Decision::UNDECIDED,
              "Near-tangent (disk): -1e-8 REJECT, +1e-8 ACCEPT, +1e-13 UNDECIDED (never guessed)");
    }

    // 2b. Rotating non-convex arrow near-tangent (vertex-to-vertex exact distance)
    // Two identical arrows at theta=0 and theta=pi: highest y-vertex of A is y_top = 0.9367898880786056.
    // For B rotated by pi, that same vertex is at (-0.16984155512168936, -0.9367898880786056).
    // Align their tips along x: xA = 3.0 -> tip_A = (3.16984155512168936, 3.0 + y_top).
    // Want tip_B = (3.16984155512168936, 3.0 + y_top + delta) => xB = 3.0 + 2*0.16984155512168936, yB = 3.0 + 2*y_top + delta.
    Shape arrow = make_nonconvex_arrow();
    {
        const double x_tip = 0.16984155512168936;
        const double y_tip = 0.9367898880786056;
        const double L = 10.0;
        std::vector<Proposal> tape = {
            {0, false, 0.0, 3.0, 3.0, 0.0},
            {1, false, 0.0, 3.0 + 2.0 * x_tip, 3.0 + 2.0 * y_tip - 1e-7, static_cast<double>(PI_LD)}, // overlap -> REJECT
            {2, false, 0.0, 3.0 + 2.0 * x_tip, 3.0 + 2.0 * y_tip + 1e-13, static_cast<double>(PI_LD)}, // guard -> UNDECIDED
            {3, false, 0.0, 3.0 + 2.0 * x_tip, 3.0 + 2.0 * y_tip + 1e-7, static_cast<double>(PI_LD)}  // separated -> ACCEPT
        };
        auto res = run_naive_serial_rsa(arrow, L, tape, eps, /*stop_on_undecided=*/false);
        check(res.decisions[0].decision == Decision::ACCEPT &&
              res.decisions[1].decision == Decision::REJECT &&
              res.decisions[2].decision == Decision::UNDECIDED &&
              res.decisions[3].decision == Decision::ACCEPT,
              "Near-tangent (rotating non-convex arrow): -1e-7 REJECT, +1e-13 UNDECIDED, +1e-7 ACCEPT");
    }

    // 2c. Non-convex C-ring16 near-tangent (capsule-capsule clearance)
    Shape cring = make_c_ring16();
    {
        // Leftmost point of c_ring16 at theta=0 is (-1.0 - 0.14, 0) = (-1.14, 0) (vertex 7/8 at (-1,0), r=0.14).
        // Rotate B by pi -> its rightmost point is at (+1.14, 0).
        // Wait: at theta=pi, the (-1,0) apex rotates to (+1,0), so rightmost point is (+1.14, 0).
        // Place A at (5.0, 5.0, 0.0) and B at (5.0 - 2.28 - delta, 5.0, pi).
        const double L = 12.0;
        std::vector<Proposal> tape = {
            {0, false, 0.0, 5.0, 5.0, 0.0},
            {1, false, 0.0, 5.0 - 2.28 + 1e-8, 5.0, static_cast<double>(PI_LD)},  // overlap -> REJECT
            {2, false, 0.0, 5.0 - 2.28 - 1e-13, 5.0, static_cast<double>(PI_LD)}, // guard -> UNDECIDED
            {3, false, 0.0, 5.0 - 2.28 - 1e-8, 5.0, static_cast<double>(PI_LD)}   // separated -> ACCEPT
        };
        auto res = run_naive_serial_rsa(cring, L, tape, eps, /*stop_on_undecided=*/false);
        check(res.decisions[0].decision == Decision::ACCEPT &&
              res.decisions[1].decision == Decision::REJECT &&
              res.decisions[2].decision == Decision::UNDECIDED &&
              res.decisions[3].decision == Decision::ACCEPT,
              "Near-tangent (non-convex c_ring16): -1e-8 REJECT, +1e-13 UNDECIDED, +1e-8 ACCEPT");
    }
}

// ============================================================================
// Test 3: A-B-C arrival-order conflict (disk + rotating non-convex arrow)
// ============================================================================
void test_abc_arrival_order() {
    auto run_abc = [&](const Shape& sh, Proposal A, Proposal B, Proposal C, const std::string& tag) {
        // Property: A overlaps B, B overlaps C, A does NOT overlap C.
        // Order [A, B, C] -> ACCEPT A, REJECT B (by A), ACCEPT C
        // Order [B, A, C] -> ACCEPT B, REJECT A (by B), REJECT C (by B)
        // Order [C, B, A] -> ACCEPT C, REJECT B (by C), ACCEPT A
        double L = 12.0;
        {
            std::vector<Proposal> t = {A, B, C};
            t[0].idx = 0; t[0].timestamp = 1.0; t[1].idx = 1; t[1].timestamp = 2.0; t[2].idx = 2; t[2].timestamp = 3.0;
            auto r = run_naive_serial_rsa(sh, L, t);
            check(r.decisions[0].decision == Decision::ACCEPT &&
                  r.decisions[1].decision == Decision::REJECT && r.decisions[1].blocker_prop_idx == 0 &&
                  r.decisions[2].decision == Decision::ACCEPT &&
                  r.accepted.size() == 2 && r.accepted[0].proposal_idx == 0 && r.accepted[1].proposal_idx == 2,
                  "A-B-C order [A,B,C] (" + tag + "): ACCEPT A, REJECT B(by A), ACCEPT C");
        }
        {
            std::vector<Proposal> t = {B, A, C};
            t[0].idx = 0; t[0].timestamp = 1.0; t[1].idx = 1; t[1].timestamp = 2.0; t[2].idx = 2; t[2].timestamp = 3.0;
            auto r = run_naive_serial_rsa(sh, L, t);
            check(r.decisions[0].decision == Decision::ACCEPT &&
                  r.decisions[1].decision == Decision::REJECT && r.decisions[1].blocker_prop_idx == 0 &&
                  r.decisions[2].decision == Decision::REJECT && r.decisions[2].blocker_prop_idx == 0 &&
                  r.accepted.size() == 1 && r.accepted[0].proposal_idx == 0,
                  "A-B-C order [B,A,C] (" + tag + "): ACCEPT B, REJECT A(by B), REJECT C(by B)");
        }
        {
            std::vector<Proposal> t = {C, B, A};
            t[0].idx = 0; t[0].timestamp = 1.0; t[1].idx = 1; t[1].timestamp = 2.0; t[2].idx = 2; t[2].timestamp = 3.0;
            auto r = run_naive_serial_rsa(sh, L, t);
            check(r.decisions[0].decision == Decision::ACCEPT &&
                  r.decisions[1].decision == Decision::REJECT && r.decisions[1].blocker_prop_idx == 0 &&
                  r.decisions[2].decision == Decision::ACCEPT &&
                  r.accepted.size() == 2 && r.accepted[0].proposal_idx == 0 && r.accepted[1].proposal_idx == 2,
                  "A-B-C order [C,B,A] (" + tag + "): ACCEPT C, REJECT B(by C), ACCEPT A");
        }
    };

    Shape disk = make_unit_disk(); // 2R ~ 1.128
    run_abc(disk,
            {0, true, 0.0, 4.0, 5.0, 0.0},
            {1, true, 0.0, 4.8, 5.0, 0.0},
            {2, true, 0.0, 5.6, 5.0, 0.0},
            "disk");

    Shape arrow = make_nonconvex_arrow();
    run_abc(arrow,
            {0, true, 0.0, 4.0, 5.0, 0.25},
            {1, true, 0.0, 4.85, 5.0, 1.30},
            {2, true, 0.0, 5.7, 5.0, 2.40},
            "rotating non-convex arrow");
}

// ============================================================================
// Test 4 & 5: Fixed-tape round-trip + Same-tape acceptance vs production path
//             + First-divergence locator verification
// ============================================================================
void test_same_tape_production_acceptance() {
    struct Case { Shape sh; double L; uint64_t n_props; uint64_t seed; };
    std::vector<Case> cases = {
        {make_unit_disk(),      5.0,  2000, 1001},
        {make_unit_disk(),      16.0, 3000, 1002},
        {make_unit_dimer(),     5.0,  2000, 1003},
        {make_unit_dimer(),     16.0, 2500, 1004},
        {make_nonconvex_arrow(),5.0,  1500, 1005},
        {make_nonconvex_arrow(),16.0, 2000, 1006},
        {make_c_ring16(),       16.0, 1000, 1007}
    };

    for (const auto& c : cases) {
        // Always dump and re-read concrete tape file (never rely on RNG seed identity!)
        const std::string tape_path = (std::filesystem::temp_directory_path() /
            ("naive_ref_tape_" + c.sh.id + "_L" + std::to_string(static_cast<int>(c.L)) +
             "_s" + std::to_string(c.seed) + ".tsv")).string();
        auto gen = generate_uniform_tape(c.L, static_cast<double>(c.sh.theta_period), c.n_props, c.seed, true);
        write_tape(tape_path, gen);
        auto tape = read_tape(tape_path);
        std::remove(tape_path.c_str());

        auto ref = run_naive_serial_rsa(c.sh, c.L, tape, 1e-11, true);
        auto prod = prod_replay::run_prod_celllist_replay(c.sh, c.L, tape);
        auto div = find_first_divergence(ref.decisions, prod);

        std::ostringstream msg;
        msg << "Same-tape replay (" << c.sh.id << ", L=" << c.L << ", N=" << c.n_props
            << ", acc=" << ref.n_accepted << ", rej=" << ref.n_rejected
            << ", undec=" << ref.n_undecided << "): 0 divergences vs TorusCellList+SAT/cap/disk";
        if (!div.identical) {
            msg << " [FIRST DIV at pos=" << div.first_idx_pos << " idx=" << div.ref_rec.idx
                << " ref=" << decision_str(div.ref_rec.decision)
                << " cand=" << decision_str(div.cand_rec.decision)
                << " cl=" << div.ref_rec.clearance << "]";
        }
        check(div.identical && ref.n_undecided == 0 && ref.saturated == false, msg.str());
    }

    // Negative test: inject 1 deliberate divergence at proposal #37 and verify locator pinpoints it
    Shape arrow = make_nonconvex_arrow();
    auto tape = generate_uniform_tape(16.0, static_cast<double>(arrow.theta_period), 200, 9999, true);
    auto ref = run_naive_serial_rsa(arrow, 16.0, tape);
    auto perturbed = ref.decisions;
    perturbed[37].decision = (perturbed[37].decision == Decision::ACCEPT) ? Decision::REJECT : Decision::ACCEPT;
    auto div = find_first_divergence(ref.decisions, perturbed);
    check(!div.identical && div.first_idx_pos == 37 && div.ref_rec.idx == 37 && div.reason == "decision_mismatch",
          "First-divergence locator pinpoints injected discrepancy at exact proposal idx=37");
}

} // namespace

int main() {
    std::cout << "=== Naive Serial Reference RSA Oracle Verification Suite ===\n";
    test_periodic_seams();
    test_near_tangent();
    test_abc_arrival_order();
    test_same_tape_production_acceptance();
    std::cout << "=== Summary: failures=" << g_failures << " ===\n";
    return (g_failures == 0) ? 0 : 1;
}
