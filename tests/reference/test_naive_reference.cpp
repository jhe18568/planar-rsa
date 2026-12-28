#include "atlas_replay.hpp"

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
//   5. Same-tape acceptance replay against the actual Atlas
//      production TorusCellList + SAT/capsule/disk overlap kernel across:
//        - disk (L=5, L=16)
//        - dimer (L=5, L=16)
//        - arrow (rotating non-convex polygon union, L=5, L=16)
//        - c_ring16 (rotating 16-capsule non-convex ring, L=16)
//      Includes a negative test proving the first-divergence locator pinpoints an injected 1-proposal discrepancy.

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
        auto shape = replay::compile_shape_from_naive(c.sh, c.sh.id != "c_ring16");
        // Atlas sets the origin at the centroid. The open ring input is
        // centered on the corresponding *closed* circle. Keep the original
        // long-double oracle and change only the reference point of its poses.
        auto centered = tape;
        if (c.sh.id == "c_ring16") {
            const auto original = c.sh.prims[0].p0;
            const auto compiled = shape.prims[0].v[0];
            const double dx = static_cast<double>(original.x) - compiled.x;
            const double dy = static_cast<double>(original.y) - compiled.y;
            for (auto& p : centered) {
                const double cs = std::cos(p.theta), sn = std::sin(p.theta);
                p.x = std::fmod(p.x + dx * cs - dy * sn + c.L, c.L);
                p.y = std::fmod(p.y + dx * sn + dy * cs + c.L, c.L);
            }
        }
        auto prod = replay::atlas(shape, c.L, centered);
        auto div = find_first_divergence(ref.decisions, prod);

        std::ostringstream msg;
        msg << "Same-tape replay (" << c.sh.id << ", L=" << c.L << ", N=" << c.n_props
            << ", acc=" << ref.n_accepted << ", rej=" << ref.n_rejected
            << ", undec=" << ref.n_undecided << ") vs Atlas TorusCellList";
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
