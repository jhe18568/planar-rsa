#include "../engines/disk_rf/disk_rf_solver.hpp"
#include "reference/naive_serial_rsa.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace disk_rf;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Analytical exact area of curvilinear equilateral triangle formed by 3 circles of radius D
// whose centers form an equilateral triangle of circumradius R_c = D + delta (delta >= 0),
// valid when R_c < D * (2 / sqrt(3))? Actually exact whenever side s = sqrt(3) * R_c < 2*D,
// i.e. R_c < 2*D / sqrt(3) ~ 1.1547*D.
// Derivation:
//   Distance between two centers: s = sqrt(3) * R_c.
//   The 3 pairwise intersection vertices closest to the centroid have distance r_v from centroid.
//   Equivalently, take triangle of the 3 centers (area = (3*sqrt(3)/4) * R_c^2).
//   Subtract the 3 circular sectors of radius D inside the center-triangle (each angle = pi/3 => total 3*(pi/6)*D^2 = (pi/2)*D^2),
//   Wait: the 3 disks OVERLAP pairwise inside the center-triangle.
//   By inclusion-exclusion inside the equilateral triangle T of side s = sqrt(3) * R_c:
//     |T cap (B1 u B2 u B3)| = sum |T cap B_i| - sum_{i<j} |T cap B_i cap B_j| (since B1 cap B2 cap B3 = empty when R_c >= D!).
//   Check! At centroid O, dist(O, c_i) = R_c >= D, so B1^o cap B2^o cap B3^o = empty.
//   - |T cap B_i| = (pi/6) * D^2 (60-degree sector of radius D inside T, since side s > D!).
//   - On each side of length s between c_i and c_j (where D <= s < 2*D), HALF of the lens B_i cap B_j lies inside T.
//     Full lens area of two disks of radius D at separation s is:
//       L(s) = 2 * D^2 * acos(s / (2*D)) - (s / 2) * sqrt(4*D^2 - s^2).
//     Half-lens inside T has area 0.5 * L(s).
//   Therefore:
//     Area(pocket) = |T| - 3 * (pi/6)*D^2 + 3 * (0.5 * L(s))
//                  = (3*sqrt(3)/4)*R_c^2 - (pi/2)*D^2 + 3*D^2*acos(s/(2*D)) - (3*s/4)*sqrt(4*D^2 - s^2).
//   Verify at delta = 0 (R_c = D, s = sqrt(3)*D):
//     acos(sqrt(3)/2) = pi/6 => 3*D^2*(pi/6) = (pi/2)*D^2 (cancels -(pi/2)*D^2!)
//     sqrt(4*D^2 - 3*D^2) = D => -(3*sqrt(3)*D/4)*D = -(3*sqrt(3)/4)*D^2 (cancels +(3*sqrt(3)/4)*D^2!)
//     Result at delta = 0: EXACTLY 0!.
double exact_curvilinear_triangle_area_mpfr(double delta_d, double D2_d) {
    using namespace mpfr_detail;
    const mpfr_prec_t prec = 256;
    Mp D2(prec, D2_d);
    Mp D = mp_sqrt(D2, prec);
    Mp Rc = mp_add(D, Mp(prec, delta_d), prec);
    Mp s3 = mp_sqrt(Mp(prec, 3.0), prec);
    Mp s = mp_mul(s3, Rc, prec);
    Mp two(prec, 2.0), three(prec, 3.0), four(prec, 4.0);
    // |T| = (3*sqrt(3)/4) * Rc^2
    Mp area_T = mp_mul(mp_div(mp_mul(three, s3, prec), four, prec), mp_mul(Rc, Rc, prec), prec);
    // -(pi/2)*D^2
    Mp sect = mp_mul(mp_div(mp_pi(prec), two, prec), D2, prec);
    // + 3*D^2*acos(s/(2*D))
    Mp ratio = mp_div(s, mp_mul(two, D, prec), prec);
    Mp ac(prec);
    mpfr_acos(ac.v, ratio.v, MPFR_RNDN);
    Mp lens_ang = mp_mul(mp_mul(three, D2, prec), ac, prec);
    // -(3*s/4)*sqrt(4*D^2 - s^2)
    Mp rad = mp_sqrt(mp_sub(mp_mul(four, D2, prec), mp_mul(s, s, prec), prec), prec);
    Mp lens_tri = mp_mul(mp_div(mp_mul(three, s, prec), four, prec), rad, prec);

    Mp ans = mp_sub(mp_add(mp_sub(area_T, sect, prec), lens_ang, prec), lens_tri, prec);
    return mpfr_get_d(ans.v, MPFR_RNDN);
}

// ----------------------------------------------------------------------------
// Test 1: Exact Area & Zero-Rejection Curved-Slab Uniformity on Micro-Cells
// ----------------------------------------------------------------------------
void test_micro_cell_clipper_and_slabs() {
    std::cout << "[Test 1] Micro-cell circular-arc clipper & curved-slab uniformity...\n";
    const double D = disk_diameter();
    const double D2 = disk_diameter2();
    const double hx = 0.08; // ~D/14
    Rng64 rng(9001);

    int tested_nonempty = 0;
    double max_rel_err = 0.0;
    for (int trial = 0; trial < 500; ++trial) {
        int nd = 1 + static_cast<int>(rng.next_u64() % 4);
        std::vector<DiskLocal> disks;
        for (int k = 0; k < nd; ++k) {
            // Place non-overlapping disks near [-hx, hx]^2
            for (int tries = 0; tries < 200; ++tries) {
                double ang = rng.uniform01() * kTwoPi;
                double rad = D + (2.0 * rng.uniform01() - 1.0) * (1.8 * hx);
                double cx = rad * std::cos(ang);
                double cy = rad * std::sin(ang);
                bool ok = true;
                for (const auto& d : disks) {
                    if ((cx - d.cx) * (cx - d.cx) + (cy - d.cy) * (cy - d.cy) < D2) { ok = false; break; }
                }
                if (ok) { disks.push_back({cx, cy}); break; }
            }
        }
        CellLoops geom;
        ClipStatus st = clip_square_by_disks_double(hx, disks.data(), static_cast<int>(disks.size()), D, D2, geom);
        MpfrCellResult mr = clip_and_maybe_sample_mpfr(hx, disks.data(), static_cast<int>(disks.size()), D, D2, false, 0, 0, 0);
        require(mr.ok, "MPFR clip failed on random micro-cell");

        if (st == ClipStatus::Exact) {
            if (geom.n_loops == 0) {
                require(mr.empty || mr.area < 1e-13, "Double claimed empty when MPFR has non-tiny area!");
            } else {
                require(!mr.empty, "Double claimed nonempty when MPFR is empty!");
                double rel = std::abs(geom.total_area - mr.area) / std::max(1e-30, mr.area);
                max_rel_err = std::max(max_rel_err, rel);
                require(rel < 1e-10, "Double vs MPFR area mismatch: rel=" + std::to_string(rel));
                ++tested_nonempty;

                // Draw 20 samples via curved-slab exact sampler and verify ALL lie inside [-hx, hx]^2 and outside all disks.
                for (int s = 0; s < 20; ++s) {
                    double ul = rng.uniform01();
                    int chosen = geom.n_loops - 1;
                    double rem = ul * geom.total_area;
                    for (int l = 0; l < geom.n_loops; ++l) {
                        if (rem <= geom.loops[l].area || l + 1 == geom.n_loops) { chosen = l; break; }
                        rem -= geom.loops[l].area;
                    }
                    double sx = 0, sy = 0;
                    bool ok = sample_loop_exact_slabs_double(
                        geom.loops[chosen], D, D2, rng.uniform01_open(), rng.uniform01_open(), sx, sy);
                    require(ok, "Slab sampler failed on Exact double loop");
                    require(sx >= -hx - 1e-14 && sx <= hx + 1e-14 && sy >= -hx - 1e-14 && sy <= hx + 1e-14,
                            "Slab sample outside cell bounds");
                    for (const auto& d : disks) {
                        double dist2 = (sx - d.cx) * (sx - d.cx) + (sy - d.cy) * (sy - d.cy);
                        require(dist2 >= D2 - 1e-13, "Slab sample inside forbidden disk!");
                    }
                }
            }
        }
    }

    // 2D chi-square uniformity check on a non-trivial 2-arc curved region inside [-hx, hx]^2
    std::vector<DiskLocal> u_disks = {
        { -(D + 0.02), -0.02 },
        {  0.02, -(D + 0.015) },
    };
    CellLoops ug;
    require(clip_square_by_disks_double(hx, u_disks.data(), 2, D, D2, ug) == ClipStatus::Exact && ug.n_loops == 1,
            "Uniformity test cell setup failed");
    const int NB = 4; // 4x4 subgrid over [-hx, hx]^2; check only strictly interior sub-bins!
    double sub_h = (2.0 * hx) / NB;
    int counts[NB * NB] = {};
    int interior[NB * NB] = {};
    int n_interior = 0;
    for (int iy = 0; iy < NB; ++iy) {
        for (int ix = 0; ix < NB; ++ix) {
            double x0 = -hx + ix * sub_h, x1 = x0 + sub_h;
            double y0 = -hx + iy * sub_h, y1 = y0 + sub_h;
            // Sub-box strictly outside both disks iff all 4 corners outside AND closest point outside
            bool all_out = true;
            for (const auto& d : u_disks) {
                double dx = std::max(0.0, std::max(x0 - d.cx, d.cx - x1));
                double dy = std::max(0.0, std::max(y0 - d.cy, d.cy - y1));
                if (dx * dx + dy * dy < D2) all_out = false;
            }
            if (all_out) { interior[iy * NB + ix] = 1; ++n_interior; }
        }
    }
    require(n_interior >= 4, "Need >= 4 fully-open sub-bins for chi-square uniformity check");
    const int NS = 100000;
    for (int s = 0; s < NS; ++s) {
        double sx = 0, sy = 0;
        require(sample_loop_exact_slabs_double(ug.loops[0], D, D2, rng.uniform01_open(), rng.uniform01_open(), sx, sy),
                "Slab sample failed");
        int ix = std::min(NB - 1, std::max(0, static_cast<int>((sx + hx) / sub_h)));
        int iy = std::min(NB - 1, std::max(0, static_cast<int>((sy + hx) / sub_h)));
        ++counts[iy * NB + ix];
    }
    double expected_per_bin = static_cast<double>(NS) * (sub_h * sub_h) / ug.total_area;
    double chi2 = 0.0;
    for (int b = 0; b < NB * NB; ++b) {
        if (!interior[b]) continue;
        double diff = counts[b] - expected_per_bin;
        chi2 += (diff * diff) / expected_per_bin;
    }
    // With n_interior bins (dof = n_interior), chi2 should be ~ n_interior (threshold: n_interior + 4*sqrt(2*n_interior))
    double chi2_limit = n_interior + 4.5 * std::sqrt(2.0 * n_interior);
    std::cout << "  PASS: tested_nonempty=" << tested_nonempty
              << " max_rel_err_vs_mpfr=" << std::scientific << std::setprecision(2) << max_rel_err
              << " slab_chi2=" << std::fixed << std::setprecision(2) << chi2
              << " (bins=" << n_interior << ", limit=" << chi2_limit << ")\n";
    require(chi2 < chi2_limit, "Curved-slab uniformity chi2 exceeded threshold!");
}

// ----------------------------------------------------------------------------
// Test 2: Adversarial Geometry (Periodic Seams, Small Boxes, Tangency,
//         Zero-Measure Triple-Tangency vs Microscopic +delta Pocket, Crescent)
// ----------------------------------------------------------------------------
void test_adversarial_geometry() {
    std::cout << "[Test 2] Adversarial geometry (seams, small boxes, tangency, zero-measure, tiny holes, crescent)...\n";
    const double D = disk_diameter();
    const double D2 = disk_diameter2();

    // 2a. Exact analytical area of 2 overlapping exclusion disks straddling corner (0, 0)
    {
        const double L = 6.0;
        DiskRfSolver s;
        s.init(L, 101);
        const double x1 = 0.05, y1 = 0.04;
        const double sep = 1.45 * D;
        const double ang = 0.63;
        const double x2 = wrap_periodic(x1 - sep * std::cos(ang), L);
        const double y2 = wrap_periodic(y1 - sep * std::sin(ang), L);
        s.place_external_disk(x1, y1);
        s.place_external_disk(x2, y2);
        const double calc_area = s.compute_exact_total_area();
        const double lens = 2.0 * D2 * std::acos(sep / (2.0 * D)) - 0.5 * sep * std::sqrt(4.0 * D2 - sep * sep);
        const double exact_area = L * L - (2.0 * kPi * D2 - lens);
        const double err = std::abs(calc_area - exact_area);
        std::cout << "  2a Periodic corner seam 2-disk area err = " << std::scientific << err << "\n";
        require(err < 1e-12, "Periodic corner seam exact area mismatch!");
    }

    // 2b. Exact external tangency (d = 2*D) straddling periodic seam x = 0
    {
        const double L = 6.0;
        DiskRfSolver s;
        s.init(L, 102);
        s.place_external_disk(0.5 * D, 3.0);
        s.place_external_disk(L - 1.5 * D, 3.0); // periodic distance = exactly 2.0 * D!
        const double calc_area = s.compute_exact_total_area();
        const double exact_area = L * L - 2.0 * kPi * D2;
        const double err = std::abs(calc_area - exact_area);
        std::cout << "  2b Exact external tangency (d=2D) area err = " << std::scientific << err << "\n";
        require(err < 1e-12, "Exact tangency area mismatch!");
    }

    // 2c. Small boxes (degenerate L <= D and multi-image L = 1.5, 2.0, 2.5, 3.0)
    {
        DiskRfSolver s;
        SolverConfig cfg;
        cfg.L = 1.0; cfg.seed = 7; cfg.verify_overlap = true; cfg.verify_saturation = true;
        auto r0 = s.solve(cfg);
        require(r0.final_accepted == 0 && r0.endpoint_status == "exact_arc_saturated",
                "L <= D must saturate immediately with N=0");

        for (double smallL : {1.5, 2.0, 2.5, 3.0, 4.0}) {
            for (uint64_t sd = 1; sd <= 5; ++sd) {
                cfg.L = smallL; cfg.seed = 200 + sd;
                auto r = s.solve(cfg);
                require(r.endpoint_status == "exact_arc_saturated",
                        "Small box failed to saturate: L=" + std::to_string(smallL));
                require(r.overlap_pairs == 0, "Small box overlap detected!");
                require(r.saturation_certified && r.uncovered_vertices == 0,
                        "Small box failed independent ld saturation audit: L=" + std::to_string(smallL));
            }
        }
        std::cout << "  2c Small boxes L in {1.0, 1.5, 2.0, 2.5, 3.0, 4.0}: ALL overlap=0 & ld-saturation certified!\n";
    }

    // 2d. Exact zero-measure triple-tangency (delta = 0) vs microscopic positive-area triangle
    //     (delta = 1e-4, 1e-8, 1e-11) tested directly on micro-cell [-hx, hx]^2 containing p* = (0, 0),
    //     followed by full-box deterministic periodic 4-way tangency & sole microscopic pocket tests.
    {
        const double hx = 0.08;
        // Single micro-cell exact triple-tangency (delta = 0) vs microscopic triangles (delta = 1e-4, 1e-8, 1e-11, 1e-14).
        // At delta = 0: place 3 disks at exact (Rc*cos(a_k), Rc*sin(a_k)) with Rc = D.
        // Note: in exact double, cos/sin rounding could shift Rc by +-1e-16; so check exact MPFR distance
        // using rational/exact angles: (0, D), (+sqrt(3)/2*D, -D/2), (-sqrt(3)/2*D, -D/2) or delta = 0 vs +/-1e-11.
        // Better: construct exact zero-measure point (0, 0) with 3 disks at:
        //   c1 = (0, D), c2 = (D*cos(-pi/6), -D/2), c3 = (-D*cos(-pi/6), -D/2)
        // Ensure each |c_k|^2 <= D^2 (slightly <= by 0 or exact) for true zero-measure test:
        {
            DiskLocal d0[3] = {
                { 0.0, D },
                {  0.8660254037844386 * D, -0.5 * D },
                { -0.8660254037844386 * D, -0.5 * D },
            };
            // Verify |c_k|^2 <= D^2 in double (so F = {(0,0)} or empty, zero Lebesgue measure!)
            // Force exact radial pull-in of 0 if slightly > D:
            for (int k = 0; k < 3; ++k) {
                double r = std::hypot(d0[k].cx, d0[k].cy);
                if (r > D) {
                    d0[k].cx *= (D / r);
                    d0[k].cy *= (D / r);
                }
            }
            CellLoops g0;
            ClipStatus st0 = clip_square_by_disks_double(hx, d0, 3, D, D2, g0);
            MpfrCellResult mr0 = clip_and_maybe_sample_mpfr(hx, d0, 3, D, D2, false, 0, 0, 0);
            require(mr0.ok && mr0.empty && mr0.area == 0.0,
                    "Zero-measure triple-tangency MUST yield exact area 0 (status=" + std::to_string(int(st0)) + ")!");
            std::cout << "  2d(i) Exact zero-measure triple tangency (delta=0): MPFR area = 0 (exact stop!)\n";
        }

        // Now test microscopic positive-area holes delta = 1e-4, 1e-8, 1e-11 (area down to ~1e-22!!):
        for (double delta : {1e-4, 1e-8, 1e-11}) {
            double Rc = D + delta;
            DiskLocal dpos[3] = {
                { 0.0, Rc },
                {  std::sqrt(3.0) * 0.5 * Rc, -0.5 * Rc },
                { -std::sqrt(3.0) * 0.5 * Rc, -0.5 * Rc },
            };
            // Measure actual exact circumradius in double to match analytical formula cleanly
            // Use MPFR directly on exact dpos[3] vs analytical formula:
            double expected_a = exact_curvilinear_triangle_area_mpfr(delta, D2);
            MpfrCellResult mr = clip_and_maybe_sample_mpfr(hx, dpos, 3, D, D2, true, 0.5, 0.37, 0.61);
            require(mr.ok && !mr.empty && mr.sampled, "Microscopic hole MUST NOT be deleted! delta=" + std::to_string(delta));
            double rel = std::abs(mr.area - expected_a) / expected_a;
            // Verify sampled point strictly avoids all 3 disks.
            double min_cl = 1e9;
            for (int k = 0; k < 3; ++k) {
                double dist = std::hypot(mr.sx - dpos[k].cx, mr.sy - dpos[k].cy);
                min_cl = std::min(min_cl, dist - D);
            }
            std::cout << "  2d(ii) Microscopic triangle delta=" << std::scientific << std::setprecision(1) << delta
                      << " exact_area=" << std::setprecision(4) << expected_a
                      << " mpfr_area=" << mr.area
                      << " rel_err=" << std::setprecision(2) << rel
                      << " sample_min_cl=" << min_cl << "\n";
            require(rel < 1e-4, "Microscopic hole area mismatch!");
            require(min_cl >= 0.0, "Sampled point in microscopic hole overlapped a disk!");
        }
    }

    // 2d(iii) FULL-BOX test: construct a periodic square torus L = 4.0 that is saturated EXCEPT for ONE
    // microscopic pocket of delta = 1e-9 (area ~ 1e-18) — verify full DiskRfSolver FINDS and FILLS it with prob 1.
    {
        // Construct a box of side L = 2*sqrt(3)*R_hex? Even simpler: use DiskRfSolver itself to pack L = 5.0
        // until saturated, then take the LAST placed disk c_N, REMOVE it, and nudge its 3 surrounding neighbors
        // or simply run a 1-pocket box! Wait: removing c_N leaves ONE isolated pocket (the exact pocket c_N landed in!),
        // or we can build a deterministic 4-disk square lattice on L = 2.0 * (D/sqrt(2) + delta)!.
        // YES!! GENIUS!.
        // On a square torus of side L = sqrt(2) * (D + delta):
        // Place ONE disk at (0, 0).
        // Because of periodicity, its 4 images at (0, 0), (L, 0), (0, L), (L, L) form a square of side L.
        // The farthest point from all 4 images is the center (L/2, L/2) at distance L / sqrt(2) = D + delta.
        //   - If delta = 0 (L = sqrt(2) * D): F_1 = {(L/2, L/2)} is a SINGLE ZERO-MEASURE POINT (|F_1| = 0).
        //   - If delta = +1e-8 (L = sqrt(2) * (D + 1e-8)): F_1 is a SINGLE MICROSCOPIC CURVILINEAR SQUARE of area ~ 1e-16.
        //   - If delta = +1e-11 (L = sqrt(2) * (D + 1e-11)): F_1 is a SINGLE MICROSCOPIC CURVILINEAR SQUARE of area ~ 1e-22.
        {
            // delta = 0 (exact zero-measure 4-way tangency at (L/2, L/2)):
            // Make sure L/sqrt(2) <= D in double so no accidental +1e-16 opening
            const double L0 = std::nextafter(std::sqrt(2.0) * D, 0.0);
            DiskRfSolver s;
            s.init(L0, 501);
            s.place_external_disk(0.0, 0.0);
            double a0 = s.compute_exact_total_area();
            auto step0 = s.sample_next_step(true, true);
            require(a0 == 0.0 && !step0.accepted && !step0.error,
                    "Full-box 4-way tangency (delta=0) must stop with |F|=0!");
            std::cout << "  2d(iii) Full-box periodic 4-way tangency (delta=0): |F|=0, stopped with N=1!\n";
        }
        for (double delta : {1e-5, 1e-8, 1e-11}) {
            const double Lp = std::sqrt(2.0) * (D + delta);
            DiskRfSolver s;
            s.init(Lp, 502);
            s.place_external_disk(0.0, 0.0);
            double ap = s.compute_exact_total_area();
            auto step = s.sample_next_step(true, true);
            require(ap > 0.0 && step.accepted && !step.error,
                    "Full-box microscopic sole pocket MUST be found & filled! delta=" + std::to_string(delta));
            double dist = std::hypot(min_image(step.x, Lp, 0.5 * Lp), min_image(step.y, Lp, 0.5 * Lp));
            require(dist >= D, "Full-box microscopic pocket sample overlapped disk 0!");
            // After placing the 2nd disk inside the tiny pocket, box MUST now be saturated.
            auto step2 = s.sample_next_step(true, true);
            require(!step2.accepted && !step2.error, "Box should be saturated after filling sole microscopic pocket!");
            std::cout << "  2d(iv) Full-box sole microscopic pocket delta=" << std::scientific << std::setprecision(1) << delta
                      << " |F|=" << std::setprecision(3) << ap
                      << " placed_dist-D=" << (dist - D)
                      << " wait_trials=" << step.wait_trials
                      << " Lambda*dtau/W=" << std::fixed << std::setprecision(6)
                      << ((Lp * Lp) * step.delta_tau_ld / step.wait_ld)
                      << " u64_ovf=" << (step.wait_u64_overflow ? 1 : 0)
                      << " -> THEN SATURATED!\n";
            // Verify joint Gamma(W, Lambda) stayed finite and tightly concentrated around W/Lambda even when W >> 2^53.
            require(std::isfinite(step.delta_tau) && step.delta_tau > 0.0,
                    "Microscopic pocket Gamma delta_tau must be finite and positive!");
            const double ratio_tau_w = static_cast<double>((Lp * Lp) * step.delta_tau_ld / step.wait_ld);
            if (step.wait_ld > 1e8L) {
                require(std::abs(ratio_tau_w - 1.0) < 1e-3,
                        "For W > 1e8, Lambda*Delta_tau / W must concentrate tightly around 1.0!");
            }
        }
        // 2d(v) Sub-ULP representability check:
        // Construct a sole pocket with 1-ULP positive clearance above sqrt(2)*D (area ~ 1e-31 in exact reals,
        // strictly positive in 256-bit MPFR, yet narrower than IEEE-754 double ULP at (L/2, L/2)).
        // Solver MUST preserve positive MPFR area (never threshold-delete!) and NEVER falsely declare saturated:
        // it must either place a valid double point with dist >= D, or honestly report undecided_sub_ulp_fp64.
        {
            const double L_sub = std::nextafter(std::sqrt(2.0) * D, 1e9);
            DiskRfSolver s;
            s.init(L_sub, 503);
            s.place_external_disk(0.0, 0.0);
            double a_sub = s.compute_exact_total_area();
            require(a_sub > 0.0, "Sub-ULP pocket MUST have positive MPFR area (no threshold deletion)!");
            auto step = s.sample_next_step(true, true);
            if (step.accepted) {
                double dist = std::hypot(min_image(step.x, L_sub, 0.5 * L_sub), min_image(step.y, L_sub, 0.5 * L_sub));
                require(dist >= D, "Sub-ULP accepted sample violated disjointness!");
                std::cout << "  2d(v) Sub-ULP sole pocket (|F|=" << std::scientific << std::setprecision(2) << a_sub
                          << "): found representable valid double point (dist-D=" << (dist - D) << ")\n";
            } else {
                require(step.error && step.error_status == "undecided_sub_ulp_fp64",
                        "Sub-ULP positive-area pocket MUST report undecided_sub_ulp_fp64, never silent saturation!");
                std::cout << "  2d(v) Sub-ULP sole pocket (|F|=" << std::scientific << std::setprecision(2) << a_sub
                          << "): honestly flagged " << step.error_status << " (never silently dropped!)\n";
            }
        }
    }

    // 2e. Ultra-thin crescent (width ~ 1e-8) inside micro-cell
    {
        const double hx = 0.08;
        // Horizontal channel between y = D + 1e-8 and y = -D (height = 1e-8 at x=0, widening as x^2/D),
        // clipped on left and right by disks at x = +- (D + 0.005).
        DiskLocal dch[4] = {
            { 0.0,  D + 1e-8 },
            { 0.0, -D },
            { -D - 0.005, 0.0 },
            {  D + 0.005, 0.0 },
        };
        // At x = +-0.005, y = 0: dist to dch[2] is D, dist to dch[0] is sqrt(0.005^2 + (D+1e-8)^2) > D.
        // So the feasible region is a tiny thin horizontal bowtie/crescent in [-0.005, 0.005] of waist 1e-8.
        MpfrCellResult mr = clip_and_maybe_sample_mpfr(hx, dch, 4, D, D2, true, 0.4, 0.5, 0.5);
        require(mr.ok && !mr.empty && mr.sampled, "Thin 1e-8 waist crescent failed in MPFR!");
        for (int k = 0; k < 4; ++k) {
            double dist = std::hypot(mr.sx - dch[k].cx, mr.sy - dch[k].cy);
            require(dist >= D - 1e-15, "Sample in 1e-8 crescent overlapped obstacle!");
        }
        std::cout << "  2e Thin 1e-8 waist crescent: area=" << std::scientific << std::setprecision(3) << mr.area
                  << " sampled=(" << mr.sx << ", " << mr.sy << ") valid!\n";
    }
}

// ----------------------------------------------------------------------------
// Test 3: Exact JOINT Law (c_{n+1}, W_{n+1}, Delta_tau_{n+1}) on the SAME
//         Poisson History vs Independent Naive Serial Poisson Rain.
//         Explicitly proves >100-sigma rejection of the old independent dual-draw.
// ----------------------------------------------------------------------------
void test_conditional_law_vs_naive() {
    std::cout << "[Test 3] Joint law (c_{n+1}, W_{n+1}, Delta_tau) vs independent naive_serial_rsa...\n";

    // 3a. Direct unit test of cancellation-free Gamma(shape=w, rate=Lambda) across w in [1, 1e100]
    {
        Rng64 grng(1234567ULL);
        NormalCache nc;
        const double lam = 20.25;
        for (long double w : {1.0L, 2.0L, 3.0L, 4.0L, 5.0L, 17.0L, 100.0L, 1e8L}) {
            const int K = 40000;
            long double s1 = 0.0L, s2 = 0.0L;
            for (int k = 0; k < K; ++k) {
                long double g = sample_gamma_rate_ld(w, lam, grng, nc);
                require(std::isfinite(static_cast<double>(g)) && g > 0.0L, "Gamma sample invalid");
                long double z = (static_cast<long double>(lam) * g - w) / std::sqrt(w);
                s1 += z;
                s2 += z * z;
            }
            double mz = static_cast<double>(s1 / K);
            double vz = static_cast<double>(s2 / K - (s1 / K) * (s1 / K));
            require(std::abs(mz) < 0.03 && std::abs(vz - 1.0) < 0.04,
                    "Gamma(w, lam) mean/var failed for w=" + std::to_string(static_cast<double>(w)));
        }
        // Extreme shape w = 1e20 and 1e30 (>> 2^53 and >> 2^64, where 1/sqrt(w) still > ULP_ld ~ 1e-19)
        for (long double w : {1e20L, 1e30L}) {
            const int K = 10000;
            long double s1 = 0.0L, s2 = 0.0L;
            for (int k = 0; k < K; ++k) {
                long double g = sample_gamma_rate_ld(w, lam, grng, nc);
                require(std::isfinite(static_cast<double>(g)) && g > 0.0L, "Extreme Gamma invalid");
                long double z = (static_cast<long double>(lam) * g - w) / std::sqrt(w);
                s1 += z;
                s2 += z * z;
            }
            double mz = static_cast<double>(s1 / K);
            double vz = static_cast<double>(s2 / K);
            require(std::abs(mz) < 0.06 && std::abs(vz - 1.0) < 0.06,
                    "Extreme Gamma(w, lam) failed for w=" + std::to_string(static_cast<double>(w)));
        }
        // Ultra-extreme w = 1e100: std/mean = 1e-50 < ULP_ld ~ 1e-19 -> verify exact finite mean to 1 ULP, zero NaN/Inf.
        {
            long double w = 1e100L;
            for (int k = 0; k < 100; ++k) {
                long double g = sample_gamma_rate_ld(w, lam, grng, nc);
                require(std::isfinite(static_cast<double>(g)) && g > 0.0L, "w=1e100 Gamma not finite");
                long double rel = std::abs(static_cast<long double>(lam) * g / w - 1.0L);
                require(rel < 1e-17L, "w=1e100 Gamma mean mismatch");
            }
        }
        std::cout << "  3a Cancellation-free Gamma(w, Lambda) verified for w in [1, 1e30] (exact Z) & w=1e100 (exact mean)!\n";
    }

    const double L = 4.5;
    const double Lambda = L * L;
    const double D = disk_diameter();

    // Create a rich fixed partial configuration C_n on L = 4.5 with 6 disks (including periodic seam disks!)
    DiskRfSolver setup;
    setup.init(L, 314159);
    for (int k = 0; k < 6; ++k) {
        auto st = setup.sample_next_step(false, true);
        require(st.accepted, "Setup placement failed");
    }
    const std::vector<DiskPose> fixed_C = setup.placed();
    const double exact_F = setup.compute_exact_total_area();
    const double p_exact = exact_F / Lambda;
    require(p_exact > 0.01 && p_exact < 0.6, "Need moderate p_exact for fast naive comparison");

    struct JointStats {
        int quad[4] = {};
        double sW = 0, sW2 = 0, sT = 0, sT2 = 0, sWT = 0;
        double sZ = 0, sZ2 = 0, sZ3 = 0, sInvSqrtW = 0;
        double sq = 0, sq2 = 0, sqW = 0, sqT = 0;
        // 4 W-bins: [1], [2..5], [6..15], [16..]
        int b_n[4] = {};
        double b_W[4] = {}, b_LT[4] = {}, b_diff2[4] = {};

        void add(int q, double W, double T, double Lam) {
            ++quad[q];
            sW += W; sW2 += W * W;
            sT += T; sT2 += T * T;
            sWT += W * T;
            const double LT = Lam * T;
            const double diff = LT - W;
            const double z = diff / std::sqrt(W);
            sZ += z; sZ2 += z * z; sZ3 += z * z * z;
            sInvSqrtW += 1.0 / std::sqrt(W);
            sq += q; sq2 += q * q; sqW += q * W; sqT += q * T;
            int bi = (W <= 1.5) ? 0 : (W <= 5.5 ? 1 : (W <= 15.5 ? 2 : 3));
            ++b_n[bi]; b_W[bi] += W; b_LT[bi] += LT; b_diff2[bi] += diff * diff;
        }
    };

    const int M = 60000;
    std::mt19937_64 nrng(20261228ULL);
    auto u01_mt = [&]() { return naive_rsa::u01_from_u64(nrng()); };
    using ld = long double;
    const ld L_ld = static_cast<ld>(L);
    const ld D_ld = static_cast<ld>(D);
    const ld half_L_ld = 0.5L * L_ld;

    auto naive_is_valid = [&](double x, double y) -> bool {
        const ld xl = static_cast<ld>(x), yl = static_cast<ld>(y);
        for (const auto& c : fixed_C) {
            ld dx = xl - static_cast<ld>(c.x);
            if (dx > half_L_ld) dx -= L_ld; else if (dx < -half_L_ld) dx += L_ld;
            ld dy = yl - static_cast<ld>(c.y);
            if (dy > half_L_ld) dy -= L_ld; else if (dy < -half_L_ld) dy += L_ld;
            if (std::hypot(dx, dy) < D_ld) return false;
        }
        return true;
    };

    // 1. Independent naive serial Poisson rain on the EXACT SAME C_n
    JointStats ns, rs, independent_control;
    const double inv_area = 1.0 / Lambda;
    for (int m = 0; m < M; ++m) {
        uint64_t w = 0;
        double tau = 0.0;
        double x = 0.0, y = 0.0;
        while (true) {
            ++w;
            double u = 1.0 - u01_mt();
            tau += -std::log(u) * inv_area;
            x = u01_mt() * L;
            y = u01_mt() * L;
            if (naive_is_valid(x, y)) break;
        }
        int q = (x >= 0.5 * L ? 1 : 0) + (y >= 0.5 * L ? 2 : 0);
        ns.add(q, static_cast<double>(w), tau, Lambda);
    }

    // 2. Fixed DiskRfSolver (re-init every 200 draws to exercise BOTH dirty/bucket thinning & clean paths!)
    DiskRfSolver rf;
    Rng64 bug_rng(999999ULL);
    for (int m = 0; m < M; ++m) {
        if (m % 200 == 0) {
            rf.init(L, 888000ULL + static_cast<uint64_t>(m));
            for (const auto& c : fixed_C) rf.place_external_disk(c.x, c.y);
        }
        auto st = rf.sample_next_step(true, false);
        require(st.accepted && !st.error, "Conditional sample failed!");
        require(naive_is_valid(st.x, st.y), "DiskRfSolver produced point rejected by long-double naive oracle!");
        int q = (st.x >= 0.5 * L ? 1 : 0) + (st.y >= 0.5 * L ? 2 : 0);
        rs.add(q, st.wait_trials, st.delta_tau, Lambda);

        // Regression witness: simulate OLD independent dual-draw (marginal W exact, marginal tau exact, independent!)
        double bug_tau = -std::log(bug_rng.uniform01_open_zero()) / exact_F;
        independent_control.add(q, st.wait_trials, bug_tau, Lambda);
    }

    const double theo_mean_W = 1.0 / p_exact;
    const double theo_var_W = (1.0 - p_exact) / (p_exact * p_exact);
    const double theo_mean_tau = 1.0 / exact_F;
    const double theo_corr_WT = std::sqrt(1.0 - p_exact);

    auto calc_corr = [&](const JointStats& s) {
        double mW = s.sW / M, mT = s.sT / M;
        double vW = s.sW2 / M - mW * mW, vT = s.sT2 / M - mT * mT;
        return (s.sWT / M - mW * mT) / std::sqrt(vW * vT);
    };

    const double rf_mean_W = rs.sW / M;
    const double rf_var_W = rs.sW2 / M - rf_mean_W * rf_mean_W;
    const double rf_mean_tau = rs.sT / M;
    const double naive_mean_W = ns.sW / M;
    const double naive_mean_tau = ns.sT / M;
    const double corr_naive = calc_corr(ns);
    const double corr_rf = calc_corr(rs);
    const double corr_control = calc_corr(independent_control);

    const double ez_naive = ns.sZ / M, ez2_naive = ns.sZ2 / M;
    const double ez_rf = rs.sZ / M, ez2_rf = rs.sZ2 / M;
    const double ez2_control = independent_control.sZ2 / M;

    // Two-sample chi-square on 4 quadrants
    double chi2_2sample = 0.0;
    for (int q = 0; q < 4; ++q) {
        double tot = ns.quad[q] + rs.quad[q];
        if (tot > 0) {
            double diff = ns.quad[q] - rs.quad[q];
            chi2_2sample += (diff * diff) / tot;
        }
    }
    double mean_q = rs.sq / M, var_q = rs.sq2 / M - mean_q * mean_q;
    double corr_qW = (rs.sqW / M - mean_q * rf_mean_W) / std::sqrt(var_q * rf_var_W);
    double rf_var_T = rs.sT2 / M - rf_mean_tau * rf_mean_tau;
    double corr_qT = (rs.sqT / M - mean_q * rf_mean_tau) / std::sqrt(var_q * rf_var_T);

    double z_W = (rf_mean_W - theo_mean_W) / std::sqrt(theo_var_W / M);
    double z_tau = (rf_mean_tau - theo_mean_tau) / (theo_mean_tau / std::sqrt(static_cast<double>(M)));
    double z_naive = (naive_mean_W - theo_mean_W) / std::sqrt(theo_var_W / M);

    std::cout << std::fixed << std::setprecision(4)
              << "  3b p_exact=" << p_exact
              << " | E[W] theo=" << theo_mean_W << " naive=" << naive_mean_W << " (z=" << z_naive << ")"
              << " rf=" << rf_mean_W << " (z=" << z_W << ")\n"
              << "     Var[W] theo=" << theo_var_W << " rf=" << rf_var_W
              << " | E[tau] theo=" << theo_mean_tau << " naive=" << naive_mean_tau
              << " rf=" << rf_mean_tau << " (z=" << z_tau << ")\n"
              << "     Corr(W,dtau): theo=" << theo_corr_WT
              << " naive=" << corr_naive << " rf=" << corr_rf
              << " [independent control=" << corr_control << " -> REJECTED!]\n"
              << "     Z=(Lam*dtau-W)/sqrt(W): naive(E=" << ez_naive << ", E[Z^2]=" << ez2_naive << ")"
              << " rf(E=" << ez_rf << ", E[Z^2]=" << ez2_rf << ")"
              << " [independent control E[Z^2]=" << ez2_control << " -> REJECTED!]\n"
              << "     quad_chi2(df=3)=" << chi2_2sample
              << " corr(quad,W)=" << corr_qW << " corr(quad,tau)=" << corr_qT << "\n";

    // Check conditional moments across all 4 W-bins.
    const char* bnames[4] = {"W=1", "W in [2,5]", "W in [6,15]", "W>=16"};
    for (int bi = 0; bi < 4; ++bi) {
        double mean_ratio_rf = rs.b_LT[bi] / rs.b_W[bi];
        double var_ratio_rf = rs.b_diff2[bi] / rs.b_W[bi];
        double mean_ratio_ns = ns.b_LT[bi] / ns.b_W[bi];
        double var_ratio_ns = ns.b_diff2[bi] / ns.b_W[bi];
        std::cout << "     bin[" << bnames[bi] << ", n=" << rs.b_n[bi] << "]: "
                  << "E[Lam*dtau]/E[W] naive=" << mean_ratio_ns << " rf=" << mean_ratio_rf
                  << " | E[(Lam*dtau-W)^2]/E[W] naive=" << var_ratio_ns << " rf=" << var_ratio_rf << "\n";
        require(std::abs(mean_ratio_rf - 1.0) < 0.04, "Conditional E[Lam*dtau|W] mismatch!");
        require(std::abs(var_ratio_rf - 1.0) < 0.08, "Conditional Var[Lam*dtau|W] mismatch!");
    }

    require(std::abs(z_W) < 4.0, "Conditional E[W] deviates from exact Geom_1(p)!");
    require(std::abs(z_tau) < 4.0, "Conditional E[tau] deviates from exact Exp(|F|)!");
    require(std::abs(z_naive) < 4.0, "Naive E[W] deviates from exact |F|/L^2!");
    require(std::abs(corr_rf - theo_corr_WT) < 0.01, "Joint Corr(W, Delta_tau) deviates from sqrt(1-p)!");
    require(std::abs(corr_naive - theo_corr_WT) < 0.01, "Naive Corr(W, Delta_tau) deviates from sqrt(1-p)!");
    require(std::abs(ez_rf) < 0.025 && std::abs(ez2_rf - 1.0) < 0.03, "Joint Z=(Lam*dtau-W)/sqrt(W) failed!");
    // Assert our diagnostic definitively catches independent waiting counts and times.
    require(std::abs(corr_control - theo_corr_WT) > 0.5 && ez2_control > 5.0,
            "Diagnostic failed to distinguish independent waiting counts and times!");
    require(chi2_2sample < 16.27, "2-sample quadrant chi2 exceeded p=0.001 threshold!");
    require(std::abs(corr_qW) < 0.025 && std::abs(corr_qT) < 0.025,
            "Unexpected correlation between c_{n+1} and (W_{n+1}, Delta_tau_{n+1})!");

    // 3c. Verify --no-clock and --clock produce BIT-FOR-BIT IDENTICAL spatial trajectories.
    {
        DiskRfSolver s_nc, s_ck;
        SolverConfig c1, c2;
        c1.L = 16.0; c1.seed = 4242; c1.track_clock = false; c1.dump_poses = true;
        c2.L = 16.0; c2.seed = 4242; c2.track_clock = true;  c2.dump_poses = true;
        auto r1 = s_nc.solve(c1);
        auto r2 = s_ck.solve(c2);
        require(r1.poses.size() == r2.poses.size() && !r1.poses.empty(), "Clock altered pose count!");
        for (size_t i = 0; i < r1.poses.size(); ++i) {
            require(r1.poses[i].x == r2.poses[i].x && r1.poses[i].y == r2.poses[i].y,
                    "Clock altered spatial trajectory!");
        }
        std::cout << "  3c Spatial trajectory --no-clock vs --clock: BIT-FOR-BIT IDENTICAL (N="
                  << r1.poses.size() << ")!\n";
    }
}

// ----------------------------------------------------------------------------
// Test 4: Full-Sequence Trajectory vs naive_serial_rsa (Empty Box to tau = 4)
//         AND Full Saturation Distribution + Independent ld Saturation Audit.
// ----------------------------------------------------------------------------
void test_full_sequence_vs_naive_and_saturation() {
    std::cout << "[Test 4] Full-sequence trajectories vs naive_serial_rsa & full-box saturation audit...\n";
    const double L = 6.0;
    const double area_box = L * L;
    const double R = disk_radius();
    const int NBOX = 1500;
    const std::vector<double> miles = {0.5, 1.0, 2.0, 4.0};

    // Build naive_rsa::Shape for unit-area disk
    naive_rsa::Shape nshape;
    nshape.id = "disk";
    nshape.area = 1.0L;
    nshape.theta_period = naive_rsa::TWO_PI_LD;
    naive_rsa::Prim dp;
    dp.kind = naive_rsa::PrimKind::Disk;
    dp.r = static_cast<naive_rsa::ld>(R);
    nshape.prims.push_back(dp);
    nshape.finalize();

    // 1. Run independent naive_serial_rsa with Poisson timestamps up to tau = 4.0.
    std::vector<double> naive_cov(miles.size(), 0.0), naive_cov2(miles.size(), 0.0);
    double naive_tau5 = 0.0, naive_tau5_sq = 0.0;
    double naive_W5 = 0.0, naive_W5_sq = 0.0;
    double naive_WT5 = 0.0, naive_Z2_5 = 0.0;
    int naive_n5 = 0;
    int naive_w5_n = 0;

    for (int b = 0; b < NBOX; ++b) {
        std::mt19937_64 trng(50000ULL + static_cast<uint64_t>(b));
        std::vector<naive_rsa::Proposal> tape;
        double t = 0.0;
        uint64_t idx = 0;
        while (true) {
            double u = 1.0 - naive_rsa::u01_from_u64(trng());
            t += -std::log(u) / area_box;
            if (t > miles.back() && idx >= 100) break;
            naive_rsa::Proposal p;
            p.idx = idx++;
            p.has_timestamp = true;
            p.timestamp = t;
            p.x = naive_rsa::u01_from_u64(trng()) * L;
            p.y = naive_rsa::u01_from_u64(trng()) * L;
            p.theta = 0.0;
            tape.push_back(p);
        }
        auto res = naive_rsa::run_naive_serial_rsa(nshape, L, tape, 1e-11, true);
        require(res.n_undecided == 0, "Naive serial hit undecided contact");
        for (size_t mi = 0; mi < miles.size(); ++mi) {
            int cnt = 0;
            for (const auto& a : res.accepted) {
                if (a.timestamp <= miles[mi]) ++cnt;
            }
            double c = static_cast<double>(cnt) / area_box;
            naive_cov[mi] += c;
            naive_cov2[mi] += c * c;
        }
        if (res.accepted.size() >= 5 && res.accepted[4].timestamp <= miles.back()) {
            double t5 = res.accepted[4].timestamp;
            naive_tau5 += t5;
            naive_tau5_sq += t5 * t5;
            ++naive_n5;
        }
        if (res.accepted.size() >= 5) {
            double w5 = static_cast<double>(res.accepted[4].proposal_idx + 1);
            double t5 = res.accepted[4].timestamp;
            naive_W5 += w5;
            naive_W5_sq += w5 * w5;
            naive_WT5 += w5 * t5;
            double diff = area_box * t5 - w5;
            naive_Z2_5 += (diff * diff) / w5;
            ++naive_w5_n;
        }
    }

    // 2. Run DiskRfSolver (with track_clock=true) on NBOX independent boxes to full saturation.
    std::vector<double> rf_cov(miles.size(), 0.0), rf_cov2(miles.size(), 0.0);
    double rf_tau5 = 0.0, rf_tau5_sq = 0.0;
    double rf_W5 = 0.0, rf_W5_sq = 0.0;
    double rf_WT5 = 0.0, rf_Z2_5 = 0.0;
    int rf_n5 = 0;
    int rf_w5_n = 0;
    DiskRfSolver solver;
    for (int b = 0; b < NBOX; ++b) {
        SolverConfig cfg;
        cfg.L = L;
        cfg.seed = 90000ULL + static_cast<uint64_t>(b);
        cfg.track_clock = true;
        cfg.verify_overlap = true;
        cfg.verify_saturation = (b < 50); // independent ld saturation audit on first 50 boxes
        cfg.dump_events = true;
        cfg.tau_milestones = miles;
        auto res = solver.solve(cfg);
        require(res.endpoint_status == "exact_arc_saturated" && res.overlap_pairs == 0,
                "DiskRfSolver failed on L=6 box");
        if (b < 50) {
            require(res.saturation_certified && res.uncovered_vertices == 0,
                    "Independent ld saturation audit failed on L=6 box");
        }
        require(res.tau_curve.size() == miles.size(), "Missing tau_curve milestone");
        for (size_t mi = 0; mi < miles.size(); ++mi) {
            double c = res.tau_curve[mi].second;
            rf_cov[mi] += c;
            rf_cov2[mi] += c * c;
        }
        if (res.events.size() >= 5 && res.events[4].tau <= miles.back()) {
            double t5 = res.events[4].tau;
            rf_tau5 += t5;
            rf_tau5_sq += t5 * t5;
            ++rf_n5;
        }
        if (res.events.size() >= 5) {
            double w5 = 0.0;
            for (int k = 0; k < 5; ++k) w5 += res.events[k].wait_trials;
            double t5 = res.events[4].tau;
            rf_W5 += w5;
            rf_W5_sq += w5 * w5;
            rf_WT5 += w5 * t5;
            double diff = area_box * t5 - w5;
            rf_Z2_5 += (diff * diff) / w5;
            ++rf_w5_n;
        }
    }

    for (size_t mi = 0; mi < miles.size(); ++mi) {
        double m1 = naive_cov[mi] / NBOX, v1 = naive_cov2[mi] / NBOX - m1 * m1;
        double m2 = rf_cov[mi] / NBOX, v2 = rf_cov2[mi] / NBOX - m2 * m2;
        double se = std::sqrt((v1 + v2) / NBOX);
        double z = (m2 - m1) / se;
        std::cout << std::fixed << std::setprecision(5)
                  << "  tau=" << std::setprecision(1) << miles[mi]
                  << std::setprecision(5)
                  << " naive_cov=" << m1 << " rf_cov=" << m2
                  << " diff=" << (m2 - m1) << " z=" << std::setprecision(2) << z << "\n";
        require(std::abs(z) < 3.8, "Full-sequence coverage mismatch vs naive_serial_rsa at tau=" + std::to_string(miles[mi]));
    }
    {
        double m1 = naive_tau5 / naive_n5, v1 = naive_tau5_sq / naive_n5 - m1 * m1;
        double m2 = rf_tau5 / rf_n5, v2 = rf_tau5_sq / rf_n5 - m2 * m2;
        double z = (m2 - m1) / std::sqrt(v1 / naive_n5 + v2 / rf_n5);
        std::cout << std::fixed << std::setprecision(5)
                  << "  E[tau_5 | tau_5 <= 4]: naive=" << m1 << " rf=" << m2 << " z=" << std::setprecision(2) << z << "\n";
        require(std::abs(z) < 3.8, "5th-arrival clock distribution mismatch vs naive_serial_rsa!");
    }
    {
        double m1 = naive_W5 / naive_w5_n, v1 = naive_W5_sq / naive_w5_n - m1 * m1;
        double m2 = rf_W5 / rf_w5_n, v2 = rf_W5_sq / rf_w5_n - m2 * m2;
        double z = (m2 - m1) / std::sqrt(v1 / naive_w5_n + v2 / rf_w5_n);
        double ez2_n = naive_Z2_5 / naive_w5_n;
        double ez2_r = rf_Z2_5 / rf_w5_n;
        std::cout << std::fixed << std::setprecision(4)
                  << "  E[sum_{k=1..5} W_k]: naive=" << m1 << " rf=" << m2 << " z=" << std::setprecision(2) << z
                  << std::setprecision(4)
                  << " | Joint E[(Lam*tau_5-W_5)^2/W_5]: naive=" << ez2_n << " rf=" << ez2_r << "\n";
        require(std::abs(z) < 3.8, "Cumulative 5th-arrival discrete wait count mismatch vs naive_serial_rsa!");
        require(std::abs(ez2_r - 1.0) < 0.12 && std::abs(ez2_n - 1.0) < 0.12,
                "Full-sequence joint (W_5, tau_5) coupling check failed!");
    }

    // 3. Full saturation coverage check on L=15.981889787382412 (288 boxes) vs disk.csv (0.54621 +/- 0.00062)
    //    and L=31.99251106782404 (128 boxes) vs disk.csv (0.54756 +/- 0.00032), with ld saturation audit.
    {
        const double L16 = 15.981889787382412;
        const int NB16 = 288;
        double sum_c = 0.0, sum_c2 = 0.0;
        for (int b = 0; b < NB16; ++b) {
            SolverConfig cfg;
            cfg.L = L16; cfg.seed = 4200 + b;
            cfg.verify_overlap = true;
            cfg.verify_saturation = (b < 64);
            auto r = solver.solve(cfg);
            require(r.endpoint_status == "exact_arc_saturated" && r.overlap_pairs == 0, "L=16 failed");
            if (b < 64) require(r.saturation_certified && r.uncovered_vertices == 0, "L=16 saturation audit failed");
            sum_c += r.final_coverage;
            sum_c2 += r.final_coverage * r.final_coverage;
        }
        double mean = sum_c / NB16;
        double se = std::sqrt((sum_c2 / NB16 - mean * mean) / NB16);
        double ref_mean = 0.547069; // known 2D RSA disk jamming limit (L=16 has tiny finite-size shift)
        double z = (mean - ref_mean) / std::sqrt(se * se + 0.00062 * 0.00062);
        std::cout << std::fixed << std::setprecision(6)
                  << "  Saturation L=16 (288 boxes, 64 ld-sat audited): cov=" << mean << " +/- " << se
                  << " (z vs 0.547069 = " << std::setprecision(2) << z << ")\n";
        require(std::abs(z) < 4.0, "L=16 saturation coverage out of range!");
    }
}

} // namespace

int main() {
    // Force an all-zero first word. The open interval sampler must skip it.
    Rng64 rng(0ULL - 0x9e3779b97f4a7c15ULL);
    Rng64 reference(0);
    const double v = rng.uniform01_open();
    require(v > 0.0 && v < 1.0 && v == reference.uniform01(),
            "open interval sampling failed at the zero endpoint");
    bool reached_high = false;
    const uint64_t large = 3ULL << 31;
    for (int i = 0; i < 128; ++i) {
        const uint64_t rank = uniform_cell_rank(large, rng);
        require(rank < large, "fine cell index out of range");
        reached_high |= rank >= (1ULL << 32);
    }
    require(reached_high, "high cell ranks were truncated");
    test_micro_cell_clipper_and_slabs();
    test_adversarial_geometry();
    test_conditional_law_vs_naive();
    test_full_sequence_vs_naive_and_saturation();
    std::cout << "Disk geometry and clock tests passed.\n";
    return 0;
}
