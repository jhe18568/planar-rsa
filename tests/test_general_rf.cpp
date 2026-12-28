#include "../engines/general_rf/general_rf_solver.hpp"
#include "../include/rsa_rf.hpp"
#include "../engines/atlas/detail/shape_input.hpp"
#include "reference/naive_serial_rsa.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace general_rf;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Helper: verify joint (pose, W, Delta_tau) law on a fixed partial configuration C_n
// against an independent naive serial Poisson rain oracle.
template <class Adapter>
void verify_conditional_joint_vs_naive(
    const std::string& label,
    const Adapter& adapter,
    const double L,
    const int n_seed_particles,
    const int M_samples
) {
    const double Lambda = L * L;
    const double theta_per = adapter.theta_period();

    GeneralRfSolver<Adapter> setup(adapter);
    setup.init(L, 314159ULL);
    for (int k = 0; k < n_seed_particles; ++k) {
        auto st = setup.sample_next_step(false, true);
        require(st.accepted && !st.error, label + ": setup placement failed");
    }
    const auto fixed_C = setup.placed();

    auto naive_is_valid = [&](double x, double y, double th) -> bool {
        auto probe = adapter.make_placed(x, y, th);
        const double half_L = 0.5 * L;
        for (const auto& p : fixed_C) {
            double dx = p.x - x;
            if (dx > half_L) dx -= L; else if (dx < -half_L) dx += L;
            double dy = p.y - y;
            if (dy > half_L) dy -= L; else if (dy < -half_L) dy += L;
            if (adapter.collide_pair(probe, p, dx, dy) != PairVerdict::Disjoint) return false;
        }
        return true;
    };

    struct Stats {
        int qbin[4] = {};
        int tbin[4] = {};
        double sW = 0, sW2 = 0, sT = 0, sT2 = 0, sWT = 0, sZ = 0, sZ2 = 0;
        void add(int q, int tb, double W, double T, double Lam) {
            ++qbin[q]; ++tbin[tb];
            sW += W; sW2 += W * W; sT += T; sT2 += T * T; sWT += W * T;
            double z = (Lam * T - W) / std::sqrt(W);
            sZ += z; sZ2 += z * z;
        }
    };

    Stats ns, rs;
    std::mt19937_64 nrng(20261229ULL);
    auto u01 = [&]() { return naive_rsa::u01_from_u64(nrng()); };
    const double inv_lam = 1.0 / Lambda;
    for (int m = 0; m < M_samples; ++m) {
        uint64_t w = 0;
        double tau = 0.0, x = 0.0, y = 0.0, th = 0.0;
        while (true) {
            ++w;
            tau += -std::log(1.0 - u01()) * inv_lam;
            x = u01() * L;
            y = u01() * L;
            th = u01() * theta_per;
            if (naive_is_valid(x, y, th)) break;
        }
        int q = (x >= 0.5 * L ? 1 : 0) + (y >= 0.5 * L ? 2 : 0);
        int tb = std::min(3, static_cast<int>((th / theta_per) * 4.0));
        ns.add(q, tb, static_cast<double>(w), tau, Lambda);
    }

    GeneralRfSolver<Adapter> rf(adapter);
    for (int m = 0; m < M_samples; ++m) {
        if (m % 250 == 0) {
            rf.init(L, 777000ULL + static_cast<uint64_t>(m));
            for (const auto& p : fixed_C) rf.place_external_pose(p.x, p.y, p.theta);
        }
        auto st = rf.sample_next_step(true, false);
        require(st.accepted && !st.error, label + ": rf conditional sample failed");
        require(naive_is_valid(st.x, st.y, st.theta), label + ": rf pose rejected by naive oracle!");
        int q = (st.x >= 0.5 * L ? 1 : 0) + (st.y >= 0.5 * L ? 2 : 0);
        int tb = std::min(3, static_cast<int>((st.theta / theta_per) * 4.0));
        rs.add(q, tb, st.wait_trials, st.delta_tau, Lambda);
    }

    auto corr = [&](const Stats& s) {
        double mW = s.sW / M_samples, mT = s.sT / M_samples;
        double vW = s.sW2 / M_samples - mW * mW, vT = s.sT2 / M_samples - mT * mT;
        return (s.sWT / M_samples - mW * mT) / std::sqrt(vW * vT);
    };
    auto chi2_2s = [&](const int a[4], const int b[4]) {
        double c2 = 0.0;
        for (int i = 0; i < 4; ++i) {
            double tot = a[i] + b[i];
            if (tot > 0) c2 += (a[i] - b[i]) * (a[i] - b[i]) / tot;
        }
        return c2;
    };

    const double mW_n = ns.sW / M_samples, mW_r = rs.sW / M_samples;
    const double vW_n = ns.sW2 / M_samples - mW_n * mW_n;
    const double vW_r = rs.sW2 / M_samples - mW_r * mW_r;
    const double z_W = (mW_r - mW_n) / std::sqrt((vW_n + vW_r) / M_samples);

    const double mT_n = ns.sT / M_samples, mT_r = rs.sT / M_samples;
    const double vT_n = ns.sT2 / M_samples - mT_n * mT_n;
    const double vT_r = rs.sT2 / M_samples - mT_r * mT_r;
    const double z_T = (mT_r - mT_n) / std::sqrt((vT_n + vT_r) / M_samples);

    const double c_n = corr(ns), c_r = corr(rs);
    const double ez2_n = ns.sZ2 / M_samples, ez2_r = rs.sZ2 / M_samples;
    const double qchi = chi2_2s(ns.qbin, rs.qbin);
    const double tchi = chi2_2s(ns.tbin, rs.tbin);

    std::cout << std::fixed << std::setprecision(4)
              << "  [" << label << "] E[W]: naive=" << mW_n << " rf=" << mW_r << " (z=" << std::setprecision(2) << z_W << ")"
              << std::setprecision(4) << " | E[tau]: naive=" << mT_n << " rf=" << mT_r << " (z=" << std::setprecision(2) << z_T << ")\n"
              << std::setprecision(4)
              << "    Corr(W,dtau): naive=" << c_n << " rf=" << c_r
              << " | E[Z^2]: naive=" << ez2_n << " rf=" << ez2_r
              << " | quad_chi2=" << qchi << " theta_chi2=" << tchi << "\n";

    require(std::abs(z_W) < 4.0, label + ": E[W] mismatch!");
    require(std::abs(z_T) < 4.0, label + ": E[tau] mismatch!");
    require(std::abs(c_r - c_n) < 0.02, label + ": Corr(W, dtau) mismatch!");
    require(std::abs(ez2_r - 1.0) < 0.05 && std::abs(ez2_n - 1.0) < 0.05, label + ": Joint Z^2 != 1!");
    require(qchi < 16.27, label + ": spatial quadrant chi2 exceeded threshold!");
    require(tchi < 16.27, label + ": orientation theta chi2 exceeded threshold!");
}

// Test 1: Rotating Ellipse (ar = 1.85) & Non-convex Concave Arrow conditional joint law + full sequence vs naive_serial_rsa.
void test_rotating_and_nonconvex_joint_law() {
    std::cout << "[Test 1] Conditional joint law (pose, W, Delta_tau) for Rotating Ellipse & Concave Arrow...\n";

    // 1a. Rotating Ellipse (ar = 1.85, exact Perram-Wertheim, full 2*pi rotation AND folded pi symmetry!)
    auto ell_2pi = sphero_rsa::build_ellipse_shape("ellipse_185", 1.85, sphero_rsa::TWO_PI);
    verify_conditional_joint_vs_naive("Ellipse ar=1.85 (2pi)", ShapeDefAdapter{ell_2pi}, 5.0, 7, 25000);

    auto ell_pi = sphero_rsa::build_ellipse_shape("ellipse_185_pi", 1.85, sphero_rsa::PI);
    verify_conditional_joint_vs_naive("Ellipse ar=1.85 (pi-sym)", ShapeDefAdapter{ell_pi}, 5.0, 7, 20000);

    // 1b. Non-convex Concave Arrow (geometry/arrow.json, exact UnionShape!)
    auto arrow_json = nonconvex_rsa::parse_json_file("geometry/arrow.json");
    auto arrow_sh = nonconvex_rsa::parse_union_shape(arrow_json);
    verify_conditional_joint_vs_naive("Concave Arrow (union)", UnionShapeAdapter{arrow_sh}, 6.0, 7, 20000);

    // 1c. Full-sequence trajectory comparison vs independent naive_serial_rsa for Concave Arrow on L = 6.0 (400 boxes to tau = 2.0).
    std::cout << "[Test 2] Full-sequence trajectories vs independent naive_serial_rsa for Concave Arrow (L=6, 400 boxes)...\n";
    const double L = 6.0;
    const double area_box = L * L;
    const int NBOX = 400;
    const std::vector<double> miles = {0.5, 1.0, 2.0};

    // Build exact naive_rsa::Shape from compiled UnionShape (identical scaled unit-area primitives!)
    naive_rsa::Shape nshape;
    nshape.id = arrow_sh.id;
    nshape.area = 1.0L;
    nshape.theta_period = static_cast<naive_rsa::ld>(arrow_sh.theta_period);
    for (const auto& sp : arrow_sh.prims) {
        naive_rsa::Prim np;
        np.kind = naive_rsa::PrimKind::Poly;
        np.r = static_cast<naive_rsa::ld>(sp.r);
        for (int k = 0; k < sp.nv; ++k) {
            np.v.push_back({static_cast<naive_rsa::ld>(sp.v[k].x), static_cast<naive_rsa::ld>(sp.v[k].y)});
        }
        nshape.prims.push_back(std::move(np));
    }
    nshape.finalize();

    std::vector<double> ncov(miles.size(), 0.0), ncov2(miles.size(), 0.0);
    std::vector<double> rcov(miles.size(), 0.0), rcov2(miles.size(), 0.0);
    double n_Z2 = 0.0, r_Z2 = 0.0;
    int n_c5 = 0, r_c5 = 0;

    for (int b = 0; b < NBOX; ++b) {
        std::mt19937_64 trng(60000ULL + static_cast<uint64_t>(b));
        std::vector<naive_rsa::Proposal> tape;
        double t = 0.0;
        uint64_t idx = 0;
        while (true) {
            t += -std::log(1.0 - naive_rsa::u01_from_u64(trng())) / area_box;
            if (t > miles.back() && idx >= 80) break;
            naive_rsa::Proposal p;
            p.idx = idx++;
            p.has_timestamp = true;
            p.timestamp = t;
            p.x = naive_rsa::u01_from_u64(trng()) * L;
            p.y = naive_rsa::u01_from_u64(trng()) * L;
            p.theta = naive_rsa::u01_from_u64(trng()) * arrow_sh.theta_period;
            tape.push_back(p);
        }
        auto nres = naive_rsa::run_naive_serial_rsa(nshape, L, tape, 1e-11, true);
        require(nres.n_undecided == 0, "Naive arrow hit undecided");
        for (size_t mi = 0; mi < miles.size(); ++mi) {
            int cnt = 0;
            for (const auto& a : nres.accepted) if (a.timestamp <= miles[mi]) ++cnt;
            double c = static_cast<double>(cnt) / area_box;
            ncov[mi] += c; ncov2[mi] += c * c;
        }
        if (nres.accepted.size() >= 5) {
            double w5 = static_cast<double>(nres.accepted[4].proposal_idx + 1);
            double t5 = nres.accepted[4].timestamp;
            double d = area_box * t5 - w5;
            n_Z2 += (d * d) / w5;
            ++n_c5;
        }
    }

    GeneralRfSolver<UnionShapeAdapter> rf_arrow(UnionShapeAdapter{arrow_sh});
    for (int b = 0; b < NBOX; ++b) {
        GeneralConfig cfg;
        cfg.L = L;
        cfg.seed = 80000ULL + static_cast<uint64_t>(b);
        cfg.track_clock = true;
        cfg.verify_overlap = true;
        cfg.dump_events = true;
        cfg.tau_milestones = miles;
        auto res = rf_arrow.solve(cfg);
        require(res.endpoint_status == "exact_envelope_saturated" && res.overlap_pairs == 0 && res.undecided_pairs == 0,
                "Arrow full-box solve failed: status=" + res.endpoint_status);
        for (size_t mi = 0; mi < miles.size(); ++mi) {
            double c = res.tau_curve[mi].second;
            rcov[mi] += c; rcov2[mi] += c * c;
        }
        if (res.events.size() >= 5) {
            double w5 = 0.0;
            for (int k = 0; k < 5; ++k) w5 += res.events[k].wait_trials;
            double t5 = res.events[4].tau;
            double d = area_box * t5 - w5;
            r_Z2 += (d * d) / w5;
            ++r_c5;
        }
    }

    for (size_t mi = 0; mi < miles.size(); ++mi) {
        double m1 = ncov[mi] / NBOX, v1 = ncov2[mi] / NBOX - m1 * m1;
        double m2 = rcov[mi] / NBOX, v2 = rcov2[mi] / NBOX - m2 * m2;
        double z = (m2 - m1) / std::sqrt((v1 + v2) / NBOX);
        std::cout << std::fixed << std::setprecision(5)
                  << "  Arrow tau=" << std::setprecision(1) << miles[mi]
                  << std::setprecision(5) << " naive_cov=" << m1 << " rf_cov=" << m2
                  << " z=" << std::setprecision(2) << z << "\n";
        require(std::abs(z) < 3.8, "Arrow full-sequence coverage mismatch vs naive_serial_rsa!");
    }
    double ez2_n = n_Z2 / n_c5, ez2_r = r_Z2 / r_c5;
    std::cout << std::fixed << std::setprecision(4)
              << "  Arrow Joint E[(Lam*tau_5-W_5)^2/W_5]: naive=" << ez2_n << " rf=" << ez2_r << "\n";
    require(std::abs(ez2_r - 1.0) < 0.20, "Arrow full-sequence joint (W_5, tau_5) failed!");
}

// Test 3: All 5 Representative Continuous Shapes (Square, Ellipse, VC8, Concave Arrow, Polar Fourier)
//         including small periodic-seam multi-image boxes + symmetry periods + zero overlaps.
void test_all_five_shapes_end_to_end() {
    std::cout << "[Test 3] End-to-end exact continuous solve across all 5 shapes (incl. small periodic boxes)...\n";

    // 3a. Square (2pi and pi/2 symmetry period)
    {
        auto sq = sphero_rsa::build_disk_hull_shape(
            "square", {{-0.5,-0.5,0},{0.5,-0.5,0},{0.5,0.5,0},{-0.5,0.5,0}}, sphero_rsa::HALF_PI);
        GeneralRfSolver<ShapeDefAdapter> solver(ShapeDefAdapter{sq});
        for (double L : {2.2, 8.0}) {
            GeneralConfig cfg; cfg.L = L; cfg.seed = 101; cfg.track_clock = true; cfg.verify_overlap = true;
            auto r = solver.solve(cfg);
            require(r.endpoint_status == "exact_envelope_saturated" && r.overlap_pairs == 0 && r.undecided_pairs == 0,
                    "Square failed at L=" + std::to_string(L));
            std::cout << "  Square (pi/2) L=" << L << ": N=" << r.final_accepted
                      << " cov=" << std::fixed << std::setprecision(4) << r.final_coverage
                      << " ov=0 clean=" << r.clean_accepts << " rej=" << r.point_rejects << "\n";
        }
    }

    // 3b. Ellipse ar=1.85 (small box L=2.5 + medium L=8.0)
    {
        auto ell = sphero_rsa::build_ellipse_shape("ellipse_185", 1.85, sphero_rsa::TWO_PI);
        GeneralRfSolver<ShapeDefAdapter> solver(ShapeDefAdapter{ell});
        for (double L : {2.5, 8.0}) {
            GeneralConfig cfg; cfg.L = L; cfg.seed = 102; cfg.track_clock = true; cfg.verify_overlap = true;
            auto r = solver.solve(cfg);
            require(r.endpoint_status == "exact_envelope_saturated" && r.overlap_pairs == 0 && r.undecided_pairs == 0,
                    "Ellipse failed at L=" + std::to_string(L));
            std::cout << "  Ellipse ar=1.85 L=" << L << ": N=" << r.final_accepted
                      << " cov=" << r.final_coverage << " ov=0\n";
        }
    }

    // 3c. VC8 continuous arc_spline (geometry/vc8.json)
    {
        auto j = sphero_rsa::parse_json_file("geometry/vc8.json");
        auto vc8 = sphero_rsa::parse_shape(j.at("shapes").as_array()[0]);
        GeneralRfSolver<ShapeDefAdapter> solver(ShapeDefAdapter{vc8});
        GeneralConfig cfg; cfg.L = 8.0; cfg.seed = 103; cfg.track_clock = true; cfg.verify_overlap = true;
        auto r = solver.solve(cfg);
        require(r.endpoint_status == "exact_envelope_saturated" && r.overlap_pairs == 0 && r.undecided_pairs == 0,
                "VC8 failed");
        std::cout << "  VC8 (arc_spline) L=8.0: N=" << r.final_accepted
                  << " cov=" << r.final_coverage << " ov=0\n";
    }

    // 3d. Concave Arrow (geometry/arrow.json, incl. small periodic box L=2.8)
    {
        auto aj = nonconvex_rsa::parse_json_file("geometry/arrow.json");
        auto arrow = nonconvex_rsa::parse_union_shape(aj);
        GeneralRfSolver<UnionShapeAdapter> solver(UnionShapeAdapter{arrow});
        for (double L : {2.8, 8.0}) {
            GeneralConfig cfg; cfg.L = L; cfg.seed = 104; cfg.track_clock = true; cfg.verify_overlap = true;
            auto r = solver.solve(cfg);
            require(r.endpoint_status == "exact_envelope_saturated" && r.overlap_pairs == 0 && r.undecided_pairs == 0,
                    "Concave arrow failed at L=" + std::to_string(L));
            std::cout << "  Concave Arrow L=" << L << ": N=" << r.final_accepted
                      << " cov=" << r.final_coverage << " ov=0\n";
        }
    }

    // 3e. Continuous Polar Fourier (3-lobed non-convex star r(phi) = 1 + 0.18*cos(3*phi), exact interval arithmetic!)
    {
        std::vector<rsa_fourier::PolarMode> modes = {{3, 0.18, 0.0}};
        auto pf_shape = rsa_fourier::make_polar_fourier_shape("fourier_trefoil", 1.0, modes, true);
        auto pf_geom = rsa_input::make_polar_fourier_rsa_geom(pf_shape, std::nullopt); // canonical 2*pi/3!
        GeneralRfSolver<PolarFourierAdapter> solver(PolarFourierAdapter{pf_geom});
        GeneralConfig cfg; cfg.L = 6.0; cfg.seed = 105; cfg.track_clock = true; cfg.verify_overlap = true;
        auto r = solver.solve(cfg);
        require(r.endpoint_status == "exact_envelope_saturated" && r.overlap_pairs == 0 && r.undecided_pairs == 0,
                "Continuous Polar Fourier failed: status=" + r.endpoint_status);
        std::cout << "  Polar Fourier (trefoil, 2pi/3) L=6.0: N=" << r.final_accepted
                  << " cov=" << r.final_coverage << " ov=0\n";
    }
}

// Test 4: Adversarial soundness verification of multi-owner & pairwise vertex-escape certificates:
//   4a) Exact square-1221 narrow gap blocked vs exact tangency / open slit NEVER deleted
//   4b) Non-convex concave notch (L-shape & Arrow) NEVER falsely filled by convex hull
//   4c) Cross-periodic seam & Monte Carlo false-positive stress audit across all adapters
void test_certificate_adversarial_soundness() {
    std::cout << "[Test 4] Adversarial certificate soundness (tangency, concave notches, periodic seams, MC audit)...\n";

    // 4a. Square narrow gap (exact 1221 shortfall 3.4e-5) vs exact tangency (gap=1.0) & open slit (1.0 + 1e-8)
    {
        auto sq = sphero_rsa::build_disk_hull_shape(
            "square", {{-0.5,-0.5,0},{0.5,-0.5,0},{0.5,0.5,0},{-0.5,0.5,0}}, sphero_rsa::TWO_PI);
        rf::ShapeDefAdapter ad{sq};
        rf::PeriodicNeighborGrid grid;
        grid.init(32.0, 2.0 * ad.r_max() + 0.5, 4);

        auto make_pair_test = [&](double gap_y, double hx, double hy, double ht) {
            // Two 45-deg rotated squares whose sharp tips face each other vertically at x=16,
            // y = 16 +- 0.5*gap_y (exact corner-pinch geometry of square-1221 particles 172 & 308!).
            const double diag = std::sqrt(0.5); // tip distance from square center = sqrt(2)/2
            std::vector<rf::ShapeDefAdapter::PlacedPose> pl;
            pl.push_back(ad.make_placed(16.0, 16.0 - diag - 0.5 * gap_y, 0.25 * disk_rf::kPi));
            pl.push_back(ad.make_placed(16.0, 16.0 + diag + 0.5 * gap_y, 0.25 * disk_rf::kPi));
            std::vector<int> nbs = {0, 1};
            const double cg = 1e-13;
            const bool pair_blk = ad.fast_two_owner_covers(
                grid, pl[0], pl[1], 16.0, 16.0, 0.0, 1.0, 0.0, hx, hy, ht, cg, -1, 0);
            const bool multi_blk = ad.multi_owner_covers(
                grid, pl, nbs, 16.0, 16.0, 0.0, 1.0, 0.0, hx, hy, ht, cg, -1, 0);
            return std::make_pair(pair_blk, multi_blk);
        };

        // Strictly blocked gap matching square-1221 (0.999965920765598 < 1.0)
        auto [b_blk, m_blk] = make_pair_test(0.999965920765598, 0.05, 0.05, 0.05);
        require(b_blk && m_blk, "Square strict 0.9999659 gap should be certified blocked!");

        // Exact tangency (gap == 1.0): equality MUST NEVER trigger deletion.
        auto [b_tan, m_tan] = make_pair_test(1.0, 1e-5, 1e-5, 1e-5);
        require(!b_tan && !m_tan, "Exact tangency (gap=1.0) MUST NOT be certified blocked!");

        // Microscopic open slit (gap = 1.0 + 1e-8): valid pose exists at (16, 16, 0) -> MUST NOT delete.
        auto [b_open, m_open] = make_pair_test(1.0 + 1e-8, 1e-5, 1e-5, 1e-5);
        require(!b_open && !m_open, "Open slit (gap=1+1e-8) MUST NOT be certified blocked!");

        // Cross-periodic seam (45-deg tip pinch centered at y = 0 / L = 32)
        const double diag = std::sqrt(0.5);
        std::vector<rf::ShapeDefAdapter::PlacedPose> pl_seam;
        pl_seam.push_back(ad.make_placed(16.0, 32.0 - diag - 0.5 * 0.9999, 0.25 * disk_rf::kPi));
        pl_seam.push_back(ad.make_placed(16.0, diag + 0.5 * 0.9999, 0.25 * disk_rf::kPi));
        bool seam_blk = ad.fast_two_owner_covers(
            grid, pl_seam[0], pl_seam[1], 16.0, 0.0, 0.0, 1.0, 0.0, 0.05, 0.05, 0.05, 1e-13, -1, 0);
        require(seam_blk, "Periodic-seam strict square gap should be certified blocked!");
        std::cout << "  4a Square narrow-gap blocked, exact-tangency & 1e-8 open-slit preserved, periodic seam OK!\n";
    }

    // 4b. Non-convex L-shape concave notch NEVER filled by convex hull.
    {
        // Unit-area L-shape made of two convex rectangles (concave notch in +x,+y quadrant!)
        auto l_geom = rsa_input::from_polygon(
            "L_notch", {{0.0, 0.0}, {2.0, 0.0}, {2.0, 0.6}, {0.6, 0.6}, {0.6, 2.0}, {0.0, 2.0}});
        auto l_sh = rsa_input::to_atlas_shape(l_geom, true, nonconvex_rsa::TWO_PI);
        rf::UnionShapeAdapter ad{l_sh};
        ad.on_solver_init(16.0, 120);
        rf::PeriodicNeighborGrid grid;
        grid.init(16.0, 2.0 * ad.r_max() + 0.5, 8);

        // Find a genuine valid nesting pose where a placed L-shape sits INSIDE the trial L-shape's
        // concave notch (overlapping the convex hull of the trial L-shape, yet strictly disjoint!)
        auto trial_ctr = ad.make_placed(8.0, 8.0, 0.0);
        std::vector<rf::UnionShapeAdapter::PlacedPose> placed_notch;
        bool found_notch = false;
        for (double ox = 0.05; ox <= 1.2 && !found_notch; ox += 0.05) {
            for (double oy = 0.05; oy <= 1.2 && !found_notch; oy += 0.05) {
                auto cand = ad.make_placed(8.0 + ox, 8.0 + oy, disk_rf::kPi);
                if (ad.collide_pair(trial_ctr, cand, ox, oy) == PairVerdict::Disjoint &&
                    std::hypot(ox, oy) < 1.2 * ad.r_max()) {
                    placed_notch.push_back(cand);
                    found_notch = true;
                }
            }
        }
        require(found_notch, "Failed to construct valid concave-notch nesting configuration!");
        std::vector<int> nbs = {0};
        // Even with a voxel surrounding (8, 8, 0), NO certificate may declare it killed.
        const double hx = 0.02, hy = 0.02, ht = 0.02, cg = 1e-13;
        const double d_safe = std::hypot(hx, hy) + 2.0 * ad.r_max() * std::sin(0.5 * ht) + cg + 1e-11;
        bool k_single = ad.voxel_killed_by_particle(
            placed_notch[0].x - 8.0, placed_notch[0].y - 8.0, 8.0, 8.0, 0.0, 1.0, 0.0,
            placed_notch[0], hx, hy, ht, d_safe, cg, -1, 0, 16.0);
        bool k_corner = ad.corner_owner_covers(grid, placed_notch, nbs, 8.0, 8.0, 0.0, 1.0, 0.0, hx, hy, ht, cg, -1, 0);
        bool k_multi = ad.multi_owner_covers(grid, placed_notch, nbs, 8.0, 8.0, 0.0, 1.0, 0.0, hx, hy, ht, cg, -1, 0);
        require(!k_single && !k_corner && !k_multi,
                "FALSE POSITIVE: concave notch nesting pose was falsely certified killed!");
        std::cout << "  4b Non-convex L-shape concave-notch nesting pose preserved (0 false kills)!\n";
    }

    // 4c. Monte Carlo False-Positive Stress Audit across Square, Ellipse, VC8, Concave Arrow, PolarFourier.
    auto mc_audit_adapter = [&](const std::string& label, auto adapter, double L) {
        adapter.on_solver_init(L, 120);
        rf::PeriodicNeighborGrid grid;
        grid.init(L, 2.0 * adapter.r_max() + 0.5, 64);
        disk_rf::Rng64 rng(424242ULL);
        using Pose = typename decltype(adapter)::PlacedPose;
        std::vector<Pose> placed;
        // Place ~30 valid random particles
        for (int tr = 0; tr < 4000 && placed.size() < 32; ++tr) {
            const double x = rng.uniform01() * L;
            const double y = rng.uniform01() * L;
            const double t = rng.uniform01() * adapter.theta_period();
            Pose cand = adapter.make_placed(x, y, t);
            bool ok = true;
            for (const auto& p : placed) {
                const double dx = grid.min_img(p.x, x), dy = grid.min_img(p.y, y);
                if (adapter.collide_pair(cand, p, dx, dy) != PairVerdict::Disjoint) { ok = false; break; }
            }
            if (ok) {
                grid.insert(static_cast<int32_t>(placed.size()), x, y);
                placed.push_back(std::move(cand));
            }
        }
        int n_cert = 0, n_multi = 0, n_corner = 0;
        std::vector<int> nbs;
        for (int v = 0; v < 2000; ++v) {
            const double xc = rng.uniform01() * L;
            const double yc = rng.uniform01() * L;
            const double tc = rng.uniform01() * adapter.theta_period();
            const double hx = 0.01 + 0.08 * rng.uniform01();
            const double hy = 0.01 + 0.08 * rng.uniform01();
            const double ht = 0.01 + 0.08 * rng.uniform01();
            const double cg = 1e-12;
            const double c_t = std::cos(tc), s_t = std::sin(tc);
            grid.gather_neighbors(placed, xc, yc, 2.0 * adapter.r_max() + std::hypot(hx, hy) + 0.1, nbs);
            if (nbs.empty()) continue;

            bool kc = adapter.corner_owner_covers(grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, cg, -1, 0);
            bool km = adapter.multi_owner_covers(grid, placed, nbs, xc, yc, tc, c_t, s_t, hx, hy, ht, cg, -1, 0);
            if (kc) ++n_corner;
            if (km) ++n_multi;
            if (!kc && !km) continue;
            ++n_cert;

            // Sample 40 random poses inside the certified voxel: ZERO may be Disjoint.
            for (int s = 0; s < 40; ++s) {
                const double px = disk_rf::wrap_periodic(xc + (2.0 * rng.uniform01() - 1.0) * hx, L);
                const double py = disk_rf::wrap_periodic(yc + (2.0 * rng.uniform01() - 1.0) * hy, L);
                const double pt = disk_rf::wrap_periodic(tc + (2.0 * rng.uniform01() - 1.0) * ht, adapter.theta_period());
                Pose probe = adapter.make_placed(px, py, pt);
                bool any_ov = false;
                for (int pid : nbs) {
                    const auto& p = placed[static_cast<size_t>(pid)];
                    if (adapter.collide_pair(probe, p, grid.min_img(p.x, px), grid.min_img(p.y, py)) != PairVerdict::Disjoint) {
                        any_ov = true;
                        break;
                    }
                }
                require(any_ov, "FALSE POSITIVE in " + label + " certificate (kc=" +
                        std::to_string(kc) + ", km=" + std::to_string(km) + ")!");
            }
        }
        std::cout << "  4c MC soundness [" << label << "]: certified=" << n_cert
                  << " (corner=" << n_corner << ", multi=" << n_multi << ") false_positives=0!\n";
    };

    mc_audit_adapter("Square", rf::ShapeDefAdapter{sphero_rsa::build_disk_hull_shape(
        "sq", {{-0.5,-0.5,0},{0.5,-0.5,0},{0.5,0.5,0},{-0.5,0.5,0}}, sphero_rsa::TWO_PI)}, 10.0);
    mc_audit_adapter("Ellipse185", rf::ShapeDefAdapter{sphero_rsa::build_ellipse_shape("e", 1.85)}, 10.0);
    {
        auto j = sphero_rsa::parse_json_file("geometry/vc8.json");
        mc_audit_adapter("VC8", rf::ShapeDefAdapter{sphero_rsa::parse_shape(j.at("shapes").as_array()[0])}, 10.0);
    }
    {
        auto aj = nonconvex_rsa::parse_json_file("geometry/arrow.json");
        mc_audit_adapter("Arrow", rf::UnionShapeAdapter{nonconvex_rsa::parse_union_shape(aj)}, 10.0);
    }
    {
        auto pf = rsa_input::make_polar_fourier_rsa_geom(
            rsa_fourier::make_polar_fourier_shape("pf", 1.0, {{3, 0.18, 0.0}}, true), std::nullopt);
        mc_audit_adapter("PolarFourier", rf::PolarFourierAdapter{pf}, 10.0);
    }
}

// Test 5: Seamless Stage-1 -> Stage-2 joint clock coupling & bit-identical spatial trajectory
void test_stage1_stage2_clock_coupling() {
    std::cout << "[Test 5] Stage-1 -> Stage-2 seamless joint clock coupling & --no-clock parity...\n";
    auto sq = sphero_rsa::build_disk_hull_shape(
        "square", {{-0.5,-0.5,0},{0.5,-0.5,0},{0.5,0.5,0},{-0.5,0.5,0}}, sphero_rsa::TWO_PI);

    // 5a. Bit-for-bit identical spatial trajectory between track_clock=false and track_clock=true
    //     WITH Stage-1 prefill active (tau_prefill=2.0 on L=12).
    {
        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> s0(rf::ShapeDefAdapter{sq});
        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> s1(rf::ShapeDefAdapter{sq});
        rf::SolverConfig c0;
        c0.L = 12.0; c0.seed = 777; c0.tau_prefill = 2.0; c0.track_clock = false; c0.dump_poses = true;
        rf::SolverConfig c1 = c0;
        c1.track_clock = true;
        auto r0 = s0.solve(c0);
        auto r1 = s1.solve(c1);
        require(r0.is_complete() && r1.is_complete(), "Stage1->2 parity box incomplete");
        require(r0.poses.size() == r1.poses.size(), "Clock changed pose count!");
        for (size_t i = 0; i < r0.poses.size(); ++i) {
            require(r0.poses[i].x == r1.poses[i].x &&
                    r0.poses[i].y == r1.poses[i].y &&
                    r0.poses[i].theta == r1.poses[i].theta,
                    "Clock altered spatial trajectory!");
        }
        std::cout << "  5a Stage-1->2 --no-clock vs --clock: BIT-FOR-BIT IDENTICAL (N=" << r0.final_accepted << ")!\n";
    }

    // 5b. Full-sequence Square (L=10, tau_prefill=1.0 right across transition!) vs independent naive_serial_rsa
    {
        const double L = 10.0, area_box = L * L;
        const int NBOX = 200;
        const std::vector<double> miles = {0.5, 1.0, 2.0};

        naive_rsa::Shape nsq;
        nsq.id = "square"; nsq.area = 1.0L; nsq.theta_period = static_cast<naive_rsa::ld>(sphero_rsa::TWO_PI);
        naive_rsa::Prim p;
        p.kind = naive_rsa::PrimKind::Poly; p.r = 0.0L;
        p.v = {{-0.5L,-0.5L},{0.5L,-0.5L},{0.5L,0.5L},{-0.5L,0.5L}};
        nsq.prims.push_back(p);
        nsq.finalize();

        std::vector<double> nc(3, 0.0), nc2(3, 0.0), rc(3, 0.0), rc2(3, 0.0);
        double r_z2 = 0.0;
        int r_cnt = 0;

        for (int b = 0; b < NBOX; ++b) {
            std::mt19937_64 trng(90000ULL + static_cast<uint64_t>(b));
            std::vector<naive_rsa::Proposal> tape;
            double t = 0.0;
            uint64_t idx = 0;
            while (t <= miles.back() + 0.05) {
                t += -std::log(1.0 - naive_rsa::u01_from_u64(trng())) / area_box;
                naive_rsa::Proposal pr;
                pr.idx = idx++; pr.has_timestamp = true; pr.timestamp = t;
                pr.x = naive_rsa::u01_from_u64(trng()) * L;
                pr.y = naive_rsa::u01_from_u64(trng()) * L;
                pr.theta = naive_rsa::u01_from_u64(trng()) * sphero_rsa::TWO_PI;
                tape.push_back(pr);
            }
            auto nr = naive_rsa::run_naive_serial_rsa(nsq, L, tape, 1e-11, true);
            for (size_t mi = 0; mi < 3; ++mi) {
                int cnt = 0;
                for (const auto& a : nr.accepted) if (a.timestamp <= miles[mi]) ++cnt;
                double c = static_cast<double>(cnt) / area_box;
                nc[mi] += c; nc2[mi] += c * c;
            }
        }

        rf::AdaptiveEnvelopeSolver<rf::ShapeDefAdapter> solver(rf::ShapeDefAdapter{sq});
        for (int b = 0; b < NBOX; ++b) {
            rf::SolverConfig cfg;
            cfg.L = L; cfg.seed = 95000ULL + static_cast<uint64_t>(b);
            cfg.tau_prefill = 1.0; // Stage 1 -> Stage 2 handoff right at tau = 1.0!
            cfg.track_clock = true; cfg.verify_overlap = true; cfg.dump_events = true;
            cfg.tau_milestones = miles;
            auto r = solver.solve(cfg);
            require(r.is_complete(), "Square Stage1->2 box failed!");
            for (size_t mi = 0; mi < 3; ++mi) {
                double c = r.tau_curve[mi].second;
                rc[mi] += c; rc2[mi] += c * c;
            }
            // Check joint (W_k, tau_k) across the Stage 1 -> Stage 2 boundary (k = 40 > Stage 1 accepts!)
            if (r.events.size() >= 45) {
                double wk = 0.0;
                for (int k = 0; k < 45; ++k) wk += r.events[static_cast<size_t>(k)].wait_trials;
                double tk = r.events[44].tau;
                double d = area_box * tk - wk;
                r_z2 += (d * d) / wk;
                ++r_cnt;
            }
        }
        for (size_t mi = 0; mi < 3; ++mi) {
            double m1 = nc[mi] / NBOX, v1 = nc2[mi] / NBOX - m1 * m1;
            double m2 = rc[mi] / NBOX, v2 = rc2[mi] / NBOX - m2 * m2;
            double z = (m2 - m1) / std::sqrt((v1 + v2) / NBOX);
            std::cout << std::fixed << std::setprecision(5)
                      << "  5b Square(pre=1.0) tau=" << std::setprecision(1) << miles[mi]
                      << std::setprecision(5) << " naive=" << m1 << " rf=" << m2
                      << " z=" << std::setprecision(2) << z << "\n";
            require(std::abs(z) < 3.8, "Stage1->2 transition biased tau_curve!");
        }
        double ez2 = r_z2 / std::max(1, r_cnt);
        std::cout << std::fixed << std::setprecision(4)
                  << "  5b Cross-boundary Joint E[(Lam*tau_45-W_45)^2/W_45] = " << ez2 << "\n";
        require(std::abs(ez2 - 1.0) < 0.25, "Cross-boundary joint (W, tau) failed!");
    }
}

// Test 6: Square L=32 seed=1221 regression, forced-failure incomplete semantics, & include/rsa_rf.hpp C++ API.
// A corner-only motion bound cannot be reused for a full position cell.
// The fixed probe lies strictly inside the cell and avoids the neighbor.
void test_arrow_cell_with_legal_pose() {
    const auto obj = nonconvex_rsa::parse_json_file("geometry/arrow.json");
    rf::UnionShapeAdapter adapter(nonconvex_rsa::parse_union_shape(obj));
    constexpr double side = 32.0;
    adapter.on_solver_init(side, 120);
    rf::PeriodicNeighborGrid grid;
    grid.init(side, 2 * adapter.r_max() + 0.5, 64);
    const auto p = adapter.make_placed(21.894741255499312, 6.3550432073658065, 4.3709663181164871);
    grid.insert(0, p.x, p.y);
    const auto w = adapter.make_placed(21.093833578180885, 5.833020896380445, 0.6005773783937425);
    constexpr double x = 21.095703125, y = 5.833984375, a = 0.60055347845722862;
    constexpr double h = 0.001953125, ht = 0.00076699039394282058, guard = 9.445736987154996e-13;
    require(std::abs(w.x - x) < h && std::abs(w.y - y) < h && std::abs(w.theta - a) < ht,
            "test pose outside of cell");
    require(adapter.collide_pair(w, p, p.x - w.x, p.y - w.y) == rf::PairVerdict::Disjoint,
            "the pose should be free");
    auto blocked = [&] {
        return adapter.voxel_killed_by_particle(p.x - x, p.y - y, x, y, a, std::cos(a),
            std::sin(a), p, h, h, ht, 0.0, guard, -1, 0, side);
    };
    require(!blocked(), "discarded a cell with a legal pose");
    (void)adapter.corner_owner_covers(grid, {p}, {0}, x, y, a, std::cos(a), std::sin(a),
                                      h, h, 2 * ht, guard, -1, 0);
    require(!blocked(), "a corner test changed the exclusion of a cell with a legal pose");
}

void test_square_1221_failure_and_public_api() {
    std::cout << "[Test 6] Square L=32 seed=1221, forced incomplete semantics, and include/rsa_rf.hpp public API...\n";

    // 6a. Square L=32 seed=1221 completes cleanly with bounded memory (< 100k cells, was 3,999,997!)
    auto sq_geom = rsa_input::from_polygon("square", {{-0.5,-0.5},{0.5,-0.5},{0.5,0.5},{-0.5,0.5}});
    {
        rf::SolverConfig cfg;
        cfg.L = 32.0; cfg.seed = 1221; cfg.verify_overlap = true; cfg.track_clock = true;
        auto r = rsa_input::run_rf_task(sq_geom, cfg);
        require(r.is_complete(), "Square L=32 seed=1221 did not complete!");
        require(r.peak_live_cells < 100000, "Square L=32 seed=1221 peak cells exceeded 100k!");
        std::cout << "  6a Square L=32 seed=1221: COMPLETE N=" << r.final_accepted
                  << " cov=" << std::fixed << std::setprecision(6) << r.final_coverage
                  << " peak=" << r.peak_live_cells << " multi_k=" << r.multi_owner_kills << "\n";
    }

    // 6b. Forced cap max_active_cells=10000 MUST stop incomplete and report is_complete()==false.
    {
        rf::SolverConfig cfg;
        cfg.L = 32.0; cfg.seed = 1221; cfg.max_active_cells = 10000; cfg.verify_overlap = true;
        auto r = rsa_input::run_rf_task(sq_geom, cfg);
        require(!r.is_complete(), "Forced max_active_cells=10000 MUST NOT report is_complete()==true!");
        require(r.endpoint_status == "envelope_incomplete", "Expected envelope_incomplete status!");
        require(r.needs_fallback && r.fallback_reason == "max_active_cells", "Missing fallback_reason!");
        require(r.remaining_live_cells > 0, "Incomplete run must report remaining_live_cells > 0!");
        require(r.overlap_pairs == 0, "Incomplete run must still have 0 overlaps!");
        std::cout << "  6b Forced cap=10000: INCOMPLETE N=" << r.final_accepted
                  << " status=" << r.endpoint_status << " reason=" << r.fallback_reason
                  << " rem=" << r.remaining_live_cells << " is_complete=0!\n";
    }

    // 6c. Public C++20 adapter include/rsa_rf.hpp across ALL ParticleGeometry builders.
    {
        rf::SolverConfig cfg;
        cfg.L = 8.0; cfg.seed = 555; cfg.track_clock = true; cfg.verify_overlap = true;

        auto r_disk = rsa_input::run_rf_task(rsa_input::make_disk("disk"), cfg);
        require(r_disk.is_complete() && r_disk.engine_path == "disk_exact_arc", "rsa_rf disk failed!");

        auto r_ell = rsa_input::run_rf_task(rsa_input::make_ellipse("ell", 1.85), cfg);
        require(r_ell.is_complete(), "rsa_rf ellipse failed!");

        auto r_vc8 = rsa_input::run_rf_task(rsa_input::from_var_curv_triangle("vc8", rsa_input::vc8_params()), cfg);
        require(r_vc8.is_complete(), "rsa_rf vc8 failed!");

        auto l_geom = rsa_input::from_polygon(
            "L_shape", {{0.0, 0.0}, {2.0, 0.0}, {2.0, 0.6}, {0.6, 0.6}, {0.6, 2.0}, {0.0, 2.0}});
        auto r_L = rsa_input::run_rf_task(l_geom, cfg);
        require(r_L.is_complete(), "rsa_rf non-convex L_shape failed!");

        auto pf_geom = rsa_input::from_polar_fourier_continuous("pf3", 1.0, {{3, 0.18, 0.0}});
        cfg.L = 6.0;
        auto r_pf = rsa_input::run_rf_task(pf_geom, cfg);
        require(r_pf.is_complete(), "rsa_rf continuous PolarFourier failed!");

        std::cout << "  6c include/rsa_rf.hpp public API verified across Disk (N=" << r_disk.final_accepted
                  << "), Ellipse (N=" << r_ell.final_accepted << "), VC8 (N=" << r_vc8.final_accepted
                  << "), Non-Convex L (N=" << r_L.final_accepted << "), PolarFourier (N=" << r_pf.final_accepted << ")!\n";
    }
}

} // namespace

int main() {
    test_rotating_and_nonconvex_joint_law();
    test_all_five_shapes_end_to_end();
    test_certificate_adversarial_soundness();
    test_stage1_stage2_clock_coupling();
    test_arrow_cell_with_legal_pose();
    test_square_1221_failure_and_public_api();
    std::cout << "Adaptive solver and interface tests passed.\n";
    return 0;
}
