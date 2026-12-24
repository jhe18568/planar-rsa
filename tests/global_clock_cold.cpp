// Independent cold-start strict endpoint certifier for disk, dimer, and nonconvex arrow
// across integer box lengths L in [6, 64]. Uses ZERO Atlas or naive_serial code.
// Input on stdin: `<method> <shape> <L> <seed> <n>` followed by `n` lines of `<tau> <x> <y> <theta>`.
// Optional `--control` flag injects a duplicate particle and a missing-winner hole per box.

#include "global_clock_cert.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    using namespace exact_box;

    bool control = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--control") control = true;
    }

    std::cout << "method,shape,L,seed,n,pairs,component_pairs,nodes,leaves,tests,"
                 "maxdepth,max_chart,strict,seconds\n" << std::unitbuf;

    Angles trig;
    std::string method, shape;
    int L = 0, n = 0;
    uint64_t seed = 0;
    size_t checked = 0, bad = 0;

    while (std::cin >> method >> shape >> L >> seed >> n) {
        need(n > 0 && n < 16384 && (shape == "disk" || shape == "dimer" || shape == "arrow"),
             "bad cold cert header");
        std::vector<std::array<double, 3>> z(n);
        double prev = 0.0;
        for (auto& p : z) {
            double t = 0.0;
            need(bool(std::cin >> t >> p[0] >> p[1] >> p[2]), "bad pose");
            need(p[0] >= 0.0 && p[0] < L && p[1] >= 0.0 && p[1] < L &&
                 p[2] >= 0.0 && p[2] < 6.284 && std::isfinite(t) && t > prev,
                 "coordinate/time out of bounds");
            prev = t;
        }

        auto start = Clock::now();
        bool sat = false;
        uint64_t pairs = 0, comp_pairs = 0, nodes = 0, leaves = 0, tests = 0;
        int maxd = 0, maxk = 0;

        if (shape == "arrow") {
            polygon_proof::ArrowCert c(L);
            c.old.reserve(n);
            for (const auto& p : z) {
                c.old.push_back(polygon_proof::rotate({fixed(p[0]), fixed(p[1])}, trig.shift(H, p[2])));
            }
            const bool sep = c.separate();
            sat = sep && c.fills();
            pairs = c.pairs;
            comp_pairs = c.ball_pairs;
            nodes = c.nodes;
            leaves = c.leaves;
            tests = c.axes;
            maxd = c.depth;
            maxk = c.maxk;
            if (control) {
                need(sep && sat, "arrow control baseline failed");
                polygon_proof::ArrowCert dup(L), hole(L);
                dup.old = c.old;
                dup.old.push_back(c.old.front());
                need(!dup.separate(), "arrow duplicate undetected");
                hole.old = c.old;
                hole.old.pop_back();
                need(hole.separate() && !hole.fills(), "arrow hole undetected");
                std::cerr << "control OK: arrow L=" << L << " seed=" << seed << "\n";
            }
        } else {
            const bool dimer = (shape == "dimer");
            Certificate cert(L, dimer);
            std::vector<Particle> p;
            p.reserve(n);
            for (const auto& v : z) p.push_back(trig.particle(cert.q, v[0], v[1], v[2]));
            const bool sep = cert.separate(p);
            sat = sep && cert.fills(p);
            pairs = cert.pairs;
            comp_pairs = cert.ball_pairs;
            nodes = cert.nodes;
            leaves = cert.axial + cert.directions;
            tests = cert.tests;
            maxd = cert.deepest;
            maxk = cert.max_k;
            if (control) {
                need(sep && sat, "disk/dimer control baseline failed");
                auto copy = p;
                copy.push_back(copy.front());
                need(!Certificate(L, dimer).separate(copy), "duplicate undetected");
                copy = p;
                copy.pop_back();
                Certificate hole(L, dimer);
                need(hole.separate(copy) && !hole.fills(copy), "hole undetected");
                std::cerr << "control OK: " << shape << " L=" << L << " seed=" << seed << "\n";
            }
        }

        const double sec = std::chrono::duration<double>(Clock::now() - start).count();
        ++checked;
        bad += !sat;
        std::cout << method << ',' << shape << ',' << L << ',' << seed << ',' << n << ','
                  << pairs << ',' << comp_pairs << ',' << nodes << ',' << leaves << ','
                  << tests << ',' << maxd << ',' << maxk << ',' << int(sat) << ','
                  << std::setprecision(13) << sec << '\n';
    }

    need(std::cin.eof() && checked > 0, "empty/truncated cold cert input");
    return bad ? 2 : 0;
}
