// Compare the independent final-pose index to the exhaustive pair scan.
#include "engines/common/periodic_pairs.hpp"
#include "engines/particles/detail/predicates.hpp"

#include <cmath>
#include <vector>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
struct Point {
    double x, y;
};

void check(bool ok) {
    if (!ok) throw std::runtime_error("periodic pair audit mismatch");
}

void compare(const std::vector<Point>& points, double side, double cutoff2, bool full = false) {
    const auto n = points.size();
    std::vector<unsigned char> seen(n * n);
    planar_rsa::detail::periodic_candidates(points, side, cutoff2, [&](const Point& a, const Point& b) {
        const auto i = &a - points.data(), j = &b - points.data();
        check(i < j);
        check(seen[i * n + j]++ == 0);
    });
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double dx = std::remainder(points[j].x - points[i].x, side);
            const double dy = std::remainder(points[j].y - points[i].y, side);
            if (full || dx * dx + dy * dy <= cutoff2) check(seen[i * n + j] == 1);
        }
    }
}
}

int main() {
    std::mt19937_64 rng(3899);
    for (double side : {3.031, 4.1, 17.0, 127.75, 1e6}) {
        std::uniform_real_distribution<double> uniform(0, side);
        std::vector<Point> points{{0, 0}, {side, side}, {0, side}, {side, 0}, {1, 0},
                                  {std::nextafter(1., 0.), 0}, {side - .5, 0}};
        for (int n : {7, 63, 64, 81, 256, 901}) {
            while (static_cast<int>(points.size()) < n)
                points.push_back({uniform(rng), uniform(rng)});
            compare(points, side, 1.);
        }
        compare(points, side, 0., true);
        compare(points, side, side * side, true);
        compare(points, side, std::numeric_limits<double>::infinity(), true);
        points[0].x = -.01;
        compare(points, side, 1., true);
    }
    compare(std::vector<Point>(150, {1, 1}), 20., 1., true);

    // On a growing square lattice the number of possible contacts is linear.
    for (int side : {32, 128, 256}) {
        std::vector<Point> lattice;
        for (int i = 0; i < side; ++i)
            for (int j = 0; j < side; ++j)
                lattice.push_back({double(i), double(j)});
        std::size_t count = 0, contacts = 0;
        planar_rsa::detail::periodic_candidates(lattice, side, 1., [&](Point a, Point b) {
            ++count;
            const auto dx = std::remainder(b.x - a.x, side);
            const auto dy = std::remainder(b.y - a.y, side);
            contacts += dx * dx + dy * dy == 1.;
        });
        check(count < 10 * lattice.size() && contacts == 2 * lattice.size());
    }

    // The specialized trial must retain the strict tangency convention.
    const sphero_rsa::DiskContact disk{1.};
    using sphero_rsa::PairVerdict;
    for (double x : {0., std::nextafter(1., 0.), 1., std::nextafter(1., 2.)})
        check(disk.collide_pair(x, 0, .4, 0, 1, 1.2, 0, 1) ==
              (x < 1 ? PairVerdict::Overlap : PairVerdict::Disjoint));
    std::cout << "PASS periodic pairs, tangency and candidate counts\n";
}
