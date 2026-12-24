// Standalone Native CUDA C++ (and -DRSA2D_CPU_EMULATION) benchmark CLI.
// Runs full w6295 N=3000 matrices, 4096+ VRAM-ceiling batch ladders, and concave/holey
// multi-convex-piece sweeps with ZERO Python runtime overhead and JSON output.
//
// Build (GPU): nvcc -O3 --std=c++17 -arch=native --fmad=false rsa2d_cuda_bench.cu -o rsa2d_cuda_bench
// Build (CPU): g++ -x c++ -DRSA2D_CPU_EMULATION -O2 -std=c++17 -ffp-contract=off rsa2d_cuda_bench.cu -o rsa2d_cpu_bench -lm

#include "rsa2d_native.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct HostShape {
    std::string name;
    double area = 1.0;
    double circumradius = 0.0;
    double inner_cutoff_sq = 0.0;
    int32_t use_inner_disk = 0;
    int32_t piece_count = 0;
    int32_t total_verts = 0;
    std::vector<double> vx, vy, nx, ny, smin, smax;
    std::vector<int32_t> poff;
    std::vector<double> pcx, pcy, prout, prin;
};

static double poly_signed_area(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0.0;
    const size_t n = x.size();
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        s += x[i] * y[j] - x[j] * y[i];
    }
    return 0.5 * s;
}

static void poly_centroid(const std::vector<double>& x, const std::vector<double>& y, double& cx, double& cy) {
    const double a6 = 6.0 * poly_signed_area(x, y);
    double sx = 0.0, sy = 0.0;
    const size_t n = x.size();
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        double c = x[i] * y[j] - x[j] * y[i];
        sx += (x[i] + x[j]) * c;
        sy += (y[i] + y[j]) * c;
    }
    cx = sx / a6; cy = sy / a6;
}

static HostShape build_host_shape(
    const std::string& name,
    std::vector<std::vector<std::pair<double, double>>> pieces,
    double target_area = 1.0,
    double tol = 1e-12
) {
    double total_area = 0.0, wcx = 0.0, wcy = 0.0;
    for (auto& p : pieces) {
        std::vector<double> px, py;
        for (auto& pt : p) { px.push_back(pt.first); py.push_back(pt.second); }
        double a = poly_signed_area(px, py);
        if (a < 0.0) {
            std::reverse(p.begin(), p.end());
            std::reverse(px.begin(), px.end());
            std::reverse(py.begin(), py.end());
            a = -a;
        }
        double cx = 0.0, cy = 0.0;
        poly_centroid(px, py, cx, cy);
        total_area += a; wcx += a * cx; wcy += a * cy;
    }
    wcx /= total_area; wcy /= total_area;
    const double scale = std::sqrt(target_area / total_area);
    for (auto& p : pieces) {
        for (auto& pt : p) {
            pt.first = (pt.first - wcx) * scale;
            pt.second = (pt.second - wcy) * scale;
        }
    }

    HostShape hs;
    hs.name = name;
    hs.area = target_area;
    hs.piece_count = static_cast<int32_t>(pieces.size());
    hs.poff.push_back(0);
    const double eps = std::numeric_limits<double>::epsilon();

    for (const auto& p : pieces) {
        const size_t n = p.size();
        std::vector<double> px(n), py(n), pnx(n), pny(n);
        for (size_t i = 0; i < n; ++i) { px[i] = p[i].first; py[i] = p[i].second; }
        for (size_t i = 0; i < n; ++i) {
            size_t j = (i + 1) % n;
            double ex = px[j] - px[i], ey = py[j] - py[i];
            double len = std::hypot(ex, ey);
            pnx[i] = -ey / len; pny[i] = ex / len;
        }
        double cx = 0.0, cy = 0.0;
        poly_centroid(px, py, cx, cy);
        double max_shift = 0.0, min_edge = 1e300;
        for (size_t i = 0; i < n; ++i) {
            double sx = px[i] - cx, sy = py[i] - cy;
            max_shift = std::max(max_shift, std::hypot(sx, sy));
            min_edge = std::min(min_edge, -(sx * pnx[i] + sy * pny[i]));
            hs.circumradius = std::max(hs.circumradius, std::hypot(px[i], py[i]));
        }
        double sc = std::max(1.0, max_shift);
        double guard = 128.0 * eps * sc;
        hs.pcx.push_back(cx); hs.pcy.push_back(cy);
        hs.prout.push_back(max_shift + guard);
        hs.prin.push_back(std::max(0.0, min_edge - guard));
        for (size_t i = 0; i < n; ++i) {
            double smin = 1e300, smax = -1e300;
            for (size_t j = 0; j < n; ++j) {
                double proj = px[j] * pnx[i] + py[j] * pny[i];
                smin = std::min(smin, proj); smax = std::max(smax, proj);
            }
            hs.vx.push_back(px[i]); hs.vy.push_back(py[i]);
            hs.nx.push_back(pnx[i]); hs.ny.push_back(pny[i]);
            hs.smin.push_back(smin); hs.smax.push_back(smax);
        }
        hs.total_verts += static_cast<int32_t>(n);
        hs.poff.push_back(hs.total_verts);
    }

    if (hs.piece_count == 1) {
        double safe_r = hs.prin[0];
        double sc = std::max(1.0, hs.circumradius);
        double guard = 128.0 * eps * sc;
        double ovl_d = std::max(0.0, 2.0 * safe_r - tol - guard);
        double ratio = (hs.circumradius > 0.0) ? (ovl_d / (2.0 * hs.circumradius)) : 0.0;
        if (ratio >= 0.4) {
            hs.inner_cutoff_sq = ovl_d * ovl_d;
            hs.use_inner_disk = 1;
        }
    }
    return hs;
}

static HostShape make_regular_polygon(int sides) {
    // Regular polygon orientation (vertex 0 at angle 0, CCW).
    std::vector<std::pair<double, double>> pts;
    for (int i = 0; i < sides; ++i) {
        double a = TWO_PI * static_cast<double>(i) / static_cast<double>(sides);
        pts.emplace_back(std::cos(a), std::sin(a));
    }
    return build_host_shape("regular_" + std::to_string(sides), {pts}, 1.0, 1e-12);
}

static HostShape make_rectangle(double aspect) {
    const double hx = 0.5 * std::sqrt(aspect);
    const double hy = 0.5 / std::sqrt(aspect);
    std::vector<std::pair<double, double>> pts = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
    return build_host_shape("rect_" + std::to_string(aspect), {pts}, 1.0, 1e-12);
}

static HostShape make_ellipse_polygon(double aspect, int sides) {
    const double rx = std::sqrt(aspect);
    const double ry = 1.0 / std::sqrt(aspect);
    std::vector<std::pair<double, double>> pts;
    pts.reserve(static_cast<size_t>(sides));
    for (int i = 0; i < sides; ++i) {
        double a = TWO_PI * static_cast<double>(i) / static_cast<double>(sides);
        pts.emplace_back(rx * std::cos(a), ry * std::sin(a));
    }
    return build_host_shape("ellipse_" + std::to_string(aspect) + "_n" + std::to_string(sides), {pts}, 1.0, 1e-12);
}

static HostShape make_asymmetric_quad() {
    std::vector<std::pair<double, double>> pts = {{-0.8, -0.4}, {0.9, -0.5}, {0.5, 0.7}, {-0.4, 0.5}};
    return build_host_shape("asymmetric_quad", {pts}, 1.0, 1e-12);
}

static HostShape make_concave_star(int points, double inner_ratio) {
    std::vector<std::pair<double, double>> outer(points), inner(points);
    for (int i = 0; i < points; ++i) {
        double ao = TWO_PI * static_cast<double>(i) / static_cast<double>(points);
        double ai = ao + 0.5 * TWO_PI / static_cast<double>(points);
        outer[i] = {std::cos(ao), std::sin(ao)};
        inner[i] = {inner_ratio * std::cos(ai), inner_ratio * std::sin(ai)};
    }
    std::vector<std::vector<std::pair<double, double>>> pieces;
    pieces.push_back(inner);
    for (int i = 0; i < points; ++i) {
        pieces.push_back({inner[(i + points - 1) % points], outer[i], inner[i]});
    }
    return build_host_shape("concave_star_" + std::to_string(points), pieces, 1.0, 1e-12);
}

static HostShape make_hollow_square_ring(double inner_ratio) {
    const double h = 0.5, a = 0.5 * inner_ratio;
    std::vector<std::vector<std::pair<double, double>>> pieces = {
        {{-h, -h}, {h, -h}, {h, -a}, {-h, -a}},
        {{-h, a}, {h, a}, {h, h}, {-h, h}},
        {{-h, -a}, {-a, -a}, {-a, a}, {-h, a}},
        {{a, -a}, {h, -a}, {h, a}, {a, a}},
    };
    return build_host_shape("hollow_square_ring", pieces, 1.0, 1e-12);
}

static HostShape parse_shape_spec(const std::string& spec) {
    auto split_colon = [](const std::string& s) {
        std::vector<std::string> parts;
        size_t start = 0;
        while (start <= s.size()) {
            size_t pos = s.find(':', start);
            if (pos == std::string::npos) { parts.push_back(s.substr(start)); break; }
            parts.push_back(s.substr(start, pos - start));
            start = pos + 1;
        }
        return parts;
    };
    auto p = split_colon(spec);
    if (p.size() == 2 && p[0] == "regular") return make_regular_polygon(std::stoi(p[1]));
    if (p.size() == 2 && p[0] == "rect") return make_rectangle(std::stod(p[1]));
    if ((p.size() == 2 || p.size() == 3) && p[0] == "ellipse") {
        return make_ellipse_polygon(std::stod(p[1]), p.size() == 3 ? std::stoi(p[2]) : 16);
    }
    if (p.size() == 3 && p[0] == "star") return make_concave_star(std::stoi(p[1]), std::stod(p[2]));
    if (p.size() == 2 && p[0] == "ring") return make_hollow_square_ring(std::stod(p[1]));
    if (spec == "asymmetric_quad") return make_asymmetric_quad();
    std::fprintf(stderr, "Unsupported --shape spec '%s' (expected regular:N | rect:aspect | ellipse:aspect[:sides] | star:pts:ratio | ring:ratio)\n", spec.c_str());
    std::exit(2);
}

static uint64_t fnv1a_records_hash(
    int64_t T, const int32_t* acc, const int64_t* prop, const int64_t* rej,
    const int64_t* streak, const int32_t* reason
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    for (int64_t i = 0; i < T; ++i) {
        mix(static_cast<uint64_t>(acc[i]));
        mix(static_cast<uint64_t>(prop[i]));
        mix(static_cast<uint64_t>(rej[i]));
        mix(static_cast<uint64_t>(streak[i]));
        mix(static_cast<uint64_t>(reason[i]));
    }
    return h;
}

struct RunOutcome {
    int rc = 0;
    double kernel_seconds = 0.0;
    double wall_seconds = 0.0;
    int64_t total_proposals = 0;
    int64_t total_accepted = 0;
    double theta_mean = 0.0;
    double theta_std = 0.0;
    double theta_sem = 0.0;
    int64_t reason_stall = 0;
    int64_t reason_cap = 0;
    int64_t reason_capacity = 0;
    int64_t verified_trajectories = 0;
    int64_t verified_overlaps = 0;
    int32_t symmetry_flags = 0;
    size_t allocated_bytes = 0;
    size_t peak_driver_bytes = 0;
    uint64_t records_fnv64 = 0;
};

static RunOutcome run_one(
    const HostShape& hs, double box_length, uint64_t master_seed,
    int64_t replicas, int64_t stall_attempts, int64_t max_proposals,
    int layout, int center_first, int tpb, int force_multi_piece, bool reuse_ws,
    int override_sym_flags = -1, int64_t verify_overlaps_n = 0,
    const std::string& poses_csv_out = ""
) {
    const double cutoff = 2.0 * hs.circumradius;
    if (!(cutoff < 0.5 * box_length)) {
        std::fprintf(stderr, "Minimum-image safety guard failed: 2*R=%.6f >= 0.5*L=%.6f\n", cutoff, 0.5 * box_length);
        RunOutcome bad; bad.rc = -1; return bad;
    }
    const int32_t ncell = std::max(1, static_cast<int32_t>(std::floor(box_length / cutoff)));
    const int32_t capacity = static_cast<int32_t>(std::floor((box_length * box_length) / hs.area)) + 1;
    ShapeParams sp{};
    sp.box_length = box_length;
    sp.cutoff_sq = cutoff * cutoff;
    sp.inner_overlap_cutoff_sq = hs.inner_cutoff_sq;
    sp.tolerance = 1e-12;
    sp.cell_width = box_length / static_cast<double>(ncell);
    sp.stall_attempts = stall_attempts;
    sp.max_proposals = max_proposals;
    sp.piece_start = 0;
    sp.piece_count = hs.piece_count;
    sp.n_vertices = hs.total_verts;
    sp.ncell = ncell;
    sp.capacity = capacity;
    sp.use_inner_disk = hs.use_inner_disk;
    sp.symmetry_flags = (override_sym_flags >= 0)
        ? override_sym_flags
        : ((hs.piece_count == 1)
            ? detect_convex_symmetry_flags(hs.vx.data(), hs.vy.data(), hs.nx.data(), hs.ny.data(), hs.total_verts)
            : 0);

    std::vector<int32_t> tidx(static_cast<size_t>(replicas), 0);
    std::vector<uint64_t> seeds(static_cast<size_t>(replicas));
    for (int64_t i = 0; i < replicas; ++i) seeds[static_cast<size_t>(i)] = master_seed + static_cast<uint64_t>(i);

    std::vector<int32_t> acc(static_cast<size_t>(replicas)), reason(static_cast<size_t>(replicas));
    std::vector<int64_t> prop(static_cast<size_t>(replicas)), rej(static_cast<size_t>(replicas)), streak(static_cast<size_t>(replicas));
    const bool need_poses = (verify_overlaps_n > 0) || !poses_csv_out.empty();
    std::vector<double> poses_xya;
    if (need_poses) {
        poses_xya.resize(static_cast<size_t>(replicas) * static_cast<size_t>(capacity) * 3, 0.0);
    }

    RunOutcome out;
    out.symmetry_flags = sp.symmetry_flags;
    const auto t0 = std::chrono::steady_clock::now();
#ifndef RSA2D_CPU_EMULATION
    out.rc = rsa2d_native_run_batch(
        0, layout, center_first, force_multi_piece, tpb, reuse_ws ? 1 : 0,
        1, hs.piece_count, hs.total_verts,
        replicas, capacity, static_cast<int64_t>(ncell) * ncell,
        hs.total_verts, hs.piece_count, (hs.piece_count == 1 ? hs.total_verts : 0),
        hs.vx.data(), hs.vy.data(), hs.nx.data(), hs.ny.data(), hs.smin.data(), hs.smax.data(),
        hs.poff.data(), hs.pcx.data(), hs.pcy.data(), hs.prout.data(), hs.prin.data(),
        &sp, tidx.data(), seeds.data(), need_poses ? 1 : 0,
        acc.data(), prop.data(), rej.data(), streak.data(), reason.data(),
        need_poses ? poses_xya.data() : nullptr,
        &out.kernel_seconds, &out.allocated_bytes, &out.peak_driver_bytes
    );
#else
    (void)tpb; (void)reuse_ws;
    out.rc = rsa2d_cpu_emu_run_batch(
        layout, center_first, force_multi_piece,
        1, hs.piece_count, hs.total_verts,
        replicas, capacity, static_cast<int64_t>(ncell) * ncell,
        hs.piece_count, (hs.piece_count == 1 ? hs.total_verts : 0),
        hs.vx.data(), hs.vy.data(), hs.nx.data(), hs.ny.data(), hs.smin.data(), hs.smax.data(),
        hs.poff.data(), hs.pcx.data(), hs.pcy.data(), hs.prout.data(), hs.prin.data(),
        &sp, tidx.data(), seeds.data(), need_poses ? 1 : 0,
        acc.data(), prop.data(), rej.data(), streak.data(), reason.data(),
        need_poses ? poses_xya.data() : nullptr
    );
#endif
    const auto t1 = std::chrono::steady_clock::now();
    out.wall_seconds = std::chrono::duration<double>(t1 - t0).count();
#ifdef RSA2D_CPU_EMULATION
    out.kernel_seconds = out.wall_seconds;
#endif
    if (out.rc == 0) {
        const double inv_area_box = hs.area / (box_length * box_length);
        double sum_th = 0.0;
        for (int64_t i = 0; i < replicas; ++i) {
            const size_t idx = static_cast<size_t>(i);
            out.total_proposals += prop[idx];
            out.total_accepted += acc[idx];
            sum_th += static_cast<double>(acc[idx]) * inv_area_box;
            if (reason[idx] == 0) out.reason_stall += 1;
            else if (reason[idx] == 1) out.reason_cap += 1;
            else if (reason[idx] == 2) out.reason_capacity += 1;
        }
        out.theta_mean = sum_th / static_cast<double>(replicas);
        if (replicas > 1) {
            double var = 0.0;
            for (int64_t i = 0; i < replicas; ++i) {
                const double d = static_cast<double>(acc[static_cast<size_t>(i)]) * inv_area_box - out.theta_mean;
                var += d * d;
            }
            out.theta_std = std::sqrt(var / static_cast<double>(replicas - 1));
            out.theta_sem = out.theta_std / std::sqrt(static_cast<double>(replicas));
        }
        out.records_fnv64 = fnv1a_records_hash(replicas, acc.data(), prop.data(), rej.data(), streak.data(), reason.data());

        if (verify_overlaps_n > 0) {
            const int64_t check_n = std::min(replicas, verify_overlaps_n);
            out.verified_trajectories = check_n;
            for (int64_t i = 0; i < check_n; ++i) {
                const double* base = poses_xya.data() + static_cast<size_t>(i) * static_cast<size_t>(capacity) * 3;
                out.verified_overlaps += host_count_overlaps(
                    hs.piece_count, hs.vx.data(), hs.vy.data(), hs.nx.data(), hs.ny.data(),
                    hs.smin.data(), hs.smax.data(), hs.poff.data(),
                    hs.pcx.data(), hs.pcy.data(), hs.prout.data(), hs.prin.data(),
                    hs.circumradius, box_length, 1e-12, acc[static_cast<size_t>(i)], base
                );
            }
        }
        if (!poses_csv_out.empty()) {
            std::ofstream pfs(poses_csv_out);
            pfs << "replica,particle,x,y,theta\n";
            char buf[160];
            for (int64_t i = 0; i < replicas; ++i) {
                const int32_t cnt = acc[static_cast<size_t>(i)];
                const double* base = poses_xya.data() + static_cast<size_t>(i) * static_cast<size_t>(capacity) * 3;
                for (int32_t j = 0; j < cnt; ++j) {
                    std::snprintf(buf, sizeof(buf), "%lld,%d,%.17g,%.17g,%.17g\n",
                                  static_cast<long long>(i), j, base[j * 3 + 0], base[j * 3 + 1], base[j * 3 + 2]);
                    pfs << buf;
                }
            }
        }
    }
    return out;
}

static RunOutcome run_one(
    const HostShape& hs, double box_length, uint64_t master_seed,
    int64_t replicas, int64_t cap, int layout, int center_first,
    int tpb, int force_multi_piece, bool reuse_ws
) {
    return run_one(hs, box_length, master_seed, replicas, cap, cap, layout, center_first, tpb, force_multi_piece, reuse_ws);
}

static bool verify_shuffled_heterogeneous_blocks() {
    const HostShape s0 = make_regular_polygon(4);
    const HostShape s1 = make_regular_polygon(10);
    const double L = 10.0;
    const int64_t cap = 1500;
    const int64_t reps_each = 4;
    const int64_t T = 2 * reps_each;
    const uint64_t seed0 = 420001ULL, seed1 = 420101ULL;

    auto mk_sp = [&](const HostShape& hs, int32_t p_start) {
        const double cutoff = 2.0 * hs.circumradius;
        const int32_t ncell = std::max(1, static_cast<int32_t>(std::floor(L / cutoff)));
        const int32_t capacity = static_cast<int32_t>(std::floor((L * L) / hs.area)) + 1;
        ShapeParams sp{};
        sp.box_length = L;
        sp.cutoff_sq = cutoff * cutoff;
        sp.inner_overlap_cutoff_sq = hs.inner_cutoff_sq;
        sp.tolerance = 1e-12;
        sp.cell_width = L / static_cast<double>(ncell);
        sp.stall_attempts = 80;
        sp.max_proposals = cap;
        sp.piece_start = p_start;
        sp.piece_count = 1;
        sp.n_vertices = hs.total_verts;
        sp.ncell = ncell;
        sp.capacity = capacity;
        sp.use_inner_disk = hs.use_inner_disk;
        sp.symmetry_flags = detect_convex_symmetry_flags(hs.vx.data(), hs.vy.data(), hs.nx.data(), hs.ny.data(), hs.total_verts);
        return sp;
    };

    const ShapeParams sp_arr[2] = {mk_sp(s0, 0), mk_sp(s1, 1)};
    const int64_t max_c = std::max(sp_arr[0].capacity, sp_arr[1].capacity);
    const int64_t max_m = std::max(static_cast<int64_t>(sp_arr[0].ncell) * sp_arr[0].ncell,
                                   static_cast<int64_t>(sp_arr[1].ncell) * sp_arr[1].ncell);
    std::vector<double> vx = s0.vx, vy = s0.vy, nx = s0.nx, ny = s0.ny, smin = s0.smin, smax = s0.smax;
    vx.insert(vx.end(), s1.vx.begin(), s1.vx.end());
    vy.insert(vy.end(), s1.vy.begin(), s1.vy.end());
    nx.insert(nx.end(), s1.nx.begin(), s1.nx.end());
    ny.insert(ny.end(), s1.ny.begin(), s1.ny.end());
    smin.insert(smin.end(), s1.smin.begin(), s1.smin.end());
    smax.insert(smax.end(), s1.smax.begin(), s1.smax.end());
    const std::vector<int32_t> poff = {0, s0.total_verts, s0.total_verts + s1.total_verts};
    const std::vector<double> pcx = {s0.pcx[0], s1.pcx[0]}, pcy = {s0.pcy[0], s1.pcy[0]};
    const std::vector<double> prout = {s0.prout[0], s1.prout[0]}, prin = {s0.prin[0], s1.prin[0]};

    // Deliberately make first and last element BOTH shape 0 while interleaving shape 1 in the middle!
    const std::vector<int32_t> tidx = {0, 1, 0, 1, 1, 0, 1, 0};
    std::vector<uint64_t> seeds(static_cast<size_t>(T));
    int64_t c0 = 0, c1 = 0;
    for (int64_t i = 0; i < T; ++i) {
        seeds[static_cast<size_t>(i)] = (tidx[static_cast<size_t>(i)] == 0) ? (seed0 + static_cast<uint64_t>(c0++)) : (seed1 + static_cast<uint64_t>(c1++));
    }

    std::vector<int32_t> acc(static_cast<size_t>(T)), reason(static_cast<size_t>(T));
    std::vector<int64_t> prop(static_cast<size_t>(T)), rej(static_cast<size_t>(T)), streak(static_cast<size_t>(T));
    int rc = 0;
#ifndef RSA2D_CPU_EMULATION
    double ks = 0.0; size_t ab = 0, pb = 0;
    rc = rsa2d_native_run_batch(
        0, 0, 1, 0, 32, 1,
        2, 2, static_cast<int32_t>(vx.size()), T, max_c, max_m,
        std::max(s0.total_verts, s1.total_verts), 1, 0,
        vx.data(), vy.data(), nx.data(), ny.data(), smin.data(), smax.data(),
        poff.data(), pcx.data(), pcy.data(), prout.data(), prin.data(),
        sp_arr, tidx.data(), seeds.data(), 0,
        acc.data(), prop.data(), rej.data(), streak.data(), reason.data(), nullptr,
        &ks, &ab, &pb
    );
#else
    rc = rsa2d_cpu_emu_run_batch(
        0, 1, 0, 2, 2, static_cast<int32_t>(vx.size()), T, max_c, max_m, 1, 0,
        vx.data(), vy.data(), nx.data(), ny.data(), smin.data(), smax.data(),
        poff.data(), pcx.data(), pcy.data(), prout.data(), prin.data(),
        sp_arr, tidx.data(), seeds.data(), 0,
        acc.data(), prop.data(), rej.data(), streak.data(), reason.data(), nullptr
    );
#endif
    if (rc != 0) return false;
    std::vector<int32_t> a0, r0, a1, r1;
    std::vector<int64_t> p0, j0, st0, p1, j1, st1;
    for (int64_t i = 0; i < T; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (tidx[k] == 0) { a0.push_back(acc[k]); p0.push_back(prop[k]); j0.push_back(rej[k]); st0.push_back(streak[k]); r0.push_back(reason[k]); }
        else { a1.push_back(acc[k]); p1.push_back(prop[k]); j1.push_back(rej[k]); st1.push_back(streak[k]); r1.push_back(reason[k]); }
    }
    const RunOutcome ref0 = run_one(s0, L, seed0, reps_each, 80, cap, 0, 1, 32, 0, true);
    const RunOutcome ref1 = run_one(s1, L, seed1, reps_each, 80, cap, 0, 1, 32, 0, true);
    const uint64_t h0 = fnv1a_records_hash(reps_each, a0.data(), p0.data(), j0.data(), st0.data(), r0.data());
    const uint64_t h1 = fnv1a_records_hash(reps_each, a1.data(), p1.data(), j1.data(), st1.data(), r1.data());
    return ref0.rc == 0 && ref1.rc == 0 && h0 == ref0.records_fnv64 && h1 == ref1.records_fnv64;
}

static const char* layout_name(int l) {
    static const char* kNames[4] = {"split_tc", "aos4_tc", "soa_ct", "compact32_tc"};
    return (l >= 0 && l < 4) ? kNames[l] : "unknown";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "smoke";
    int64_t matrix_reps = 16384;
    int64_t matrix_cap = 50000;
    int64_t ladder_cap = 200000;
    int best_tpb = 64, best_layout = 0, best_cf = 1;
    std::string out_json;
    // Generic pure-C++/CUDA runner options (--mode run)
    std::string shape_spec = "regular:4";
    double run_L = 40.0;
    int64_t run_reps = 1024;
    int64_t run_stall = 50000;
    int64_t run_max_props = -1;
    uint64_t run_seed = 20261129ULL;
    int64_t verify_overlaps_n = 0;
    int force_mp = 0;
    std::string poses_csv_out;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--matrix-reps" && i + 1 < argc) matrix_reps = std::stoll(argv[++i]);
        else if (a == "--matrix-cap" && i + 1 < argc) matrix_cap = std::stoll(argv[++i]);
        else if (a == "--ladder-cap" && i + 1 < argc) ladder_cap = std::stoll(argv[++i]);
        else if (a == "--tpb" && i + 1 < argc) best_tpb = std::stoi(argv[++i]);
        else if (a == "--layout" && i + 1 < argc) best_layout = std::stoi(argv[++i]);
        else if (a == "--cf" && i + 1 < argc) best_cf = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--shape" && i + 1 < argc) shape_spec = argv[++i];
        else if ((a == "--L" || a == "--box-length") && i + 1 < argc) run_L = std::stod(argv[++i]);
        else if (a == "--replicas" && i + 1 < argc) run_reps = std::stoll(argv[++i]);
        else if (a == "--stall" && i + 1 < argc) run_stall = std::stoll(argv[++i]);
        else if (a == "--max-proposals" && i + 1 < argc) run_max_props = std::stoll(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) run_seed = std::stoull(argv[++i]);
        else if (a == "--verify-overlaps" && i + 1 < argc) verify_overlaps_n = std::stoll(argv[++i]);
        else if (a == "--force-multi-piece") force_mp = 1;
        else if (a == "--poses-out" && i + 1 < argc) poses_csv_out = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: rsa2d_cuda_bench --mode <smoke|verify|run|matrix|ladder> [options]\n"
                "  --mode verify : pure C++/CUDA self-check (symmetry, 4 layouts, cf 0/1, 0-overlap, shuffled blocks)\n"
                "  --mode run    : --shape <regular:N|rect:A|ellipse:A[:N]|star:P:R|ring:R>\n"
                "                  --L <box> --replicas <T> --stall <S> [--max-proposals <P>]\n"
                "                  [--seed <u64>] [--tpb 64] [--layout 0..3] [--cf 0|1]\n"
                "                  [--verify-overlaps <K>] [--poses-out <file.csv>] [--out <file.json>]\n"
            );
            return 0;
        }
    }
    if (run_max_props < 0) run_max_props = run_stall;

    struct Cell { const char* name; int sides; double L; uint64_t seed; };
    const Cell cells[3] = {
        {"square_N3000", 4, 74.44604214105269, 2026152600ULL},
        {"hexagon_N3000", 6, 74.596821394715, 2026162600ULL},
        {"decagon_N3000", 10, 74.25396825666228, 2026172600ULL},
    };

    int cc_maj = 0, cc_min = 0, sms = 0;
    size_t tot_mem = 0, free_mem = 0;
#ifndef RSA2D_CPU_EMULATION
    rsa2d_native_device_info(0, &cc_maj, &cc_min, &sms, &tot_mem, &free_mem);
#else
    (void)free_mem;
#endif

    std::string js = "{\n";
    js += "  \"mode\": \"" + mode + "\",\n";
    js += "  \"device\": {\"cc\": [" + std::to_string(cc_maj) + "," + std::to_string(cc_min) +
          "], \"sm_count\": " + std::to_string(sms) +
          ", \"total_memory_bytes\": " + std::to_string(tot_mem) + "},\n";

    if (mode == "verify") {
        struct VerifyCase { std::string spec; double L; int expected_sym; int force_mp; };
        const std::vector<VerifyCase> cases = {
            {"regular:3", 4.5, 0, 0},
            {"regular:4", 10.0, 3, 0},
            {"regular:5", 10.0, 0, 0},
            {"regular:6", 10.0, 3, 0},
            {"regular:10", 10.0, 3, 0},
            {"rect:6.0", 12.0, 3, 0},
            {"ellipse:4.0:16", 12.0, 3, 0},
            {"asymmetric_quad", 10.0, 0, 0},
            {"star:5:0.45", 9.0, 0, 1},
            {"ring:0.5", 9.0, 0, 1},
        };
        js += "  \"verify\": [\n";
        bool all_ok = true;
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& vc = cases[ci];
            const HostShape hs = parse_shape_spec(vc.spec);
            const uint64_t seed = 910000ULL + static_cast<uint64_t>(ci) * 101ULL;
            // Anchor with symmetry_flags=0 (full SAT), layout=0, cf=0, verify all 4 poses for 0 overlaps.
            const RunOutcome base = run_one(hs, vc.L, seed, 4, 80, 1500, 0, 0, 64, vc.force_mp, true, 0, 4);
            const RunOutcome opt  = run_one(hs, vc.L, seed, 4, 80, 1500, 0, 1, 64, vc.force_mp, true, -1, 4);
            bool ok = (base.rc == 0 && opt.rc == 0 &&
                       opt.symmetry_flags == vc.expected_sym &&
                       base.records_fnv64 == opt.records_fnv64 &&
                       base.verified_overlaps == 0 && opt.verified_overlaps == 0);
            for (int l = 0; l < 4 && ok; ++l) {
                for (int cf = 0; cf <= (vc.force_mp ? 0 : 1) && ok; ++cf) {
                    const RunOutcome r = run_one(hs, vc.L, seed, 4, 80, 1500, l, cf, 64, vc.force_mp, true, -1, 0);
                    if (r.rc != 0 || r.records_fnv64 != base.records_fnv64) ok = false;
                }
            }
            all_ok = all_ok && ok;
            std::printf("[cpp-verify] %-16s sym=%d/%d acc=%4lld ovl=%lld layouts_exact=%d\n",
                        vc.spec.c_str(), opt.symmetry_flags, vc.expected_sym,
                        static_cast<long long>(opt.total_accepted), static_cast<long long>(opt.verified_overlaps),
                        ok ? 1 : 0);
            js += "    {\"shape\":\"" + vc.spec + "\",\"symmetry_flags\":" + std::to_string(opt.symmetry_flags) +
                  ",\"expected_symmetry_flags\":" + std::to_string(vc.expected_sym) +
                  ",\"total_accepted\":" + std::to_string(opt.total_accepted) +
                  ",\"verified_overlaps\":" + std::to_string(opt.verified_overlaps) +
                  ",\"ok\":" + (ok ? "true" : "false") + "},\n";
        }
        const bool shuffled_ok = verify_shuffled_heterogeneous_blocks();
        all_ok = all_ok && shuffled_ok;
        std::printf("[cpp-verify] %-16s ok=%d\n", "shuffled_blocks", shuffled_ok ? 1 : 0);
        js += "    {\"shape\":\"shuffled_blocks\",\"ok\":" + std::string(shuffled_ok ? "true" : "false") + "}\n";
        js += "  ],\n  \"all_ok\": " + std::string(all_ok ? "true" : "false") + "\n}\n";
        if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << js; }
        return all_ok ? 0 : 3;
    } else if (mode == "run") {
        const HostShape hs = parse_shape_spec(shape_spec);
        const int use_mp = (force_mp != 0 || hs.piece_count > 1) ? 1 : 0;
        const RunOutcome r = run_one(
            hs, run_L, run_seed, run_reps, run_stall, run_max_props,
            best_layout, best_cf, best_tpb, use_mp, false, -1, verify_overlaps_n, poses_csv_out
        );
        if (r.rc != 0) {
            std::fprintf(stderr, "[cpp-run] FAILED rc=%d\n", r.rc);
            return 4;
        }
        const double pps = static_cast<double>(r.total_proposals) / std::max(1e-12, r.kernel_seconds);
        const double aps = static_cast<double>(r.total_accepted) / std::max(1e-12, r.kernel_seconds);
        std::printf(
            "[cpp-run] shape=%s L=%.6g reps=%lld stall=%lld cap=%lld sym=%d | "
            "theta=%.6f +/- %.6f (std=%.6f) | k=%.4fs wall=%.4fs | "
            "gross=%.2fM prop/s | acc=%.2fM/s | reasons(stall/cap/cap_guard)=%lld/%lld/%lld | ovl=%lld/%lld\n",
            hs.name.c_str(), run_L, static_cast<long long>(run_reps),
            static_cast<long long>(run_stall), static_cast<long long>(run_max_props), r.symmetry_flags,
            r.theta_mean, r.theta_sem, r.theta_std, r.kernel_seconds, r.wall_seconds,
            pps / 1e6, aps / 1e6,
            static_cast<long long>(r.reason_stall), static_cast<long long>(r.reason_cap),
            static_cast<long long>(r.reason_capacity),
            static_cast<long long>(r.verified_overlaps), static_cast<long long>(r.verified_trajectories)
        );
        js += "  \"run\": {\n";
        js += "    \"shape\": \"" + hs.name + "\",\n";
        js += "    \"pieces\": " + std::to_string(hs.piece_count) + ",\n";
        js += "    \"verts\": " + std::to_string(hs.total_verts) + ",\n";
        js += "    \"symmetry_flags\": " + std::to_string(r.symmetry_flags) + ",\n";
        js += "    \"box_length\": " + std::to_string(run_L) + ",\n";
        js += "    \"replicas\": " + std::to_string(run_reps) + ",\n";
        js += "    \"stall_attempts\": " + std::to_string(run_stall) + ",\n";
        js += "    \"max_proposals\": " + std::to_string(run_max_props) + ",\n";
        js += "    \"master_seed\": " + std::to_string(run_seed) + ",\n";
        js += "    \"tpb\": " + std::to_string(best_tpb) + ",\n";
        js += "    \"layout\": \"" + std::string(layout_name(best_layout)) + "\",\n";
        js += "    \"center_first\": " + std::string(best_cf ? "true" : "false") + ",\n";
        js += "    \"kernel_seconds\": " + std::to_string(r.kernel_seconds) + ",\n";
        js += "    \"wall_seconds\": " + std::to_string(r.wall_seconds) + ",\n";
        js += "    \"total_proposals\": " + std::to_string(r.total_proposals) + ",\n";
        js += "    \"total_accepted\": " + std::to_string(r.total_accepted) + ",\n";
        js += "    \"gross_proposals_per_second\": " + std::to_string(pps) + ",\n";
        js += "    \"accepted_moves_per_second\": " + std::to_string(aps) + ",\n";
        js += "    \"theta_mean\": " + std::to_string(r.theta_mean) + ",\n";
        js += "    \"theta_std\": " + std::to_string(r.theta_std) + ",\n";
        js += "    \"theta_sem\": " + std::to_string(r.theta_sem) + ",\n";
        js += "    \"reason_counts\": {\"rejection_stall\": " + std::to_string(r.reason_stall) +
              ", \"proposal_cap\": " + std::to_string(r.reason_cap) +
              ", \"capacity_guard\": " + std::to_string(r.reason_capacity) + "},\n";
        js += "    \"verified_trajectories\": " + std::to_string(r.verified_trajectories) + ",\n";
        js += "    \"verified_overlaps\": " + std::to_string(r.verified_overlaps) + ",\n";
        js += "    \"allocated_bytes\": " + std::to_string(r.allocated_bytes) + ",\n";
        js += "    \"peak_driver_bytes\": " + std::to_string(r.peak_driver_bytes) + ",\n";
        js += "    \"records_fnv64\": \"" + std::to_string(r.records_fnv64) + "\"\n";
        js += "  }\n}\n";
    } else if (mode == "smoke") {
        js += "  \"smoke\": [\n";
        for (int ci = 0; ci < 3; ++ci) {
            HostShape hs = make_regular_polygon(cells[ci].sides);
            RunOutcome r0 = run_one(hs, cells[ci].L, cells[ci].seed, 4, 10000, 0, 1, 64, 0, true);
            RunOutcome r3 = run_one(hs, cells[ci].L, cells[ci].seed, 4, 10000, 3, 1, 64, 0, true);
            const bool exact = (r0.rc == 0 && r3.rc == 0 && r0.records_fnv64 == r3.records_fnv64);
            std::printf("[cpp-smoke] %-13s props=%lld acc=%lld k=%.4fs split_vs_c32_exact=%d\n",
                        cells[ci].name, static_cast<long long>(r0.total_proposals),
                        static_cast<long long>(r0.total_accepted), r0.kernel_seconds, exact ? 1 : 0);
            js += "    {\"cell\":\"" + std::string(cells[ci].name) + "\",\"kernel_seconds\":" +
                  std::to_string(r0.kernel_seconds) + ",\"total_proposals\":" + std::to_string(r0.total_proposals) +
                  ",\"total_accepted\":" + std::to_string(r0.total_accepted) +
                  ",\"split_vs_c32_exact\":" + (exact ? "true" : "false") + "}" + (ci < 2 ? ",\n" : "\n");
            if (!exact) return 2;
        }
        js += "  ]\n}\n";
    } else if (mode == "matrix") {
        // Matrix sweep across tpb (32/64/128), layouts (0..3), center_first (0/1) on square & decagon.
        struct Cfg { int tpb; int layout; int cf; };
        const std::vector<Cfg> cfgs = {
            {32, 0, 1}, {64, 0, 1}, {128, 0, 1},
            {64, 1, 1}, {64, 2, 1}, {64, 3, 1}, {128, 3, 1},
            {64, 0, 0}, {128, 0, 0}, {64, 1, 0}, {64, 3, 0},
        };
        js += "  \"matrix\": [\n";
        bool first_row = true;
        for (int ci : {0, 2}) {
            HostShape hs = make_regular_polygon(cells[ci].sides);
            // Warmup & anchor hash
            RunOutcome anc = run_one(hs, cells[ci].L, cells[ci].seed, matrix_reps, matrix_cap, 0, 1, 64, 0, true);
            for (const auto& c : cfgs) {
                RunOutcome r1 = run_one(hs, cells[ci].L, cells[ci].seed, matrix_reps, matrix_cap, c.layout, c.cf, c.tpb, 0, true);
                RunOutcome r2 = run_one(hs, cells[ci].L, cells[ci].seed, matrix_reps, matrix_cap, c.layout, c.cf, c.tpb, 0, true);
                const double med = 0.5 * (r1.kernel_seconds + r2.kernel_seconds);
                const double drift = std::max(r1.kernel_seconds, r2.kernel_seconds) / std::max(1e-9, std::min(r1.kernel_seconds, r2.kernel_seconds));
                const bool dig_ok = (r1.records_fnv64 == anc.records_fnv64 && r2.records_fnv64 == anc.records_fnv64);
                const double pps = static_cast<double>(r2.total_proposals) / med;
                const double aps = static_cast<double>(r2.total_accepted) / med;
                std::printf("[cpp-matrix] %-13s tpb=%3d %-12s cf=%d med=%.3fs prop/s=%.2fM/s acc/s=%.2fM/s drift=%.4f dig=%d\n",
                            cells[ci].name, c.tpb, layout_name(c.layout), c.cf, med, pps / 1e6, aps / 1e6, drift, dig_ok ? 1 : 0);
                if (!first_row) js += ",\n";
                first_row = false;
                js += "    {\"cell\":\"" + std::string(cells[ci].name) + "\",\"tpb\":" + std::to_string(c.tpb) +
                      ",\"layout\":\"" + layout_name(c.layout) + "\",\"center_first\":" + (c.cf ? "true" : "false") +
                      ",\"kernel_seconds_mean\":" + std::to_string(med) +
                      ",\"proposals_per_second\":" + std::to_string(pps) +
                      ",\"accepted_moves_per_second\":" + std::to_string(aps) +
                      ",\"drift_ratio\":" + std::to_string(drift) +
                      ",\"digest_ok\":" + (dig_ok ? "true" : "false") +
                      ",\"allocated_bytes\":" + std::to_string(r2.allocated_bytes) + "}";
            }
        }
        js += "\n  ]\n}\n";
    } else if (mode == "ladder") {
        // Large-batch ladder breaking 4096-block (131,072) ceiling subject to available memory + concave/holey sweep.
        const std::vector<int64_t> rungs_sq = {4096, 16384, 32768, 65536, 131072, 163840, 196608, 262144, 327680};
        const std::vector<int64_t> rungs_hd = {32768, 131072, 163840, 262144, 327680};
        js += "  \"batch_ladder\": [\n";
        bool first_row = true;
        for (int ci = 0; ci < 3; ++ci) {
            HostShape hs = make_regular_polygon(cells[ci].sides);
            const auto& rungs = (ci == 0) ? rungs_sq : rungs_hd;
            for (int64_t reps : rungs) {
                const double est_b = static_cast<double>(reps) * (best_layout == 3 ? 196000.0 : 212000.0);
                if (tot_mem > 0 && est_b > 0.90 * static_cast<double>(tot_mem)) continue;
                RunOutcome r = run_one(hs, cells[ci].L, cells[ci].seed, reps, ladder_cap, best_layout, best_cf, best_tpb, 0, false);
                if (r.rc != 0) {
                    std::printf("[cpp-ladder] %-13s reps=%6lld FAILED rc=%d\n", cells[ci].name, static_cast<long long>(reps), r.rc);
                    break;
                }
                const double pps = static_cast<double>(r.total_proposals) / r.kernel_seconds;
                const double aps = static_cast<double>(r.total_accepted) / r.kernel_seconds;
                std::printf("[cpp-ladder] %-13s reps=%6lld k=%6.2fs prop/s=%7.2fM/s acc/s=%5.2fM/s vram=%.2fGB drv=%.2fGB\n",
                            cells[ci].name, static_cast<long long>(reps), r.kernel_seconds, pps / 1e6, aps / 1e6,
                            static_cast<double>(r.allocated_bytes) / 1e9, static_cast<double>(r.peak_driver_bytes) / 1e9);
                if (!first_row) js += ",\n";
                first_row = false;
                js += "    {\"cell\":\"" + std::string(cells[ci].name) + "\",\"replicas\":" + std::to_string(reps) +
                      ",\"tpb\":" + std::to_string(best_tpb) + ",\"layout\":\"" + layout_name(best_layout) +
                      "\",\"kernel_seconds\":" + std::to_string(r.kernel_seconds) +
                      ",\"proposals_per_second\":" + std::to_string(pps) +
                      ",\"accepted_moves_per_second\":" + std::to_string(aps) +
                      ",\"allocated_bytes\":" + std::to_string(r.allocated_bytes) +
                      ",\"peak_driver_bytes\":" + std::to_string(r.peak_driver_bytes) + "}";
            }
        }
        js += "\n  ],\n  \"composite_benchmarks\": [\n";
        const std::vector<HostShape> comps = {make_concave_star(5, 0.45), make_hollow_square_ring(0.50)};
        for (size_t i = 0; i < comps.size(); ++i) {
            const double L = 40.0;
            const int64_t reps = 16384;
            RunOutcome r = run_one(comps[i], L, 20261128ULL, reps, ladder_cap, best_layout, 0, best_tpb, 1, false);
            const double pps = static_cast<double>(r.total_proposals) / r.kernel_seconds;
            const double aps = static_cast<double>(r.total_accepted) / r.kernel_seconds;
            const double theta = (static_cast<double>(r.total_accepted) / static_cast<double>(reps)) / (L * L);
            std::printf("[cpp-composite] %-22s K=%d reps=%lld k=%6.2fs prop/s=%7.2fM/s acc/s=%5.2fM/s theta=%.5f\n",
                        comps[i].name.c_str(), comps[i].piece_count, static_cast<long long>(reps),
                        r.kernel_seconds, pps / 1e6, aps / 1e6, theta);
            js += "    {\"shape\":\"" + comps[i].name + "\",\"pieces\":" + std::to_string(comps[i].piece_count) +
                  ",\"verts\":" + std::to_string(comps[i].total_verts) + ",\"replicas\":" + std::to_string(reps) +
                  ",\"box_length\":40.0,\"kernel_seconds\":" + std::to_string(r.kernel_seconds) +
                  ",\"proposals_per_second\":" + std::to_string(pps) +
                  ",\"accepted_moves_per_second\":" + std::to_string(aps) +
                  ",\"theta_stall_mean\":" + std::to_string(theta) + "}" + (i + 1 < comps.size() ? ",\n" : "\n");
        }
        js += "  ]\n}\n";
    }

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << js;
    }
    return 0;
}
