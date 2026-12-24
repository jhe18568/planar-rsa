// Fast zero-allocation-inner-loop C++20 RSA prefiller with rejection-stall ladder snapshots
// and exact rational zero-overlap handoff to strict_polygon_barrier.
// Supports candidate_polygon, parts, and rings (including concave & holed polygons).

#include "strict_barrier/exact_geom.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strict_barrier;

namespace {

struct DPoint {
    double x, y;
};

struct DPart {
    std::vector<DPoint> pts;
    double cx = 0.0, cy = 0.0, r = 0.0;
    double minx = 0.0, maxx = 0.0, miny = 0.0, maxy = 0.0;
};

inline void compute_part_bounds(DPart& dp) {
    dp.minx = dp.maxx = dp.pts[0].x;
    dp.miny = dp.maxy = dp.pts[0].y;
    for (size_t i = 1; i < dp.pts.size(); ++i) {
        double x = dp.pts[i].x, y = dp.pts[i].y;
        if (x < dp.minx) dp.minx = x;
        if (x > dp.maxx) dp.maxx = x;
        if (y < dp.miny) dp.miny = y;
        if (y > dp.maxy) dp.maxy = y;
    }
    dp.cx = 0.5 * (dp.minx + dp.maxx);
    dp.cy = 0.5 * (dp.miny + dp.maxy);
    double r2 = 0.0;
    for (const auto& p : dp.pts) {
        double dx = p.x - dp.cx, dy = p.y - dp.cy;
        double d2 = dx * dx + dy * dy;
        if (d2 > r2) r2 = d2;
    }
    dp.r = std::sqrt(r2);
}

inline bool fp64_sat_overlap_shifted(const DPart& a, const DPart& b, double shx, double shy) {
    // Fast AABB reject first
    if (a.maxx <= b.minx + shx || b.maxx + shx <= a.minx ||
        a.maxy <= b.miny + shy || b.maxy + shy <= a.miny) {
        return false;
    }
    const auto& ap = a.pts;
    const auto& bp = b.pts;
    const size_t na = ap.size();
    const size_t nb = bp.size();

    for (size_t i = 0; i < na; ++i) {
        const DPoint& p = ap[i];
        const DPoint& q = ap[(i + 1 == na) ? 0 : (i + 1)];
        double nx = q.y - p.y;
        double ny = p.x - q.x;
        double a_min = nx * ap[0].x + ny * ap[0].y, a_max = a_min;
        for (size_t k = 1; k < na; ++k) {
            double v = nx * ap[k].x + ny * ap[k].y;
            if (v < a_min) a_min = v;
            if (v > a_max) a_max = v;
        }
        double shift_proj = nx * shx + ny * shy;
        double b_min = nx * bp[0].x + ny * bp[0].y + shift_proj, b_max = b_min;
        for (size_t k = 1; k < nb; ++k) {
            double v = nx * bp[k].x + ny * bp[k].y + shift_proj;
            if (v < b_min) b_min = v;
            if (v > b_max) b_max = v;
        }
        if (a_max <= b_min || b_max <= a_min) return false;
    }
    for (size_t i = 0; i < nb; ++i) {
        const DPoint& p = bp[i];
        const DPoint& q = bp[(i + 1 == nb) ? 0 : (i + 1)];
        double nx = q.y - p.y;
        double ny = p.x - q.x;
        double a_min = nx * ap[0].x + ny * ap[0].y, a_max = a_min;
        for (size_t k = 1; k < na; ++k) {
            double v = nx * ap[k].x + ny * ap[k].y;
            if (v < a_min) a_min = v;
            if (v > a_max) a_max = v;
        }
        double shift_proj = nx * shx + ny * shy;
        double b_min = nx * bp[0].x + ny * bp[0].y + shift_proj, b_max = b_min;
        for (size_t k = 1; k < nb; ++k) {
            double v = nx * bp[k].x + ny * bp[k].y + shift_proj;
            if (v < b_min) b_min = v;
            if (v > b_max) b_max = v;
        }
        if (a_max <= b_min || b_max <= a_min) return false;
    }
    return true;
}

struct ExactOwnerCache {
    std::vector<Polygon> shifted_parts;
    mpq_class minx, maxx, miny, maxy;
};

ExactOwnerCache build_exact_cache(const JsonValue& owner_obj, const mpq_class& period) {
    ExactOwnerCache out;
    const auto& carr = owner_obj.at("center").as_array();
    mpq_class cx = mod_period(json_to_mpq(carr[0]), period);
    mpq_class cy = mod_period(json_to_mpq(carr[1]), period);
    auto bodies = parse_parts(owner_obj, "vertices");
    bool first = true;
    for (const auto& body : bodies) {
        Polygon sp;
        sp.reserve(body.size());
        for (const auto& p : body) {
            QPoint q{p.x + cx, p.y + cy};
            if (first) {
                out.minx = out.maxx = q.x;
                out.miny = out.maxy = q.y;
                first = false;
            } else {
                if (q.x < out.minx) out.minx = q.x;
                if (q.x > out.maxx) out.maxx = q.x;
                if (q.y < out.miny) out.miny = q.y;
                if (q.y > out.maxy) out.maxy = q.y;
            }
            sp.push_back(std::move(q));
        }
        out.shifted_parts.push_back(std::move(sp));
    }
    return out;
}

bool exact_owners_overlap_torus(
    const ExactOwnerCache& a,
    const ExactOwnerCache& b,
    const mpq_class& period) {
    int64_t sx_lo = ceil_mpq((a.minx - b.maxx) / period).get_si();
    int64_t sx_hi = floor_mpq((a.maxx - b.minx) / period).get_si();
    int64_t sy_lo = ceil_mpq((a.miny - b.maxy) / period).get_si();
    int64_t sy_hi = floor_mpq((a.maxy - b.miny) / period).get_si();
    for (int64_t sx = sx_lo; sx <= sx_hi; ++sx) {
        mpq_class dx = mpq_class(static_cast<signed long>(sx)) * period;
        if (!(b.minx + dx < a.maxx && a.minx < b.maxx + dx)) continue;
        for (int64_t sy = sy_lo; sy <= sy_hi; ++sy) {
            mpq_class dy = mpq_class(static_cast<signed long>(sy)) * period;
            if (!(b.miny + dy < a.maxy && a.miny < b.maxy + dy)) continue;
            for (const auto& pa : a.shifted_parts) {
                for (const auto& pb : b.shifted_parts) {
                    Polygon moved_b;
                    moved_b.reserve(pb.size());
                    for (const auto& p : pb) moved_b.push_back({p.x + dx, p.y + dy});
                    if (polygons_overlap_interior_exact(pa, moved_b)) return true;
                }
            }
        }
    }
    return false;
}

std::vector<uint64_t> parse_ladder(const std::string& s) {
    std::vector<uint64_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoull(tok));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.empty()) throw std::invalid_argument("empty ladder");
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage: rsa_ladder_prefill <shape.json> <out_scene.json> <out_ladder.json> "
                         "--box-length L [--seed 0] [--ladder 10000,100000,1000000,10000000]\n";
            return 2;
        }
        std::string shape_path = argv[1];
        std::string out_scene_path = argv[2];
        std::string out_ladder_path = argv[3];
        std::string L_str = "10";
        uint64_t seed = 0;
        std::vector<uint64_t> ladder = {10000ULL, 100000ULL, 1000000ULL, 10000000ULL};

        for (int i = 4; i < argc; ++i) {
            std::string fl = argv[i];
            if (fl == "--box-length" && i + 1 < argc) L_str = argv[++i];
            else if (fl == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
            else if (fl == "--ladder" && i + 1 < argc) ladder = parse_ladder(argv[++i]);
            else throw std::invalid_argument("unknown flag: " + fl);
        }

        JsonValue shape_json = read_json_file(shape_path);
        // Accept either raw polygon array or object with candidate_polygon / rings / parts
        JsonValue shape_obj = JsonValue::make_object();
        std::string shape_key = "candidate_polygon";
        if (shape_json.is_object()) {
            if (shape_json.find("rings") != nullptr) {
                shape_key = "rings";
                shape_obj.obj_val["rings"] = shape_json.at("rings");
            } else if (shape_json.find("parts") != nullptr) {
                shape_key = "parts";
                shape_obj.obj_val["parts"] = shape_json.at("parts");
            } else if (shape_json.find("candidate_polygon") != nullptr) {
                shape_key = "candidate_polygon";
                shape_obj.obj_val["candidate_polygon"] = shape_json.at("candidate_polygon");
            } else {
                throw std::invalid_argument("shape.json must contain candidate_polygon, rings, or parts");
            }
        } else {
            shape_obj.obj_val["candidate_polygon"] = shape_json;
        }

        auto cand_parts = parse_parts(shape_obj, "candidate_polygon");
        std::vector<std::vector<DPoint>> d_parts;
        double max_r = 0.0;
        for (const auto& poly : cand_parts) {
            std::vector<DPoint> dp;
            dp.reserve(poly.size());
            for (const auto& pt : poly) {
                double x = pt.x.get_d(), y = pt.y.get_d();
                double r = std::hypot(x, y);
                if (r > max_r) max_r = r;
                dp.push_back({x, y});
            }
            d_parts.push_back(std::move(dp));
        }

        mpq_class period_q = json_to_mpq(JsonValue::make_string(L_str));
        double L = period_q.get_d();
        if (period_q <= 0 || L <= 0.0) throw std::invalid_argument("box-length must be positive");

        const double R2 = 2.0 * max_r + 1e-9;
        const double R2_sq = R2 * R2;
        int cell_n = std::max(1, static_cast<int>(std::floor(L / R2)));
        double cell_w = L / cell_n;
        double inv_cell_w = 1.0 / cell_w;
        int rad_cells = std::min(cell_n, static_cast<int>(std::ceil(R2 * inv_cell_w)));
        bool scan_all_cells = (2 * rad_cells + 1 >= cell_n);

        std::vector<std::vector<size_t>> grid(static_cast<size_t>(cell_n * cell_n));

        struct Placed {
            double x, y, theta;
            std::vector<DPart> parts;
        };
        std::vector<Placed> placed;
        std::vector<JsonValue> exact_owners;
        std::vector<ExactOwnerCache> exact_caches;

        // Preallocated reusable trial buffer (zero heap allocations inside main loop!)
        std::vector<DPart> trial_parts(d_parts.size());
        for (size_t pi = 0; pi < d_parts.size(); ++pi) {
            trial_parts[pi].pts.resize(d_parts[pi].size());
        }

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u_pos(0.0, L);
        std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);

        const uint64_t max_rejects = ladder.back();
        size_t next_snap = 0;
        std::vector<JsonValue> snapshots;

        auto t0 = std::chrono::steady_clock::now();
        uint64_t streak = 0;
        uint64_t total_attempts = 0;
        uint64_t exact_vetoes = 0;

        auto record_snapshots = [&]() {
            while (next_snap < ladder.size() && streak >= ladder[next_snap]) {
                double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count();
                JsonValue snap = JsonValue::make_object();
                snap.obj_val["K"] = JsonValue::make_int_str(std::to_string(ladder[next_snap]));
                snap.obj_val["status"] = JsonValue::make_string("rejection_stall");
                snap.obj_val["n_particles"] = JsonValue::make_int(static_cast<int64_t>(placed.size()));
                snap.obj_val["total_proposals"] = JsonValue::make_int_str(std::to_string(total_attempts));
                snap.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
                if (elapsed > 0.0) {
                    snap.obj_val["gross_proposals_per_sec"] = JsonValue::make_double(total_attempts / elapsed);
                    snap.obj_val["accepted_moves_per_sec"] = JsonValue::make_double(placed.size() / elapsed);
                }
                snapshots.push_back(std::move(snap));
                ++next_snap;
            }
        };

        const double half_L = 0.5 * L;
        const bool single_image_ok = (R2 < half_L);

        while (streak < max_rejects) {
            double x = u_pos(rng);
            double y = u_pos(rng);
            double th = u_ang(rng);
            double c = std::cos(th), s = std::sin(th);
            ++total_attempts;

            int cx = static_cast<int>(x * inv_cell_w);
            if (cx >= cell_n) cx = cell_n - 1;
            int cy = static_cast<int>(y * inv_cell_w);
            if (cy >= cell_n) cy = cell_n - 1;

            bool trial_ready = false;
            auto ensure_trial = [&]() {
                if (trial_ready) return;
                for (size_t pi = 0; pi < d_parts.size(); ++pi) {
                    const auto& src = d_parts[pi];
                    auto& dst = trial_parts[pi];
                    for (size_t k = 0; k < src.size(); ++k) {
                        dst.pts[k] = {x + c * src[k].x - s * src[k].y,
                                      y + s * src[k].x + c * src[k].y};
                    }
                    compute_part_bounds(dst);
                }
                trial_ready = true;
            };

            bool hit = false;

            auto check_cell = [&](int wx, int wy) {
                const auto& bucket = grid[static_cast<size_t>(wx * cell_n + wy)];
                for (size_t oi : bucket) {
                    const Placed& other = placed[oi];
                    double ddx = other.x - x;
                    double ddy = other.y - y;
                    if (single_image_ok) {
                        double shx = 0.0, shy = 0.0;
                        if (ddx > half_L) shx = -L;
                        else if (ddx < -half_L) shx = L;
                        if (ddy > half_L) shy = -L;
                        else if (ddy < -half_L) shy = L;
                        double dx_s = ddx + shx;
                        double dy_s = ddy + shy;
                        if (dx_s * dx_s + dy_s * dy_s >= R2_sq) continue;
                        ensure_trial();
                        for (const auto& pa : trial_parts) {
                            for (const auto& pb : other.parts) {
                                if (fp64_sat_overlap_shifted(pa, pb, shx, shy)) {
                                    hit = true;
                                    return;
                                }
                            }
                        }
                    } else {
                        int sx_lo = static_cast<int>(std::ceil((-ddx - R2) / L));
                        int sx_hi = static_cast<int>(std::floor((-ddx + R2) / L));
                        int sy_lo = static_cast<int>(std::ceil((-ddy - R2) / L));
                        int sy_hi = static_cast<int>(std::floor((-ddy + R2) / L));
                        for (int sx = sx_lo; sx <= sx_hi && !hit; ++sx) {
                            double shx = sx * L;
                            double dx_s = ddx + shx;
                            if (std::abs(dx_s) >= R2) continue;
                            for (int sy = sy_lo; sy <= sy_hi && !hit; ++sy) {
                                double shy = sy * L;
                                double dy_s = ddy + shy;
                                if (dx_s * dx_s + dy_s * dy_s >= R2_sq) continue;
                                ensure_trial();
                                for (const auto& pa : trial_parts) {
                                    for (const auto& pb : other.parts) {
                                        if (fp64_sat_overlap_shifted(pa, pb, shx, shy)) {
                                            hit = true;
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };

            if (scan_all_cells) {
                for (int wx = 0; wx < cell_n && !hit; ++wx) {
                    for (int wy = 0; wy < cell_n && !hit; ++wy) {
                        check_cell(wx, wy);
                    }
                }
            } else {
                for (int dx = -rad_cells; dx <= rad_cells && !hit; ++dx) {
                    int wx = cx + dx;
                    if (wx < 0) wx += cell_n;
                    else if (wx >= cell_n) wx -= cell_n;
                    for (int dy = -rad_cells; dy <= rad_cells && !hit; ++dy) {
                        int wy = cy + dy;
                        if (wy < 0) wy += cell_n;
                        else if (wy >= cell_n) wy -= cell_n;
                        check_cell(wx, wy);
                    }
                }
            }

            if (hit) {
                ++streak;
                if (next_snap < ladder.size() && streak >= ladder[next_snap]) {
                    record_snapshots();
                }
                continue;
            }

            // Candidate passed FP64 SAT! Convert to compact 16-bit dyadic rationals (den=65536)
            // to prevent Sturm polynomial bit-length blowup, and verify zero interior overlap in Q.
            constexpr int64_t DYADIC_DEN = 65536LL;
            mpq_class qx(static_cast<signed long>(std::llround(x * static_cast<double>(DYADIC_DEN))),
                         static_cast<unsigned long>(DYADIC_DEN));
            mpq_class qy(static_cast<signed long>(std::llround(y * static_cast<double>(DYADIC_DEN))),
                         static_cast<unsigned long>(DYADIC_DEN));
            qx.canonicalize();
            qy.canonicalize();
            qx = mod_period(qx, period_q);
            qy = mod_period(qy, period_q);

            auto [branch, t_raw] = theta_to_branch_t(th);
            int64_t t_num = std::clamp<int64_t>(
                std::llround(t_raw.get_d() * static_cast<double>(DYADIC_DEN)),
                -DYADIC_DEN, DYADIC_DEN);
            mpq_class t_q(static_cast<signed long>(t_num), static_cast<unsigned long>(DYADIC_DEN));
            t_q.canonicalize();

            JsonValue cand_owner = make_rotated_owner(cand_parts, qx, qy, branch, t_q);
            ExactOwnerCache cand_cache = build_exact_cache(cand_owner, period_q);

            bool exact_hit = false;
            for (const auto& oc : exact_caches) {
                if (exact_owners_overlap_torus(cand_cache, oc, period_q)) {
                    exact_hit = true;
                    break;
                }
            }
            if (exact_hit) {
                ++exact_vetoes;
                ++streak;
                if (next_snap < ladder.size() && streak >= ladder[next_snap]) {
                    record_snapshots();
                }
                continue;
            }

            // Sync FP64 placed geometry with the exact quantized dyadic pose
            double qx_d = qx.get_d();
            double qy_d = qy.get_d();
            double t_d = t_q.get_d();
            double den_d = 1.0 + t_d * t_d;
            double cq = static_cast<double>(branch) * (1.0 - t_d * t_d) / den_d;
            double sq = static_cast<double>(branch) * (2.0 * t_d) / den_d;
            double th_q = std::atan2(sq, cq);
            if (th_q < 0.0) th_q += 2.0 * std::numbers::pi;
            for (size_t pi = 0; pi < d_parts.size(); ++pi) {
                const auto& src = d_parts[pi];
                auto& dst = trial_parts[pi];
                for (size_t k = 0; k < src.size(); ++k) {
                    dst.pts[k] = {qx_d + cq * src[k].x - sq * src[k].y,
                                  qy_d + sq * src[k].x + cq * src[k].y};
                }
                compute_part_bounds(dst);
            }
            int qcx = static_cast<int>(qx_d * inv_cell_w);
            if (qcx < 0) qcx = 0;
            if (qcx >= cell_n) qcx = cell_n - 1;
            int qcy = static_cast<int>(qy_d * inv_cell_w);
            if (qcy < 0) qcy = 0;
            if (qcy >= cell_n) qcy = cell_n - 1;

            streak = 0;
            size_t id = placed.size();
            grid[static_cast<size_t>(qcx * cell_n + qcy)].push_back(id);
            placed.push_back({qx_d, qy_d, th_q, trial_parts});
            exact_owners.push_back(std::move(cand_owner));
            exact_caches.push_back(std::move(cand_cache));
        }

        record_snapshots();

        JsonValue scene = JsonValue::make_object();
        scene.obj_val["spatial_period"] = mpq_to_json(period_q);
        scene.obj_val[shape_key] = shape_obj.at(shape_key);
        scene.obj_val["owners"] = JsonValue::make_array(std::move(exact_owners));
        validate_scene_zero_overlap_linear(scene);
        write_json_file(out_scene_path, scene);

        double total_elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        JsonValue out_ladder = JsonValue::make_object();
        out_ladder.obj_val["box_length"] = JsonValue::make_string(L_str);
        out_ladder.obj_val["seed"] = JsonValue::make_int_str(std::to_string(seed));
        out_ladder.obj_val["final_n"] = JsonValue::make_int(static_cast<int64_t>(placed.size()));
        out_ladder.obj_val["k_prev"] = JsonValue::make_int_str(std::to_string(streak));
        out_ladder.obj_val["total_attempts"] = JsonValue::make_int_str(std::to_string(total_attempts));
        out_ladder.obj_val["exact_vetoes"] = JsonValue::make_int_str(std::to_string(exact_vetoes));
        out_ladder.obj_val["wall_seconds"] = JsonValue::make_double(total_elapsed);
        out_ladder.obj_val["snapshots"] = JsonValue::make_array(std::move(snapshots));
        write_json_file(out_ladder_path, out_ladder);

        std::cout << dumps_json_compact(out_ladder) << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
