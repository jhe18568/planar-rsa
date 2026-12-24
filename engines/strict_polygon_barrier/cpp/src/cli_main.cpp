#include "strict_barrier/finishing.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numbers>
#include <omp.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strict_barrier;

namespace {

void print_usage() {
    std::cerr
        << "Usage: strict_barrier_cli <command> [args...]\n"
        << "Commands:\n"
        << "  solve <scene.json> <cert.json> [--depth 42] [--grid 0] [--rule vertex|balanced] [--workers 0] [--telemetry]\n"
        << "  verify <scene.json> <cert.json> [--workers 0] [--telemetry]\n"
        << "  certify-terminal <scene.json> <term_cert.json> [--depth 42] [--grid 0] [--rule vertex|balanced] [--workers 0] [--closed-depth -1] [--telemetry]\n"
        << "  verify-terminal <scene.json> <term_cert.json> [--workers 0] [--telemetry]\n"
        << "  validate-handoff <scene.json>\n"
        << "  convert-fp64 <poses.json> <scene.json>\n"
        << "  fp64-rsa-prefill <cand_poly.json> <out_scene.json> --box-length L [--seed 0] [--max-rejects 50000] [--target-n -1]\n"
        << "  rsa-finish <scene.json> <out.json> [--seed 0] [--depth 42] [--grid 0] [--rule vertex|balanced] [--workers 0] [--refine-trigger 64] [--max-steps -1] [--max-proposals -1] [--max-stalled 16384] [--trace-cap 0] [--lambda 1.0] [--k-prev 0] [--t-prev -1] [--closed-depth -1] [--no-verify]\n"
        << "  det-finish <scene.json> <out.json> [--depth 42] [--grid 0] [--rule vertex|balanced] [--workers 0] [--max-steps -1] [--no-verify]\n";
}

struct FlagParser {
    int i;
    int argc;
    char** argv;

    bool has_next() const noexcept { return i < argc; }
    std::string next_str() {
        if (!has_next()) throw std::invalid_argument("missing CLI argument");
        return std::string(argv[i++]);
    }
    int next_int() { return std::stoi(next_str()); }
    int64_t next_i64() { return std::stoll(next_str()); }
    uint64_t next_u64() { return std::stoull(next_str()); }
    double next_double() { return std::stod(next_str()); }
};

struct DPoint { double x, y; };

bool fp64_sat_overlap(const std::vector<DPoint>& a, const std::vector<DPoint>& b) {
    auto test_axes = [&](const std::vector<DPoint>& ref) -> bool {
        size_t n = ref.size();
        for (size_t i = 0; i < n; ++i) {
            const DPoint& p = ref[i];
            const DPoint& q = ref[(i + 1) % n];
            double nx = q.y - p.y;
            double ny = p.x - q.x;
            double a_min = nx * a[0].x + ny * a[0].y, a_max = a_min;
            for (size_t k = 1; k < a.size(); ++k) {
                double v = nx * a[k].x + ny * a[k].y;
                if (v < a_min) a_min = v;
                if (v > a_max) a_max = v;
            }
            double b_min = nx * b[0].x + ny * b[0].y, b_max = b_min;
            for (size_t k = 1; k < b.size(); ++k) {
                double v = nx * b[k].x + ny * b[k].y;
                if (v < b_min) b_min = v;
                if (v > b_max) b_max = v;
            }
            if (a_max <= b_min || b_max <= a_min) return true;
        }
        return false;
    };
    return !test_axes(a) && !test_axes(b);
}

int run_fp64_prefill(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("fp64-rsa-prefill requires <cand.json> <out_scene.json>");
    std::string cand_path = argv[2];
    std::string out_path = argv[3];
    double L = 10.0;
    uint64_t seed = 0;
    uint64_t max_rejects = 50000;
    int64_t target_n = -1;

    FlagParser fp{4, argc, argv};
    while (fp.has_next()) {
        std::string fl = fp.next_str();
        if (fl == "--box-length") L = fp.next_double();
        else if (fl == "--seed") seed = fp.next_u64();
        else if (fl == "--max-rejects") max_rejects = fp.next_u64();
        else if (fl == "--target-n") target_n = fp.next_i64();
        else throw std::invalid_argument("unknown flag: " + fl);
    }

    JsonValue cand_json = read_json_file(cand_path);
    JsonValue poly_raw = cand_json.is_object() && cand_json.find("candidate_polygon") != nullptr
                             ? cand_json.at("candidate_polygon")
                             : cand_json;
    JsonValue holder = JsonValue::make_object();
    holder.obj_val["candidate_polygon"] = poly_raw;
    auto cand_parts = parse_parts(holder, "candidate_polygon");
    std::vector<std::vector<DPoint>> d_parts;
    double max_r = 0.0;
    for (const auto& poly : cand_parts) {
        std::vector<DPoint> dp;
        for (const auto& pt : poly) {
            double x = pt.x.get_d(), y = pt.y.get_d();
            double r = std::hypot(x, y);
            if (r > max_r) max_r = r;
            dp.push_back({x, y});
        }
        d_parts.push_back(std::move(dp));
    }

    mpq_class period_q;
    mpq_set_d(period_q.get_mpq_t(), L);
    if (L == std::floor(L)) period_q = mpq_class(static_cast<signed long>(std::llround(L)));

    int cell_n = std::max(1, static_cast<int>(std::floor(L / (2.2 * max_r))));
    double cell_w = L / cell_n;
    std::vector<std::vector<size_t>> grid(static_cast<size_t>(cell_n * cell_n));

    struct Placed {
        double x, y, theta;
        std::vector<std::vector<DPoint>> rotated;
    };
    std::vector<Placed> placed;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_pos(0.0, L);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t streak = 0;
    uint64_t total_attempts = 0;

    while (streak < max_rejects &&
           (target_n < 0 || static_cast<int64_t>(placed.size()) < target_n)) {
        double x = u_pos(rng);
        double y = u_pos(rng);
        double th = u_ang(rng);
        double c = std::cos(th), s = std::sin(th);
        ++total_attempts;

        std::vector<std::vector<DPoint>> trial_parts;
        trial_parts.reserve(d_parts.size());
        for (const auto& part : d_parts) {
            std::vector<DPoint> rp;
            rp.reserve(part.size());
            for (const auto& pt : part) {
                rp.push_back({x + c * pt.x - s * pt.y, y + s * pt.x + c * pt.y});
            }
            trial_parts.push_back(std::move(rp));
        }

        int cx = std::min(cell_n - 1, std::max(0, static_cast<int>(std::floor(x / cell_w))));
        int cy = std::min(cell_n - 1, std::max(0, static_cast<int>(std::floor(y / cell_w))));
        bool hit = false;
        const double R2 = 2.0 * max_r + 1e-9;

        // Guard small boxes (L <= 2*max_r) against periodic self-overlap
        if (L <= R2) {
            int self_lim = static_cast<int>(std::ceil(R2 / L));
            for (int sx = -self_lim; sx <= self_lim && !hit; ++sx) {
                for (int sy = -self_lim; sy <= self_lim && !hit; ++sy) {
                    if (sx == 0 && sy == 0) continue;
                    double shx = sx * L, shy = sy * L;
                    if (shx * shx + shy * shy >= R2 * R2) continue;
                    for (const auto& pa : trial_parts) {
                        for (const auto& pb : trial_parts) {
                            std::vector<DPoint> pb_sh;
                            pb_sh.reserve(pb.size());
                            for (const auto& pt : pb) pb_sh.push_back({pt.x + shx, pt.y + shy});
                            if (fp64_sat_overlap(pa, pb_sh)) { hit = true; break; }
                        }
                        if (hit) break;
                    }
                }
            }
        }

        auto check_cell = [&](int wx, int wy) {
            for (size_t oi : grid[static_cast<size_t>(wx * cell_n + wy)]) {
                const Placed& other = placed[oi];
                double ddx = other.x - x;
                double ddy = other.y - y;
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
                        if (dx_s * dx_s + dy_s * dy_s >= R2 * R2) continue;
                        for (const auto& pa : trial_parts) {
                            for (const auto& pb : other.rotated) {
                                std::vector<DPoint> pb_sh;
                                pb_sh.reserve(pb.size());
                                for (const auto& pt : pb) pb_sh.push_back({pt.x + shx, pt.y + shy});
                                if (fp64_sat_overlap(pa, pb_sh)) { hit = true; break; }
                            }
                            if (hit) break;
                        }
                    }
                }
                if (hit) break;
            }
        };

        int rad_cells = std::min(cell_n, static_cast<int>(std::ceil(R2 / cell_w)));
        if (!hit) {
            if (2 * rad_cells + 1 >= cell_n) {
                for (int wx = 0; wx < cell_n && !hit; ++wx) {
                    for (int wy = 0; wy < cell_n && !hit; ++wy) {
                        check_cell(wx, wy);
                    }
                }
            } else {
                for (int dx = -rad_cells; dx <= rad_cells && !hit; ++dx) {
                    int wx = ((cx + dx) % cell_n + cell_n) % cell_n;
                    for (int dy = -rad_cells; dy <= rad_cells && !hit; ++dy) {
                        int wy = ((cy + dy) % cell_n + cell_n) % cell_n;
                        check_cell(wx, wy);
                    }
                }
            }
        }
        if (hit) {
            ++streak;
            continue;
        }
        streak = 0;
        size_t id = placed.size();
        grid[static_cast<size_t>(cx * cell_n + cy)].push_back(id);
        placed.push_back({x, y, th, std::move(trial_parts)});
    }

    std::vector<Fp64Pose> fp64_poses;
    fp64_poses.reserve(placed.size());
    for (const auto& p : placed) fp64_poses.push_back({p.x, p.y, p.theta});
    JsonValue scene = convert_fp64_poses_to_rational_scene(poly_raw, fp64_poses, period_q);
    validate_scene_zero_overlap_linear(scene);
    write_json_file(out_path, scene);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JsonValue tele = JsonValue::make_object();
    tele.obj_val["n_owners"] = JsonValue::make_int(static_cast<int64_t>(placed.size()));
    tele.obj_val["k_prev"] = JsonValue::make_int_str(std::to_string(streak));
    tele.obj_val["total_attempts"] = JsonValue::make_int_str(std::to_string(total_attempts));
    tele.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
    std::cout << dumps_json_compact(tele) << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 2;
        }
        std::string cmd = argv[1];

        if (cmd == "solve") {
            if (argc < 4) throw std::invalid_argument("solve requires <scene.json> <cert.json>");
            std::string scene_path = argv[2];
            std::string cert_path = argv[3];
            int depth = 42;
            int64_t grid = 0;
            Rule rule = Rule::Vertex;
            int workers = 0;
            bool telemetry = false;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--depth") depth = fp.next_int();
                else if (fl == "--grid") grid = fp.next_i64();
                else if (fl == "--rule") rule = parse_rule(fp.next_str());
                else if (fl == "--workers") workers = fp.next_int();
                else if (fl == "--telemetry") telemetry = true;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            auto t0 = std::chrono::steady_clock::now();
            JsonValue cert = solve_open(scene, depth, grid, rule, workers);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string serialized = dumps_json_compact_parallel(cert, workers) + "\n";
            {
                std::ofstream ofs(cert_path, std::ios::binary | std::ios::trunc);
                ofs.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
            }
            if (telemetry) {
                JsonValue tj = JsonValue::make_object();
                tj.obj_val["verdict"] = cert.at("verdict");
                tj.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
                tj.obj_val["cert_bytes"] = JsonValue::make_int(static_cast<int64_t>(serialized.size() - 1));
                tj.obj_val["grid"] = cert.at("grid");
                tj.obj_val["workers"] = JsonValue::make_int(workers > 0 ? workers : omp_get_max_threads());
                std::cout << dumps_json_compact(tj) << "\n";
            } else {
                std::cout << cert.at("verdict").as_string() << "\n";
            }
            return 0;
        }

        if (cmd == "verify") {
            if (argc < 4) throw std::invalid_argument("verify requires <scene.json> <cert.json>");
            std::string scene_path = argv[2];
            std::string cert_path = argv[3];
            int workers = 0;
            bool telemetry = false;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--workers") workers = fp.next_int();
                else if (fl == "--telemetry") telemetry = true;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            JsonValue cert = read_json_file(cert_path);
            auto t0 = std::chrono::steady_clock::now();
            std::string verdict = verify_open(scene, cert, workers);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (telemetry) {
                JsonValue tj = JsonValue::make_object();
                tj.obj_val["verdict"] = JsonValue::make_string(verdict);
                tj.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
                std::cout << dumps_json_compact(tj) << "\n";
            } else {
                std::cout << verdict << "\n";
            }
            return 0;
        }

        if (cmd == "certify-terminal") {
            if (argc < 4) throw std::invalid_argument("certify-terminal requires <scene.json> <out.json>");
            std::string scene_path = argv[2];
            std::string out_path = argv[3];
            int depth = 42;
            int64_t grid = 0;
            Rule rule = Rule::Vertex;
            int workers = 0;
            int closed_depth = -1;
            bool telemetry = false;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--depth") depth = fp.next_int();
                else if (fl == "--grid") grid = fp.next_i64();
                else if (fl == "--rule") rule = parse_rule(fp.next_str());
                else if (fl == "--workers") workers = fp.next_int();
                else if (fl == "--closed-depth") closed_depth = fp.next_int();
                else if (fl == "--telemetry") telemetry = true;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            auto t0 = std::chrono::steady_clock::now();
            JsonValue tc = certify_terminal(scene, depth, grid, rule, workers, closed_depth);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string serialized = dumps_json_compact_parallel(tc, workers) + "\n";
            {
                std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
                ofs.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
            }
            if (telemetry) {
                JsonValue tj = JsonValue::make_object();
                tj.obj_val["terminal_status"] = tc.at("terminal_status");
                tj.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
                tj.obj_val["cert_bytes"] = JsonValue::make_int(static_cast<int64_t>(serialized.size() - 1));
                std::cout << dumps_json_compact(tj) << "\n";
            } else {
                std::cout << tc.at("terminal_status").as_string() << "\n";
            }
            return 0;
        }

        if (cmd == "verify-terminal") {
            if (argc < 4) throw std::invalid_argument("verify-terminal requires <scene.json> <term_cert.json>");
            std::string scene_path = argv[2];
            std::string tc_path = argv[3];
            int workers = 0;
            bool telemetry = false;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--workers") workers = fp.next_int();
                else if (fl == "--telemetry") telemetry = true;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            JsonValue tc = read_json_file(tc_path);
            auto t0 = std::chrono::steady_clock::now();
            std::string status = verify_terminal(scene, tc, workers);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (telemetry) {
                JsonValue tj = JsonValue::make_object();
                tj.obj_val["terminal_status"] = JsonValue::make_string(status);
                tj.obj_val["wall_seconds"] = JsonValue::make_double(elapsed);
                std::cout << dumps_json_compact(tj) << "\n";
            } else {
                std::cout << status << "\n";
            }
            return 0;
        }

        if (cmd == "validate-handoff") {
            if (argc < 3) throw std::invalid_argument("validate-handoff requires <scene.json>");
            JsonValue scene = read_json_file(argv[2]);
            validate_scene_zero_overlap_linear(scene);
            std::cout << "VALID_ZERO_OVERLAP " << scene.at("owners").as_array().size() << "\n";
            return 0;
        }

        if (cmd == "convert-fp64") {
            if (argc < 4) throw std::invalid_argument("convert-fp64 requires <poses.json> <scene.json>");
            JsonValue in = read_json_file(argv[2]);
            mpq_class period = json_to_mpq(in.at("spatial_period"));
            std::vector<Fp64Pose> poses;
            for (const auto& pv : in.at("poses").as_array()) {
                const auto& a = pv.as_array();
                if (a.size() != 3) throw std::invalid_argument("each pose must have [x, y, theta]");
                poses.push_back({a[0].as_double(), a[1].as_double(), a[2].as_double()});
            }
            JsonValue scene = convert_fp64_poses_to_rational_scene(in.at("candidate_polygon"), poses, period);
            validate_scene_zero_overlap_linear(scene);
            write_json_file(argv[3], scene);
            std::cout << "CONVERTED_VALID " << poses.size() << "\n";
            return 0;
        }

        if (cmd == "fp64-rsa-prefill") {
            return run_fp64_prefill(argc, argv);
        }

        if (cmd == "rsa-finish") {
            if (argc < 4) throw std::invalid_argument("rsa-finish requires <scene.json> <out.json>");
            std::string scene_path = argv[2];
            std::string out_path = argv[3];
            RsaFinishConfig cfg;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--seed") cfg.seed = fp.next_u64();
                else if (fl == "--depth") cfg.depth = fp.next_int();
                else if (fl == "--grid") cfg.grid = fp.next_i64();
                else if (fl == "--rule") cfg.rule = parse_rule(fp.next_str());
                else if (fl == "--workers") cfg.workers = fp.next_int();
                else if (fl == "--refine-trigger") cfg.refine_trigger = fp.next_int();
                else if (fl == "--max-steps") cfg.max_steps = fp.next_i64();
                else if (fl == "--max-proposals") cfg.max_total_proposals = fp.next_i64();
                else if (fl == "--max-stalled") cfg.max_stalled_at_limit = fp.next_i64();
                else if (fl == "--trace-cap") cfg.trace_active_cap = fp.next_int();
                else if (fl == "--lambda") cfg.arrival_rate = fp.next_double();
                else if (fl == "--k-prev") cfg.k_prev = fp.next_u64();
                else if (fl == "--t-prev") cfg.t_prev = fp.next_double();
                else if (fl == "--closed-depth") cfg.closed_depth = fp.next_int();
                else if (fl == "--no-verify") cfg.verify_final = false;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            JsonValue res = rsa_uniform_finish(scene, cfg);
            {
                std::string data = dumps_json_compact_parallel(res, cfg.workers) + "\n";
                std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
                if (!ofs) throw std::runtime_error("failed to open output file: " + out_path);
                ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
            }
            std::cout << dumps_json_compact(res.at("stats")) << "\n";
            return 0;
        }

        if (cmd == "det-finish") {
            if (argc < 4) throw std::invalid_argument("det-finish requires <scene.json> <out.json>");
            std::string scene_path = argv[2];
            std::string out_path = argv[3];
            DetFinishConfig cfg;
            FlagParser fp{4, argc, argv};
            while (fp.has_next()) {
                std::string fl = fp.next_str();
                if (fl == "--depth") cfg.depth = fp.next_int();
                else if (fl == "--grid") cfg.grid = fp.next_i64();
                else if (fl == "--rule") cfg.rule = parse_rule(fp.next_str());
                else if (fl == "--workers") cfg.workers = fp.next_int();
                else if (fl == "--max-steps") cfg.max_steps = fp.next_i64();
                else if (fl == "--no-verify") cfg.verify_final = false;
                else throw std::invalid_argument("unknown flag: " + fl);
            }
            JsonValue scene = read_json_file(scene_path);
            JsonValue res = deterministic_finish(scene, cfg);
            {
                std::string data = dumps_json_compact_parallel(res, cfg.workers) + "\n";
                std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
                if (!ofs) throw std::runtime_error("failed to open output file: " + out_path);
                ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
            }
            std::cout << dumps_json_compact(res.at("stats")) << "\n";
            return 0;
        }

        print_usage();
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
