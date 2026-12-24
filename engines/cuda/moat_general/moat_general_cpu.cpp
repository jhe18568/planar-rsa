// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// Multi-Threaded CPU Reference Driver & Benchmark CLI
//
// Build:
//   g++ -O3 -frounding-math -fno-fast-math -ffp-contract=off -std=c++20 -Wall -Wextra -Werror -pthread moat_general_cpu.cpp -o moat_general_cpu
// ============================================================================

#include "moat_general_engine.cuh"
#include "moat_general_cert_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moat_gen;

struct CliConfig {
    std::string mode = "single"; // "single" or "pair"
    std::string shape_a = "disk";
    std::string shape_b = "";
    uint64_t    seed_base = MG_DEFAULT_SEED_BASE;
    uint64_t    start_id = 0ULL;
    uint64_t    n_samples = 64ULL;
    int         threads = 6;

    // Dimensionless grid multipliers (relative to d = 2 * max(R_max)):
    double rw_mult  = 1.0;
    double buf_mult = 7.5;
    double t1_d2    = 32.0;

    // Optional explicit overrides (> 0 overrides dimensionless formula)
    double rw_override    = -1.0;
    double rout_override  = -1.0;
    double t1_override    = -1.0;
    double broot_override = -1.0;

    double tile_size = 2.0;
    double slab_dt   = 1.0;
    double delta_half_a = 0.0;
    double delta_half_b = 0.0;

    int iso_lxy_coarse = -1; // auto from B_root & d if < 0
    int iso_lt_coarse  = 5;
    int iso_lxy_fine   = -1;
    int iso_lt_fine    = 6;
    int max_cover_depth = 48;
    uint32_t fin_max_steps = 65536u;
    int enable_stage3 = 1;
    int enable_finisher = 1;

    std::string export_certs = "";
    uint64_t    export_max   = 64ULL;
    std::string out_json     = "";
    std::string out_pairs    = "";
};

double parse_delta_half(const std::string& s) {
    if (s == "0" || s == "zero" || s == "none") return 0.0;
    if (s == "f6_aligned" || s == "f6") return F6_W25_E30_DELTA_HALF;
    if (s == "f6_neg" || s == "-f6") return -F6_W25_E30_DELTA_HALF;
    return std::stod(s);
}

uint64_t parse_u64_strict(const std::string& s, const std::string& flag) {
    if (s.empty() || s[0] == '-' || s[0] == '+') {
        throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    }
    size_t pos = 0;
    const unsigned long long v = std::stoull(s, &pos, 10);
    if (pos != s.size()) {
        throw std::runtime_error("Trailing characters in " + flag + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

int parse_i32_strict(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Empty integer for " + flag);
    size_t pos = 0;
    const long long v = std::stoll(s, &pos, 10);
    if (pos != s.size() || v < -2147483648LL || v > 2147483647LL) {
        throw std::runtime_error("Invalid 32-bit integer for " + flag + ": " + s);
    }
    return static_cast<int>(v);
}

std::string json_opt_double(bool valid, double v) {
    if (!valid || !std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(15) << v;
    return oss.str();
}

CliConfig parse_args(int argc, char** argv) {
    CliConfig cfg;
    bool iso_lxy_c_set = false, iso_lxy_f_set = false;
    uint64_t fin_steps_u64 = cfg.fin_max_steps;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--mode") cfg.mode = need();
        else if (arg == "--shape" || arg == "--shape-a") cfg.shape_a = need();
        else if (arg == "--shape-b") { cfg.shape_b = need(); cfg.mode = "pair"; }
        else if (arg == "--seed-base") cfg.seed_base = parse_u64_strict(need(), arg);
        else if (arg == "--start-id") cfg.start_id = parse_u64_strict(need(), arg);
        else if (arg == "--n-samples") cfg.n_samples = parse_u64_strict(need(), arg);
        else if (arg == "--threads") cfg.threads = parse_i32_strict(need(), arg);
        else if (arg == "--rw-mult") cfg.rw_mult = std::stod(need());
        else if (arg == "--buf-mult") cfg.buf_mult = std::stod(need());
        else if (arg == "--t1-d2") cfg.t1_d2 = std::stod(need());
        else if (arg == "--rw") cfg.rw_override = std::stod(need());
        else if (arg == "--rout") cfg.rout_override = std::stod(need());
        else if (arg == "--t1") cfg.t1_override = std::stod(need());
        else if (arg == "--b-root") cfg.broot_override = std::stod(need());
        else if (arg == "--tile-size") cfg.tile_size = std::stod(need());
        else if (arg == "--slab-dt") cfg.slab_dt = std::stod(need());
        else if (arg == "--delta-half-a") cfg.delta_half_a = parse_delta_half(need());
        else if (arg == "--delta-half-b") cfg.delta_half_b = parse_delta_half(need());
        else if (arg == "--iso-lxy-coarse") { cfg.iso_lxy_coarse = parse_i32_strict(need(), arg); iso_lxy_c_set = true; }
        else if (arg == "--iso-lt-coarse") cfg.iso_lt_coarse = parse_i32_strict(need(), arg);
        else if (arg == "--iso-lxy-fine") { cfg.iso_lxy_fine = parse_i32_strict(need(), arg); iso_lxy_f_set = true; }
        else if (arg == "--iso-lt-fine") cfg.iso_lt_fine = parse_i32_strict(need(), arg);
        else if (arg == "--max-cover-depth") cfg.max_cover_depth = parse_i32_strict(need(), arg);
        else if (arg == "--fin-max-steps") fin_steps_u64 = parse_u64_strict(need(), arg);
        else if (arg == "--no-stage3") cfg.enable_stage3 = 0;
        else if (arg == "--no-finisher") cfg.enable_finisher = 0;
        else if (arg == "--export-certs") cfg.export_certs = need();
        else if (arg == "--export-max") cfg.export_max = parse_u64_strict(need(), arg);
        else if (arg == "--out-json") cfg.out_json = need();
        else if (arg == "--out-pairs") cfg.out_pairs = need();
        else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: moat_general_cpu --shape SPEC [--shape-b SPEC] [--delta-half-b f6_aligned|VAL]\n"
                      << "  [--n-samples N] [--start-id ID] [--threads T]\n"
                      << "  [--rw-mult M] [--buf-mult B] [--t1-d2 T1D2]\n"
                      << "  [--iso-lxy-coarse L] [--iso-lt-coarse LT] [--iso-lxy-fine L] [--iso-lt-fine LT]\n"
                      << "  [--export-certs FILE] [--export-max K] [--out-json FILE] [--out-pairs FILE]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    if (cfg.mode != "single" && cfg.mode != "pair") {
        throw std::runtime_error("Invalid --mode (must be single or pair): " + cfg.mode);
    }
    if (cfg.mode == "pair" && cfg.shape_b.empty()) {
        throw std::runtime_error("--mode pair requires --shape-b");
    }
    if (cfg.n_samples == 0ULL) {
        throw std::runtime_error("--n-samples must be >= 1");
    }
    if ((cfg.n_samples - 1ULL) > (~uint64_t{0} - cfg.start_id)) {
        throw std::runtime_error("start_id + n_samples - 1 overflows uint64_t!");
    }
    if (!cfg.export_certs.empty() && cfg.export_max == 0ULL) {
        throw std::runtime_error("--export-max must be >= 1 when --export-certs is specified");
    }
    if (fin_steps_u64 < 1ULL || fin_steps_u64 > 100000000ULL) {
        throw std::runtime_error("--fin-max-steps must be in [1, 100000000]");
    }
    cfg.fin_max_steps = static_cast<uint32_t>(fin_steps_u64);
    if ((iso_lxy_c_set && (cfg.iso_lxy_coarse < 1 || cfg.iso_lxy_coarse > 16)) ||
        (iso_lxy_f_set && (cfg.iso_lxy_fine < 1 || cfg.iso_lxy_fine > 16))) {
        throw std::runtime_error("--iso-lxy-{coarse,fine} must be in [1, 16]");
    }
    if (cfg.iso_lt_coarse < 0 || cfg.iso_lt_coarse > 14 || cfg.iso_lt_fine < 0 || cfg.iso_lt_fine > 14) {
        throw std::runtime_error("--iso-lt-{coarse,fine} must be in [0, 14]");
    }
    if (cfg.max_cover_depth < 1 || cfg.max_cover_depth > 60) {
        throw std::runtime_error("--max-cover-depth must be in [1, 60]");
    }
    if (cfg.threads < 1) cfg.threads = 1;
    return cfg;
}

MoatGenParams build_params(const CliConfig& cfg, double d_ref, bool is_disk) {
    MoatGenParams p{};
    p.seed_base    = cfg.seed_base;
    p.R_W          = (cfg.rw_override   > 0.0) ? cfg.rw_override   : (cfg.rw_mult * d_ref);
    p.R_out        = (cfg.rout_override > 0.0) ? cfg.rout_override : (p.R_W + cfg.buf_mult * d_ref);
    p.T_1          = (cfg.t1_override   > 0.0) ? cfg.t1_override   : (cfg.t1_d2 / (d_ref * d_ref));
    p.tile_size    = cfg.tile_size;
    p.slab_dt      = cfg.slab_dt;
    p.delta_half_a = cfg.delta_half_a;
    p.delta_half_b = cfg.delta_half_b;

    // Smallest power of 2 >= max(R_out + d_ref, 16.0)
    double b = 16.0;
    const double need_b = p.R_out + d_ref;
    while (b < need_b) b *= 2.0;
    p.B_root = (cfg.broot_override > 0.0) ? cfg.broot_override : b;

    // Auto-select coarse/fine isolation grid levels:
    //   disk:     h_coarse ~= 0.085*d, h_fine ~= 0.042*d (2D, lt=0)
    //   oriented: h_coarse ~= 0.045*d, h_fine ~= 0.022*d (3D, lt=5->6)
    const double S_root = 2.0 * p.B_root;
    const double h_target = is_disk ? (0.085 * d_ref) : (0.048 * d_ref);
    int l_auto = 8;
    while (l_auto < 13 && (S_root * std::ldexp(1.0, -l_auto)) > h_target) ++l_auto;
    const int lc = (cfg.iso_lxy_coarse > 0) ? cfg.iso_lxy_coarse : l_auto;
    const int lf = (cfg.iso_lxy_fine > 0) ? cfg.iso_lxy_fine : std::min(16, l_auto + 1);
    p.iso_lxy_coarse = static_cast<uint8_t>(lc);
    p.iso_lt_coarse  = static_cast<uint8_t>(cfg.iso_lt_coarse);
    p.iso_lxy_fine   = static_cast<uint8_t>(lf);
    p.iso_lt_fine    = static_cast<uint8_t>(cfg.iso_lt_fine);
    p.max_cover_depth = static_cast<uint8_t>(cfg.max_cover_depth);
    p.fin_max_steps   = cfg.fin_max_steps;
    p.enable_stage3   = static_cast<uint8_t>(cfg.enable_stage3);
    p.enable_finisher = static_cast<uint8_t>(cfg.enable_finisher);
    uint8_t ang_shift = 0u;
    double sr = p.B_root;
    while (ang_shift < 12u && sr > d_ref) { sr *= 0.5; ++ang_shift; }
    p.fin_ang_shift = ang_shift;
    return p;
}

struct ArmSummaryStats {
    uint64_t n = 0;
    uint64_t n_direct = 0;
    uint64_t n_isolated_only = 0;
    uint64_t n_finished = 0;
    uint64_t n_unsealed = 0;
    uint64_t n_sealed_total = 0;
    uint64_t n_iso_fine = 0;

    uint64_t sum_arrivals = 0;
    uint64_t sum_acc_p1 = 0;
    uint64_t sum_rej_p1 = 0;
    uint64_t sum_unc_p1 = 0;
    uint64_t sum_fin_thin = 0;
    uint64_t sum_fin_prop = 0;
    uint64_t sum_fin_acc = 0;
    uint64_t sum_n_A_in_W = 0;
    uint64_t sum_n_U_in_W = 0;

    double mean_L_int = 0.0, mean_U_int = 0.0;
    double mean_X_lo = 0.0, mean_X_hi = 0.0, mean_X_mid = 0.0;
    double se_X_mid = 0.0, var_X_mid = 0.0;
    double mean_causal_width_int = 0.0;
    double mean_causal_width_X = 0.0;
    double mean_area_width_X = 0.0;
    double mean_direct_leaves = 0.0;
    double mean_iso_tiles = 0.0;
    double mean_iso_active = 0.0;
    uint32_t union_flags = 0u;
    uint64_t flag_counts[20] = {};
};

ArmSummaryStats summarize_arms(const std::vector<MoatGenArmRecord>& recs) {
    ArmSummaryStats s{};
    s.n = recs.size();
    if (s.n == 0) return s;

    double sum_L = 0.0, sum_U = 0.0, sum_Xlo = 0.0, sum_Xhi = 0.0, sum_Xmid = 0.0;
    double sum_cwid_X = 0.0, sum_awid_X = 0.0;
    double sum_dleaves = 0.0, sum_itiles = 0.0, sum_iact = 0.0;

    for (const auto& r : recs) {
        const auto st = static_cast<SealStatus>(r.status);
        if (st == SealStatus::DIRECT_STRICT) { ++s.n_direct; ++s.n_sealed_total; }
        else if (st == SealStatus::FINISHED_STRICT) { ++s.n_finished; ++s.n_sealed_total; }
        else if (st == SealStatus::ISOLATED_ACTIVE) { ++s.n_isolated_only; }
        else { ++s.n_unsealed; }
        if (r.iso_used_fine) ++s.n_iso_fine;

        s.sum_arrivals += r.n_arrivals;
        s.sum_acc_p1   += r.n_acc_p1;
        s.sum_rej_p1   += r.n_rej_p1;
        s.sum_unc_p1   += r.n_unc_p1;
        s.sum_fin_thin += r.n_fin_thin_steps;
        s.sum_fin_prop += r.n_fin_proposals;
        s.sum_fin_acc  += r.n_fin_acc;
        s.sum_n_A_in_W += r.n_A_in_W;
        s.sum_n_U_in_W += r.n_U_in_W;

        sum_L    += static_cast<double>(r.L_int);
        sum_U    += static_cast<double>(r.U_int);
        sum_Xlo  += r.X_lo;
        sum_Xhi  += r.X_hi;
        const double xm = 0.5 * (r.X_lo + r.X_hi);
        sum_Xmid += xm;

        const double tot_w = r.X_hi - r.X_lo;
        if (r.L_int == r.U_int) {
            sum_awid_X += tot_w;
        } else {
            sum_cwid_X += tot_w;
        }
        sum_dleaves += static_cast<double>(r.direct_leaves);
        sum_itiles  += static_cast<double>(r.iso_tiles_exp);
        sum_iact    += static_cast<double>(r.iso_active_init);

        s.union_flags |= r.flags;
        for (int b = 0; b < 20; ++b) {
            if (r.flags & (1u << b)) ++s.flag_counts[b];
        }
    }

    const double dn = static_cast<double>(s.n);
    s.mean_L_int = sum_L / dn;
    s.mean_U_int = sum_U / dn;
    s.mean_X_lo  = sum_Xlo / dn;
    s.mean_X_hi  = sum_Xhi / dn;
    s.mean_X_mid = sum_Xmid / dn;
    s.mean_causal_width_int = (sum_U - sum_L) / dn;
    s.mean_causal_width_X   = sum_cwid_X / dn;
    s.mean_area_width_X     = sum_awid_X / dn;
    s.mean_direct_leaves    = sum_dleaves / dn;
    s.mean_iso_tiles        = sum_itiles / dn;
    s.mean_iso_active       = sum_iact / dn;

    if (s.n > 1) {
        double ss = 0.0;
        for (const auto& r : recs) {
            const double d = 0.5 * (r.X_lo + r.X_hi) - s.mean_X_mid;
            ss += d * d;
        }
        s.var_X_mid = ss / static_cast<double>(s.n - 1);
        s.se_X_mid  = std::sqrt(s.var_X_mid / dn);
    }
    return s;
}

std::string arm_stats_to_json(const ArmSummaryStats& s, const Shape2D& sh, const ShapeCertMeta& meta, double delta_half) {
    std::ostringstream oss;
    oss << std::setprecision(15);
    const double dn = (s.n > 0) ? static_cast<double>(s.n) : 1.0;
    oss << "{"
        << "\"shape\": \"" << sh.name << "\", "
        << "\"shape_sha256\": \"" << meta.shape_sha256 << "\", "
        << "\"mode\": " << static_cast<int>(sh.mode) << ", "
        << "\"r_max_cert\": " << meta.r_max_cert << ", "
        << "\"r_in_cert\": " << meta.r_in_cert << ", "
        << "\"area_lo\": " << meta.area_lo << ", "
        << "\"area_hi\": " << meta.area_hi << ", "
        << "\"delta_half\": " << delta_half << ", "
        << "\"n\": " << s.n << ", "
        << "\"DIRECT_STRICT\": " << s.n_direct << ", "
        << "\"ISOLATED_ACTIVE\": " << s.n_isolated_only << ", "
        << "\"FINISHED_STRICT\": " << s.n_finished << ", "
        << "\"UNSEALED_SAFE_INTERVAL\": " << s.n_unsealed << ", "
        << "\"sealed_total\": " << s.n_sealed_total << ", "
        << "\"sealed_rate\": " << (static_cast<double>(s.n_sealed_total) / dn) << ", "
        << "\"direct_rate\": " << (static_cast<double>(s.n_direct) / dn) << ", "
        << "\"finished_rate\": " << (static_cast<double>(s.n_finished) / dn) << ", "
        << "\"iso_used_fine\": " << s.n_iso_fine << ", "
        << "\"mean_arrivals\": " << (static_cast<double>(s.sum_arrivals) / dn) << ", "
        << "\"mean_acc_p1\": " << (static_cast<double>(s.sum_acc_p1) / dn) << ", "
        << "\"mean_unc_p1\": " << (static_cast<double>(s.sum_unc_p1) / dn) << ", "
        << "\"mean_n_A_in_W\": " << (static_cast<double>(s.sum_n_A_in_W) / dn) << ", "
        << "\"mean_n_U_in_W\": " << (static_cast<double>(s.sum_n_U_in_W) / dn) << ", "
        << "\"sum_fin_thin_steps\": " << s.sum_fin_thin << ", "
        << "\"sum_fin_proposals\": " << s.sum_fin_prop << ", "
        << "\"sum_fin_acc\": " << s.sum_fin_acc << ", "
        << "\"mean_L_int\": " << s.mean_L_int << ", "
        << "\"mean_U_int\": " << s.mean_U_int << ", "
        << "\"mean_X_lo\": " << s.mean_X_lo << ", "
        << "\"mean_X_hi\": " << s.mean_X_hi << ", "
        << "\"mean_X_mid\": " << s.mean_X_mid << ", "
        << "\"se_X_mid\": " << json_opt_double(s.n > 1, s.se_X_mid) << ", "
        << "\"var_X_mid\": " << json_opt_double(s.n > 1, s.var_X_mid) << ", "
        << "\"mean_causal_width_int\": " << s.mean_causal_width_int << ", "
        << "\"mean_causal_width_X\": " << s.mean_causal_width_X << ", "
        << "\"mean_area_width_X\": " << s.mean_area_width_X << ", "
        << "\"mean_direct_leaves\": " << s.mean_direct_leaves << ", "
        << "\"mean_iso_tiles\": " << s.mean_iso_tiles << ", "
        << "\"mean_iso_active\": " << s.mean_iso_active << ", "
        << "\"union_flags\": " << s.union_flags << ", "
        << "\"flag_counts\": [";
    for (int b = 0; b < 20; ++b) {
        if (b > 0) oss << ", ";
        oss << s.flag_counts[b];
    }
    oss << "]}";
    return oss.str();
}

void print_arm_summary(const char* tag, const ArmSummaryStats& s) {
    const double dn = (s.n > 0) ? static_cast<double>(s.n) : 1.0;
    std::printf(
        "[%s] n=%llu | SEALED=%llu (%.2f%%) [DIRECT=%llu (%.2f%%), FINISHED=%llu (%.2f%%), ISO_ONLY=%llu, UNSEALED=%llu]\n"
        "      X=[%.6f, %.6f] (mid=%.6f +/- %.6f) | causal_w_int=%.4f | area_w_X=%.3e | mean_A(W)=%.2f mean_U(W)=%.4f\n"
        "      mean_arr=%.1f mean_A=%.1f mean_U=%.1f | fin_acc=%llu fin_prop=%llu | iso_fine=%llu flags=0x%x\n",
        tag,
        static_cast<unsigned long long>(s.n),
        static_cast<unsigned long long>(s.n_sealed_total), 100.0 * s.n_sealed_total / dn,
        static_cast<unsigned long long>(s.n_direct), 100.0 * s.n_direct / dn,
        static_cast<unsigned long long>(s.n_finished), 100.0 * s.n_finished / dn,
        static_cast<unsigned long long>(s.n_isolated_only),
        static_cast<unsigned long long>(s.n_unsealed),
        s.mean_X_lo, s.mean_X_hi, s.mean_X_mid, s.se_X_mid,
        s.mean_causal_width_int, s.mean_area_width_X,
        static_cast<double>(s.sum_n_A_in_W) / dn, static_cast<double>(s.sum_n_U_in_W) / dn,
        static_cast<double>(s.sum_arrivals) / dn,
        static_cast<double>(s.sum_acc_p1) / dn,
        static_cast<double>(s.sum_unc_p1) / dn,
        static_cast<unsigned long long>(s.sum_fin_acc),
        static_cast<unsigned long long>(s.sum_fin_prop),
        static_cast<unsigned long long>(s.n_iso_fine),
        s.union_flags
    );
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliConfig cfg = parse_args(argc, argv);

        // Runtime rounding-mode self-check at startup
        {
            rsa_iv::FpuRoundUpGuard g;
            if (!rsa_iv::verify_round_up_active()) {
                throw std::runtime_error("Host FE_UPWARD / DAZ=0 / FTZ=0 verification failed!");
            }
        }

        ShapeCertMeta meta_a{}, meta_b{};
        const Shape2D sh_a = host_shapes::load_shape_spec(cfg.shape_a, &meta_a);
        Shape2D sh_b{};
        const bool is_pair = (cfg.mode == "pair");
        if (is_pair) {
            sh_b = host_shapes::load_shape_spec(cfg.shape_b, &meta_b);
        }

        const double max_rmax = is_pair ? std::max(meta_a.r_max_cert, meta_b.r_max_cert) : meta_a.r_max_cert;
        const double d_ref = 2.0 * max_rmax;
        const bool is_disk_both = (sh_a.is_centered_disk != 0) && (!is_pair || sh_b.is_centered_disk != 0);
        const MoatGenParams params = build_params(cfg, d_ref, is_disk_both);

        std::printf(
            "=== moat_general_cpu (%s) ===\n"
            "shape_a=%s (r_max=%.6f, r_in=%.6f, area=[%.12f, %.12f])\n",
            cfg.mode.c_str(), sh_a.name, meta_a.r_max_cert, meta_a.r_in_cert, meta_a.area_lo, meta_a.area_hi
        );
        if (is_pair) {
            std::printf(
                "shape_b=%s (r_max=%.6f, r_in=%.6f, area=[%.12f, %.12f], delta_half_b=%.12g)\n",
                sh_b.name, meta_b.r_max_cert, meta_b.r_in_cert, meta_b.area_lo, meta_b.area_hi, params.delta_half_b
            );
        }
        std::printf(
            "d=%.6f | R_W=%.6f (%.2fd) | R_out=%.6f (buf=%.2fd) | T_1=%.6f (T1*d^2=%.2f) | B_root=%.1f | iso=(%u,%u)->(%u,%u) | n=%llu threads=%d\n",
            d_ref, params.R_W, params.R_W / d_ref, params.R_out, (params.R_out - params.R_W) / d_ref,
            params.T_1, params.T_1 * d_ref * d_ref, params.B_root,
            params.iso_lxy_coarse, params.iso_lt_coarse, params.iso_lxy_fine, params.iso_lt_fine,
            static_cast<unsigned long long>(cfg.n_samples), cfg.threads
        );

        const bool want_export = !cfg.export_certs.empty();
        const uint64_t n_export = want_export ? std::min(cfg.n_samples, cfg.export_max) : 0ULL;

        std::vector<MoatGenArmRecord> recs_a(cfg.n_samples);
        std::vector<MoatGenArmRecord> recs_b(is_pair ? cfg.n_samples : 0ULL);
        std::vector<MoatGenPairRecord> precs(is_pair ? cfg.n_samples : 0ULL);
        std::vector<AuditReceiptArm> audits_single(is_pair ? 0ULL : n_export);
        std::vector<AuditReceiptPair> audits_pair(is_pair ? n_export : 0ULL);

        std::atomic<uint64_t> next_idx{0ULL};
        const auto t0 = std::chrono::steady_clock::now();

        auto worker = [&]() {
            if (!is_pair) {
                auto sc = std::make_unique<SingleRealizationScratch>();
                while (true) {
                    const uint64_t i = next_idx.fetch_add(1ULL, std::memory_order_relaxed);
                    if (i >= cfg.n_samples) break;
                    AuditReceiptArm* au = (i < n_export) ? &audits_single[i] : nullptr;
                    recs_a[i] = run_single_realization(cfg.start_id + i, params, sh_a, meta_a, sc.get(), au);
                }
            } else {
                auto sc = std::make_unique<PairRealizationScratch>();
                while (true) {
                    const uint64_t i = next_idx.fetch_add(1ULL, std::memory_order_relaxed);
                    if (i >= cfg.n_samples) break;
                    AuditReceiptPair* au = (i < n_export) ? &audits_pair[i] : nullptr;
                    const MoatGenPairRecord pr = run_paired_realization(
                        cfg.start_id + i, params, sh_a, meta_a, sh_b, meta_b, sc.get(), au);
                    precs[i]  = pr;
                    recs_a[i] = pr.arm_a;
                    recs_b[i] = pr.arm_b;
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(cfg.threads));
        for (int t = 0; t < cfg.threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        const auto t1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double wall_s  = std::max(1e-9, wall_ms * 1e-3);

        const ArmSummaryStats sa = summarize_arms(recs_a);
        print_arm_summary(is_pair ? "ARM_A" : "SINGLE", sa);

        ArmSummaryStats sb{};
        double diff_lo_mean = 0.0, diff_hi_mean = 0.0, diff_mid_mean = 0.0;
        double diff_lo_var = 0.0, diff_lo_se = 0.0;
        double diff_hi_var = 0.0, diff_hi_se = 0.0;
        double diff_var = 0.0, diff_se = 0.0, vr_ratio = 0.0;
        double vr_ratio_sealed_only = 0.0;
        bool has_vr = false, has_vr_sealed = false;
        std::string vr_note = "insufficient_sealed_pairs";
        double cov_mid = 0.0;
        uint64_t both_sealed = 0;
        if (is_pair) {
            sb = summarize_arms(recs_b);
            print_arm_summary("ARM_B", sb);
            const double dn = static_cast<double>(cfg.n_samples);
            double slo = 0.0, shi = 0.0, smid = 0.0;
            double s_a_sealed = 0.0, s_b_sealed = 0.0, s_d_sealed = 0.0;
            for (const auto& pr : precs) {
                slo += pr.diff_lo;
                shi += pr.diff_hi;
                smid += 0.5 * (pr.diff_lo + pr.diff_hi);
                const bool ok_a = (pr.arm_a.status == static_cast<uint8_t>(SealStatus::DIRECT_STRICT) ||
                                   pr.arm_a.status == static_cast<uint8_t>(SealStatus::FINISHED_STRICT));
                const bool ok_b = (pr.arm_b.status == static_cast<uint8_t>(SealStatus::DIRECT_STRICT) ||
                                   pr.arm_b.status == static_cast<uint8_t>(SealStatus::FINISHED_STRICT));
                if (ok_a && ok_b) {
                    ++both_sealed;
                    const double xa = 0.5 * (pr.arm_a.X_lo + pr.arm_a.X_hi);
                    const double xb = 0.5 * (pr.arm_b.X_lo + pr.arm_b.X_hi);
                    s_a_sealed += xa;
                    s_b_sealed += xb;
                    s_d_sealed += (xa - xb);
                }
            }
            diff_lo_mean  = slo / dn;
            diff_hi_mean  = shi / dn;
            diff_mid_mean = smid / dn;
            if (cfg.n_samples > 1) {
                double ss_lo = 0.0, ss_hi = 0.0, ss_mid = 0.0, ss_cov = 0.0;
                for (const auto& pr : precs) {
                    const double dl = pr.diff_lo - diff_lo_mean;
                    const double dh = pr.diff_hi - diff_hi_mean;
                    const double dm = 0.5 * (pr.diff_lo + pr.diff_hi) - diff_mid_mean;
                    const double da = 0.5 * (pr.arm_a.X_lo + pr.arm_a.X_hi) - sa.mean_X_mid;
                    const double db = 0.5 * (pr.arm_b.X_lo + pr.arm_b.X_hi) - sb.mean_X_mid;
                    ss_lo  += dl * dl;
                    ss_hi  += dh * dh;
                    ss_mid += dm * dm;
                    ss_cov += da * db;
                }
                const double denom = static_cast<double>(cfg.n_samples - 1);
                diff_lo_var = ss_lo / denom;
                diff_hi_var = ss_hi / denom;
                diff_var    = ss_mid / denom;
                cov_mid     = ss_cov / denom;
                diff_lo_se  = std::sqrt(diff_lo_var / dn);
                diff_hi_se  = std::sqrt(diff_hi_var / dn);
                diff_se     = std::sqrt(diff_var / dn);
                const double indep_var = sa.var_X_mid + sb.var_X_mid;
                if (diff_var > 1e-18) {
                    has_vr = true;
                    vr_ratio = indep_var / diff_var;
                }
            }
            if (both_sealed > 1) {
                const double ds = static_cast<double>(both_sealed);
                const double ma = s_a_sealed / ds, mb = s_b_sealed / ds, md = s_d_sealed / ds;
                double ssa = 0.0, ssb = 0.0, ssd = 0.0;
                for (const auto& pr : precs) {
                    const bool ok_a = (pr.arm_a.status == static_cast<uint8_t>(SealStatus::DIRECT_STRICT) ||
                                       pr.arm_a.status == static_cast<uint8_t>(SealStatus::FINISHED_STRICT));
                    const bool ok_b = (pr.arm_b.status == static_cast<uint8_t>(SealStatus::DIRECT_STRICT) ||
                                       pr.arm_b.status == static_cast<uint8_t>(SealStatus::FINISHED_STRICT));
                    if (!(ok_a && ok_b)) continue;
                    const double xa = 0.5 * (pr.arm_a.X_lo + pr.arm_a.X_hi);
                    const double xb = 0.5 * (pr.arm_b.X_lo + pr.arm_b.X_hi);
                    ssa += (xa - ma) * (xa - ma);
                    ssb += (xb - mb) * (xb - mb);
                    ssd += ((xa - xb) - md) * ((xa - xb) - md);
                }
                if (ssd > 1e-18) {
                    has_vr_sealed = true;
                    vr_ratio_sealed_only = (ssa + ssb) / ssd;
                    vr_note = "ok";
                } else if ((ssa + ssb) > 1e-18) {
                    vr_note = "zero_diff_variance_exact_match";
                } else {
                    vr_note = "zero_arm_and_diff_variance";
                }
            }
            if (cfg.n_samples > 1) {
                std::printf(
                    "[PAIR]  both_sealed=%llu/%llu (%.2f%%) | diff_lo=%.6f+/-%.6f | diff_hi=%.6f+/-%.6f | "
                    "ci95=[%.6f, %.6f] | VR_sealed=%s\n",
                    static_cast<unsigned long long>(both_sealed),
                    static_cast<unsigned long long>(cfg.n_samples),
                    100.0 * static_cast<double>(both_sealed) / dn,
                    diff_lo_mean, diff_lo_se, diff_hi_mean, diff_hi_se,
                    diff_lo_mean - 1.96 * diff_lo_se, diff_hi_mean + 1.96 * diff_hi_se,
                    has_vr_sealed ? (std::to_string(vr_ratio_sealed_only) + "x").c_str() : vr_note.c_str()
                );
            } else {
                std::printf(
                    "[PAIR]  both_sealed=%llu/%llu (%.2f%%) | diff=[%.6f, %.6f] | SE=N/A (n<2) | VR_sealed=%s\n",
                    static_cast<unsigned long long>(both_sealed),
                    static_cast<unsigned long long>(cfg.n_samples),
                    100.0 * static_cast<double>(both_sealed) / dn,
                    diff_lo_mean, diff_hi_mean, vr_note.c_str()
                );
            }
        }

        const uint64_t total_gross_prop = sa.sum_arrivals + sa.sum_fin_prop +
                                          (is_pair ? (sb.sum_arrivals + sb.sum_fin_prop) : 0ULL);
        const uint64_t total_acc_moves  = sa.sum_acc_p1 + sa.sum_fin_acc +
                                          (is_pair ? (sb.sum_acc_p1 + sb.sum_fin_acc) : 0ULL);
        const double gross_prop_s = static_cast<double>(total_gross_prop) / wall_s;
        const double acc_moves_s  = static_cast<double>(total_acc_moves) / wall_s;
        const double units_s      = static_cast<double>(cfg.n_samples) / wall_s;
        std::printf(
            "[PERF]  wall_ms=%.2f | %.2f %s/s | gross_proposals/s=%.3e | accepted_moves/s=%.3e\n",
            wall_ms, units_s, is_pair ? "pairs" : "realizations", gross_prop_s, acc_moves_s
        );

        std::string cert_sha = "";
        if (want_export) {
            CertFileWriter cw;
            cw.write_header(params, is_pair ? 1u : 0u, static_cast<uint32_t>(n_export),
                            sh_a, meta_a, is_pair ? &sh_b : nullptr, is_pair ? &meta_b : nullptr);
            if (!is_pair) {
                for (uint64_t i = 0; i < n_export; ++i) cw.write_arm(audits_single[i]);
            } else {
                for (uint64_t i = 0; i < n_export; ++i) cw.write_pair(audits_pair[i]);
            }
            cert_sha = cw.flush_to_file(cfg.export_certs);
            std::printf("[CERT]  exported %llu receipts -> %s (sha256=%s)\n",
                        static_cast<unsigned long long>(n_export), cfg.export_certs.c_str(), cert_sha.c_str());
        }

        if (!cfg.out_pairs.empty()) {
            std::ofstream pfs(cfg.out_pairs);
            if (!pfs) throw std::runtime_error("Cannot open --out-pairs: " + cfg.out_pairs);
            pfs << std::setprecision(17);
            pfs << "# mode=" << cfg.mode << " seed_base=" << params.seed_base
                << " start_id=" << cfg.start_id << " n_samples=" << cfg.n_samples
                << " shape_a=" << sh_a.name << " shape_b=" << (is_pair ? sh_b.name : "")
                << " delta_half_a=" << params.delta_half_a << " delta_half_b=" << params.delta_half_b
                << " R_W=" << params.R_W << " R_out=" << params.R_out << " T_1=" << params.T_1 << "\n";
            if (!is_pair) {
                pfs << "pair_id,status_a,L_a,U_a,n_A_W_a,n_U_W_a,X_a_lo,X_a_hi,flags_a,digest_a\n";
                for (const auto& r : recs_a) {
                    pfs << r.pair_id << "," << unsigned(r.status) << "," << r.L_int << "," << r.U_int << ","
                        << r.n_A_in_W << "," << r.n_U_in_W << "," << r.X_lo << "," << r.X_hi << ","
                        << r.flags << "," << r.witness_digest << "\n";
                }
            } else {
                pfs << "pair_id,status_a,status_b,L_a,U_a,L_b,U_b,n_A_W_a,n_A_W_b,X_a_lo,X_a_hi,X_b_lo,X_b_hi,diff_lo,diff_hi,flags_a,flags_b\n";
                for (const auto& pr : precs) {
                    pfs << pr.pair_id << "," << unsigned(pr.arm_a.status) << "," << unsigned(pr.arm_b.status) << ","
                        << pr.arm_a.L_int << "," << pr.arm_a.U_int << "," << pr.arm_b.L_int << "," << pr.arm_b.U_int << ","
                        << pr.arm_a.n_A_in_W << "," << pr.arm_b.n_A_in_W << ","
                        << pr.arm_a.X_lo << "," << pr.arm_a.X_hi << "," << pr.arm_b.X_lo << "," << pr.arm_b.X_hi << ","
                        << pr.diff_lo << "," << pr.diff_hi << "," << pr.arm_a.flags << "," << pr.arm_b.flags << "\n";
                }
            }
        }

        if (!cfg.out_json.empty()) {
            std::ofstream ofs(cfg.out_json);
            if (!ofs) throw std::runtime_error("Cannot open --out-json: " + cfg.out_json);
            ofs << std::setprecision(15);
            const uint64_t end_id_inc = (cfg.n_samples > 0ULL) ? (cfg.start_id + cfg.n_samples - 1ULL) : cfg.start_id;
            ofs << "{\n"
                << "  \"engine\": \"moat_general_cpu\",\n"
                << "  \"mode\": \"" << cfg.mode << "\",\n"
                << "  \"threads\": " << cfg.threads << ",\n"
                << "  \"seed_base\": " << params.seed_base << ",\n"
                << "  \"start_id\": " << cfg.start_id << ",\n"
                << "  \"end_id_inclusive\": " << end_id_inc << ",\n"
                << "  \"n_samples\": " << cfg.n_samples << ",\n"
                << "  \"d_ref\": " << d_ref << ",\n"
                << "  \"params\": {\n"
                << "    \"R_W\": " << params.R_W << ",\n"
                << "    \"R_out\": " << params.R_out << ",\n"
                << "    \"T_1\": " << params.T_1 << ",\n"
                << "    \"rw_mult\": " << (params.R_W / d_ref) << ",\n"
                << "    \"buf_mult\": " << ((params.R_out - params.R_W) / d_ref) << ",\n"
                << "    \"t1_d2\": " << (params.T_1 * d_ref * d_ref) << ",\n"
                << "    \"tile_size\": " << params.tile_size << ",\n"
                << "    \"slab_dt\": " << params.slab_dt << ",\n"
                << "    \"B_root\": " << params.B_root << ",\n"
                << "    \"iso_lxy_coarse\": " << static_cast<int>(params.iso_lxy_coarse) << ",\n"
                << "    \"iso_lt_coarse\": " << static_cast<int>(params.iso_lt_coarse) << ",\n"
                << "    \"iso_lxy_fine\": " << static_cast<int>(params.iso_lxy_fine) << ",\n"
                << "    \"iso_lt_fine\": " << static_cast<int>(params.iso_lt_fine) << ",\n"
                << "    \"fin_ang_shift\": " << static_cast<int>(params.fin_ang_shift) << "\n"
                << "  },\n"
                << "  \"perf\": {\n"
                << "    \"wall_ms\": " << wall_ms << ",\n"
                << "    \"units_per_sec\": " << units_s << ",\n"
                << "    \"gross_proposals\": " << total_gross_prop << ",\n"
                << "    \"accepted_moves\": " << total_acc_moves << ",\n"
                << "    \"gross_proposals_per_sec\": " << gross_prop_s << ",\n"
                << "    \"accepted_moves_per_sec\": " << acc_moves_s << "\n"
                << "  },\n"
                << "  \"cert_file\": \"" << cfg.export_certs << "\",\n"
                << "  \"cert_exported\": " << n_export << ",\n"
                << "  \"cert_sha256\": \"" << cert_sha << "\",\n"
                << "  \"out_pairs_file\": \"" << cfg.out_pairs << "\",\n"
                << "  \"arm_a\": " << arm_stats_to_json(sa, sh_a, meta_a, params.delta_half_a);
            if (is_pair) {
                const bool has_se = (cfg.n_samples > 1ULL);
                ofs << ",\n  \"arm_b\": " << arm_stats_to_json(sb, sh_b, meta_b, params.delta_half_b)
                    << ",\n  \"pair\": {\n"
                    << "    \"both_sealed\": " << both_sealed << ",\n"
                    << "    \"both_sealed_rate\": " << (static_cast<double>(both_sealed) / static_cast<double>(cfg.n_samples)) << ",\n"
                    << "    \"all_pairs_sealed\": " << (both_sealed == cfg.n_samples ? "true" : "false") << ",\n"
                    << "    \"diff_lo_mean\": " << diff_lo_mean << ",\n"
                    << "    \"diff_lo_var\": " << json_opt_double(has_se, diff_lo_var) << ",\n"
                    << "    \"diff_lo_se\": " << json_opt_double(has_se, diff_lo_se) << ",\n"
                    << "    \"diff_hi_mean\": " << diff_hi_mean << ",\n"
                    << "    \"diff_hi_var\": " << json_opt_double(has_se, diff_hi_var) << ",\n"
                    << "    \"diff_hi_se\": " << json_opt_double(has_se, diff_hi_se) << ",\n"
                    << "    \"ci95_conservative_lo\": " << json_opt_double(has_se, diff_lo_mean - 1.96 * diff_lo_se) << ",\n"
                    << "    \"ci95_conservative_hi\": " << json_opt_double(has_se, diff_hi_mean + 1.96 * diff_hi_se) << ",\n"
                    << "    \"diff_mid_mean\": " << diff_mid_mean << ",\n"
                    << "    \"diff_var\": " << json_opt_double(has_se, diff_var) << ",\n"
                    << "    \"diff_se\": " << json_opt_double(has_se, diff_se) << ",\n"
                    << "    \"cov_mid\": " << json_opt_double(has_se, cov_mid) << ",\n"
                    << "    \"vr_ratio\": " << json_opt_double(has_vr, vr_ratio) << ",\n"
                    << "    \"vr_ratio_sealed_only\": " << json_opt_double(has_vr_sealed, vr_ratio_sealed_only) << ",\n"
                    << "    \"vr_note\": \"" << vr_note << "\"\n"
                    << "  }\n";
            } else {
                ofs << "\n";
            }
            ofs << "}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
