// Independent local RSA trials on one or more CUDA devices.
#if defined(MG_MOCK_CUDA)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
struct dim3 { unsigned x, y, z; };
static const dim3 blockIdx{0,0,0}, blockDim{1,1,1}, threadIdx{0,0,0};
#if defined(__CUDA_ARCH__)
// Minimal PTX intrinsic mocks ONLY for local g++ -D__CUDA_ARCH__=700 device-pass check
inline int __ffs(int x) { return __builtin_ffs(x); }
inline uint32_t __umulhi(uint32_t a, uint32_t b) { return static_cast<uint32_t>((uint64_t(a) * b) >> 32); }
inline uint64_t __umul64hi(uint64_t a, uint64_t b) { return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64); }
inline long long __double_as_longlong(double x) { long long r; std::memcpy(&r, &x, 8); return r; }
inline double __longlong_as_double(long long x) { double r; std::memcpy(&r, &x, 8); return r; }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dadd_ru(double a, double b) { return a + b; }
inline double __dadd_rd(double a, double b) { return a + b; }
inline double __dsub_rn(double a, double b) { return a - b; }
inline double __dsub_ru(double a, double b) { return a - b; }
inline double __dsub_rd(double a, double b) { return a - b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __dmul_ru(double a, double b) { return a * b; }
inline double __dmul_rd(double a, double b) { return a * b; }
inline double __ddiv_rn(double a, double b) { return a / b; }
inline double __ddiv_ru(double a, double b) { return a / b; }
inline double __ddiv_rd(double a, double b) { return a / b; }
inline double __dsqrt_rn(double a) { return std::sqrt(a); }
inline double __dsqrt_ru(double a) { return std::sqrt(a); }
inline double __dsqrt_rd(double a) { return std::sqrt(a); }
inline double __fma_rn(double a, double b, double c) { return a * b + c; }
inline double __fma_ru(double a, double b, double c) { return a * b + c; }
inline double __fma_rd(double a, double b, double c) { return a * b + c; }
#else
using cudaError_t = int;
using cudaEvent_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToHost = 2;
inline const char* cudaGetErrorString(cudaError_t) { return "mock"; }
inline cudaError_t cudaGetDeviceCount(int* c) { *c = 0; return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 0; *t = 0; return 0; }
inline cudaError_t cudaMalloc(void**, size_t) { return 0; }
inline cudaError_t cudaFree(void*) { return 0; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, int) { return 0; }
template<typename T>
inline cudaError_t cudaMemcpyToSymbol(const T&, const void*, size_t) { return 0; }
inline cudaError_t cudaDeviceSynchronize() { return 0; }
inline cudaError_t cudaGetLastError() { return 0; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return 0; }
#endif
#else
#include <cuda_runtime.h>
#endif

#include "moat_general_engine.cuh"

namespace moat_gen {

// Read-only constant memory shapes + certified metadata (total ~57.3 KB < 64 KB __constant__ limit!)
__constant__ rsa_voxel::Shape2D d_sh_a;
__constant__ ShapeCertMeta      d_meta_a;
__constant__ rsa_voxel::Shape2D d_sh_b;
__constant__ ShapeCertMeta      d_meta_b;

__global__ __launch_bounds__(64, 2) void moat_general_single_kernel(
    uint64_t start_pair_id,
    uint64_t count,
    MoatGenParams params,
    SingleRealizationScratch* scratch_pool,
    uint32_t n_slots,
    MoatGenArmRecord* out_recs
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_slots) return;
    SingleRealizationScratch* sc = &scratch_pool[tid];
    for (uint64_t i = static_cast<uint64_t>(tid); i < count; i += static_cast<uint64_t>(n_slots)) {
        out_recs[i] = run_single_realization(start_pair_id + i, params, d_sh_a, d_meta_a, sc);
    }
}

__global__ __launch_bounds__(64, 2) void moat_general_pair_kernel(
    uint64_t start_pair_id,
    uint64_t count,
    MoatGenParams params,
    PairRealizationScratch* scratch_pool,
    uint32_t n_slots,
    MoatGenPairRecord* out_recs
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_slots) return;
    PairRealizationScratch* sc = &scratch_pool[tid];
    for (uint64_t i = static_cast<uint64_t>(tid); i < count; i += static_cast<uint64_t>(n_slots)) {
        out_recs[i] = run_paired_realization(
            start_pair_id + i, params, d_sh_a, d_meta_a, d_sh_b, d_meta_b, sc);
    }
}

} // namespace moat_gen

// ============================================================================
// Strictly Host-Only CLI, Multi-GPU Orchestrator, Per-GPU Parity & I/O
// Completely excluded from CUDA device compilation pass (__CUDA_ARCH__)!
// ============================================================================
#if !defined(__CUDA_ARCH__)

#include "moat_general_cert_io.hpp"

#include <algorithm>
#include <bit>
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace moat_gen;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        const cudaError_t _err = (call);                                                          \
        if (_err != cudaSuccess) {                                                                \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +             \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_err)); \
        }                                                                                         \
    } while (0)

struct GpuCliConfig {
    std::string mode = "single";
    std::string shape_a = "disk";
    std::string shape_b = "";
    uint64_t    seed_base = MG_DEFAULT_SEED_BASE;
    uint64_t    start_id = 0ULL;
    uint64_t    n_samples = 4096ULL;
    int         gpus = 1;       // 0 = use all available GPUs
    uint32_t    slots_per_gpu = 0u; // 0 = auto from free VRAM
    int         block_size = 64;

    double rw_mult  = 1.0;
    double buf_mult = 7.5;
    double t1_d2    = 32.0;
    double rw_override    = -1.0;
    double rout_override  = -1.0;
    double t1_override    = -1.0;
    double broot_override = -1.0;

    double tile_size = 2.0;
    double slab_dt   = 1.0;
    double delta_half_a = 0.0;
    double delta_half_b = 0.0;

    int iso_lxy_coarse = -1;
    int iso_lt_coarse  = 5;
    int iso_lxy_fine   = -1;
    int iso_lt_fine    = 6;
    int max_cover_depth = 48;
    uint32_t fin_max_steps = 65536u;
    int enable_stage3 = 1;
    int enable_finisher = 1;

    std::string export_certs = "";
    uint64_t    export_max   = 128ULL;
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

GpuCliConfig parse_args(int argc, char** argv) {
    GpuCliConfig cfg;
    bool slots_set = false, iso_lxy_c_set = false, iso_lxy_f_set = false;
    uint64_t slots_u64 = 0ULL;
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
        else if (arg == "--gpus") cfg.gpus = parse_i32_strict(need(), arg);
        else if (arg == "--slots") { slots_u64 = parse_u64_strict(need(), arg); slots_set = true; }
        else if (arg == "--block-size") cfg.block_size = parse_i32_strict(need(), arg);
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
            std::cout << "Usage: moat_general_gpu --shape SPEC [--shape-b SPEC] [--delta-half-b f6_aligned|VAL]\n"
                      << "  [--n-samples N] [--start-id ID] [--gpus G] [--slots S] [--block-size 1..64]\n"
                      << "  [--rw-mult M] [--buf-mult B] [--t1-d2 T1D2]\n"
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
    // Strict batch ID overflow & device kernel/level bounds BEFORE narrowing!
    if ((cfg.n_samples - 1ULL) > (~uint64_t{0} - cfg.start_id)) {
        throw std::runtime_error("start_id + n_samples - 1 overflows uint64_t!");
    }
    if (!cfg.export_certs.empty() && cfg.export_max == 0ULL) {
        throw std::runtime_error("--export-max must be >= active GPU count when --export-certs is specified");
    }
    if (slots_set) {
        if (slots_u64 < 1ULL || slots_u64 > 65536ULL) {
            throw std::runtime_error("--slots must be in [1, 65536]");
        }
        cfg.slots_per_gpu = static_cast<uint32_t>(slots_u64);
    }
    if (fin_steps_u64 < 1ULL || fin_steps_u64 > 100000000ULL) {
        throw std::runtime_error("--fin-max-steps must be in [1, 100000000]");
    }
    cfg.fin_max_steps = static_cast<uint32_t>(fin_steps_u64);
    if (cfg.block_size < 1 || cfg.block_size > 64) {
        throw std::runtime_error("--block-size must be in [1, 64] (matches __launch_bounds__(64, 2))");
    }
    if ((iso_lxy_c_set && (cfg.iso_lxy_coarse < 1 || cfg.iso_lxy_coarse > 16)) ||
        (iso_lxy_f_set && (cfg.iso_lxy_fine < 1 || cfg.iso_lxy_fine > 16))) {
        throw std::runtime_error("--iso-lxy-{coarse,fine} must be in [1, 16] (or omitted)");
    }
    if (cfg.iso_lt_coarse < 0 || cfg.iso_lt_coarse > 14 || cfg.iso_lt_fine < 0 || cfg.iso_lt_fine > 14) {
        throw std::runtime_error("--iso-lt-{coarse,fine} must be in [0, 14]");
    }
    if (cfg.max_cover_depth < 1 || cfg.max_cover_depth > 60) {
        throw std::runtime_error("--max-cover-depth must be in [1, 60]");
    }
    return cfg;
}

MoatGenParams build_params(const GpuCliConfig& cfg, double d_ref, bool is_disk) {
    MoatGenParams p{};
    p.seed_base    = cfg.seed_base;
    p.R_W          = (cfg.rw_override   > 0.0) ? cfg.rw_override   : (cfg.rw_mult * d_ref);
    p.R_out        = (cfg.rout_override > 0.0) ? cfg.rout_override : (p.R_W + cfg.buf_mult * d_ref);
    p.T_1          = (cfg.t1_override   > 0.0) ? cfg.t1_override   : (cfg.t1_d2 / (d_ref * d_ref));
    p.tile_size    = cfg.tile_size;
    p.slab_dt      = cfg.slab_dt;
    p.delta_half_a = cfg.delta_half_a;
    p.delta_half_b = cfg.delta_half_b;

    double b = 16.0;
    const double need_b = p.R_out + d_ref;
    while (b < need_b) b *= 2.0;
    p.B_root = (cfg.broot_override > 0.0) ? cfg.broot_override : b;

    const double S_root = 2.0 * p.B_root;
    const double h_target = is_disk ? (0.085 * d_ref) : (0.048 * d_ref);
    int l_auto = 8;
    while (l_auto < 13 && (S_root * std::ldexp(1.0, -l_auto)) > h_target) ++l_auto;
    const int lc = (cfg.iso_lxy_coarse > 0) ? cfg.iso_lxy_coarse : l_auto;
    const int lf = (cfg.iso_lxy_fine > 0) ? cfg.iso_lxy_fine : std::min(16, l_auto + 1);
    p.iso_lxy_coarse  = static_cast<uint8_t>(lc);
    p.iso_lt_coarse   = static_cast<uint8_t>(cfg.iso_lt_coarse);
    p.iso_lxy_fine    = static_cast<uint8_t>(lf);
    p.iso_lt_fine     = static_cast<uint8_t>(cfg.iso_lt_fine);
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

// Full bit-exact comparison of EVERY field in MoatGenArmRecord including witness_digest!
bool arm_records_bit_equal(const MoatGenArmRecord& a, const MoatGenArmRecord& b) noexcept {
    return a.pair_id == b.pair_id &&
           a.status == b.status &&
           a.iso_used_fine == b.iso_used_fine &&
           a.arm_idx == b.arm_idx &&
           a.flags == b.flags &&
           a.n_arrivals == b.n_arrivals &&
           a.n_acc_p1 == b.n_acc_p1 &&
           a.n_rej_p1 == b.n_rej_p1 &&
           a.n_unc_p1 == b.n_unc_p1 &&
           a.n_A_in_W == b.n_A_in_W &&
           a.n_U_in_W == b.n_U_in_W &&
           a.n_fin_thin_steps == b.n_fin_thin_steps &&
           a.n_fin_proposals == b.n_fin_proposals &&
           a.n_fin_acc == b.n_fin_acc &&
           a.n_fin_acc_in_W == b.n_fin_acc_in_W &&
           a.L_int == b.L_int &&
           a.U_int == b.U_int &&
           std::bit_cast<uint64_t>(a.X_lo) == std::bit_cast<uint64_t>(b.X_lo) &&
           std::bit_cast<uint64_t>(a.X_hi) == std::bit_cast<uint64_t>(b.X_hi) &&
           a.direct_leaves == b.direct_leaves &&
           a.iso_tiles_exp == b.iso_tiles_exp &&
           a.iso_active_init == b.iso_active_init &&
           a.iso_moat_leaves == b.iso_moat_leaves &&
           a.iso_disjoint_surv == b.iso_disjoint_surv &&
           a.fin_ops_count == b.fin_ops_count &&
           a.witness_digest == b.witness_digest;
}

bool pair_records_bit_equal(const MoatGenPairRecord& a, const MoatGenPairRecord& b) noexcept {
    return a.pair_id == b.pair_id &&
           arm_records_bit_equal(a.arm_a, b.arm_a) &&
           arm_records_bit_equal(a.arm_b, b.arm_b) &&
           std::bit_cast<uint64_t>(a.diff_lo) == std::bit_cast<uint64_t>(b.diff_lo) &&
           std::bit_cast<uint64_t>(a.diff_hi) == std::bit_cast<uint64_t>(b.diff_hi);
}

struct GpuArmStats {
    uint64_t n = 0;
    uint64_t direct = 0, fin = 0, iso = 0, unsealed = 0, iso_fine = 0;
    uint64_t gross_prop = 0, acc_moves = 0;
    uint64_t sum_n_A_W = 0, sum_n_U_W = 0;
    double mean_X_lo = 0.0, mean_X_hi = 0.0, mean_X_mid = 0.0;
    double var_X_mid = 0.0, se_X_mid = 0.0;
    double mean_causal_width_int = 0.0;
    uint32_t union_flags = 0u;
    uint64_t flag_counts[20] = {};
};

GpuArmStats summarize_gpu_arms(const std::vector<MoatGenArmRecord>& v) {
    GpuArmStats s{};
    s.n = v.size();
    if (s.n == 0) return s;
    const double dn = static_cast<double>(s.n);
    double sxlo = 0.0, sxhi = 0.0, sxmid = 0.0, scw = 0.0;
    for (const auto& r : v) {
        const auto st = static_cast<SealStatus>(r.status);
        if (st == SealStatus::DIRECT_STRICT) ++s.direct;
        else if (st == SealStatus::FINISHED_STRICT) ++s.fin;
        else if (st == SealStatus::ISOLATED_ACTIVE) ++s.iso;
        else ++s.unsealed;
        if (r.iso_used_fine) ++s.iso_fine;
        s.gross_prop += r.n_arrivals + r.n_fin_proposals;
        s.acc_moves  += r.n_acc_p1 + r.n_fin_acc;
        s.sum_n_A_W  += r.n_A_in_W;
        s.sum_n_U_W  += r.n_U_in_W;
        sxlo  += r.X_lo;
        sxhi  += r.X_hi;
        sxmid += 0.5 * (r.X_lo + r.X_hi);
        scw   += static_cast<double>(r.U_int - r.L_int);
        s.union_flags |= r.flags;
        for (int b = 0; b < 20; ++b) {
            if (r.flags & (1u << b)) ++s.flag_counts[b];
        }
    }
    s.mean_X_lo  = sxlo / dn;
    s.mean_X_hi  = sxhi / dn;
    s.mean_X_mid = sxmid / dn;
    s.mean_causal_width_int = scw / dn;
    if (s.n > 1) {
        double ss = 0.0;
        for (const auto& r : v) {
            const double d = 0.5 * (r.X_lo + r.X_hi) - s.mean_X_mid;
            ss += d * d;
        }
        s.var_X_mid = ss / static_cast<double>(s.n - 1);
        s.se_X_mid  = std::sqrt(s.var_X_mid / dn);
    }
    return s;
}

std::string gpu_arm_json(const GpuArmStats& s, const Shape2D& sh, const ShapeCertMeta& meta, double dh) {
    const double dn = (s.n > 0) ? static_cast<double>(s.n) : 1.0;
    std::ostringstream oss;
    oss << std::setprecision(15)
        << "{"
        << "\"shape\": \"" << sh.name << "\", "
        << "\"shape_sha256\": \"" << meta.shape_sha256 << "\", "
        << "\"r_max_cert\": " << meta.r_max_cert << ", "
        << "\"r_in_cert\": " << meta.r_in_cert << ", "
        << "\"area_lo\": " << meta.area_lo << ", "
        << "\"area_hi\": " << meta.area_hi << ", "
        << "\"delta_half\": " << dh << ", "
        << "\"n\": " << s.n << ", "
        << "\"DIRECT_STRICT\": " << s.direct << ", "
        << "\"ISOLATED_ACTIVE\": " << s.iso << ", "
        << "\"FINISHED_STRICT\": " << s.fin << ", "
        << "\"UNSEALED_SAFE_INTERVAL\": " << s.unsealed << ", "
        << "\"sealed_total\": " << (s.direct + s.fin) << ", "
        << "\"sealed_rate\": " << (static_cast<double>(s.direct + s.fin) / dn) << ", "
        << "\"iso_used_fine\": " << s.iso_fine << ", "
        << "\"mean_n_A_in_W\": " << (static_cast<double>(s.sum_n_A_W) / dn) << ", "
        << "\"mean_n_U_in_W\": " << (static_cast<double>(s.sum_n_U_W) / dn) << ", "
        << "\"mean_X_lo\": " << s.mean_X_lo << ", "
        << "\"mean_X_hi\": " << s.mean_X_hi << ", "
        << "\"mean_X_mid\": " << s.mean_X_mid << ", "
        << "\"se_X_mid\": " << json_opt_double(s.n > 1, s.se_X_mid) << ", "
        << "\"var_X_mid\": " << json_opt_double(s.n > 1, s.var_X_mid) << ", "
        << "\"mean_causal_width_int\": " << s.mean_causal_width_int << ", "
        << "\"union_flags\": " << s.union_flags << ", "
        << "\"flag_counts\": [";
    for (int b = 0; b < 20; ++b) oss << (b ? "," : "") << s.flag_counts[b];
    oss << "]}";
    return oss.str();
}

} // namespace

int main(int argc, char** argv) {
    try {
        const GpuCliConfig cfg = parse_args(argc, argv);

        int dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count <= 0) throw std::runtime_error("No CUDA GPUs found!");
        const int n_gpus = (cfg.gpus > 0 && cfg.gpus < dev_count) ? cfg.gpus : dev_count;

        ShapeCertMeta meta_a{}, meta_b{};
        const Shape2D sh_a = host_shapes::load_shape_spec(cfg.shape_a, &meta_a);
        Shape2D sh_b{};
        const bool is_pair = (cfg.mode == "pair");
        if (is_pair) sh_b = host_shapes::load_shape_spec(cfg.shape_b, &meta_b);

        const double max_rmax = is_pair ? std::max(meta_a.r_max_cert, meta_b.r_max_cert) : meta_a.r_max_cert;
        const double d_ref = 2.0 * max_rmax;
        const bool is_disk_both = (sh_a.is_centered_disk != 0) && (!is_pair || sh_b.is_centered_disk != 0);
        const MoatGenParams params = build_params(cfg, d_ref, is_disk_both);
        if (!validate_params(params, max_rmax)) {
            throw std::runtime_error("Computed MoatGenParams failed validate_params()!");
        }

        std::vector<MoatGenArmRecord> recs_a(cfg.n_samples);
        std::vector<MoatGenArmRecord> recs_b(is_pair ? cfg.n_samples : 0ULL);
        std::vector<MoatGenPairRecord> precs(is_pair ? cfg.n_samples : 0ULL);

        std::vector<double> gpu_kernel_ms(static_cast<size_t>(n_gpus), 0.0);
        std::vector<std::pair<uint64_t, uint64_t>> gpu_chunks(static_cast<size_t>(n_gpus));
        std::vector<std::exception_ptr> gpu_errs(static_cast<size_t>(n_gpus), nullptr);
        uint64_t n_active_gpus = 0ULL;
        for (int g = 0; g < n_gpus; ++g) {
            const uint64_t chunk_lo = (cfg.n_samples * static_cast<uint64_t>(g)) / static_cast<uint64_t>(n_gpus);
            const uint64_t chunk_hi = (cfg.n_samples * static_cast<uint64_t>(g + 1)) / static_cast<uint64_t>(n_gpus);
            gpu_chunks[static_cast<size_t>(g)] = {chunk_lo, chunk_hi};
            if (chunk_hi > chunk_lo) ++n_active_gpus;
        }
        if (!cfg.export_certs.empty() && cfg.export_max < n_active_gpus) {
            throw std::runtime_error(
                "--export-max (" + std::to_string(cfg.export_max) +
                ") must be >= active GPU count (" + std::to_string(n_active_gpus) +
                ") when --export-certs is specified so every active GPU contributes >= 1 audited receipt!");
        }

        const auto wall_t0 = std::chrono::steady_clock::now();

        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_gpus));
        for (int g = 0; g < n_gpus; ++g) {
            const uint64_t chunk_lo = gpu_chunks[static_cast<size_t>(g)].first;
            const uint64_t chunk_hi = gpu_chunks[static_cast<size_t>(g)].second;
            workers.emplace_back([&, g, chunk_lo, chunk_hi]() {
                try {
                    CUDA_CHECK(cudaSetDevice(g));
                    const uint64_t cnt = chunk_hi - chunk_lo;
                    if (cnt == 0ULL) return;

                    CUDA_CHECK(cudaMemcpyToSymbol(d_sh_a, &sh_a, sizeof(Shape2D)));
                    CUDA_CHECK(cudaMemcpyToSymbol(d_meta_a, &meta_a, sizeof(ShapeCertMeta)));
                    if (is_pair) {
                        CUDA_CHECK(cudaMemcpyToSymbol(d_sh_b, &sh_b, sizeof(Shape2D)));
                        CUDA_CHECK(cudaMemcpyToSymbol(d_meta_b, &meta_b, sizeof(ShapeCertMeta)));
                    }

                    // Deduct output record array + 256 MiB driver headroom BEFORE auto-sizing slots!
                    // NEVER force slots up to 64 if available HBM2 cannot fit it!
                    size_t free_b = 0, total_b = 0;
                    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                    const size_t sc_bytes  = is_pair ? sizeof(PairRealizationScratch) : sizeof(SingleRealizationScratch);
                    const size_t out_bytes = static_cast<size_t>(cnt) *
                                             (is_pair ? sizeof(MoatGenPairRecord) : sizeof(MoatGenArmRecord));
                    const size_t headroom  = 256ULL * 1024ULL * 1024ULL;
                    if (free_b <= out_bytes + headroom) {
                        throw std::runtime_error("Insufficient GPU HBM2 for output buffer + headroom on GPU " + std::to_string(g));
                    }
                    const size_t avail_sc_b = ((free_b - out_bytes - headroom) * 80ULL) / 100ULL;
                    const uint64_t max_fit_slots = avail_sc_b / sc_bytes;
                    if (max_fit_slots == 0ULL) {
                        throw std::runtime_error("Insufficient GPU HBM2 for even 1 scratch slot on GPU " + std::to_string(g));
                    }
                    uint32_t slots = cfg.slots_per_gpu;
                    if (slots == 0u) {
                        slots = static_cast<uint32_t>(std::min<uint64_t>(cnt, std::min<uint64_t>(4096ULL, max_fit_slots)));
                    } else if (static_cast<uint64_t>(slots) > max_fit_slots) {
                        throw std::runtime_error("Requested --slots exceeds available GPU HBM2 on GPU " + std::to_string(g));
                    }
                    if (slots > cnt) slots = static_cast<uint32_t>(cnt);
                    if (slots == 0u) slots = 1u;

                    const int bs = cfg.block_size; // Already validated in [1, 64]!
                    const int gs = static_cast<int>((slots + static_cast<uint32_t>(bs) - 1u) / static_cast<uint32_t>(bs));

                    cudaEvent_t ev0{}, ev1{};
                    CUDA_CHECK(cudaEventCreate(&ev0));
                    CUDA_CHECK(cudaEventCreate(&ev1));

                    if (!is_pair) {
                        SingleRealizationScratch* d_sc = nullptr;
                        MoatGenArmRecord* d_out = nullptr;
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sc), static_cast<size_t>(slots) * sizeof(SingleRealizationScratch)));
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), static_cast<size_t>(cnt) * sizeof(MoatGenArmRecord)));

                        CUDA_CHECK(cudaEventRecord(ev0));
#if !defined(MG_MOCK_CUDA)
                        moat_general_single_kernel<<<gs, bs>>>(cfg.start_id + chunk_lo, cnt, params, d_sc, slots, d_out);
#else
                        (void)gs;
                        moat_general_single_kernel(cfg.start_id + chunk_lo, cnt, params, d_sc, slots, d_out);
#endif
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        gpu_kernel_ms[static_cast<size_t>(g)] = static_cast<double>(ms);

                        CUDA_CHECK(cudaMemcpy(recs_a.data() + chunk_lo, d_out,
                                              static_cast<size_t>(cnt) * sizeof(MoatGenArmRecord), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaFree(d_out));
                        CUDA_CHECK(cudaFree(d_sc));
                    } else {
                        PairRealizationScratch* d_sc = nullptr;
                        MoatGenPairRecord* d_out = nullptr;
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sc), static_cast<size_t>(slots) * sizeof(PairRealizationScratch)));
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), static_cast<size_t>(cnt) * sizeof(MoatGenPairRecord)));

                        CUDA_CHECK(cudaEventRecord(ev0));
#if !defined(MG_MOCK_CUDA)
                        moat_general_pair_kernel<<<gs, bs>>>(cfg.start_id + chunk_lo, cnt, params, d_sc, slots, d_out);
#else
                        (void)gs;
                        moat_general_pair_kernel(cfg.start_id + chunk_lo, cnt, params, d_sc, slots, d_out);
#endif
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        gpu_kernel_ms[static_cast<size_t>(g)] = static_cast<double>(ms);

                        CUDA_CHECK(cudaMemcpy(precs.data() + chunk_lo, d_out,
                                              static_cast<size_t>(cnt) * sizeof(MoatGenPairRecord), cudaMemcpyDeviceToHost));
                        for (uint64_t i = chunk_lo; i < chunk_hi; ++i) {
                            recs_a[i] = precs[i].arm_a;
                            recs_b[i] = precs[i].arm_b;
                        }
                        CUDA_CHECK(cudaFree(d_out));
                        CUDA_CHECK(cudaFree(d_sc));
                    }

                    CUDA_CHECK(cudaEventDestroy(ev0));
                    CUDA_CHECK(cudaEventDestroy(ev1));
                } catch (...) {
                    gpu_errs[static_cast<size_t>(g)] = std::current_exception();
                }
            });
        }
        for (auto& w : workers) w.join();
        for (auto& ep : gpu_errs) {
            if (ep) std::rethrow_exception(ep);
        }

        const auto wall_t1 = std::chrono::steady_clock::now();
        const double cluster_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        double sum_single_gpu_kernel_ms = 0.0;
        for (double ms : gpu_kernel_ms) sum_single_gpu_kernel_ms += ms;

        const GpuArmStats sa = summarize_gpu_arms(recs_a);
        const GpuArmStats sb = is_pair ? summarize_gpu_arms(recs_b) : GpuArmStats{};
        const double dn = static_cast<double>(cfg.n_samples);
        const double wall_s = std::max(1e-9, cluster_wall_ms * 1e-3);
        const double kern_s = std::max(1e-9, sum_single_gpu_kernel_ms * 1e-3);
        const uint64_t tot_gross = sa.gross_prop + sb.gross_prop;
        const uint64_t tot_acc   = sa.acc_moves + sb.acc_moves;

        // Full unbiased paired endpoint statistics!
        double diff_lo_mean = 0.0, diff_lo_var = 0.0, diff_lo_se = 0.0;
        double diff_hi_mean = 0.0, diff_hi_var = 0.0, diff_hi_se = 0.0;
        double diff_mid_mean = 0.0, diff_var = 0.0, diff_se = 0.0, cov_mid = 0.0;
        double vr_ratio = 0.0, vr_ratio_sealed_only = 0.0;
        bool has_vr = false, has_vr_sealed = false;
        std::string vr_note = "insufficient_sealed_pairs";
        uint64_t both_sealed = 0ULL;
        if (is_pair) {
            double slo = 0.0, shi = 0.0, smid = 0.0;
            double s_as = 0.0, s_bs = 0.0, s_ds = 0.0;
            for (const auto& pr : precs) {
                slo  += pr.diff_lo;
                shi  += pr.diff_hi;
                smid += 0.5 * (pr.diff_lo + pr.diff_hi);
                const bool oka = (pr.arm_a.status == 0u || pr.arm_a.status == 2u);
                const bool okb = (pr.arm_b.status == 0u || pr.arm_b.status == 2u);
                if (oka && okb) {
                    ++both_sealed;
                    const double xa = 0.5 * (pr.arm_a.X_lo + pr.arm_a.X_hi);
                    const double xb = 0.5 * (pr.arm_b.X_lo + pr.arm_b.X_hi);
                    s_as += xa; s_bs += xb; s_ds += (xa - xb);
                }
            }
            diff_lo_mean  = slo / dn;
            diff_hi_mean  = shi / dn;
            diff_mid_mean = smid / dn;
            if (cfg.n_samples > 1ULL) {
                double ss_lo = 0.0, ss_hi = 0.0, ss_mid = 0.0, ss_cov = 0.0;
                for (const auto& pr : precs) {
                    const double dl = pr.diff_lo - diff_lo_mean;
                    const double dh = pr.diff_hi - diff_hi_mean;
                    const double dm = 0.5 * (pr.diff_lo + pr.diff_hi) - diff_mid_mean;
                    const double da = 0.5 * (pr.arm_a.X_lo + pr.arm_a.X_hi) - sa.mean_X_mid;
                    const double db = 0.5 * (pr.arm_b.X_lo + pr.arm_b.X_hi) - sb.mean_X_mid;
                    ss_lo += dl * dl; ss_hi += dh * dh; ss_mid += dm * dm; ss_cov += da * db;
                }
                const double denom = static_cast<double>(cfg.n_samples - 1ULL);
                diff_lo_var = ss_lo / denom; diff_hi_var = ss_hi / denom;
                diff_var = ss_mid / denom;   cov_mid = ss_cov / denom;
                diff_lo_se = std::sqrt(diff_lo_var / dn);
                diff_hi_se = std::sqrt(diff_hi_var / dn);
                diff_se    = std::sqrt(diff_var / dn);
                if (diff_var > 1e-18) {
                    has_vr = true;
                    vr_ratio = (sa.var_X_mid + sb.var_X_mid) / diff_var;
                }
            }
            if (both_sealed > 1ULL) {
                const double ds = static_cast<double>(both_sealed);
                const double ma = s_as / ds, mb = s_bs / ds, md = s_ds / ds;
                double ssa = 0.0, ssb = 0.0, ssd = 0.0;
                for (const auto& pr : precs) {
                    const bool oka = (pr.arm_a.status == 0u || pr.arm_a.status == 2u);
                    const bool okb = (pr.arm_b.status == 0u || pr.arm_b.status == 2u);
                    if (!(oka && okb)) continue;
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
        }

        std::printf(
            "=== moat_general_gpu (%s, gpus=%d, n=%llu, ids=[%llu..%llu]) ===\n"
            "[ARM_A %s] SEALED=%llu/%llu (%.4f%%) [DIRECT=%llu, FINISHED=%llu, ISO_ONLY=%llu, UNSEALED=%llu] X=[%.6f, %.6f]\n",
            cfg.mode.c_str(), n_gpus, static_cast<unsigned long long>(cfg.n_samples),
            static_cast<unsigned long long>(cfg.start_id),
            static_cast<unsigned long long>(cfg.n_samples > 0 ? cfg.start_id + cfg.n_samples - 1ULL : cfg.start_id),
            sh_a.name, static_cast<unsigned long long>(sa.direct + sa.fin), static_cast<unsigned long long>(cfg.n_samples),
            100.0 * static_cast<double>(sa.direct + sa.fin) / dn,
            static_cast<unsigned long long>(sa.direct), static_cast<unsigned long long>(sa.fin),
            static_cast<unsigned long long>(sa.iso), static_cast<unsigned long long>(sa.unsealed),
            sa.mean_X_lo, sa.mean_X_hi
        );
        if (is_pair) {
            std::printf(
                "[ARM_B %s] SEALED=%llu/%llu (%.4f%%) [DIRECT=%llu, FINISHED=%llu, ISO_ONLY=%llu, UNSEALED=%llu] X=[%.6f, %.6f]\n",
                sh_b.name, static_cast<unsigned long long>(sb.direct + sb.fin), static_cast<unsigned long long>(cfg.n_samples),
                100.0 * static_cast<double>(sb.direct + sb.fin) / dn,
                static_cast<unsigned long long>(sb.direct), static_cast<unsigned long long>(sb.fin),
                static_cast<unsigned long long>(sb.iso), static_cast<unsigned long long>(sb.unsealed),
                sb.mean_X_lo, sb.mean_X_hi
            );
            if (cfg.n_samples > 1ULL) {
                std::printf(
                    "[PAIR] both_sealed=%llu/%llu (%.4f%%) | diff_lo=%.6f+/-%.6f | diff_hi=%.6f+/-%.6f | ci95=[%.6f, %.6f] | VR_sealed=%s\n",
                    static_cast<unsigned long long>(both_sealed), static_cast<unsigned long long>(cfg.n_samples),
                    100.0 * static_cast<double>(both_sealed) / dn,
                    diff_lo_mean, diff_lo_se, diff_hi_mean, diff_hi_se,
                    diff_lo_mean - 1.96 * diff_lo_se, diff_hi_mean + 1.96 * diff_hi_se,
                    has_vr_sealed ? (std::to_string(vr_ratio_sealed_only) + "x").c_str() : vr_note.c_str()
                );
            } else {
                std::printf(
                    "[PAIR] both_sealed=%llu/%llu (%.4f%%) | diff=[%.6f, %.6f] | SE=N/A (n<2) | VR_sealed=%s\n",
                    static_cast<unsigned long long>(both_sealed), static_cast<unsigned long long>(cfg.n_samples),
                    100.0 * static_cast<double>(both_sealed) / dn,
                    diff_lo_mean, diff_hi_mean, vr_note.c_str()
                );
            }
        }
        std::printf(
            "[PERF] cluster_wall_ms=%.2f (%.2f %s/s) | sum_single_gpu_kernel_ms=%.2f\n"
            "       cluster:    gross_proposals/s=%.3e | accepted_moves/s=%.3e\n"
            "       single_gpu: gross_proposals/s=%.3e | accepted_moves/s=%.3e\n",
            cluster_wall_ms, dn / wall_s, is_pair ? "pairs" : "realizations",
            sum_single_gpu_kernel_ms,
            static_cast<double>(tot_gross) / wall_s, static_cast<double>(tot_acc) / wall_s,
            static_cast<double>(tot_gross) / kern_s, static_cast<double>(tot_acc) / kern_s
        );

        // Stratified Multi-GPU Parity Verification BEFORE Publishing Receipts!
        // Requires --export-max >= active GPU count so EVERY active GPU contributes >= 1 audited
        // receipt; verifies ALL 25 MoatGenArmRecord fields + 64-bit witness_digest + paired diff_lo/hi!
        uint64_t parity_mismatches = 0ULL;
        uint64_t n_audited_total = 0ULL;
        std::string cert_sha;
        std::vector<uint64_t> audit_indices;
        if (!cfg.export_certs.empty()) {
            std::vector<int> active_g;
            for (int g = 0; g < n_gpus; ++g) {
                if (gpu_chunks[static_cast<size_t>(g)].second > gpu_chunks[static_cast<size_t>(g)].first) {
                    active_g.push_back(g);
                }
            }
            const uint64_t n_active = static_cast<uint64_t>(active_g.size());
            if (cfg.export_max < n_active) {
                throw std::runtime_error(
                    "--export-max (" + std::to_string(cfg.export_max) +
                    ") must be >= active GPU count (" + std::to_string(n_active) +
                    ") when --export-certs is specified so every active GPU contributes >= 1 audited receipt!");
            }
            const uint64_t target_exp = std::min(cfg.n_samples, cfg.export_max);
            for (uint64_t k = 0; k < n_active; ++k) {
                const int g = active_g[static_cast<size_t>(k)];
                const uint64_t lo = gpu_chunks[static_cast<size_t>(g)].first;
                const uint64_t hi = gpu_chunks[static_cast<size_t>(g)].second;
                const uint64_t g_quota = (target_exp * (k + 1ULL)) / n_active -
                                         (target_exp * k)          / n_active;
                const uint64_t take = std::min(hi - lo, g_quota);
                for (uint64_t j = 0; j < take; ++j) {
                    audit_indices.push_back(lo + j);
                }
            }
            n_audited_total = audit_indices.size();
            CertFileWriter cw;
            cw.write_header(params, is_pair ? 1u : 0u, static_cast<uint32_t>(n_audited_total),
                            sh_a, meta_a, is_pair ? &sh_b : nullptr, is_pair ? &meta_b : nullptr);
            if (!is_pair) {
                auto sc = std::make_unique<SingleRealizationScratch>();
                for (uint64_t idx : audit_indices) {
                    AuditReceiptArm au;
                    const MoatGenArmRecord cpu_rec = run_single_realization(
                        cfg.start_id + idx, params, sh_a, meta_a, sc.get(), &au);
                    if (!arm_records_bit_equal(cpu_rec, recs_a[idx])) ++parity_mismatches;
                    cw.write_arm(au);
                }
            } else {
                auto sc = std::make_unique<PairRealizationScratch>();
                for (uint64_t idx : audit_indices) {
                    AuditReceiptPair au;
                    const MoatGenPairRecord cpu_pr = run_paired_realization(
                        cfg.start_id + idx, params, sh_a, meta_a, sh_b, meta_b, sc.get(), &au);
                    if (!pair_records_bit_equal(cpu_pr, precs[idx])) {
                        ++parity_mismatches;
                    }
                    cw.write_pair(au);
                }
            }
            // HARD GATE: NEVER publish receipt file if ANY single bit differed on ANY GPU!
            if (parity_mismatches > 0ULL) {
                throw std::runtime_error(
                    "GPU/CPU bit-exact parity mismatch on " + std::to_string(parity_mismatches) +
                    "/" + std::to_string(n_audited_total) + " stratified receipts; receipt NOT published!");
            }
            cert_sha = cw.flush_to_file(cfg.export_certs);
            std::printf("[CERT] verified 0/%llu stratified multi-GPU parity mismatches -> published %s (sha256=%s)\n",
                        static_cast<unsigned long long>(n_audited_total), cfg.export_certs.c_str(), cert_sha.c_str());
        }

        // Complete per-pair table export (--out-pairs) for exact offline inference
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
            const uint64_t end_id_inc = (cfg.n_samples > 0ULL) ? (cfg.start_id + cfg.n_samples - 1ULL) : cfg.start_id;
            ofs << std::setprecision(15);
            ofs << "{\n"
                << "  \"engine\": \"moat_general_gpu\",\n"
                << "  \"mode\": \"" << cfg.mode << "\",\n"
                << "  \"gpus\": " << n_gpus << ",\n"
                << "  \"seed_base\": " << params.seed_base << ",\n"
                << "  \"start_id\": " << cfg.start_id << ",\n"
                << "  \"end_id_inclusive\": " << end_id_inc << ",\n"
                << "  \"n_samples\": " << cfg.n_samples << ",\n"
                << "  \"params\": {\n"
                << "    \"R_W\": " << params.R_W << ",\n"
                << "    \"R_out\": " << params.R_out << ",\n"
                << "    \"T_1\": " << params.T_1 << ",\n"
                << "    \"B_root\": " << params.B_root << ",\n"
                << "    \"tile_size\": " << params.tile_size << ",\n"
                << "    \"slab_dt\": " << params.slab_dt << ",\n"
                << "    \"fin_ang_shift\": " << static_cast<int>(params.fin_ang_shift) << "\n"
                << "  },\n"
                << "  \"perf\": {\n"
                << "    \"cluster_wall_ms\": " << cluster_wall_ms << ",\n"
                << "    \"sum_single_gpu_kernel_ms\": " << sum_single_gpu_kernel_ms << ",\n"
                << "    \"units_per_sec\": " << (dn / wall_s) << ",\n"
                << "    \"cluster_gross_proposals_per_sec\": " << (static_cast<double>(tot_gross) / wall_s) << ",\n"
                << "    \"cluster_accepted_moves_per_sec\": " << (static_cast<double>(tot_acc) / wall_s) << ",\n"
                << "    \"single_gpu_gross_proposals_per_sec\": " << (static_cast<double>(tot_gross) / kern_s) << ",\n"
                << "    \"single_gpu_accepted_moves_per_sec\": " << (static_cast<double>(tot_acc) / kern_s) << "\n"
                << "  },\n"
                << "  \"cert_file\": \"" << cfg.export_certs << "\",\n"
                << "  \"cert_exported_stratified\": " << n_audited_total << ",\n"
                << "  \"cert_sha256\": \"" << cert_sha << "\",\n"
                << "  \"gpu_cpu_parity_mismatches\": " << parity_mismatches << ",\n"
                << "  \"out_pairs_file\": \"" << cfg.out_pairs << "\",\n"
                << "  \"arm_a\": " << gpu_arm_json(sa, sh_a, meta_a, params.delta_half_a);
            if (is_pair) {
                const bool has_se = (cfg.n_samples > 1ULL);
                ofs << ",\n  \"arm_b\": " << gpu_arm_json(sb, sh_b, meta_b, params.delta_half_b)
                    << ",\n  \"pair\": {\n"
                    << "    \"both_sealed\": " << both_sealed << ",\n"
                    << "    \"both_sealed_rate\": " << (static_cast<double>(both_sealed) / dn) << ",\n"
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

#endif // !defined(__CUDA_ARCH__)
