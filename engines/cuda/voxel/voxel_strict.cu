// ============================================================================
// GPU-STRICT-2D: CUDA and multicore CPU
//                Unified 2D Exact-Voxel & Zero-Tolerance STRICT_SATURATED CLI
//
// Dual-compilable (ZERO Python!):
//   - CUDA: nvcc -arch=native -O3 --fmad=false -std=c++20 -Xcompiler "-frounding-math -fno-fast-math"
//                voxel_strict.cu -lgmp -lmpfr -lpthread -o voxel_strict_gpu
//   - Host CPU:  g++ -O3 -march=native -frounding-math -fno-fast-math -std=c++20 -pthread
//                -Wall -Wextra -Werror -x c++ voxel_strict.cu -lgmp -lmpfr -o voxel_strict
//
// Integrates rsa_devices::MultiGpuRuntime (multi_gpu.hpp) for lock-free LPT
// work stealing, atomic checkpoints, SHA-256 manifest.jsonl, and Rule 4
// telemetry (gross_proposals/s vs accepted_moves/s, kernel_ms vs wall_ms).
// ============================================================================

#include "voxel_strict_kernels.cuh"
#if !defined(__CUDA_ARCH__)
#include "../orchestrator/multi_gpu.hpp"

// Include independent cold verifier as library so --strict-cert ONLY reports
// STRICT_SATURATED after independent cold verification passes!
#define COLD_VERIFY_AS_LIBRARY 1
#include "cold_verify_cert.cpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace rsa_devices {
using MultiGpuRunner = MultiGpuRuntime;
}

namespace {

#if defined(__CUDACC__)
constexpr uint32_t default_prefill_batch = 65536;
#else
constexpr uint32_t default_prefill_batch = 4096;
#endif

struct CliArgs {
    std::string shape_spec = "disk";
    std::string shape_json_path;
    double L = 20.0;
    int num_seeds = 4;
    uint64_t seed_base = 1000ULL;
    double tau_prefill = 512.0;
    bool voxel_finish = true;
    bool strict_cert = false;
    bool compute_sk = false;
    bool inspect_only = false;
    bool pin_cpu = false;
    int num_gpus = 1;
    int streams_per_gpu = 0; // Zero selects the number of streams automatically.
    int wave_batch = 0;      // 0 = auto (1=multi-stream GPU-resident; 2..64=lockstep cross-box wave)
    int host_threads = 0; // Zero divides available CPU threads among the active slots.
    int max_levels = 44;
    double init_dx = 0.35;
    int init_lt = 4;
    uint32_t batch_size = 4096;
    uint32_t prefill_batch_size = default_prefill_batch;
    rsa_voxel::RngKind rng_kind = rsa_voxel::RngKind::SplitMix64;
    bool narrow_pocket_rescue = true;
    bool durable_fsync = true;
    std::string out_dir = "./voxel_run_out";
};

void print_usage() {
    std::cout
        << "Usage: voxel_strict [options]\n"
        << "  --shape <spec>        Built-in shape: disk, unit_square, ckk_hw140_r025,\n"
        << "                        w2a_rt0.44_ds0.04_db0.22, vc8_apex_ogive_c28_s58,\n"
        << "                        iso_rad_8_15_D2, iso_rad_8_15_C4, iso_inertia_D2,\n"
        << "                        iso_inertia_C4, c_ring:R/r:w/t:n_seg, capsule:AR\n"
        << "  --shape-json <path>   Load custom Shape2D from JSON file\n"
        << "  --L <double>          Periodic torus side length (default 20.0)\n"
        << "  --seeds <int>         Number of independent seeds (default 4)\n"
        << "  --seed-base <u64>     Starting seed (default 1000)\n"
        << "  --tau-prefill <dbl>   Poisson prefill time before voxel finisher (default 512)\n"
        << "  --strict-cert         Write a finite-box certificate and replay it with native GMP/MPFR\n"
        << "                        Tier-2 ensemble reporting requires the independent FLINT audit\n"
        << "  --no-voxel            Prefill-only finite-tau run (reports rejection_stall)\n"
        << "  --structure-factor    Compute radially binned 2D structure factor S(k)\n"
        << "  --gpus, --workers <N> Number of physical GPUs (CPU build: worker groups, default 1)\n"
        << "  --streams-per-gpu <S> Concurrent seeds per GPU (1..16, default auto on CUDA / 1 on CPU)\n"
        << "  --wave-batch <B>      Lockstep cross-box wave batch size per stream (0=auto, 1=off, 2..64)\n"
        << "  --threads <N>         Host CPU threads per worker for deterministic parallel solve/verify (0=auto)\n"
        << "  --max-levels <int>    Dyadic level threshold before optional rescue (default 44)\n"
        << "  --init-dx <double>    Target initial voxel spacing (default 0.35)\n"
        << "  --init-lt <int>       Initial angular dyadic bits per chart (default 4)\n"
        << "  --batch-size <u32>    Set both prefill and adaptive batches (defaults "
        << default_prefill_batch << " and 4096 respectively)\n"
        << "  --rng <name>          Counter RNG stream: splitmix (default) or philox\n"
        << "  --no-narrow-rescue    Disable tiny-active (<=64) local rescue past --max-levels\n"
        << "  --out-dir <path>      Output directory for atomic checkpoints & certs\n"
        << "  --no-fsync            Skip per-shard fsync (for ephemeral scratch dirs only)\n"
        << "  --pin-cpu             Enable pthread CPU core affinity pinning\n"
        << "  --inspect             Print compiled Shape2D geometry summary and exit\n";
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { print_usage(); std::exit(0); }
        else if (arg == "--shape") a.shape_spec = need_val("--shape");
        else if (arg == "--shape-json") a.shape_json_path = need_val("--shape-json");
        else if (arg == "--L") a.L = std::stod(need_val("--L"));
        else if (arg == "--seeds") a.num_seeds = std::stoi(need_val("--seeds"));
        else if (arg == "--seed-base") a.seed_base = std::stoull(need_val("--seed-base"));
        else if (arg == "--tau-prefill") a.tau_prefill = std::stod(need_val("--tau-prefill"));
        else if (arg == "--strict-cert") a.strict_cert = true;
        else if (arg == "--no-voxel") a.voxel_finish = false;
        else if (arg == "--structure-factor") a.compute_sk = true;
        else if (arg == "--workers" || arg == "--gpus") a.num_gpus = std::stoi(need_val(arg.c_str()));
        else if (arg == "--streams-per-gpu") {
            a.streams_per_gpu = std::stoi(need_val("--streams-per-gpu"));
            if (a.streams_per_gpu < 1 || a.streams_per_gpu > 16) {
                throw std::runtime_error("Invalid --streams-per-gpu (expected 1..16)");
            }
        }
        else if (arg == "--wave-batch") {
            const std::string v = need_val("--wave-batch");
            size_t used = 0;
            a.wave_batch = std::stoi(v, &used);
            if (used != v.size() || a.wave_batch < 0 || a.wave_batch > 64) {
                throw std::runtime_error("Invalid --wave-batch (expected 0=auto or 1..64)");
            }
        }
        else if (arg == "--threads") {
            const std::string v = need_val("--threads");
            size_t used = 0;
            a.host_threads = std::stoi(v, &used);
            if (used != v.size()) throw std::invalid_argument("Invalid --threads value");
        }
        else if (arg == "--max-levels") a.max_levels = std::stoi(need_val("--max-levels"));
        else if (arg == "--init-dx") a.init_dx = std::stod(need_val("--init-dx"));
        else if (arg == "--init-lt") a.init_lt = std::stoi(need_val("--init-lt"));
        else if (arg == "--batch-size") {
            const auto n = std::stoull(need_val("--batch-size"));
            if (!n || n > UINT32_MAX) throw std::invalid_argument("--batch-size outside uint32 range");
            a.prefill_batch_size = a.batch_size = static_cast<uint32_t>(n);
        }
        else if (arg == "--rng") {
            const std::string v = need_val("--rng");
            if (v == "splitmix") a.rng_kind = rsa_voxel::RngKind::SplitMix64;
            else if (v == "philox") a.rng_kind = rsa_voxel::RngKind::Philox4x32_10;
            else throw std::runtime_error("Unknown --rng value (expected splitmix|philox): " + v);
        }
        else if (arg == "--no-narrow-rescue") a.narrow_pocket_rescue = false;
        else if (arg == "--out-dir") a.out_dir = need_val("--out-dir");
        else if (arg == "--no-fsync") a.durable_fsync = false;
        else if (arg == "--pin-cpu") a.pin_cpu = true;
        else if (arg == "--inspect") a.inspect_only = true;
        else throw std::runtime_error("Unknown CLI option: " + arg);
    }
    if (!(std::isfinite(a.L) && a.L > 0 && std::isfinite(a.L * a.L)) ||
        !(std::isfinite(a.tau_prefill) && a.tau_prefill >= 0) ||
        !(std::isfinite(a.init_dx) && a.init_dx > 0) || a.num_seeds < 1 ||
        a.num_gpus < 1 || a.streams_per_gpu < 0 || a.streams_per_gpu > 16 ||
        a.host_threads < 0 ||
        a.num_gpus > std::numeric_limits<int>::max() / std::max(1, a.streams_per_gpu) ||
        a.max_levels < 0 || !a.batch_size ||
        UINT64_MAX - a.seed_base < static_cast<uint64_t>(a.num_seeds - 1)) {
        throw std::runtime_error("Invalid voxel run domain or seed range");
    }
    return a;
}

std::string serialize_result_json(const rsa_voxel::VoxelRunResult& r, double cold_verify_ms, bool cold_ok) {
    std::ostringstream os;
    os << std::setprecision(std::numeric_limits<double>::max_digits10)
       << "{"
       << "\"shape\":\"" << rsa_devices::detail::json_escape(r.shape_name) << "\""
       << ",\"L\":" << r.L
       << ",\"seed\":" << r.seed
       << ",\"endpoint_status\":\"" << r.endpoint_status << "\""
       << ",\"zero_tolerance_verified\":" << (r.zero_tolerance_verified && cold_ok ? "true" : "false")
       << ",\"certificate_verifier\":" << (r.zero_tolerance_verified && cold_ok ? "\"native_gmp_mpfr\"" : "null")
       << ",\"strict_cert_mode\":" << (r.strict_cert_mode ? "true" : "false")
       << ",\"rng\":\"" << rsa_voxel::rng_kind_name(r.rng_kind) << "\""
       << ",\"prefill_accepted\":" << r.prefill_accepted
       << ",\"voxel_inserted\":" << r.voxel_inserted
       << ",\"final_accepted\":" << r.final_accepted
       << ",\"final_coverage\":" << r.final_coverage
       << ",\"overlap_pairs\":" << r.overlap_pairs
       << ",\"gross_proposals\":" << r.gross_proposals
       << ",\"accepted_moves\":" << r.accepted_moves
       << ",\"kernel_ms\":" << r.kernel_ms
       << ",\"wall_ms\":" << r.wall_ms
       << ",\"cold_verify_ms\":" << cold_verify_ms
       << ",\"gross_proposals_per_sec\":" << r.gross_proposals_per_sec
       << ",\"accepted_moves_per_sec\":" << r.accepted_moves_per_sec
       << ",\"surviving_voxels\":" << r.surviving_voxels
       << ",\"deep_live_witness_voxels\":" << r.deep_live_witness_voxels
       << ",\"deep_tight_undecided_voxels\":" << r.deep_tight_undecided_voxels
       << ",\"narrow_rescue_rounds\":" << r.narrow_rescue_rounds
       << ",\"peak_voxels\":" << r.peak_voxels
       << ",\"final_level\":" << r.final_level
       << ",\"n_cert_leaves\":" << r.n_cert_leaves
       << ",\"n_single_owner_leaves\":" << r.n_single_owner_leaves
       << ",\"n_farkas_leaves\":" << r.n_farkas_leaves
       << ",\"n_corner_leaves\":" << r.n_corner_leaves
       << ",\"n_exact_fallback_leaves\":" << r.n_exact_fallback_leaves
       << ",\"cert_bytes\":" << r.cert_bytes
       << ",\"cert_sha256\":\"" << r.cert_sha256 << "\""
       << ",\"tau_90\":" << r.tau_90
       << ",\"tau_95\":" << r.tau_95
       << ",\"tau_99\":" << r.tau_99
       << ",\"tau_last\":" << r.tau_last
       << ",\"tau_curve\":[";
    for (size_t i = 0; i < r.tau_milestones.size(); ++i) {
        if (i > 0) os << ",";
        os << "[" << r.tau_milestones[i].first << "," << r.tau_milestones[i].second << "]";
    }
    os << "]";
    if (!r.structure_factor.empty()) {
        os << ",\"structure_factor\":[";
        for (size_t i = 0; i < r.structure_factor.size(); ++i) {
            if (i > 0) os << ",";
            os << "[" << r.structure_factor[i].k_mean << ","
               << r.structure_factor[i].S_k << ","
               << r.structure_factor[i].n_modes << "]";
        }
        os << "]";
    }
    os << "}\n";
    return os.str();
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream bytes;
    bytes << input.rdbuf();
    if (input.bad() || !bytes) throw std::runtime_error("cannot read " + path.string());
    return bytes.str();
}

constexpr char verifier_version[] = "voxel-frozen-shape-v2";

std::string run_parameters(const CliArgs& cli, const std::string& source,
                           const rsa_voxel::Shape2D& shape) {
    // Commit to the frozen input bytes and the compiled shape used by device and verifier.
    std::ostringstream spec;
    // Active-cell traversal affects the sampled trajectory. Keep old shards
    // separate even when SplitMix and all public settings are unchanged.
    spec << verifier_version << " voxel_policy=adaptive-v1";
#if defined(__CUDACC__)
    // Older GPU checkpoints ran the interval predicate in the FP64 subdivision/Farkas kernels.
    if (!cli.strict_cert && cli.voxel_finish) spec << " gpu_tier_a=fp64 tier_b=fp64_v2";
#else
    if (!cli.strict_cert && cli.voxel_finish) spec << " tier_b=fp64_v2";
#endif
    spec << " L_bits=" << rsa_iv::detail::d2u(cli.L)
         << " tau_bits=" << rsa_iv::detail::d2u(cli.tau_prefill)
         << " dx_bits=" << rsa_iv::detail::d2u(cli.init_dx)
         << " lt=" << cli.init_lt << " levels=" << cli.max_levels
         << " batch=" << cli.batch_size << " finish=" << cli.voxel_finish
         << " strict=" << cli.strict_cert << " sk=" << cli.compute_sk;
    if (cli.prefill_batch_size != cli.batch_size) spec << " prefill_batch=" << cli.prefill_batch_size;
    spec << " rng=" << rsa_voxel::rng_kind_name(cli.rng_kind);
    if (!cli.narrow_pocket_rescue) spec << " rescue=0";
    spec << " geometry=" << rsa_devices::Sha256::hash_bytes(&shape, sizeof(shape))
         << " source=" << (cli.shape_json_path.empty() ? "builtin:" : "json:") << source;
    return spec.str();
}

struct Sample {
    double coverage;
    std::string endpoint;
    uint64_t overlaps;
};

} // namespace

int main(int argc, char** argv) {
    try {
        const CliArgs cli = parse_args(argc, argv);
        const auto shape_source = cli.shape_json_path.empty() ? cli.shape_spec : read_file(cli.shape_json_path);
        const rsa_voxel::Shape2D sh = cli.shape_json_path.empty()
            ? rsa_voxel::make_builtin_shape(shape_source)
            : rsa_voxel::parse_shape_json_string(shape_source);

        if (cli.inspect_only) {
            std::cout << std::fixed << std::setprecision(10)
                      << "shape=" << sh.name
                      << " mode=" << (sh.mode == rsa_voxel::ShapeMode::ArcSpline ? "ArcSpline" : "PrimitiveUnion")
                      << " sizeof(Shape2D)=" << sizeof(rsa_voxel::Shape2D) << "B\n"
                      << "  area=" << sh.area
                      << " perimeter=" << sh.perimeter
                      << " vex_exact=" << sh.vex_exact
                      << " r_max=" << sh.r_max
                      << " r_core_max=" << sh.r_core_max
                      << " r_in=" << sh.r_in
                      << " theta_period=" << sh.theta_period
                      << " strict_n_charts=" << sh.strict_n_charts() << "\n"
                      << "  n_arcs=" << sh.n_arcs
                      << " n_prims=" << sh.n_prims
                      << " n_clusters=" << sh.n_clusters
                      << " is_centered_disk=" << static_cast<int>(sh.is_centered_disk) << "\n";
            return 0;
        }

#if defined(__CUDACC__)
        {
            int visible_gpus = 0;
            const cudaError_t dev_err = cudaGetDeviceCount(&visible_gpus);
            if (dev_err != cudaSuccess) {
                throw std::runtime_error(std::string("CUDA device query failed: ") + cudaGetErrorString(dev_err));
            }
            if (visible_gpus < cli.num_gpus) {
                throw std::runtime_error("Requested --gpus " + std::to_string(cli.num_gpus) +
                                         " but only " + std::to_string(visible_gpus) +
                                         " CUDA device(s) are visible");
            }
        }
#endif

        const int avail_cpus = rsa_voxel::detect_affinity_cpus();
        const int max_useful_streams = std::max(1, (cli.num_seeds + cli.num_gpus - 1) / cli.num_gpus);
        const bool wave_eligible = (!cli.strict_cert && cli.voxel_finish);
        int effective_wave_batch = 1;
        int default_streams = 1;
        if (wave_eligible && cli.wave_batch > 0) {
            effective_wave_batch = std::min(cli.wave_batch, max_useful_streams);
#if defined(__CUDACC__)
            default_streams = 1;
#endif
        } else {
#if defined(__CUDACC__)
            // Schedule independent boxes within each device.
            // Use multiple batches per stream for larger non-disk workloads.
            // Allow the host to rebuild a neighbor grid while another batch runs.
            // For disks and smaller batches, limit the number of concurrent
            // workspaces to reduce setup and pinned-memory use.
            // Certificate generation and prefill-only runs use single-box streams.
            const int per_gpu = std::max(1, cli.num_seeds / cli.num_gpus);
            const int cpu_per_gpu = std::max(4, avail_cpus / std::max(1, cli.num_gpus));
            const int total_slot_budget = std::max(4, 32 / std::max(1, cli.num_gpus));
            if (wave_eligible && cli.wave_batch == 0 && cli.streams_per_gpu == 0 &&
                !sh.is_centered_disk && per_gpu >= 32) {
                default_streams = std::min(4, cpu_per_gpu);
                effective_wave_batch = std::min(8, std::max(1, per_gpu / std::max(1, 2 * default_streams)));
            } else {
                const int auto_stream_cap = (cli.strict_cert || !cli.voxel_finish)
                    ? 4
                    : (sh.is_centered_disk
                        ? std::min(12, std::min(cpu_per_gpu, total_slot_budget))
                        : std::min(8, std::min(cpu_per_gpu, total_slot_budget)));
                default_streams = std::min(auto_stream_cap, per_gpu);
            }
#endif
        }
        const int requested_streams = (cli.streams_per_gpu > 0) ? cli.streams_per_gpu : default_streams;
        const int effective_streams = std::min(requested_streams, max_useful_streams);
        const int total_slots = std::max(1, cli.num_gpus * effective_streams);
#if defined(__CUDACC__)
        const int auto_cap = (effective_streams >= 4) ? 1 : ((effective_streams > 1) ? 2 : 8);
        const int auto_threads = std::min(auto_cap, std::max(1, avail_cpus / total_slots));
#else
        const int auto_threads = std::max(1, avail_cpus / total_slots);
#endif
        const int resolved_threads = (cli.host_threads > 0)
            ? std::min(cli.host_threads, avail_cpus)
            : auto_threads;

        const std::filesystem::path out_dir(cli.out_dir);
        const auto params = run_parameters(cli, shape_source, sh);
        const auto geom_id = rsa_devices::Sha256::hash_bytes(params.data(), params.size());
        std::map<std::string, uint64_t> seeds;
        std::map<std::string, Sample> samples;
        std::mutex sample_mutex;
        std::atomic<bool> cold_failure{false};
#if defined(__CUDACC__)
        std::vector<rsa_voxel::DeviceWorkspace> workspaces(static_cast<size_t>(total_slots));
#endif
        std::vector<std::unique_ptr<rsa_voxel::HostThreadPool>> slot_pools;
        slot_pools.reserve(static_cast<size_t>(total_slots));
        for (int s = 0; s < total_slots; ++s) {
            slot_pools.push_back(std::make_unique<rsa_voxel::HostThreadPool>(resolved_threads));
        }

        rsa_devices::RuntimeConfig rcfg;
        rcfg.out_dir = out_dir;
        rcfg.num_gpus = cli.num_gpus;
        rcfg.streams_per_gpu = effective_streams;
        rcfg.durable_fsync = cli.durable_fsync;
#if defined(__CUDACC__)
        rcfg.completion_stream = [&](int slot) { return workspaces.at(slot).stream; };
#endif
        rcfg.pin_cpu = cli.pin_cpu;
        rcfg.verify_existing_on_start = true;
        rcfg.write_progress_json = true;
        rcfg.validate_resumed = [&](const rsa_devices::ShardTask& task, const rsa_devices::ReceiptRecord& record) {
            const std::string body = read_file(out_dir / task.resolved_relpath());
            Sample sample{};
            uint64_t seed, accepted;
            std::string cert_sha;
            if (!rsa_devices::detail::extract_json_string(body, "endpoint_status", sample.endpoint) ||
                !rsa_devices::detail::extract_json_double(body, "final_coverage", sample.coverage) ||
                !std::isfinite(sample.coverage) ||
                !rsa_devices::detail::extract_json_u64(body, "overlap_pairs", sample.overlaps) ||
                !rsa_devices::detail::extract_json_u64(body, "seed", seed) || seed != seeds.at(task.shard_id) ||
                !rsa_devices::detail::extract_json_u64(body, "final_accepted", accepted)) return false;
            if (cli.strict_cert && cli.voxel_finish) {
                if (record.certification_status != "STRICT_SATURATED" || sample.endpoint != "STRICT_SATURATED" ||
                    !rsa_devices::detail::extract_json_string(body, "cert_sha256", cert_sha)) return false;
                const auto path = out_dir / "certs" / (task.shard_id + ".rsa_cert");
                const auto cv = cold_verifier::verify_certificate_file(path.string(), sh, cli.L, seed, resolved_threads);
                if (!cv.passed || cert_sha != cv.sha256 || accepted != cv.n_placed ||
                    sample.coverage != cv.coverage || sample.overlaps != cv.overlap_pairs) return false;
            }
            samples[task.shard_id] = sample;
            return true;
        };

        std::vector<rsa_devices::ShardTask> tasks;
        tasks.reserve(static_cast<size_t>(cli.num_seeds));
        for (int s = 0; s < cli.num_seeds; ++s) {
            const uint64_t seed = cli.seed_base + static_cast<uint64_t>(s);
            rsa_devices::ShardTask t;
            t.shard_id = "voxel_" + geom_id + "_s" + std::to_string(seed);
            t.task_type = cli.strict_cert ? "rsa_voxel_strict_cert" : "rsa_voxel_fp64";
            t.priority = 1;
            t.estimated_cost = cli.L * cli.L;
            t.output_relpath = "shards/" + t.shard_id + ".json";
            t.payload = params + " seed=" + std::to_string(seed);
            t.verifier_version = verifier_version;
            seeds.emplace(t.shard_id, seed);
            tasks.push_back(std::move(t));
        }

        auto build_shard_result = [&](const rsa_devices::ShardTask& task,
                                      const rsa_voxel::VoxelRunResult& r,
                                      const std::string& cert_path,
                                      uint64_t seed) -> rsa_devices::ShardExecResult {
            rsa_devices::ShardExecResult sr{};
            if (r.endpoint_status == "voxel_undecided") {
                std::cerr << "Undecided exact overlap for " << task.shard_id << "\n";
                sr.outcome = rsa_devices::ShardOutcome::TransientError;
                sr.error_message = "voxel_undecided";
                return sr;
            }
            bool cold_ok = true;
            double cold_ms = 0.0;
            if (cli.strict_cert && r.endpoint_status == "STRICT_SATURATED" && !cert_path.empty()) {
                const auto cv = cold_verifier::verify_certificate_file(cert_path, sh, cli.L, seed, resolved_threads);
                cold_ok = cv.passed && cv.sha256 == r.cert_sha256 &&
                          cv.n_placed == static_cast<uint32_t>(r.final_accepted) && cv.coverage == r.final_coverage;
                cold_ms = cv.wall_ms;
                if (!cold_ok) {
                    cold_failure = true;
                    sr.outcome = rsa_devices::ShardOutcome::TransientError;
                    sr.error_message = "cold verification failed: " + cv.error;
                    std::cerr << task.shard_id << ": " << sr.error_message << "\n";
                    return sr;
                }
            }
            sr.outcome = rsa_devices::ShardOutcome::Success;
            sr.output_bytes = serialize_result_json(r, cold_ms, cold_ok);
            sr.metrics.single_gpu_kernel_ms = r.kernel_ms;
            sr.metrics.has_kernel_time = r.kernel_ms > 0.0;
            sr.metrics.gross_proposals = r.gross_proposals;
            sr.metrics.accepted_moves = r.accepted_moves;
            sr.metrics.boxes_processed = r.n_cert_leaves;
            sr.metrics.certified_boxes = r.n_cert_leaves;
            sr.metrics.unresolved_boxes = r.surviving_voxels;
            sr.metrics.realizations_completed = 1ULL;
            sr.metrics.zero_tolerance_verified = (r.zero_tolerance_verified && cold_ok);
            if (r.endpoint_status == "STRICT_SATURATED" && sr.metrics.zero_tolerance_verified) {
                sr.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
            } else if (r.endpoint_status == "voxel_eliminated_fp64") {
                sr.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            } else if (r.endpoint_status == "rejection_stall") {
                sr.metrics.certification_status = rsa_devices::CertStatus::RejectionStall;
            } else {
                sr.metrics.certification_status = rsa_devices::CertStatus::CertifiedPartial;
            }
            {
                std::lock_guard<std::mutex> lk(sample_mutex);
                samples[task.shard_id] = {r.final_coverage, r.endpoint_status,
                                          static_cast<uint64_t>(r.overlap_pairs)};
            }
            return sr;
        };

        rsa_devices::MultiGpuRunner runner(rcfg);
        rsa_devices::TelemetrySummary summary{};
        if (effective_wave_batch > 1) {
            summary = runner.run_waves_on_slots(tasks, [&](int gpu_id, [[maybe_unused]] int slot,
                                                           rsa_devices::MultiGpuRunner::SlotWaveContext& ctx) {
                rsa_voxel::VoxelRunConfig base_vcfg;
                base_vcfg.L = cli.L;
                base_vcfg.tau_prefill = cli.tau_prefill;
                base_vcfg.voxel_finish = true;
                base_vcfg.strict_cert = false;
                base_vcfg.init_voxel_dx = cli.init_dx;
                base_vcfg.init_lt = cli.init_lt;
                base_vcfg.max_voxel_levels = cli.max_levels;
                base_vcfg.phase_a_batch_size = cli.batch_size;
                base_vcfg.prefill_batch_size = cli.prefill_batch_size;
                base_vcfg.rng_kind = cli.rng_kind;
                base_vcfg.narrow_pocket_rescue = cli.narrow_pocket_rescue;
                base_vcfg.host_threads = resolved_threads;
                base_vcfg.host_pool = slot_pools.at(static_cast<size_t>(slot)).get();
                base_vcfg.compute_structure_factor = cli.compute_sk;
                base_vcfg.gpu_id = gpu_id;
#if defined(__CUDACC__)
                base_vcfg.workspace = &workspaces.at(slot);
#endif
                rsa_voxel::WaveBatchRunner wave_runner;
                uint64_t next_tag = 1ULL;
                std::map<uint64_t, rsa_devices::MultiGpuRunner::PendingShard> in_flight;

                while (ctx.gpu_online()) {
                    bool claimed_any = false;
                    auto claim_cb = [&](uint64_t& out_seed, uint64_t& out_tag) -> bool {
                        if (!ctx.gpu_online()) return false;
                        rsa_devices::MultiGpuRunner::PendingShard item{};
                        if (!ctx.try_claim(item)) return false;
                        claimed_any = true;
                        out_seed = seeds.at(item.task.shard_id);
                        out_tag = next_tag++;
                        in_flight.emplace(out_tag, std::move(item));
                        return true;
                    };
                    auto complete_cb = [&](uint64_t tag, rsa_voxel::VoxelRunResult&& r) {
                        auto it = in_flight.find(tag);
                        if (it == in_flight.end()) return;
                        auto pending = std::move(it->second);
                        in_flight.erase(it);
                        auto sr = build_shard_result(pending.task, r, "", seeds.at(pending.task.shard_id));
                        ctx.commit(std::move(pending), std::move(sr), r.wall_ms);
                    };

                    try {
                        wave_runner.run_stream(sh, base_vcfg, static_cast<uint32_t>(effective_wave_batch),
                                               claim_cb, complete_cb);
#if defined(__CUDACC__)
                    } catch (const rsa_voxel::CudaFailure& err) {
                        const auto outcome = rsa_devices::detail::is_fatal_cuda_error(err.code)
                            ? rsa_devices::ShardOutcome::GpuHardwareError
                            : rsa_devices::ShardOutcome::TransientError;
                        for (auto& kv : in_flight) {
                            rsa_devices::ShardExecResult sr{};
                            sr.outcome = outcome;
                            sr.error_message = err.what();
                            ctx.commit(std::move(kv.second), std::move(sr), 0.0);
                        }
                        in_flight.clear();
#endif
                    } catch (const std::exception& ex) {
                        for (auto& kv : in_flight) {
                            rsa_devices::ShardExecResult sr{};
                            sr.outcome = rsa_devices::ShardOutcome::TransientError;
                            sr.error_message = std::string("wave exception: ") + ex.what();
                            ctx.commit(std::move(kv.second), std::move(sr), 0.0);
                        }
                        in_flight.clear();
                    }

                    if (!claimed_any) {
                        if (ctx.all_work_done()) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                try { wave_runner.release(); }
                catch (const std::exception& ex) { std::cerr << "wave runner release: " << ex.what() << "\n"; }
            });
        } else {
            summary = runner.run_on_slots(tasks, [&](int gpu_id, [[maybe_unused]] int slot, const rsa_devices::ShardTask& task, int /*attempt*/) -> rsa_devices::ShardExecResult {
                rsa_voxel::VoxelRunConfig vcfg;
                vcfg.L = cli.L;
                vcfg.seed = seeds.at(task.shard_id);
                vcfg.tau_prefill = cli.tau_prefill;
                vcfg.voxel_finish = cli.voxel_finish;
                vcfg.strict_cert = cli.strict_cert;
                vcfg.init_voxel_dx = cli.init_dx;
                vcfg.init_lt = cli.init_lt;
                vcfg.max_voxel_levels = cli.max_levels;
                vcfg.phase_a_batch_size = cli.batch_size;
                vcfg.prefill_batch_size = cli.prefill_batch_size;
                vcfg.rng_kind = cli.rng_kind;
                vcfg.narrow_pocket_rescue = cli.narrow_pocket_rescue;
                vcfg.host_threads = resolved_threads;
                vcfg.host_pool = slot_pools.at(static_cast<size_t>(slot)).get();
                vcfg.compute_structure_factor = cli.compute_sk;
                vcfg.gpu_id = gpu_id;
#if defined(__CUDACC__)
                vcfg.workspace = &workspaces.at(slot);
#endif

                std::string cert_path;
                if (cli.strict_cert) {
                    cert_path = (out_dir / "certs" / (task.shard_id + ".rsa_cert")).string();
                    vcfg.cert_out_path = cert_path;
                }

                rsa_voxel::VoxelRunResult r;
#if defined(__CUDACC__)
                try {
#endif
                    r = rsa_voxel::run_voxel_strict_rsa(sh, vcfg);
#if defined(__CUDACC__)
                } catch (const rsa_voxel::CudaFailure& err) {
                    rsa_devices::ShardExecResult sr{};
                    sr.outcome = rsa_devices::detail::is_fatal_cuda_error(err.code)
                        ? rsa_devices::ShardOutcome::GpuHardwareError : rsa_devices::ShardOutcome::TransientError;
                    sr.error_message = err.what();
                    return sr;
                }
#endif
                return build_shard_result(task, r, cert_path, vcfg.seed);
            });
        }

#if defined(__CUDACC__)
        for (auto& ws : workspaces) ws.release();
#endif
        if (cold_failure || summary.failed_shards || summary.completed_shards != tasks.size() ||
            !summary.progress_write_ok || samples.size() != tasks.size()) {
            std::cerr << "voxel run failed; completed " << summary.completed_shards << "/" << tasks.size() << "\n";
            for (const auto& g : summary.gpus) {
                if (!g.active || !g.quarantine_reason.empty()) {
                    std::cerr << "  gpu " << g.gpu_id << " quarantined: " << g.quarantine_reason << "\n";
                }
            }
            return 1;
        }
        std::vector<double> coverages;
        std::vector<uint64_t> incomplete_seeds;
        uint64_t total_strict = 0, total_fp64_zero = 0, total_incomplete = 0, total_overlaps = 0;
        for (const auto& task : tasks) {
            const Sample& sample = samples.at(task.shard_id);
            total_overlaps += sample.overlaps;
            if (sample.endpoint == "STRICT_SATURATED") ++total_strict;
            else if (sample.endpoint == "voxel_eliminated_fp64") ++total_fp64_zero;
            else if (sample.endpoint == "voxel_incomplete") {
                ++total_incomplete;
                incomplete_seeds.push_back(seeds.at(task.shard_id));
            }
            coverages.push_back(sample.coverage);
        }
        if (cli.strict_cert && cli.voxel_finish && total_strict != tasks.size()) {
            std::cerr << "Incomplete strict proof: verified " << total_strict << "/" << tasks.size() << "\n";
            return 1;
        }
        double mean_cov = 0.0, se_cov = 0.0;
        if (!coverages.empty()) {
            for (double c : coverages) mean_cov += c;
            mean_cov /= static_cast<double>(coverages.size());
            if (coverages.size() > 1) {
                double var = 0.0;
                for (double c : coverages) var += (c - mean_cov) * (c - mean_cov);
                se_cov = std::sqrt(var / static_cast<double>(coverages.size() - 1)) /
                         std::sqrt(static_cast<double>(coverages.size()));
            }
        }

        std::cout << std::fixed << std::setprecision(6)
                  << "shape=" << sh.name
                  << " L=" << cli.L
                  << " shards=" << summary.completed_shards << "/" << summary.total_shards
                  << " resumed=" << summary.skipped_resumed_shards
                  << " mean_theta=";
        if (total_incomplete > 0) {
            std::cout << "incomplete";
        } else {
            std::cout << mean_cov << "+-" << se_cov;
        }
        std::cout << " STRICT_SATURATED=" << total_strict
                  << " vox_fp64=" << total_fp64_zero
                  << " incomplete=" << total_incomplete
                  << " overlaps=" << total_overlaps << "\n"
                  << "  wall_ms=" << std::setprecision(2) << summary.cluster_wall_ms
                  << " sum_kernel_ms=" << summary.sum_single_gpu_kernel_ms
                  << " gross_props/s(wall)=" << summary.gross_proposals_per_sec_wall
                  << " acc_moves/s(wall)=" << summary.accepted_moves_per_sec_wall << "\n";
        if (!incomplete_seeds.empty()) {
            std::cerr << "WARNING: " << incomplete_seeds.size() << "/" << tasks.size()
                      << " box(es) did not reach saturation (voxel_incomplete), seeds=[";
            for (size_t i = 0; i < incomplete_seeds.size(); ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << incomplete_seeds[i];
            }
            std::cerr << "]\n";
        }
        if (total_overlaps != 0) return 1;
        return total_incomplete == 0 ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "FATAL: " << ex.what() << "\n";
        return 1;
    }
}

#endif // host CLI
