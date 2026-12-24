// Disk-only moat ensemble driver.
#include "moat_r2_kernels.cuh"

#ifndef __CUDA_ARCH__
#include "../orchestrator/multi_gpu.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#ifndef MOAT_CUDA_ARCH_STR
#define MOAT_CUDA_ARCH_STR "native"
#endif
#endif

#include <bit>
#include <cinttypes>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {
struct CliConfig {
    moat_r2::DiskMoatParams disk;
    uint64_t n_realizations = 10000;
    uint64_t seed_id_offset = 0;
#if defined(__CUDACC__)
    int shards = 0; // Size the default GPU shards after parsing the ensemble.
#else
    int shards = 32;
#endif
    int gpus = 1;
    bool pin_cpu = false;
    std::string checkpoint_dir = "moat_checkpoints";
    std::string out_path = "moat_r2_result.json";
};

struct ShardHeader {
    uint64_t magic;
    uint64_t start_seed_id;
    uint64_t count;
    uint32_t record_size;
    uint32_t mode_tag;
};

constexpr uint64_t kShardMagic = 0x4D4F415452325631ULL; // "MOATR2V1"

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --mode disks                 Hard disks of diameter one\n"
        "  --r-in <double>               Target radius R_in (>= 0.5)\n"
        "  --r-out <double>              Outer window radius R_out\n"
        "  --t1 <double>                 Single-pass horizon t_1\n"
        "  --h-coarse <double>           Optional coarse moat cell size\n"
        "  --h-fine <double>             Optional fine moat cell size\n"
        "  --n-realizations <uint64>     Total independent realizations\n"
        "  --seed-base <uint64>          Deterministic seed base\n"
        "  --seed-id-offset <uint64>     Global starting seed_id offset (default: 0)\n"
        "  --shards <int>                Number of checkpointed shards (GPU default ~32768 records/shard, CPU 32)\n"
        "  --gpus <int>                  Number of GPU / CPU worker threads (default: 1)\n"
        "  --pin-cpu                     Enable pthread CPU core affinity pinning\n"
        "  --checkpoint-dir <dir>        Atomic checkpoint & manifest directory\n"
        "  --out <path>                  Output JSON report path\n",
        prog
    );
}

CliConfig parse_args(int argc, char** argv) {
    CliConfig cfg{};
    auto parse_u64_dec = [](const char* s, const char* flag) -> uint64_t {
        const std::string str(s);
        if (str.empty())
            throw std::runtime_error(std::string("Invalid decimal uint64 for ") + flag);
        for (char c : str) {
            if (c < '0' || c > '9')
                throw std::runtime_error(std::string("Invalid decimal uint64 for ") + flag);
        }
        size_t pos = 0;
        const unsigned long long v = std::stoull(str, &pos, 10);
        if (pos != str.size())
            throw std::runtime_error(std::string("Invalid decimal uint64 for ") + flag);
        return static_cast<uint64_t>(v);
    };
    auto parse_u64_dec_or_hex = [&](const char* s, const char* flag) -> uint64_t {
        const std::string str(s);
        if (str.size() >= 2 && str[0] == '0' && (str[1] == 'x' || str[1] == 'X')) {
            if (str.size() == 2)
                throw std::runtime_error(std::string("Invalid hex uint64 for ") + flag);
            for (size_t k = 2; k < str.size(); ++k) {
                const char c = str[k];
                const bool is_hex = (c >= '0' && c <= '9') ||
                                    (c >= 'a' && c <= 'f') ||
                                    (c >= 'A' && c <= 'F');
                if (!is_hex)
                    throw std::runtime_error(std::string("Invalid hex uint64 for ") + flag);
            }
            size_t pos = 0;
            const unsigned long long v = std::stoull(str.substr(2), &pos, 16);
            if (pos != str.size() - 2)
                throw std::runtime_error(std::string("Invalid hex uint64 for ") + flag);
            return static_cast<uint64_t>(v);
        }
        return parse_u64_dec(s, flag);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--mode") {
            if (std::string(need("--mode")) != "disks")
                throw std::runtime_error("Only --mode disks is supported");
        } else if (a == "--r-in") {
            cfg.disk.R_in = std::stod(need("--r-in"));
        } else if (a == "--r-out") {
            cfg.disk.R_out = std::stod(need("--r-out"));
        } else if (a == "--t1") {
            cfg.disk.t1 = std::stod(need("--t1"));
        } else if (a == "--h-coarse") {
            cfg.disk.h_coarse = std::stod(need("--h-coarse"));
        } else if (a == "--h-fine") {
            cfg.disk.h_fine = std::stod(need("--h-fine"));
        } else if (a == "--n-realizations") {
            cfg.n_realizations = parse_u64_dec(need("--n-realizations"), "--n-realizations");
        } else if (a == "--seed-base") {
            cfg.disk.seed_base = parse_u64_dec_or_hex(need("--seed-base"), "--seed-base");
        } else if (a == "--seed-id-offset") {
            cfg.seed_id_offset = parse_u64_dec(need("--seed-id-offset"), "--seed-id-offset");
        } else if (a == "--shards") {
            cfg.shards = std::stoi(need("--shards"));
            if (cfg.shards < 1) throw std::runtime_error("Invalid shard count");
        } else if (a == "--gpus") {
            cfg.gpus = std::stoi(need("--gpus"));
        } else if (a == "--pin-cpu") {
            cfg.pin_cpu = true;
        } else if (a == "--checkpoint-dir") {
            cfg.checkpoint_dir = need("--checkpoint-dir");
        } else if (a == "--out") {
            cfg.out_path = need("--out");
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }
    if (!moat_r2::valid_disk_params(cfg.disk))
        throw std::runtime_error("Unsupported disk window, time horizon, or grid resolution");
#if defined(__CUDACC__)
    if (!cfg.shards && cfg.n_realizations && cfg.gpus > 0) {
        const uint64_t waves = 1 + (cfg.n_realizations - 1) / (32768ULL * cfg.gpus);
        cfg.shards = static_cast<int>(std::min<uint64_t>(INT_MAX, waves * cfg.gpus));
    }
#endif
    if (!cfg.n_realizations || cfg.shards < 1 || cfg.gpus < 1 ||
        cfg.n_realizations > std::vector<moat_stats::MoatSampleRecord>().max_size())
        throw std::runtime_error("Invalid realization, shard, or worker count");
    if (UINT64_MAX - cfg.seed_id_offset < cfg.n_realizations - 1ULL)
        throw std::runtime_error("seed_id_offset + n_realizations - 1 overflows uint64");
    const auto output = fs::weakly_canonical(fs::absolute(cfg.out_path));
    const auto root = fs::weakly_canonical(fs::absolute(cfg.checkpoint_dir));
    const auto rel = output.lexically_relative(root);
    if (!rel.empty()) {
        const auto first = *rel.begin();
        if (first == "manifest.jsonl" || first == "progress.json" ||
            first == rsa_devices::kTmpInflightDirName || first == "shards" || first == ".")
            throw std::runtime_error("Output report collides with checkpoint storage");
    }
    return cfg;
}

using DiskRecord = moat_stats::MoatSampleRecord;

std::string serialize_shard_records(
    uint64_t start_seed_id,
    const DiskRecord* records, size_t count
) {
    ShardHeader hdr{};
    hdr.magic = kShardMagic;
    hdr.start_seed_id = start_seed_id;
    hdr.count = count;
    hdr.record_size = static_cast<uint32_t>(sizeof(DiskRecord));
    hdr.mode_tag = 1;

    std::string bytes;
    bytes.reserve(sizeof(ShardHeader) + count * sizeof(DiskRecord));
    bytes.append(reinterpret_cast<const char*>(&hdr), sizeof(ShardHeader));
    if (count) {
        bytes.append(reinterpret_cast<const char*>(records), count * sizeof(DiskRecord));
    }
    return bytes;
}

bool load_shard_records(const fs::path& path, uint64_t start, uint64_t count, DiskRecord* records) {
    std::ifstream ifs(path, std::ios::binary);
    ShardHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) ||
        hdr.magic != kShardMagic || hdr.record_size != sizeof(DiskRecord) || hdr.mode_tag != 1 ||
        hdr.start_seed_id != start || hdr.count != count) return false;
    return bool(ifs.read(reinterpret_cast<char*>(records), count * sizeof(DiskRecord))) &&
           ifs.peek() == std::char_traits<char>::eof();
}

std::string disk_payload(const moat_r2::DiskMoatParams& p, uint64_t start, uint64_t count) {
    std::ostringstream out;
#if defined(__CUDACC__)
    out << "backend=cuda_" MOAT_CUDA_ARCH_STR ";";
#else
    out << "backend=cpu;";
#endif
    out << "rng=philox4x32_10;mode=disks;R_in=" << std::bit_cast<uint64_t>(p.R_in)
        << ";R_out=" << std::bit_cast<uint64_t>(p.R_out) << ";t1=" << std::bit_cast<uint64_t>(p.t1)
        << ";h_coarse=" << std::bit_cast<uint64_t>(p.h_coarse) << ";h_fine=" << std::bit_cast<uint64_t>(p.h_fine)
        << ";seed_base=" << p.seed_base << ";start_id=" << start << ";count=" << count;
    return out.str();
}

#if defined(__CUDACC__)
// Per-GPU persistent CUDA scratch pool manager (zero malloc inside kernels!)
struct CudaDiskPool {
    int device_id = -1;
    moat_r2::DiskMoatFastScratch* d_fast = nullptr;
    moat_r2::DiskMoatScratch* d_slow = nullptr;
    DiskRecord* d_out = nullptr;
    unsigned* d_indices = nullptr;
    unsigned* d_slow_count = nullptr;
    unsigned slots = 0, slow_slots = 0;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;

    CudaDiskPool() = default;
    CudaDiskPool(const CudaDiskPool&) = delete;
    CudaDiskPool& operator=(const CudaDiskPool&) = delete;

    ~CudaDiskPool() {
        if (device_id >= 0) cudaSetDevice(device_id);
        if (d_fast) cudaFree(d_fast);
        if (d_slow) cudaFree(d_slow);
        if (d_indices) cudaFree(d_indices);
        if (d_slow_count) cudaFree(d_slow_count);
        if (d_out) cudaFree(d_out);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
    }

    cudaError_t ensure(int gpu_id, size_t needed_out) {
        device_id = gpu_id;
        cudaError_t e = cudaSetDevice(device_id);
        if (e != cudaSuccess) return e;
        if (!ev_start) {
            e = cudaDeviceSetLimit(cudaLimitStackSize, 4096);
            if (e != cudaSuccess) return e;
            e = cudaEventCreate(&ev_start);
            if (e != cudaSuccess) return e;
        }
        if (!ev_stop) {
            e = cudaEventCreate(&ev_stop);
            if (e != cudaSuccess) return e;
        }
        if (!d_fast) {
            size_t free_b, total_b;
            if ((e = cudaMemGetInfo(&free_b, &total_b)) != cudaSuccess) return e;
            const size_t per_slot = sizeof(*d_fast) + sizeof(*d_out) + sizeof(*d_indices);
            slots = static_cast<unsigned>(std::min({size_t(32768), (free_b * 6 / 10) / per_slot, needed_out}));
            if (!slots) return cudaErrorMemoryAllocation;
            if ((e = cudaMalloc(&d_fast, slots * sizeof(*d_fast))) != cudaSuccess) return e;
        }
        if (!d_indices && (e = cudaMalloc(&d_indices, slots * sizeof(*d_indices))) != cudaSuccess) return e;
        if (!d_slow_count && (e = cudaMalloc(&d_slow_count, sizeof(*d_slow_count))) != cudaSuccess) return e;
        if (!d_out && (e = cudaMalloc(&d_out, slots * sizeof(*d_out))) != cudaSuccess) return e;
        return cudaSuccess;
    }

    cudaError_t ensure_slow() {
        if (d_slow) return cudaSuccess;
        size_t free_b, total_b;
        cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
        if (e != cudaSuccess) return e;
        slow_slots = static_cast<unsigned>(std::min<size_t>(std::min(128u, slots), free_b / 2 / sizeof(*d_slow)));
        if (!slow_slots) return cudaErrorMemoryAllocation;
        return cudaMalloc(&d_slow, slow_slots * sizeof(*d_slow));
    }

    cudaError_t stop_timer(double& kernel_ms) {
        cudaError_t e;
        float elapsed;
        if ((e = cudaGetLastError()) != cudaSuccess ||
            (e = cudaEventRecord(ev_stop)) != cudaSuccess ||
            (e = cudaEventSynchronize(ev_stop)) != cudaSuccess ||
            (e = cudaEventElapsedTime(&elapsed, ev_start, ev_stop)) != cudaSuccess) return e;
        kernel_ms += elapsed;
        return cudaSuccess;
    }

    cudaError_t run(uint64_t start, uint64_t count, const moat_r2::DiskMoatParams& params,
                    DiskRecord* records, double& kernel_ms, uint64_t& slow_count) {
        cudaError_t e;
        for (uint64_t offset = 0; offset < count; offset += slots) {
            const unsigned n = static_cast<unsigned>(std::min<uint64_t>(slots, count - offset));
            if ((e = cudaMemset(d_slow_count, 0, sizeof(*d_slow_count))) != cudaSuccess ||
                (e = cudaEventRecord(ev_start)) != cudaSuccess) return e;
            moat_r2::disk_moat_fast_kernel<<<(n + 127) / 128, 128>>>(
                start + offset, n, params, d_fast, d_out, d_indices, d_slow_count);
            if ((e = stop_timer(kernel_ms)) != cudaSuccess) return e;
            unsigned n_slow;
            if ((e = cudaMemcpy(&n_slow, d_slow_count, sizeof(n_slow), cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
            if (n_slow) {
                slow_count += n_slow;
                if ((e = ensure_slow()) != cudaSuccess || (e = cudaEventRecord(ev_start)) != cudaSuccess) return e;
                const unsigned active = std::min(n_slow, slow_slots);
                moat_r2::disk_moat_fallback_kernel<<<(active + 63) / 64, 64>>>(
                    start + offset, d_indices, n_slow, params, d_slow, active, d_out);
                if ((e = stop_timer(kernel_ms)) != cudaSuccess) return e;
            }
            if ((e = cudaMemcpy(records + offset, d_out, n * sizeof(*d_out), cudaMemcpyDeviceToHost)) != cudaSuccess)
                return e;
        }
        return cudaSuccess;
    }
};

#endif

void write_ensemble_stats_json(std::ostringstream& js, const moat_stats::MoatEnsembleStats& s, const std::string& ind) {
    js << std::setprecision(17);
    js << ind << "\"n\": " << s.n << ",\n"
       << ind << "\"n_sealed\": " << s.n_sealed << ",\n"
       << ind << "\"n_unsealed\": " << s.n_unsealed << ",\n"
       << ind << "\"p_seal\": " << s.p_seal << ",\n"
       << ind << "\"delta_emp\": " << s.delta_emp << ",\n"
       << ind << "\"delta_cp95_ub\": " << moat_stats::format_ub_outward(s.delta_cp95_ub, 9) << ",\n"
       << ind << "\"delta_cp999_ub\": " << moat_stats::format_ub_outward(s.delta_cp999_ub, 9) << ",\n"
       << ind << "\"n_target_empty\": " << s.n_target_empty << ",\n"
       << ind << "\"n_u_in_target\": " << s.n_u_in_target << ",\n"
       << ind << "\"n_sealed_coarse\": " << s.n_sealed_coarse << ",\n"
       << ind << "\"n_undecided_samples\": " << s.n_undecided_samples << ",\n"
       << ind << "\"n_boundary_ambig_samples\": " << s.n_boundary_ambig_samples << ",\n"
       << ind << "\"n_unc_overflow_samples\": " << s.n_unc_overflow_samples << ",\n"
       << ind << "\"n_acc_overflow_samples\": " << s.n_acc_overflow_samples << ",\n"
       << ind << "\"n_acc_slot_collisions\": " << s.n_acc_slot_collisions << ",\n"
       << ind << "\"n_rng_overflow_samples\": " << s.n_rng_overflow_samples << ",\n"
       << ind << "\"mean_lb_iv\": [" << moat_stats::format_lb_outward(s.mean_lb.lo, 9) << ", " << moat_stats::format_ub_outward(s.mean_lb.hi, 9) << "],\n"
       << ind << "\"mean_ub_geom_iv\": [" << moat_stats::format_lb_outward(s.mean_ub_geom.lo, 9) << ", " << moat_stats::format_ub_outward(s.mean_ub_geom.hi, 9) << "],\n"
       << ind << "\"mean_ub_triv_iv\": [" << moat_stats::format_lb_outward(s.mean_ub_triv.lo, 9) << ", " << moat_stats::format_ub_outward(s.mean_ub_triv.hi, 9) << "],\n"
       << ind << "\"sd_lb_iv\": [" << moat_stats::format_lb_outward(s.sd_lb.lo, 9) << ", " << moat_stats::format_ub_outward(s.sd_lb.hi, 9) << "],\n"
       << ind << "\"sd_ub_geom_iv\": [" << moat_stats::format_lb_outward(s.sd_ub_geom.lo, 9) << ", " << moat_stats::format_ub_outward(s.sd_ub_geom.hi, 9) << "],\n"
       << ind << "\"mean_center_theta_sealed\": " << s.mean_center_theta_sealed << ",\n"
       << ind << "\"mean_gap_sealed\": " << s.mean_gap_sealed << ",\n"
       << ind << "\"max_gap_sealed\": " << s.max_gap_sealed << ",\n"
       << ind << "\"mean_gap_geom\": " << s.mean_gap_geom << ",\n"
       << ind << "\"mean_gap_triv\": " << s.mean_gap_triv << ",\n"
       << ind << "\"hoeffding_999_triv\": [" << moat_stats::format_lb_outward(s.hoeffding_999_triv_lb, 9) << ", " << moat_stats::format_ub_outward(s.hoeffding_999_triv_ub, 9) << "],\n"
       << ind << "\"hoeffding_999_geom\": [" << moat_stats::format_lb_outward(s.hoeffding_999_geom_lb, 9) << ", " << moat_stats::format_ub_outward(s.hoeffding_999_geom_ub, 9) << "],\n"
       << ind << "\"eb_999_triv\": [" << moat_stats::format_lb_outward(s.eb_999_triv_lb, 9) << ", " << moat_stats::format_ub_outward(s.eb_999_triv_ub, 9) << "],\n"
       << ind << "\"eb_999_geom\": [" << moat_stats::format_lb_outward(s.eb_999_geom_lb, 9) << ", " << moat_stats::format_ub_outward(s.eb_999_geom_ub, 9) << "],\n"
       << ind << "\"eb_999_geom_outward_6dp\": [\"" << moat_stats::format_lb_outward(s.eb_999_geom_lb, 6)
       << "\", \"" << moat_stats::format_ub_outward(s.eb_999_geom_ub, 6) << "\"]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliConfig cfg = parse_args(argc, argv);

        const int n_shards = static_cast<int>(std::min<uint64_t>(cfg.shards, cfg.n_realizations));
        std::vector<rsa_devices::ShardTask> tasks;
        tasks.reserve(static_cast<size_t>(n_shards));

        struct ShardSpec {
            size_t shard_idx = 0;
            uint64_t start_id = 0;
            uint64_t local_offset = 0;
            uint64_t count = 0;
        };
        std::unordered_map<std::string, ShardSpec> spec_by_id;

        const uint64_t base_per = cfg.n_realizations / static_cast<uint64_t>(n_shards);
        const uint64_t rem = cfg.n_realizations % static_cast<uint64_t>(n_shards);
        uint64_t cursor = 0;
        for (int s = 0; s < n_shards; ++s) {
            const uint64_t cnt = base_per + (static_cast<uint64_t>(s) < rem ? 1ULL : 0ULL);
            const uint64_t global_start = cfg.seed_id_offset + cursor;
            char sid[32];
            std::snprintf(sid, sizeof(sid), "shard_%05d", s);
            rsa_devices::ShardTask t{};
            t.shard_id = sid;
            t.verifier_version = "disk-moat-v3-philox";
            t.payload = disk_payload(cfg.disk, global_start, cnt);
            t.task_type = "moat_r2_disks";
            t.priority = 0;
            t.estimated_cost = static_cast<double>(cnt);
            t.output_relpath = std::string("shards/") + sid + ".bin";
            t.max_retries = 3;
            tasks.push_back(t);
            spec_by_id[t.shard_id] = ShardSpec{static_cast<size_t>(s), global_start, cursor, cnt};
            cursor += cnt;
        }

        std::vector<DiskRecord> all_recs(cfg.n_realizations);
        rsa_devices::RuntimeConfig rt_cfg{};
        rt_cfg.out_dir = cfg.checkpoint_dir;
        rt_cfg.num_gpus = cfg.gpus;
        rt_cfg.pin_cpu = cfg.pin_cpu;
        rt_cfg.verify_existing_on_start = true;
        rt_cfg.write_progress_json = true;
        rt_cfg.validate_resumed = [&](const rsa_devices::ShardTask& t, const rsa_devices::ReceiptRecord&) {
            const auto sp = spec_by_id.at(t.shard_id);
            return load_shard_records(fs::path(cfg.checkpoint_dir) / t.resolved_relpath(),
                                      sp.start_id, sp.count, all_recs.data() + sp.local_offset);
        };

#if defined(__CUDACC__)
        std::vector<CudaDiskPool> disk_pools(cfg.gpus);
#endif
        std::vector<uint64_t> shard_slow_counts(static_cast<size_t>(n_shards), 0ULL);

        rsa_devices::MultiGpuRuntime runtime(rt_cfg);
        const auto summary = runtime.run(tasks, [&](int gpu_id, const rsa_devices::ShardTask& t, int /*attempt*/) -> rsa_devices::ShardExecResult {
            rsa_devices::ShardExecResult res{};
            const ShardSpec sp = spec_by_id.at(t.shard_id);

            const auto& dp = cfg.disk;
            DiskRecord* const recs = all_recs.data() + sp.local_offset;
            uint64_t shard_slow = 0;
#if defined(__CUDACC__)
            CudaDiskPool& pool = disk_pools.at(gpu_id);
            auto failed = [&](cudaError_t error) {
                if (error == cudaSuccess) return false;
                res.outcome = rsa_devices::ShardOutcome::GpuHardwareError;
                res.error_message = cudaGetErrorString(error);
                return true;
            };
            if (failed(pool.ensure(gpu_id, sp.count))) return res;
            if (failed(pool.run(sp.start_id, sp.count, dp, recs, res.metrics.single_gpu_kernel_ms, shard_slow))) return res;
            res.metrics.has_kernel_time = true;
#else
            (void)gpu_id;
            thread_local std::unique_ptr<moat_r2::DiskMoatFastScratch> fast;
            thread_local std::unique_ptr<moat_r2::DiskMoatScratch> slow;
            if (!fast) fast = std::make_unique<moat_r2::DiskMoatFastScratch>();
            for (uint64_t i = 0; i < sp.count; ++i) {
                auto& rec = recs[i];
                moat_r2::run_disk_moat_realization_impl<true>(sp.start_id + i, dp, fast.get(), rec);
                if (rec.flags == moat_r2::NEEDS_SLOW_PATH) {
                    ++shard_slow;
                    if (!slow) slow = std::make_unique<moat_r2::DiskMoatScratch>();
                    rec = moat_r2::run_disk_moat_realization(sp.start_id + i, dp, slow.get());
                }
            }
#endif
            uint64_t props = 0, accs = 0, sealed = 0, unresolved = 0;
            for (size_t i = 0; i < sp.count; ++i) {
                const auto& r = recs[i];
                props += r.n_proposals;
                accs += (r.n_acc_phase1 + r.n_acc_finisher);
                if (r.sealed && !r.rng_overflow) ++sealed;
                if (!r.sealed || r.hit_min_side || r.hit_cell_cap || r.hit_boundary_ambig || r.rng_overflow) ++unresolved;
            }
            shard_slow_counts[sp.shard_idx] = shard_slow;
            res.outcome = rsa_devices::ShardOutcome::Success;
            res.output_bytes = serialize_shard_records(sp.start_id, recs, sp.count);
            res.metrics.gross_proposals = props;
            res.metrics.accepted_moves = accs;
            res.metrics.realizations_completed = sp.count;
            res.metrics.certified_boxes = sealed;
            res.metrics.unresolved_boxes = unresolved;
            res.metrics.zero_tolerance_verified = false;
            res.metrics.certification_status = rsa_devices::CertStatus::CertifiedPartial;
            return res;
        });

        if (summary.failed_shards > 0 || summary.completed_shards != tasks.size()) {
            std::fprintf(stderr, "ERROR: %" PRIu64 " shard(s) failed!\n", summary.failed_shards);
            return 2;
        }

        uint64_t n_slow_fallback_samples = 0;
        for (uint64_t c : shard_slow_counts) n_slow_fallback_samples += c;

        char seed_base_hex[32];
        std::snprintf(seed_base_hex, sizeof(seed_base_hex), "0x%016" PRIx64, cfg.disk.seed_base);
        // Aggregate all shards in canonical shard order [0 .. n_shards - 1]
        std::ostringstream js;
        js << std::setprecision(17);
        js << "{\n";
#if defined(__CUDACC__)
        js << "  \"backend\": \"cuda_" MOAT_CUDA_ARCH_STR "\",\n";
#else
        js << "  \"backend\": \"cpu_host\",\n";
#endif
        js << "  \"mode\": \"disks\",\n"
           << "  \"evidence\": \"Tier 4: sampled disk coupling bounds, no independently cold-audited ensemble\",\n"
           << "  \"params\": {\n"
           << "    \"r_in\": " << cfg.disk.R_in << ",\n"
           << "    \"r_out\": " << cfg.disk.R_out << ",\n"
           << "    \"t1\": " << cfg.disk.t1 << ",\n"
           << "    \"h_coarse\": " << cfg.disk.h_coarse << ",\n"
           << "    \"h_fine\": " << cfg.disk.h_fine << ",\n"
           << "    \"n_realizations\": " << cfg.n_realizations << ",\n"
           << "    \"shards\": " << n_shards << ",\n"
           << "    \"gpus\": " << cfg.gpus << ",\n"
           << "    \"seed_base\": " << cfg.disk.seed_base << ",\n"
           << "    \"seed_base_hex\": \"" << seed_base_hex << "\",\n"
           << "    \"seed_id_offset\": " << cfg.seed_id_offset << "\n"
           << "  },\n"
           << "  \"telemetry\": {\n"
           << "    \"cluster_wall_ms\": " << summary.cluster_wall_ms << ",\n"
           << "    \"sum_single_gpu_kernel_ms\": " << summary.sum_single_gpu_kernel_ms << ",\n"
           << "    \"realizations_completed\": " << summary.realizations_completed << ",\n"
           << "    \"realizations_per_sec_wall\": " << summary.realizations_per_sec_wall << ",\n"
           << "    \"gross_proposals\": " << summary.gross_proposals << ",\n"
           << "    \"accepted_moves\": " << summary.accepted_moves << ",\n"
           << "    \"gross_proposals_per_sec_wall\": " << summary.gross_proposals_per_sec_wall << ",\n"
           << "    \"accepted_moves_per_sec_wall\": " << summary.accepted_moves_per_sec_wall << ",\n"
           << "    \"gross_proposals_per_sec_kernel\": " << summary.gross_proposals_per_sec_kernel << ",\n"
           << "    \"accepted_moves_per_sec_kernel\": " << summary.accepted_moves_per_sec_kernel << ",\n"
           << "    \"n_slow_fallback_samples_this_run\": " << n_slow_fallback_samples << "\n"
           << "  },\n";

        const auto records_sha = rsa_devices::Sha256::hash_bytes(all_recs.data(), all_recs.size() * sizeof(DiskRecord));
        const auto st = moat_stats::aggregate_moat_stats(all_recs, 0.001);
        js << "  \"shape\": \"hard_disk_diam1\",\n"
           << "  \"records_sha256\": \"" << records_sha << "\",\n"
           << "  \"stats\": {\n";
        write_ensemble_stats_json(js, st, "    ");
        js << "  }\n}\n";
        std::fprintf(stderr, "disks N=%" PRIu64 ", sealed=%" PRIu64 ", 99.9%% EB CI=[%s, %s]\n",
            st.n, st.n_sealed, moat_stats::format_lb_outward(st.eb_999_geom_lb).c_str(),
            moat_stats::format_ub_outward(st.eb_999_geom_ub).c_str());

        const std::string body = js.str();
        const fs::path out_p(cfg.out_path);
        const fs::path parent = out_p.has_parent_path() ? out_p.parent_path() : fs::current_path();
        const fs::path tmp_p = parent / (out_p.filename().string() + ".tmp." + std::to_string(::getpid()));
        std::string ignored_sha;
        if (!rsa_devices::atomic_commit_file(tmp_p, out_p, body.data(), body.size(), ignored_sha)) {
            throw std::runtime_error("Failed to atomically write output JSON: " + cfg.out_path);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}

#endif // !__CUDA_ARCH__
