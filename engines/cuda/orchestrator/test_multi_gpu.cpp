// Pure C++20 native unit & regression test suite for multi_gpu.hpp (ZERO Python required).
//
// Build & run:
//   g++ -O3 -std=c++20 -pthread -Wall -Wextra -Werror test_multi_gpu.cpp -o test_multi_gpu
//   ./test_multi_gpu

#include "multi_gpu.hpp"

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_failures;                                                              \
            return;                                                                    \
        }                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _va = (a);                                                          \
        const auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s != %s\n", __FILE__, __LINE__, #a, #b); \
            ++g_failures;                                                              \
            return;                                                                    \
        }                                                                              \
    } while (0)

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("scheduler_test_" + tag + "_" + std::to_string(ns));
        fs::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void test_sha256_nist_vectors_and_idempotent_finalize() {
    EXPECT_EQ(
        rsa_devices::Sha256::hash_string(""),
        std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    );
    EXPECT_EQ(
        rsa_devices::Sha256::hash_string("abc"),
        std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    );
    EXPECT_EQ(
        rsa_devices::Sha256::hash_string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
    );
    const std::string one_million_a(1000000, 'a');
    EXPECT_EQ(
        rsa_devices::Sha256::hash_string(one_million_a),
        std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")
    );

    // repeated finalize() / digest() / hex_digest() MUST be idempotent!
    rsa_devices::Sha256 h;
    h.update("abc");
    const auto d1 = h.finalize();
    const auto d2 = h.finalize();
    const auto d3 = h.digest();
    const std::string hex1 = h.hex_digest();
    const std::string hex2 = h.finalize_hex();
    EXPECT_TRUE(d1 == d2);
    EXPECT_TRUE(d1 == d3);
    EXPECT_EQ(hex1, std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    EXPECT_EQ(hex2, hex1);

    // Continuing to update after const finalize() must still produce exact hash of "abcdef"
    h.update("def");
    EXPECT_EQ(h.hex_digest(), rsa_devices::Sha256::hash_string("abcdef"));

    std::printf("[PASS] test_sha256_nist_vectors_and_idempotent_finalize\n");
}

void test_cpu_affinity_72_vcpus() {
    for (int g = 0; g < 8; ++g) {
        const auto r = rsa_devices::compute_cpu_affinity(g, 8, 72, 8);
        EXPECT_TRUE(r.valid());
        EXPECT_EQ(r.start_core, g * 8);
        EXPECT_EQ(r.end_core, g * 8 + 7);
        EXPECT_EQ(r.count(), 8);
    }
    std::printf("[PASS] test_cpu_affinity_72_vcpus\n");
}

void test_8worker_work_stealing_lpt_and_telemetry() {
    TempDirGuard tmp("ws64");
    std::vector<rsa_devices::ShardTask> tasks;
    tasks.reserve(64);
    for (int i = 0; i < 64; ++i) {
        rsa_devices::ShardTask t;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "shard_%03d", i);
        t.shard_id = buf;
        t.task_type = (i % 4 == 0) ? "cap_box_subdivision" : "rsa_mc";
        t.priority = (i < 8) ? 2 : ((i < 24) ? 1 : 0);
        t.estimated_cost = 1.0 + static_cast<double>((i * 13) % 19);
        t.payload = "seed=" + std::to_string(1000 + i);
        tasks.push_back(std::move(t));
    }

    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 8;
    cfg.pin_cpu = true;
    cfg.total_vcpus = 0;
    cfg.reserve_host_cores = 4;

    std::mutex order_mu;
    std::vector<std::pair<int, double>> dispatch_order;

    rsa_devices::MultiGpuRuntime rt(cfg);
    const auto summary = rt.run(tasks, [&](int gpu_id, const rsa_devices::ShardTask& t, int attempt) {
        {
            std::lock_guard<std::mutex> lk(order_mu);
            dispatch_order.emplace_back(t.priority, t.estimated_cost);
        }
        const int ms = 1 + (static_cast<int>(t.estimated_cost) % 6);
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));

        rsa_devices::ShardExecResult r;
        r.outcome = rsa_devices::ShardOutcome::Success;
        r.output_bytes = "{\"shard\":\"" + t.shard_id + "\",\"gpu\":" + std::to_string(gpu_id) +
                         ",\"attempt\":" + std::to_string(attempt) + "}\n";
        r.metrics.has_kernel_time = true;
        r.metrics.single_gpu_kernel_ms = static_cast<double>(ms) * 0.85;
        if (t.task_type == "cap_box_subdivision") {
            r.metrics.boxes_processed = 2048;
            r.metrics.certified_boxes = 2048;
            r.metrics.unresolved_boxes = 0;
            r.metrics.zero_tolerance_verified = true;
            r.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
        } else {
            r.metrics.gross_proposals = 500000;
            r.metrics.accepted_moves = 1200;
            r.metrics.realizations_completed = 1;
            r.metrics.zero_tolerance_verified = (t.priority == 2);
            r.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
        }
        return r;
    });

    EXPECT_EQ(summary.total_shards, 64ULL);
    EXPECT_EQ(summary.completed_shards, 64ULL);
    EXPECT_EQ(summary.failed_shards, 0ULL);
    EXPECT_EQ(summary.executed_this_run, 64ULL);
    EXPECT_EQ(summary.skipped_resumed_shards, 0ULL);
    EXPECT_TRUE(summary.progress_write_ok);

    int high_prio_in_first_12 = 0;
    for (size_t i = 0; i < std::min<size_t>(12, dispatch_order.size()); ++i) {
        if (dispatch_order[i].first == 2) ++high_prio_in_first_12;
    }
    EXPECT_EQ(high_prio_in_first_12, 8);

    int active_participants = 0;
    int total_gpu_done = 0;
    for (const auto& g : summary.gpus) {
        EXPECT_TRUE(g.active);
        if (g.total_completed > 0) ++active_participants;
        total_gpu_done += g.total_completed;
    }
    EXPECT_EQ(total_gpu_done, 64);
    EXPECT_TRUE(active_participants >= 4);

    EXPECT_TRUE(summary.gross_proposals > summary.accepted_moves * 100ULL);
    EXPECT_TRUE(summary.gross_proposals_per_sec_kernel > summary.accepted_moves_per_sec_kernel * 100.0);
    EXPECT_TRUE(summary.gross_proposals_per_sec_wall > summary.accepted_moves_per_sec_wall * 100.0);
    EXPECT_EQ(summary.strict_saturated_count, 6ULL);
    EXPECT_EQ(summary.rejection_stall_count, 42ULL);
    EXPECT_EQ(summary.certified_complete_count, 16ULL);
    EXPECT_EQ(summary.certified_partial_count, 0ULL);
    EXPECT_EQ(summary.boxes_processed, 16ULL * 2048ULL);

    for (const auto& t : tasks) {
        EXPECT_TRUE(fs::is_regular_file(tmp.path / t.resolved_relpath()));
    }
    EXPECT_TRUE(fs::is_regular_file(tmp.path / "manifest.jsonl"));
    EXPECT_TRUE(fs::is_regular_file(tmp.path / "progress.json"));

    std::printf("[PASS] test_8worker_work_stealing_lpt_and_telemetry\n");
}

// Four simultaneous seeds. Once GPU 7 is quarantined, both streams of GPU 2
// must be allowed to retry work previously failed on the only remaining GPU.
void test_multistream_physical_quarantine_and_retry() {
    TempDirGuard tmp("streams");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.pin_cpu = false;
    cfg.gpu_ids = {2, 7};
    cfg.streams_per_gpu = 2;
    std::vector<rsa_devices::ShardTask> tasks(4);
    for (int i = 0; i < 4; ++i) tasks[i].shard_id = "stream_" + std::to_string(i);
    std::barrier first_wave(4);
    std::atomic<bool> slots_ok{true};
    rsa_devices::MultiGpuRuntime rt(cfg);
    const auto summary = rt.run_on_slots(tasks, [&](int gid, int slot, const auto& task, int attempt) {
        rsa_devices::ShardExecResult r;
        if (cfg.gpu_ids[slot % 2] != gid) slots_ok.store(false);
        if (attempt == 1) {
            first_wave.arrive_and_wait();
            r.outcome = gid == 7 ? rsa_devices::ShardOutcome::GpuHardwareError : rsa_devices::ShardOutcome::TransientError;
        } else {
            r.output_bytes = task.shard_id;
        }
        return r;
    });
    EXPECT_TRUE(slots_ok.load());
    EXPECT_EQ(summary.gpus.size(), 2u);
    EXPECT_TRUE(summary.gpus[0].active && !summary.gpus[1].active);
    EXPECT_EQ(summary.gpus[0].total_completed, 4);
    EXPECT_EQ(summary.completed_shards, 4u);
    EXPECT_EQ(summary.failed_shards, 0u);
    std::printf("[PASS] test_multistream_physical_quarantine_and_retry\n");
}

void test_bad_gpu_quarantine_consecutive_and_hardware() {
    {
        TempDirGuard tmp("quar_consec");
        std::vector<rsa_devices::ShardTask> tasks;
        for (int i = 0; i < 32; ++i) {
            rsa_devices::ShardTask t;
            t.shard_id = "qshard_" + std::to_string(i);
            t.max_retries = 3;
            tasks.push_back(std::move(t));
        }

        rsa_devices::RuntimeConfig cfg;
        cfg.out_dir = tmp.path;
        cfg.num_gpus = 8;
        cfg.gpu_failure_threshold = 3;

        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto summary = rt.run(tasks, [](int gpu_id, const rsa_devices::ShardTask& t, int) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            rsa_devices::ShardExecResult r;
            if (gpu_id == 3) {
                r.outcome = rsa_devices::ShardOutcome::TransientError;
                r.error_message = "simulated GPU 3 transient fault";
                return r;
            }
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "ok:" + t.shard_id + ":gpu" + std::to_string(gpu_id) + "\n";
            return r;
        });

        EXPECT_EQ(summary.completed_shards, 32ULL);
        EXPECT_EQ(summary.failed_shards, 0ULL);
        EXPECT_TRUE(!summary.gpus[3].active);
        EXPECT_EQ(summary.gpus[3].total_completed, 0);
        EXPECT_EQ(summary.gpus[3].consecutive_failures, 3);
        for (int g = 0; g < 8; ++g) {
            if (g != 3) EXPECT_TRUE(summary.gpus[static_cast<size_t>(g)].active);
        }
    }

    {
        TempDirGuard tmp("quar_hw");
        std::vector<rsa_devices::ShardTask> tasks;
        for (int i = 0; i < 24; ++i) {
            rsa_devices::ShardTask t;
            t.shard_id = "hwshard_" + std::to_string(i);
            t.max_retries = 2;
            tasks.push_back(std::move(t));
        }

        rsa_devices::RuntimeConfig cfg;
        cfg.out_dir = tmp.path;
        cfg.num_gpus = 8;
        cfg.hw_error_quarantine_threshold = 1;

        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto summary = rt.run(tasks, [](int gpu_id, const rsa_devices::ShardTask& t, int) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            rsa_devices::ShardExecResult r;
            if (gpu_id == 5) {
                r.outcome = rsa_devices::ShardOutcome::GpuHardwareError;
                r.error_message = "NVRM: Xid 79 GPU has fallen off the bus";
                return r;
            }
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "ok:" + t.shard_id + "\n";
            return r;
        });

        EXPECT_EQ(summary.completed_shards, 24ULL);
        EXPECT_EQ(summary.failed_shards, 0ULL);
        EXPECT_TRUE(!summary.gpus[5].active);
        EXPECT_EQ(summary.gpus[5].hardware_errors, 1);
        EXPECT_EQ(summary.gpus[5].total_failures, 1);
        EXPECT_EQ(summary.gpus[5].total_completed, 0);
    }

    std::printf("[PASS] test_bad_gpu_quarantine_consecutive_and_hardware\n");
}

void test_crash_recovery_idempotent_resume_and_sha256_corruption() {
    TempDirGuard tmp("resume");
    std::vector<rsa_devices::ShardTask> all_tasks;
    for (int i = 0; i < 16; ++i) {
        rsa_devices::ShardTask t;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "rshard_%02d", i);
        t.shard_id = buf;
        all_tasks.push_back(std::move(t));
    }

    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 8;

    // Phase 1: Complete first 12 shards
    {
        std::vector<rsa_devices::ShardTask> partial(all_tasks.begin(), all_tasks.begin() + 12);
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s1 = rt.run(partial, [](int gpu_id, const rsa_devices::ShardTask& t, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "payload:" + t.shard_id + ":g" + std::to_string(gpu_id) + "\n";
            r.metrics.has_kernel_time = true;
            r.metrics.gross_proposals = 500;
            r.metrics.accepted_moves = 3;
            r.metrics.boxes_processed = 40;
            r.metrics.realizations_completed = 1;
            r.metrics.single_gpu_kernel_ms = 2.0;
            return r;
        });
        EXPECT_EQ(s1.completed_shards, 12ULL);
    }

    // Drop orphan temp file INSIDE .tmp_inflight/ AND truncated partial trailing manifest line
    {
        fs::create_directories(tmp.path / rsa_devices::kTmpInflightDirName);
        std::ofstream orphan(tmp.path / rsa_devices::kTmpInflightDirName / "rshard_12.tmp");
        orphan << "partial garbage before crash";
    }
    {
        std::ofstream mf(tmp.path / "manifest.jsonl", std::ios::app);
        mf << "{\"shard_id\":\"rshard_12\",\"sha256\":\"trunca";
    }

    // Phase 2: Resume full 16-shard set -> skip 12 valid, execute ONLY 4, remove orphan tmp
    std::atomic<int> phase2_execs{0};
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s2 = rt.run(all_tasks, [&](int gpu_id, const rsa_devices::ShardTask& t, int) {
            phase2_execs.fetch_add(1);
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "payload:" + t.shard_id + ":g" + std::to_string(gpu_id) + "\n";
            r.metrics.has_kernel_time = true;
            r.metrics.gross_proposals = 7;
            r.metrics.single_gpu_kernel_ms = 1.0;
            return r;
        });
        EXPECT_EQ(s2.completed_shards, 16ULL);
        EXPECT_EQ(s2.failed_shards, 0ULL);
        EXPECT_EQ(s2.resume_audit.valid_completed, 12ULL);
        EXPECT_EQ(s2.resume_audit.orphan_tmp_removed, 1ULL);
        EXPECT_EQ(s2.skipped_resumed_shards, 12ULL);
        EXPECT_EQ(s2.executed_this_run, 4ULL);
        EXPECT_EQ(phase2_execs.load(), 4);
        EXPECT_EQ(s2.gross_proposals, 28ULL);
        EXPECT_EQ(s2.sum_single_gpu_kernel_ms, 4.0);
        EXPECT_EQ(s2.gross_proposals_per_sec_kernel, 7000.0);
    }

    // Phase 3: Full idempotent re-run -> 0 executed, 16 skipped
    std::atomic<int> phase3_execs{0};
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s3 = rt.run(all_tasks, [&](int, const rsa_devices::ShardTask&, int) {
            phase3_execs.fetch_add(1);
            return rsa_devices::ShardExecResult{};
        });
        EXPECT_EQ(s3.completed_shards, 16ULL);
        EXPECT_EQ(s3.skipped_resumed_shards, 16ULL);
        EXPECT_EQ(s3.executed_this_run, 0ULL);
        EXPECT_EQ(phase3_execs.load(), 0);
        EXPECT_EQ(s3.gross_proposals_per_sec_wall, 0.0);
        EXPECT_EQ(s3.accepted_moves_per_sec_wall, 0.0);
        EXPECT_EQ(s3.boxes_per_sec_wall, 0.0);
        EXPECT_EQ(s3.realizations_per_sec_wall, 0.0);
        EXPECT_EQ(s3.sum_single_gpu_kernel_ms, 0.0);
    }

    // Phase 4: Corrupt 2 files + delete 1 file -> repair ONLY those 3
    {
        std::ofstream c1(tmp.path / all_tasks[2].resolved_relpath(), std::ios::binary | std::ios::trunc);
        c1 << "CORRUPTED_BYTES_BITFLIP";
        std::ofstream c2(tmp.path / all_tasks[7].resolved_relpath(), std::ios::binary | std::ios::trunc);
        c2 << "TRUNC";
        fs::remove(tmp.path / all_tasks[11].resolved_relpath());
    }

    std::mutex repaired_mu;
    std::unordered_set<std::string> repaired_ids;
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s4 = rt.run(all_tasks, [&](int gpu_id, const rsa_devices::ShardTask& t, int) {
            {
                std::lock_guard<std::mutex> lk(repaired_mu);
                repaired_ids.insert(t.shard_id);
            }
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "repaired:" + t.shard_id + ":g" + std::to_string(gpu_id) + "\n";
            return r;
        });
        EXPECT_EQ(s4.completed_shards, 16ULL);
        EXPECT_EQ(s4.failed_shards, 0ULL);
        EXPECT_EQ(s4.resume_audit.valid_completed, 13ULL);
        EXPECT_EQ(s4.resume_audit.corrupt_requeued, 2ULL);
        EXPECT_EQ(s4.resume_audit.missing_requeued, 1ULL);
        EXPECT_EQ(s4.executed_this_run, 3ULL);
        EXPECT_EQ(repaired_ids.size(), 3ULL);
        EXPECT_TRUE(repaired_ids.count("rshard_02") == 1);
        EXPECT_TRUE(repaired_ids.count("rshard_07") == 1);
        EXPECT_TRUE(repaired_ids.count("rshard_11") == 1);
    }

    std::printf("[PASS] test_crash_recovery_idempotent_resume_and_sha256_corruption\n");
}

// ============================================================================
// Checkpoint and device-error tests
// ============================================================================

void test_spec_attribution_resume_payload_change() {
    TempDirGuard tmp("spec");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 2;

    // Run 1: shard_0 with seed=42 achieves STRICT_SATURATED
    rsa_devices::ShardTask t1;
    t1.shard_id = "seed_shard_0";
    t1.task_type = "rsa_mc";
    t1.payload = "{\"seed\":42,\"L\":64}";
    t1.verifier_version = "v1";

    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s1 = rt.run({t1}, [](int, const rsa_devices::ShardTask&, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "receipt_seed_42\n";
            r.metrics.zero_tolerance_verified = true;
            r.metrics.unresolved_boxes = 0;
            r.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
            return r;
        });
        EXPECT_EQ(s1.completed_shards, 1ULL);
        EXPECT_EQ(s1.strict_saturated_count, 1ULL);
    }

    // Run 2: SAME shard_id & SAME output path, DIFFERENT payload (seed=99)!
    // MUST NOT credit old STRICT_SATURATED receipt; MUST recompute!
    rsa_devices::ShardTask t2 = t1;
    t2.payload = "{\"seed\":99,\"L\":64}";
    std::atomic<int> recompute_count{0};
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s2 = rt.run({t2}, [&](int, const rsa_devices::ShardTask&, int) {
            recompute_count.fetch_add(1);
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "receipt_seed_99\n";
            r.metrics.zero_tolerance_verified = false;
            r.metrics.certification_status = rsa_devices::CertStatus::RejectionStall;
            return r;
        });
        EXPECT_EQ(recompute_count.load(), 1);
        EXPECT_EQ(s2.resume_audit.spec_mismatch_requeued, 1ULL);
        EXPECT_EQ(s2.skipped_resumed_shards, 0ULL);
        EXPECT_EQ(s2.executed_this_run, 1ULL);
        EXPECT_EQ(s2.strict_saturated_count, 0ULL);
        EXPECT_EQ(s2.rejection_stall_count, 1ULL);
    }

    // Run 3: SAME payload as Run 2, DIFFERENT verifier_version ("v2") -> MUST ALSO recompute!
    rsa_devices::ShardTask t3 = t2;
    t3.verifier_version = "v2";
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s3 = rt.run({t3}, [](int, const rsa_devices::ShardTask&, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "receipt_seed_99_v2\n";
            r.metrics.zero_tolerance_verified = true;
            r.metrics.unresolved_boxes = 0;
            r.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
            return r;
        });
        EXPECT_EQ(s3.resume_audit.spec_mismatch_requeued, 1ULL);
        EXPECT_EQ(s3.executed_this_run, 1ULL);
        EXPECT_EQ(s3.strict_saturated_count, 1ULL);
    }

    std::printf("[PASS] test_spec_attribution_resume_payload_change\n");
}

void test_cert_soundness_gate_unresolved_and_unverified() {
    TempDirGuard tmp("cert");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 2;

    std::vector<rsa_devices::ShardTask> tasks(4);
    tasks[0].shard_id = "cert_unresolved";
    tasks[0].task_type = "cap_box_subdivision";
    tasks[1].shard_id = "cert_unverified";
    tasks[1].task_type = "cap_box_subdivision";
    tasks[2].shard_id = "sat_unresolved";
    tasks[2].task_type = "rsa_mc";
    tasks[3].shard_id = "cert_valid";
    tasks[3].task_type = "cap_box_subdivision";

    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s1 = rt.run(tasks, [](int, const rsa_devices::ShardTask& t, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "body:" + t.shard_id + "\n";
            if (t.shard_id == "cert_unresolved") {
                r.metrics.zero_tolerance_verified = true;
                r.metrics.unresolved_boxes = 1;  // INVALID for CertifiedComplete!
                r.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            } else if (t.shard_id == "cert_unverified") {
                r.metrics.zero_tolerance_verified = false;  // INVALID for CertifiedComplete!
                r.metrics.unresolved_boxes = 0;
                r.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            } else if (t.shard_id == "sat_unresolved") {
                r.metrics.zero_tolerance_verified = true;
                r.metrics.unresolved_boxes = 2;  // INVALID for STRICT_SATURATED!
                r.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
            } else {
                r.metrics.zero_tolerance_verified = true;
                r.metrics.unresolved_boxes = 0;
                r.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            }
            return r;
        });

        EXPECT_EQ(s1.completed_shards, 4ULL);
        EXPECT_EQ(s1.strict_saturated_count, 0ULL);
        EXPECT_EQ(s1.rejection_stall_count, 1ULL);
        EXPECT_EQ(s1.certified_complete_count, 1ULL);
        EXPECT_EQ(s1.certified_partial_count, 2ULL);
    }

    // Tamper manifest.jsonl: forge a line claiming certified_complete with unresolved_boxes=1
    // AND valid spec_sha256 + valid file sha256 -> resume gate MUST reject & force recompute!
    {
        const fs::path f0 = tmp.path / tasks[0].resolved_relpath();
        std::string sha0;
        uint64_t sz0 = 0;
        EXPECT_TRUE(rsa_devices::Sha256::hash_file(f0, sha0, sz0));
        std::ostringstream forged;
        forged << "{\"shard_id\":\"cert_unresolved\",\"spec_sha256\":\"" << tasks[0].spec_sha256()
               << "\",\"output_relpath\":\"" << tasks[0].resolved_relpath()
               << "\",\"sha256\":\"" << sha0 << "\",\"output_bytes\":" << sz0
               << ",\"unresolved_boxes\":1,\"zero_tolerance_verified\":true"
               << ",\"certification_status\":\"certified_complete\"}\n";
        EXPECT_TRUE(rsa_devices::append_line_fsync(tmp.path / "manifest.jsonl", forged.str()));
        std::ifstream manifest(tmp.path / "manifest.jsonl");
        std::string overflow;
        while (std::getline(manifest, overflow)) {
            if (overflow.find("\"shard_id\":\"cert_valid\"") != std::string::npos) break;
        }
        const std::string field = "\"unresolved_boxes\":0";
        const auto at = overflow.find(field);
        EXPECT_TRUE(at != std::string::npos);
        if (at != std::string::npos) {
            overflow.replace(at, field.size(), "\"unresolved_boxes\":18446744073709551616");
            EXPECT_TRUE(rsa_devices::append_line_fsync(tmp.path / "manifest.jsonl", overflow + "\n"));
        }
    }

    std::atomic<int> forged_reexec{0};
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s2 = rt.run(tasks, [&](int, const rsa_devices::ShardTask& t, int) {
            forged_reexec.fetch_add(1);
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "fixed:" + t.shard_id + "\n";
            r.metrics.zero_tolerance_verified = true;
            r.metrics.unresolved_boxes = 0;
            r.metrics.certification_status = rsa_devices::CertStatus::CertifiedComplete;
            return r;
        });
        EXPECT_EQ(s2.resume_audit.invalid_cert_requeued, 2ULL);
        EXPECT_EQ(s2.resume_audit.valid_completed, 2ULL);
        EXPECT_EQ(forged_reexec.load(), 2);
    }

    std::printf("[PASS] test_cert_soundness_gate_unresolved_and_unverified\n");
}

void test_cuda_completion_classification() {
    // Non-fatal launch error (e.g., cudaErrorInvalidConfiguration=9) MUST reject shard, never commit!
    EXPECT_EQ(
        rsa_devices::detail::classify_cuda_completion(rsa_devices::ShardOutcome::Success, 9, false, 0, false),
        rsa_devices::ShardOutcome::TransientError
    );
    // Non-fatal async sync error MUST reject shard!
    EXPECT_EQ(
        rsa_devices::detail::classify_cuda_completion(rsa_devices::ShardOutcome::Success, 0, false, 2, false),
        rsa_devices::ShardOutcome::TransientError
    );
    // Fatal async sync error MUST trigger GpuHardwareError (instant GPU quarantine)!
    EXPECT_EQ(
        rsa_devices::detail::classify_cuda_completion(rsa_devices::ShardOutcome::Success, 0, false, 700, true),
        rsa_devices::ShardOutcome::GpuHardwareError
    );
    EXPECT_EQ(
        rsa_devices::detail::classify_cuda_completion(rsa_devices::ShardOutcome::Success, 9, false, 700, true),
        rsa_devices::ShardOutcome::GpuHardwareError
    );
    // Clean completion -> Success
    EXPECT_EQ(
        rsa_devices::detail::classify_cuda_completion(rsa_devices::ShardOutcome::Success, 0, false, 0, false),
        rsa_devices::ShardOutcome::Success
    );
    std::printf("[PASS] test_cuda_completion_classification\n");
}

void test_path_collision_rejection_and_safe_tmp_cleanup() {
    TempDirGuard tmp("paths");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 2;

    // 1. Colliding normalized paths: shard_id "a/b" and "a_b" both map to shards/a_b.bin -> MUST throw!
    {
        rsa_devices::ShardTask ta;
        ta.shard_id = "a/b";
        rsa_devices::ShardTask tb;
        tb.shard_id = "a_b";
        bool threw = false;
        try {
            rsa_devices::MultiGpuRuntime rt(cfg);
            (void)rt.run({ta, tb}, [](int, const rsa_devices::ShardTask&, int) { return rsa_devices::ShardExecResult{}; });
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 2. Duplicate shard_id -> MUST throw!
    {
        rsa_devices::ShardTask ta;
        ta.shard_id = "dup";
        bool threw = false;
        try {
            rsa_devices::MultiGpuRuntime rt(cfg);
            (void)rt.run({ta, ta}, [](int, const rsa_devices::ShardTask&, int) { return rsa_devices::ShardExecResult{}; });
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    for (const auto* name : {"progress.json", "./manifest.jsonl", "./.tmp_inflight/worker.bin"}) {
        rsa_devices::ShardTask t;
        t.shard_id = "reserved";
        t.output_relpath = name;
        bool threw = false;
        try {
            rsa_devices::detail::validate_task_batch({t}, tmp.path);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }
    {
        rsa_devices::detail::DirectoryWriterLock lock(tmp.path);
        rsa_devices::MultiGpuRuntime second_writer(cfg);
        bool refused = false;
        try {
            second_writer.run({}, {});
        } catch (const std::system_error& error) {
            refused = error.code().value() == EWOULDBLOCK;
        }
        EXPECT_TRUE(refused);
        EXPECT_TRUE(!fs::exists(tmp.path / rsa_devices::kTmpInflightDirName));
    }

    // 3. Valid shard file named "shards/foo.tmp.bar.bin" MUST NOT be deleted by startup temp cleanup!
    {
        fs::create_directories(tmp.path / "shards");
        fs::create_directories(tmp.path / rsa_devices::kTmpInflightDirName);
        const fs::path user_file = tmp.path / "shards" / "foo.tmp.bar.bin";
        const fs::path stale_tmp = tmp.path / rsa_devices::kTmpInflightDirName / "crashed_worker.tmp";
        {
            std::ofstream uf(user_file);
            uf << "KEEP_ME_VALID_USER_OUTPUT";
            std::ofstream sf(stale_tmp);
            sf << "DELETE_ME_ORPHAN_INFLIGHT";
        }

        rsa_devices::ShardTask ok_task;
        ok_task.shard_id = "other_shard";
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s = rt.run({ok_task}, [](int, const rsa_devices::ShardTask&, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "done\n";
            return r;
        });
        EXPECT_EQ(s.completed_shards, 1ULL);
        EXPECT_EQ(s.resume_audit.orphan_tmp_removed, 1ULL);
        EXPECT_TRUE(!fs::exists(stale_tmp));
        EXPECT_TRUE(fs::is_regular_file(user_file));
        std::ifstream check_uf(user_file);
        std::string content;
        std::getline(check_uf, content);
        EXPECT_EQ(content, std::string("KEEP_ME_VALID_USER_OUTPUT"));
    }

    // 4. Checked manifest.jsonl append failure MUST NOT increment completed/strict_saturated!
    {
        TempDirGuard tmp_io("io");
        // Block manifest.jsonl by creating a directory at that exact path so open(O_WRONLY) fails with EISDIR!
        fs::create_directories(tmp_io.path / "manifest.jsonl");
        rsa_devices::RuntimeConfig io_cfg;
        io_cfg.out_dir = tmp_io.path;
        io_cfg.num_gpus = 1;
        io_cfg.verify_existing_on_start = false;
        io_cfg.gpu_failure_threshold = 5;

        rsa_devices::ShardTask t;
        t.shard_id = "io_fail_shard";
        t.max_retries = 1;

        rsa_devices::MultiGpuRuntime rt(io_cfg);
        const auto s = rt.run({t}, [](int, const rsa_devices::ShardTask&, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "bytes\n";
            r.metrics.zero_tolerance_verified = true;
            r.metrics.certification_status = rsa_devices::CertStatus::StrictSaturated;
            return r;
        });
        EXPECT_EQ(s.completed_shards, 0ULL);
        EXPECT_EQ(s.strict_saturated_count, 0ULL);
        EXPECT_EQ(s.failed_shards, 1ULL);
    }

    std::printf("[PASS] test_path_collision_rejection_and_safe_tmp_cleanup\n");
}

void test_ephemeral_no_fsync_mode_preserves_receipts_and_resume() {
    TempDirGuard tmp("nofsync");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 2;
    cfg.streams_per_gpu = 2;
    cfg.durable_fsync = false;

    std::vector<rsa_devices::ShardTask> tasks;
    for (int i = 0; i < 8; ++i) {
        rsa_devices::ShardTask t;
        t.shard_id = "nf_shard_" + std::to_string(i);
        t.payload = "seed=" + std::to_string(i);
        tasks.push_back(std::move(t));
    }
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s1 = rt.run(tasks, [](int, const rsa_devices::ShardTask& t, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::Success;
            r.output_bytes = "payload:" + t.shard_id + "\n";
            r.metrics.realizations_completed = 1;
            return r;
        });
        EXPECT_EQ(s1.completed_shards, 8ULL);
        EXPECT_EQ(s1.failed_shards, 0ULL);
        EXPECT_TRUE(s1.progress_write_ok);
    }
    {
        cfg.durable_fsync = true;
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s2 = rt.run(tasks, [](int, const rsa_devices::ShardTask&, int) {
            rsa_devices::ShardExecResult r;
            r.outcome = rsa_devices::ShardOutcome::TransientError;
            return r;
        });
        EXPECT_EQ(s2.completed_shards, 8ULL);
        EXPECT_EQ(s2.skipped_resumed_shards, 8ULL);
        EXPECT_EQ(s2.executed_this_run, 0ULL);
    }
    std::printf("[PASS] test_ephemeral_no_fsync_mode_preserves_receipts_and_resume\n");
}

void test_wave_slots_continuous_refill_resume_and_quarantine() {
    TempDirGuard tmp("wave");
    rsa_devices::RuntimeConfig cfg;
    cfg.out_dir = tmp.path;
    cfg.num_gpus = 3;
    cfg.streams_per_gpu = 1;
    cfg.pin_cpu = false;
    cfg.durable_fsync = false;
    cfg.hw_error_quarantine_threshold = 1;

    std::vector<rsa_devices::ShardTask> tasks;
    for (int i = 0; i < 32; ++i) {
        rsa_devices::ShardTask t;
        t.shard_id = "wave_" + std::to_string(i);
        t.payload = "seed=" + std::to_string(100 + i);
        tasks.push_back(std::move(t));
    }

    // Run 1: GPU 1 injects a hardware error mid-wave with 4 items in-flight; all 4 must be
    // losslessly requeued and completed by GPUs 0 & 2 with zero lost or duplicated shards.
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        const auto s1 = rt.run_waves_on_slots(tasks, [](int gid, int /*slot*/, rsa_devices::MultiGpuRuntime::SlotWaveContext& ctx) {
            while (ctx.gpu_online()) {
                std::vector<rsa_devices::MultiGpuRuntime::PendingShard> wave;
                while (wave.size() < 4u) {
                    rsa_devices::MultiGpuRuntime::PendingShard item{};
                    if (!ctx.try_claim(item)) break;
                    wave.push_back(std::move(item));
                }
                if (wave.empty()) {
                    if (ctx.all_work_done()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                for (auto& item : wave) {
                    rsa_devices::ShardExecResult r;
                    if (gid == 1) {
                        r.outcome = rsa_devices::ShardOutcome::GpuHardwareError;
                        r.error_message = "simulated wave GPU 1 hw fault";
                    } else {
                        r.outcome = rsa_devices::ShardOutcome::Success;
                        r.output_bytes = "wave_ok:" + item.task.shard_id + ":g" + std::to_string(gid) + "\n";
                        r.metrics.realizations_completed = 1;
                        r.metrics.gross_proposals = 1000;
                        r.metrics.accepted_moves = 50;
                    }
                    ctx.commit(std::move(item), std::move(r), 1.0);
                }
            }
        });
        EXPECT_EQ(s1.completed_shards, 32ULL);
        EXPECT_EQ(s1.failed_shards, 0ULL);
        EXPECT_TRUE(s1.gpus[0].active && !s1.gpus[1].active && s1.gpus[2].active);
        EXPECT_EQ(s1.gpus[1].total_completed, 0);
        EXPECT_EQ(s1.gross_proposals, 32000ULL);
        EXPECT_EQ(s1.accepted_moves, 1600ULL);
    }

    // Run 2: Full resume skips all 32 wave-committed shards.
    {
        rsa_devices::MultiGpuRuntime rt(cfg);
        std::atomic<int> executed{0};
        const auto s2 = rt.run_waves_on_slots(tasks, [&](int, int, rsa_devices::MultiGpuRuntime::SlotWaveContext& ctx) {
            rsa_devices::MultiGpuRuntime::PendingShard item{};
            while (ctx.try_claim(item)) {
                executed.fetch_add(1);
                rsa_devices::ShardExecResult r;
                r.outcome = rsa_devices::ShardOutcome::TransientError;
                ctx.commit(std::move(item), std::move(r), 1.0);
            }
        });
        EXPECT_EQ(s2.completed_shards, 32ULL);
        EXPECT_EQ(s2.skipped_resumed_shards, 32ULL);
        EXPECT_EQ(executed.load(), 0);
    }

    std::printf("[PASS] test_wave_slots_continuous_refill_resume_and_quarantine\n");
}

}  // namespace

int main() {
    test_sha256_nist_vectors_and_idempotent_finalize();
    test_cpu_affinity_72_vcpus();
    test_8worker_work_stealing_lpt_and_telemetry();
    test_multistream_physical_quarantine_and_retry();
    test_bad_gpu_quarantine_consecutive_and_hardware();
    test_crash_recovery_idempotent_resume_and_sha256_corruption();
    test_spec_attribution_resume_payload_change();
    test_cert_soundness_gate_unresolved_and_unverified();
    test_cuda_completion_classification();
    test_path_collision_rejection_and_safe_tmp_cleanup();
    test_ephemeral_no_fsync_mode_preserves_receipts_and_resume();
    test_wave_slots_continuous_refill_resume_and_quarantine();

    if (g_failures == 0) {
        std::printf("ALL C++20 MULTI-GPU TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED %d test assertion(s)\n", g_failures);
    return 1;
}
