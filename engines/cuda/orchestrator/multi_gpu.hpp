#pragma once

// Header-only C++20 / CUDA native multi-GPU work-stealing runtime.
//
// Zero Python overhead: compiles directly with either:
//   - CUDA: nvcc -arch=native -O3 --fmad=false -std=c++20 -Xptxas=-v
//   - Host: g++ -O3 -std=c++20 -pthread -Wall -Wextra -Werror
//
// Features:
//   - One or more workers per physical GPU, each calling cudaSetDevice(g) in CUDA builds
//   - Mandatory CUDA completion and launch-error checks before committing receipts
//   - Linux pthread_setaffinity_np CPU core pinning
//   - Lock-free std::atomic<uint64_t> LPT work stealer on the hot path (priority DESC, estimated_cost DESC)
//   - Bounded retry requeue with per-GPU consecutive-failure & instant hardware/CUDA-error quarantine
//   - Strict enqueue uniqueness check on both shard_id and canonicalized output path
//   - Dedicated .tmp_inflight/ staging with O_CREAT|O_EXCL + fsync + rename + checked dir fsync
//   - Built-in const/idempotent FIPS 180-4 SHA-256 hashing & canonical spec_sha256 receipt attribution
//   - Unified receipt validation gate shared by fresh commits and crash-recovery resume
//   - Rule 4 telemetry discipline: separates gross proposals/s vs accepted moves/s vs boxes/s vs
//     realizations/s, separates single-GPU kernel time (ms) from cluster wall-clock time (ms),
//     and restricts STRICT_SATURATED / certified_complete to zero_tolerance_verified && unresolved_boxes == 0.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#if defined(__CUDACC__) || defined(RSA_ENABLE_CUDA)
#include <cuda_runtime.h>
#define RSA_HAS_CUDA 1
#else
#define RSA_HAS_CUDA 0
#endif

namespace rsa_devices {

// ============================================================================
// 1. Built-in zero-dependency FIPS 180-4 SHA-256 (const & idempotent finalize)
// ============================================================================
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                transform(buf_.data());
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void update(std::string_view sv) noexcept {
        update(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    }

    // Const & idempotent: operates on a local copy so repeated calls return identical digests.
    std::array<uint8_t, 32> digest() const noexcept {
        Sha256 copy(*this);
        std::array<uint8_t, 64> pad = copy.buf_;
        size_t i = copy.buf_len_;
        const uint64_t total_bits = copy.bit_len_ + static_cast<uint64_t>(copy.buf_len_) * 8ULL;

        pad[i++] = 0x80u;
        if (i > 56) {
            while (i < 64) pad[i++] = 0x00u;
            copy.transform(pad.data());
            i = 0;
        }
        while (i < 56) pad[i++] = 0x00u;

        for (int b = 7; b >= 0; --b) {
            pad[56 + static_cast<size_t>(7 - b)] =
                static_cast<uint8_t>((total_bits >> (b * 8)) & 0xffu);
        }
        copy.transform(pad.data());

        std::array<uint8_t, 32> out{};
        for (size_t w = 0; w < 8; ++w) {
            out[w * 4 + 0] = static_cast<uint8_t>((copy.state_[w] >> 24) & 0xffu);
            out[w * 4 + 1] = static_cast<uint8_t>((copy.state_[w] >> 16) & 0xffu);
            out[w * 4 + 2] = static_cast<uint8_t>((copy.state_[w] >> 8) & 0xffu);
            out[w * 4 + 3] = static_cast<uint8_t>(copy.state_[w] & 0xffu);
        }
        return out;
    }

    std::array<uint8_t, 32> finalize() const noexcept { return digest(); }

    std::string hex_digest() const noexcept {
        const auto d = digest();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2] = kHex[(d[i] >> 4) & 0xfu];
            s[i * 2 + 1] = kHex[d[i] & 0xfu];
        }
        return s;
    }

    std::string finalize_hex() const noexcept { return hex_digest(); }

    static std::string hash_bytes(const void* data, size_t len) noexcept {
        Sha256 h;
        h.update(static_cast<const uint8_t*>(data), len);
        return h.hex_digest();
    }

    static std::string hash_string(std::string_view sv) noexcept {
        return hash_bytes(sv.data(), sv.size());
    }

    static bool hash_file(const std::filesystem::path& path, std::string& out_hex, uint64_t& out_bytes) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        Sha256 h;
        std::array<uint8_t, 65536> buf{};
        uint64_t total = 0;
        while (f) {
            f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            const std::streamsize n = f.gcount();
            if (n > 0) {
                h.update(buf.data(), static_cast<size_t>(n));
                total += static_cast<uint64_t>(n);
            }
        }
        if (f.bad()) return false;
        out_hex = h.hex_digest();
        out_bytes = total;
        return true;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> kK = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bit_len_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
};

// ============================================================================
// 2. POSIX Atomic File Commit & Checked Directory Fsync (O_CREAT | O_EXCL)
// ============================================================================
inline constexpr const char* kTmpInflightDirName = ".tmp_inflight";

[[nodiscard]] inline bool fsync_directory(const std::filesystem::path& dir) noexcept {
#if defined(__linux__)
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    const int fs_rc = ::fsync(fd);
    const int cl_rc = ::close(fd);
    return (fs_rc == 0 && cl_rc == 0);
#else
    (void)dir;
    return true;
#endif
}

[[nodiscard]] inline bool write_all_and_fsync_excl(
    const std::filesystem::path& path,
    const void* data,
    size_t len,
    bool durable_fsync = true
) noexcept {
#if defined(__linux__)
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return false;
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(fd, ptr + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    const int rc = durable_fsync ? ::fsync(fd) : 0;
    const int c_rc = ::close(fd);
    return (rc == 0 && c_rc == 0);
#else
    (void)durable_fsync;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    f.flush();
    return f.good();
#endif
}

[[nodiscard]] inline bool write_all_and_fsync(
    const std::filesystem::path& path,
    const void* data,
    size_t len
) noexcept {
#if defined(__linux__)
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < len) {
        const ssize_t n = ::write(fd, ptr + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    const int rc = ::fsync(fd);
    const int c_rc = ::close(fd);
    return (rc == 0 && c_rc == 0);
#else
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    f.flush();
    return f.good();
#endif
}

[[nodiscard]] inline bool atomic_commit_file(
    const std::filesystem::path& tmp_path,
    const std::filesystem::path& final_path,
    const void* data,
    size_t len,
    std::string& out_sha256,
    bool durable_fsync = true
) {
    std::error_code ec;
    if (tmp_path.has_parent_path()) {
        std::filesystem::create_directories(tmp_path.parent_path(), ec);
        if (ec) return false;
    }
    if (final_path.has_parent_path()) {
        std::filesystem::create_directories(final_path.parent_path(), ec);
        if (ec) return false;
    }
    if (!write_all_and_fsync_excl(tmp_path, data, len, durable_fsync)) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    out_sha256 = Sha256::hash_bytes(data, len);
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    if (durable_fsync) {
        const std::filesystem::path parent =
            final_path.has_parent_path() ? final_path.parent_path() : std::filesystem::path(".");
        if (!fsync_directory(parent)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool append_line_fsync(
    const std::filesystem::path& path,
    std::string_view line,
    bool durable_fsync = true
) noexcept {
#if defined(__linux__)
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return false;
    const auto* ptr = reinterpret_cast<const uint8_t*>(line.data());
    size_t written = 0;
    while (written < line.size()) {
        const ssize_t n = ::write(fd, ptr + written, line.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    const int rc = durable_fsync ? ::fsync(fd) : 0;
    const int c_rc = ::close(fd);
    return (rc == 0 && c_rc == 0);
#else
    (void)durable_fsync;
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f.is_open()) return false;
    f.write(line.data(), static_cast<std::streamsize>(line.size()));
    f.flush();
    return f.good();
#endif
}

// ============================================================================
// 3. CPU Core Affinity Pinning (pthread_setaffinity_np)
// ============================================================================
struct CpuAffinityRange {
    int start_core = -1;
    int end_core = -1;
    bool valid() const noexcept { return start_core >= 0 && end_core >= start_core; }
    int count() const noexcept { return valid() ? (end_core - start_core + 1) : 0; }
};

inline CpuAffinityRange compute_cpu_affinity(
    int worker_slot,
    int num_workers,
    int total_vcpus = 0,
    int reserve_host_cores = 8
) noexcept {
    if (num_workers <= 0 || worker_slot < 0 || worker_slot >= num_workers) {
        return {};
    }
    int detected = total_vcpus > 0 ? total_vcpus : static_cast<int>(std::thread::hardware_concurrency());
    if (detected <= 0) return {};

    if (detected >= num_workers + reserve_host_cores) {
        const int usable = detected - reserve_host_cores;
        const int per_worker = usable / num_workers;
        const int start = worker_slot * per_worker;
        return {start, start + per_worker - 1};
    }
    if (detected >= num_workers) {
        const int per_worker = detected / num_workers;
        const int start = worker_slot * per_worker;
        return {start, start + per_worker - 1};
    }
    const int core = worker_slot % detected;
    return {core, core};
}

inline bool pin_current_thread_to_cores(CpuAffinityRange range) noexcept {
#if defined(__linux__)
    if (!range.valid()) return false;
    cpu_set_t current_mask;
    CPU_ZERO(&current_mask);
    if (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &current_mask) != 0) {
        return false;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int added = 0;
    for (int c = range.start_core; c <= range.end_core && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &current_mask)) {
            CPU_SET(c, &mask);
            ++added;
        }
    }
    if (added == 0) return false;
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &mask) == 0;
#else
    (void)range;
    return false;
#endif
}

// ============================================================================
// 4. Data Structures, Canonical Spec Attribution & Unified Receipt Gate
// ============================================================================
enum class CertStatus {
    StrictSaturated,   // Strictly reserved for zero_tolerance_verified && unresolved_boxes == 0
    RejectionStall,    // Finite-rejection empirical run
    CertifiedComplete, // CAP / box-subdivision strictly requiring zero_tolerance_verified && unresolved_boxes == 0
    CertifiedPartial,  // CAP / box-subdivision with unresolved residual or unverified status
    Unclassified,
};

// Rule 4 & Soundness Gate: Normalize certification status with full unresolved_boxes check.
inline const char* normalize_cert_status_str(
    CertStatus s,
    bool zero_tolerance_verified,
    uint64_t unresolved_boxes
) noexcept {
    const bool fully_verified = zero_tolerance_verified && (unresolved_boxes == 0ULL);
    switch (s) {
        case CertStatus::StrictSaturated:
            return fully_verified ? "STRICT_SATURATED" : "rejection_stall";
        case CertStatus::CertifiedComplete:
            return fully_verified ? "certified_complete" : "certified_partial";
        case CertStatus::RejectionStall:
            return "rejection_stall";
        case CertStatus::CertifiedPartial:
            return "certified_partial";
        case CertStatus::Unclassified:
            return "unclassified";
    }
    return "unclassified";
}

// Backward-compatible overload
inline const char* cert_status_str(
    CertStatus s,
    bool zero_tolerance_verified,
    uint64_t unresolved_boxes = 0
) noexcept {
    return normalize_cert_status_str(s, zero_tolerance_verified, unresolved_boxes);
}

inline std::string compute_spec_sha256(
    std::string_view shard_id,
    std::string_view task_type,
    std::string_view payload,
    std::string_view verifier_version
) noexcept {
    Sha256 h;
    auto feed = [&](std::string_view tag, std::string_view val) {
        char hdr[64];
        const int n = std::snprintf(
            hdr,
            sizeof(hdr),
            "%.*s:%zu:",
            static_cast<int>(tag.size()),
            tag.data(),
            val.size()
        );
        if (n > 0) {
            h.update(reinterpret_cast<const uint8_t*>(hdr), static_cast<size_t>(n));
        }
        h.update(val);
        h.update("\n");
    };
    feed("shard_id", shard_id);
    feed("task_type", task_type);
    feed("payload", payload);
    feed("verifier_version", verifier_version);
    return h.hex_digest();
}

struct ReceiptRecord {
    std::string shard_id;
    std::string spec_sha256;
    std::string output_relpath;
    std::string sha256;
    uint64_t output_bytes = 0;
    double single_gpu_wall_ms = 0.0;
    double single_gpu_kernel_ms = 0.0;
    uint64_t gross_proposals = 0;
    uint64_t accepted_moves = 0;
    uint64_t boxes_processed = 0;
    uint64_t certified_boxes = 0;
    uint64_t unresolved_boxes = 0;
    uint64_t realizations_completed = 0;
    bool zero_tolerance_verified = false;
    bool has_zero_tolerance_field = false;
    bool has_unresolved_boxes_field = false;
    std::string certification_status;
};

// Single unified receipt validation gate used identically by BOTH fresh commits AND resume audit.
inline bool validate_receipt_record(
    const ReceiptRecord& rec,
    std::string_view expected_spec_sha256,
    std::string* reason_out = nullptr
) {
    auto fail = [&](const char* msg) -> bool {
        if (reason_out) *reason_out = msg;
        return false;
    };
    if (rec.shard_id.empty()) return fail("empty shard_id");
    if (rec.sha256.size() != 64) return fail("invalid output sha256 length");
    if (rec.spec_sha256.size() != 64 || rec.spec_sha256 != expected_spec_sha256) {
        return fail("spec_sha256 mismatch (stale or misattributed receipt)");
    }
    if (!rec.has_zero_tolerance_field) return fail("missing zero_tolerance_verified field");
    if (!rec.has_unresolved_boxes_field) return fail("missing unresolved_boxes field");

    const bool known_status =
        (rec.certification_status == "STRICT_SATURATED" ||
         rec.certification_status == "rejection_stall" ||
         rec.certification_status == "certified_complete" ||
         rec.certification_status == "certified_partial" ||
         rec.certification_status == "unclassified");
    if (!known_status) return fail("unknown certification_status");

    if (rec.certification_status == "STRICT_SATURATED") {
        if (!rec.zero_tolerance_verified || rec.unresolved_boxes != 0ULL) {
            return fail("STRICT_SATURATED requires zero_tolerance_verified=true and unresolved_boxes=0");
        }
    }
    if (rec.certification_status == "certified_complete") {
        if (!rec.zero_tolerance_verified || rec.unresolved_boxes != 0ULL) {
            return fail("certified_complete requires zero_tolerance_verified=true and unresolved_boxes=0");
        }
    }
    return true;
}

enum class ShardOutcome {
    Success,
    TransientError,    // Normal retryable error (counts toward gpu consecutive_failures)
    GpuHardwareError,  // Fatal GPU/Xid/ECC/CUDA error -> instant GPU quarantine + lossless requeue
};

struct ShardTask {
    std::string shard_id;
    std::string task_type = "rsa_mc";
    int priority = 0;
    double estimated_cost = 1.0;
    std::string output_relpath;
    int max_retries = 3;
    std::string payload;  // Opaque caller payload (JSON, binary, or key-value params)
    std::string verifier_version = "v1";

    std::string resolved_relpath() const {
        if (!output_relpath.empty()) return output_relpath;
        std::string safe;
        safe.reserve(shard_id.size());
        for (char c : shard_id) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-') {
                safe.push_back(c);
            } else {
                safe.push_back('_');
            }
        }
        return "shards/" + safe + ".bin";
    }

    std::string spec_sha256() const noexcept {
        return compute_spec_sha256(shard_id, task_type, payload, verifier_version);
    }
};

using ShardSpec = ShardTask;

struct ShardMetrics {
    double single_gpu_kernel_ms = 0.0;
    bool has_kernel_time = false;
    uint64_t gross_proposals = 0;
    uint64_t accepted_moves = 0;
    uint64_t boxes_processed = 0;
    uint64_t certified_boxes = 0;
    uint64_t unresolved_boxes = 0;
    uint64_t realizations_completed = 0;
    bool zero_tolerance_verified = false;
    CertStatus certification_status = CertStatus::Unclassified;
};

struct ShardExecResult {
    ShardOutcome outcome = ShardOutcome::Success;
    std::string output_bytes;  // Serialized receipt/checkpoint payload written atomically to disk
    ShardMetrics metrics{};
    std::string error_message;
};

struct GpuHealth {
    int gpu_id = -1;
    bool active = true;
    int consecutive_failures = 0;
    int total_failures = 0;
    int total_completed = 0;
    int hardware_errors = 0;
    std::string quarantine_reason;
    CpuAffinityRange pinned_cores{};
    bool affinity_applied = false;
};

struct ResumeAudit {
    uint64_t valid_completed = 0;
    uint64_t corrupt_requeued = 0;
    uint64_t missing_requeued = 0;
    uint64_t spec_mismatch_requeued = 0;
    uint64_t invalid_cert_requeued = 0;
    uint64_t orphan_tmp_removed = 0;
    std::vector<std::string> corrupt_shard_ids;
    std::vector<std::string> missing_shard_ids;
    std::vector<std::string> spec_mismatch_shard_ids;
    std::vector<std::string> invalid_cert_shard_ids;
};

struct TelemetrySummary {
    uint64_t total_shards = 0;
    uint64_t completed_shards = 0;
    uint64_t failed_shards = 0;
    uint64_t skipped_resumed_shards = 0;
    uint64_t executed_this_run = 0;

    // Rule 4: strict separation of single-GPU kernel window vs wall-clock window
    double cluster_wall_ms = 0.0;
    double sum_single_gpu_kernel_ms = 0.0;
    double sum_single_gpu_wall_ms = 0.0;

    // Rule 4: strict separation of gross proposals vs accepted moves vs boxes vs realizations
    uint64_t gross_proposals = 0;
    uint64_t accepted_moves = 0;
    uint64_t boxes_processed = 0;
    uint64_t certified_boxes = 0;
    uint64_t unresolved_boxes = 0;
    uint64_t realizations_completed = 0;

    // Derived rates: single-GPU kernel window
    double gross_proposals_per_sec_kernel = 0.0;
    double accepted_moves_per_sec_kernel = 0.0;
    double boxes_per_sec_kernel = 0.0;

    // Derived rates: cluster wall-clock window
    double gross_proposals_per_sec_wall = 0.0;
    double accepted_moves_per_sec_wall = 0.0;
    double boxes_per_sec_wall = 0.0;
    double realizations_per_sec_wall = 0.0;

    uint64_t strict_saturated_count = 0;
    uint64_t rejection_stall_count = 0;
    uint64_t certified_complete_count = 0;
    uint64_t certified_partial_count = 0;
    bool progress_write_ok = true;

    ResumeAudit resume_audit{};
    std::vector<GpuHealth> gpus;
};

struct RuntimeConfig {
    std::filesystem::path out_dir;
    std::vector<int> gpu_ids;          // Empty -> 0..num_gpus-1
    int num_gpus = 1;
    bool pin_cpu = true;
    int total_vcpus = 0;               // 0 -> auto-detect hardware_concurrency()
    int reserve_host_cores = 8;
    int gpu_failure_threshold = 3;
    int hw_error_quarantine_threshold = 1;
    std::unordered_set<int> pre_quarantined_gpus;
    bool verify_existing_on_start = true;
    bool write_progress_json = true;
    bool durable_fsync = true;         // Set false only for ephemeral scratch directories deleted on exit
    // Application-specific artifacts must match the validated receipt before resume.
    std::function<bool(const ShardTask&, const ReceiptRecord&)> validate_resumed;
    int streams_per_gpu = 1;
#if RSA_HAS_CUDA
    // Multi-stream callers supply the worker's complete CUDA work stream.
    std::function<cudaStream_t(int worker_slot)> completion_stream;
#endif
};

namespace detail {

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

inline bool extract_json_string(std::string_view line, std::string_view key, std::string& out) {
    const std::string pat = "\"" + std::string(key) + "\":\"";
    const size_t pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + pat.size();
    std::string val;
    while (i < line.size()) {
        const char c = line[i++];
        if (c == '\\' && i < line.size()) {
            const char esc = line[i++];
            switch (esc) {
                case '\"': val.push_back('\"'); break;
                case '\\': val.push_back('\\'); break;
                case 'n': val.push_back('\n'); break;
                case 'r': val.push_back('\r'); break;
                case 't': val.push_back('\t'); break;
                default: val.push_back(esc); break;
            }
        } else if (c == '\"') {
            out = std::move(val);
            return true;
        } else {
            val.push_back(c);
        }
    }
    return false;
}

inline bool extract_json_u64(std::string_view line, std::string_view key, uint64_t& out) {
    const std::string pat = "\"" + std::string(key) + "\":";
    const size_t pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + pat.size();
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) return false;
    uint64_t v;
    const char* begin = line.data() + i;
    const char* end = line.data() + line.size();
    auto [tail, ec] = std::from_chars(begin, end, v);
    if (ec != std::errc{} || (begin[0] == '0' && tail != begin + 1)) return false;
    while (tail != end && std::isspace(static_cast<unsigned char>(*tail))) ++tail;
    if (tail == end || (*tail != ',' && *tail != '}')) return false;
    out = v;
    return true;
}

inline bool extract_json_bool(std::string_view line, std::string_view key, bool& out) {
    const std::string pat = "\"" + std::string(key) + "\":";
    const size_t pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + pat.size();
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (line.substr(i, 4) == "true") {
        out = true;
        return true;
    }
    if (line.substr(i, 5) == "false") {
        out = false;
        return true;
    }
    return false;
}

inline bool extract_json_double(std::string_view line, std::string_view key, double& out) {
    const std::string pat = "\"" + std::string(key) + "\":";
    const size_t pos = line.find(pat);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + pat.size();
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size()) return false;
    const std::string sub(line.substr(i, std::min<size_t>(48, line.size() - i)));
    char* endptr = nullptr;
    const double v = std::strtod(sub.c_str(), &endptr);
    if (endptr == sub.c_str()) return false;
    out = v;
    return true;
}

// Pure classification logic for CUDA completion state (shared with host unit tests):
// ANY non-zero CUDA error rejects the shard (never silently commits!); fatal errors quarantine GPU.
inline ShardOutcome classify_cuda_completion(
    ShardOutcome reported_outcome,
    int launch_err_code,
    bool launch_is_fatal,
    int sync_err_code,
    bool sync_is_fatal
) noexcept {
    if ((launch_err_code != 0 && launch_is_fatal) || (sync_err_code != 0 && sync_is_fatal)) {
        return ShardOutcome::GpuHardwareError;
    }
    if (reported_outcome == ShardOutcome::Success && (launch_err_code || sync_err_code)) {
        return ShardOutcome::TransientError;
    }
    return reported_outcome;
}

#if RSA_HAS_CUDA
inline bool is_fatal_cuda_error(cudaError_t err) noexcept {
    switch (err) {
        case cudaErrorECCUncorrectable:
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorLaunchFailure:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorMisalignedAddress:
        case cudaErrorDevicesUnavailable:
        case cudaErrorSystemNotReady:
            return true;
        default:
            return false;
    }
}
#endif

// Lock the directory inode so there is no removable lock file or stale PID to recover.
class DirectoryWriterLock {
public:
    explicit DirectoryWriterLock(const std::filesystem::path& dir) {
#if defined(__linux__)
        fd_ = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open output directory");
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            ::close(fd_);
            throw std::system_error(error, std::generic_category(), "flock output directory");
        }
#else
        (void)dir;
        throw std::runtime_error("Directory flock requires Linux");
#endif
    }
    DirectoryWriterLock(const DirectoryWriterLock&) = delete;
    DirectoryWriterLock& operator=(const DirectoryWriterLock&) = delete;
    ~DirectoryWriterLock() {
#if defined(__linux__)
        ::close(fd_);
#endif
    }
private:
    int fd_ = -1;
};

// Validates uniqueness of shard_id and canonicalized output paths before running any shard.
inline void validate_task_batch(
    const std::vector<ShardTask>& tasks,
    const std::filesystem::path& out_dir
) {
    std::unordered_set<std::string> seen_ids;
    seen_ids.reserve(tasks.size() * 2 + 1);
    std::unordered_map<std::string, std::string> seen_paths;
    seen_paths.reserve(tasks.size() * 2 + 1);

    for (const auto& t : tasks) {
        if (t.shard_id.empty()) {
            throw std::invalid_argument("ShardTask has empty shard_id");
        }
        if (!seen_ids.insert(t.shard_id).second) {
            throw std::invalid_argument("Duplicate shard_id in task batch: " + t.shard_id);
        }
        const std::string rel = t.resolved_relpath();
        const std::filesystem::path rel_p(rel);
        if (rel.empty() || rel_p.is_absolute()) {
            throw std::invalid_argument(
                "ShardTask '" + t.shard_id + "' has invalid absolute or empty output_relpath: " + rel
            );
        }
        auto component_path = out_dir;
        for (const auto& comp : rel_p) {
            if (comp == "..") {
                throw std::invalid_argument(
                    "ShardTask '" + t.shard_id + "' escapes output directory via '..': " + rel
                );
            }
            component_path /= comp;
            if (std::filesystem::is_symlink(component_path)) {
                throw std::invalid_argument(
                    "Shard output path contains a symlink: " + rel
                );
            }
        }
        const auto normalized = rel_p.lexically_normal();
        const auto first = *normalized.begin();
        if (normalized.filename().empty() || first == "." || first == kTmpInflightDirName ||
            first == "manifest.jsonl" || first == "progress.json") {
            throw std::invalid_argument("Reserved or invalid shard output path: " + rel);
        }
        const std::string canonical_out = (out_dir / rel_p).lexically_normal().generic_string();
        const auto [it, inserted] = seen_paths.emplace(canonical_out, t.shard_id);
        if (!inserted) {
            throw std::invalid_argument(
                "Output path collision between shard '" + it->second + "' and shard '" +
                t.shard_id + "': both resolve to '" + canonical_out + "'"
            );
        }
    }
}

}  // namespace detail

// ============================================================================
// 5. Native Multi-GPU Lock-Free LPT Work-Stealing Runtime
// ============================================================================
class MultiGpuRuntime {
public:
    using WorkerFn = std::function<ShardExecResult(int gpu_id, const ShardTask& task, int attempt)>;

    explicit MultiGpuRuntime(RuntimeConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.streams_per_gpu < 1) throw std::invalid_argument("invalid streams per GPU");
        if (cfg_.gpu_ids.empty()) {
            const int n = std::max(1, cfg_.num_gpus);
            cfg_.gpu_ids.resize(static_cast<size_t>(n));
            std::iota(cfg_.gpu_ids.begin(), cfg_.gpu_ids.end(), 0);
        }
        if (cfg_.gpu_ids.size() > static_cast<size_t>(std::numeric_limits<int>::max() / cfg_.streams_per_gpu))
            throw std::invalid_argument("worker count exceeds int range");
    }

    TelemetrySummary run(std::vector<ShardTask> tasks, const WorkerFn& worker_fn) {
        return run_on_slots(std::move(tasks), [&](int gid, int, const ShardTask& task, int attempt) {
            return worker_fn(gid, task, attempt);
        });
    }

    struct PendingShard {
        ShardTask task;
        std::string expected_spec_sha256;
        int attempts = 0;
        int hw_requeues = 0;
        int last_failed_gpu = -1;
    };

    struct SlotWaveContext {
        std::function<bool()> gpu_online;
        std::function<bool()> all_work_done;
        std::function<bool(PendingShard&)> try_claim;
        std::function<void(PendingShard&&, ShardExecResult&&, double)> commit;
    };

    using SlotWorkerFn = std::function<ShardExecResult(int gpu_id, int worker_slot,
                                                       const ShardTask&, int attempt)>;
    using SlotWaveWorkerFn = std::function<void(int gpu_id, int worker_slot, SlotWaveContext& ctx)>;

    TelemetrySummary run_on_slots(std::vector<ShardTask> tasks, const SlotWorkerFn& worker_fn) {
        return run_waves_on_slots(std::move(tasks), [&](int gid, int slot, SlotWaveContext& ctx) {
            while (ctx.gpu_online()) {
                PendingShard item{};
                if (!ctx.try_claim(item)) {
                    if (ctx.all_work_done()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                const auto t0 = std::chrono::steady_clock::now();
                ShardExecResult res{};
                try {
                    res = worker_fn(gid, slot, item.task, item.attempts);
                } catch (const std::exception& ex) {
                    res.outcome = ShardOutcome::TransientError;
                    res.error_message = std::string("exception: ") + ex.what();
                } catch (...) {
                    res.outcome = ShardOutcome::TransientError;
                    res.error_message = "unknown C++ exception";
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double shard_wall_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                ctx.commit(std::move(item), std::move(res), shard_wall_ms);
            }
        });
    }

    TelemetrySummary run_waves_on_slots(std::vector<ShardTask> tasks, const SlotWaveWorkerFn& wave_worker_fn) {
        // 0. Validate shard_id & canonical output path uniqueness BEFORE touching disk
        detail::validate_task_batch(tasks, cfg_.out_dir);

        std::filesystem::create_directories(cfg_.out_dir);
        const detail::DirectoryWriterLock lock(cfg_.out_dir);
        for (auto name : {kTmpInflightDirName, "manifest.jsonl", "progress.json"}) {
            if (std::filesystem::is_symlink(cfg_.out_dir / name))
                throw std::invalid_argument("Symlink at reserved runtime path: " + std::string(name));
        }
        const std::filesystem::path tmp_staging_dir = cfg_.out_dir / kTmpInflightDirName;
        std::filesystem::create_directories(tmp_staging_dir);
        const std::filesystem::path manifest_path = cfg_.out_dir / "manifest.jsonl";

        // 1. Sort all tasks in canonical Priority + LPT order:
        //    priority DESC, estimated_cost DESC, shard_id ASC
        std::stable_sort(tasks.begin(), tasks.end(), [](const ShardTask& a, const ShardTask& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            if (a.estimated_cost != b.estimated_cost) return a.estimated_cost > b.estimated_cost;
            return a.shard_id < b.shard_id;
        });

        // 2. Idempotent resume audit from manifest.jsonl through the UNIFIED validation gate
        ResumeAudit audit{};
        std::unordered_map<std::string, ReceiptRecord> completed_records;
        if (cfg_.verify_existing_on_start && std::filesystem::exists(manifest_path)) {
            completed_records = load_manifest(manifest_path);
            // Crash-recovery guard: ensure manifest.jsonl ends with '\n' so future appends
            // never concatenate onto a torn partial line left by a mid-write crash.
            std::ifstream mf_check(manifest_path, std::ios::binary | std::ios::ate);
            if (mf_check.is_open()) {
                const auto sz = mf_check.tellg();
                if (sz > 0) {
                    mf_check.seekg(sz - static_cast<std::streamoff>(1));
                    char last_ch = '\n';
                    mf_check.get(last_ch);
                    if (last_ch != '\n') {
                        if (!append_line_fsync(manifest_path, "\n")) {
                            throw std::runtime_error("Failed to sanitize manifest.jsonl trailing newline");
                        }
                    }
                }
            }
        }

        // Clean orphaned staging files ONLY inside dedicated .tmp_inflight/ directory!
        // Never scan or delete user shard output files (e.g., foo.tmp.bar.bin).
        {
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(tmp_staging_dir, ec)) {
                if (entry.is_regular_file(ec)) {
                    if (std::filesystem::remove(entry.path(), ec)) {
                        ++audit.orphan_tmp_removed;
                    }
                }
            }
        }

        std::vector<PendingShard> work_queue;
        work_queue.reserve(tasks.size());

        TelemetrySummary summary{};
        summary.total_shards = static_cast<uint64_t>(tasks.size());

        for (const auto& t : tasks) {
            const std::string expected_spec = t.spec_sha256();
            auto it = completed_records.find(t.shard_id);
            if (it != completed_records.end()) {
                const ReceiptRecord& rec = it->second;
                const std::filesystem::path fpath = cfg_.out_dir / t.resolved_relpath();
                std::string actual_sha;
                uint64_t actual_bytes = 0;

                if (rec.spec_sha256 != expected_spec) {
                    ++audit.spec_mismatch_requeued;
                    audit.spec_mismatch_shard_ids.push_back(t.shard_id);
                    work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
                    continue;
                }
                if (!validate_receipt_record(rec, expected_spec)) {
                    ++audit.invalid_cert_requeued;
                    audit.invalid_cert_shard_ids.push_back(t.shard_id);
                    work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
                    continue;
                }
                if (!std::filesystem::is_regular_file(fpath)) {
                    ++audit.missing_requeued;
                    audit.missing_shard_ids.push_back(t.shard_id);
                    work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
                    continue;
                }
                if (!Sha256::hash_file(fpath, actual_sha, actual_bytes) ||
                    actual_sha != rec.sha256 ||
                    actual_bytes != rec.output_bytes) {
                    ++audit.corrupt_requeued;
                    audit.corrupt_shard_ids.push_back(t.shard_id);
                    work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
                    continue;
                }
                if (cfg_.validate_resumed && !cfg_.validate_resumed(t, rec)) {
                    ++audit.invalid_cert_requeued;
                    audit.invalid_cert_shard_ids.push_back(t.shard_id);
                    work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
                    continue;
                }
                ++audit.valid_completed;
                ++summary.completed_shards;
                ++summary.skipped_resumed_shards;
                accumulate_certificate_counts(summary, rec);
            } else {
                work_queue.push_back(PendingShard{t, expected_spec, 0, 0, -1});
            }
        }

        // 3. Initialize per-GPU health states
        const int num_devices = static_cast<int>(cfg_.gpu_ids.size());
        const int num_workers = num_devices * cfg_.streams_per_gpu;
        std::vector<GpuHealth> gpu_states(static_cast<size_t>(num_devices));
        std::vector<std::atomic<bool>> online(static_cast<size_t>(num_devices));
        std::atomic<int> active_gpu_count{0};
        for (int i = 0; i < num_devices; ++i) {
            auto& health = gpu_states[i];
            health.gpu_id = cfg_.gpu_ids[i];
            health.active = !cfg_.pre_quarantined_gpus.count(health.gpu_id);
            online[i].store(health.active, std::memory_order_relaxed);
            if (health.active) ++active_gpu_count;
            else health.quarantine_reason = "pre-quarantined by config/preflight";
        }

        // 4. Lock-free primary stealer + bounded retry deque for failed/requeued shards
        std::atomic<uint64_t> next_primary{0};
        const uint64_t primary_total = static_cast<uint64_t>(work_queue.size());
        std::atomic<uint64_t> remaining_work{primary_total};
        std::atomic<uint64_t> tmp_seq{0};

        std::mutex retry_mu;
        std::deque<PendingShard> retry_queue;
        std::atomic<uint64_t> retry_size{0};

        std::mutex manifest_mu;
        std::mutex telemetry_mu;

        const auto wall_start = std::chrono::steady_clock::now();

        auto worker_entry = [&](int slot) {
            const int device_index = slot % num_devices;
            auto& gh = gpu_states[device_index];
            const int gid = gh.gpu_id;
            if (!online[device_index].load(std::memory_order_acquire)) return;

            if (cfg_.pin_cpu) {
                const auto cores = compute_cpu_affinity(slot, num_workers, cfg_.total_vcpus, cfg_.reserve_host_cores);
                const bool pinned = cores.valid() && pin_current_thread_to_cores(cores);
                if (slot == device_index) {
                    gh.pinned_cores = cores;
                    gh.affinity_applied = pinned;
                }
            }

            // Caller holds telemetry_mu. All sibling workers stop claiming this device's work.
            auto quarantine = [&] {
                if (gh.active) {
                    gh.active = false;
                    online[device_index].store(false, std::memory_order_release);
                    active_gpu_count.fetch_sub(1, std::memory_order_acq_rel);
                }
            };

#if RSA_HAS_CUDA
            {
                const cudaError_t set_err = cudaSetDevice(gid);
                if (set_err != cudaSuccess) {
                    std::lock_guard<std::mutex> lk(telemetry_mu);
                    gh.hardware_errors += 1;
                    gh.quarantine_reason = std::string("cudaSetDevice failed: ") + cudaGetErrorString(set_err);
                    quarantine();
                    return;
                }
            }
#endif

            SlotWaveContext ctx{};
            ctx.gpu_online = [&]() -> bool {
                return online[device_index].load(std::memory_order_acquire);
            };
            ctx.all_work_done = [&]() -> bool {
                return remaining_work.load(std::memory_order_acquire) == 0ULL;
            };
            ctx.try_claim = [&](PendingShard& item) -> bool {
                if (!online[device_index].load(std::memory_order_acquire)) return false;
                bool claimed = false;
                if (retry_size.load(std::memory_order_acquire) > 0) {
                    std::lock_guard<std::mutex> lk(retry_mu);
                    if (!retry_queue.empty()) {
                        auto pick = retry_queue.end();
                        for (auto it = retry_queue.begin(); it != retry_queue.end(); ++it) {
                            if (it->last_failed_gpu != gid) {
                                pick = it;
                                break;
                            }
                        }
                        if (pick == retry_queue.end() && active_gpu_count.load(std::memory_order_acquire) <= 1) {
                            pick = retry_queue.begin();
                        }
                        if (pick != retry_queue.end()) {
                            item = std::move(*pick);
                            retry_queue.erase(pick);
                            retry_size.store(static_cast<uint64_t>(retry_queue.size()), std::memory_order_release);
                            claimed = true;
                        }
                    }
                }
                if (!claimed) {
                    const uint64_t idx = next_primary.fetch_add(1, std::memory_order_relaxed);
                    if (idx < primary_total) {
                        item = work_queue[static_cast<size_t>(idx)];
                        claimed = true;
                    }
                }
                if (claimed) item.attempts += 1;
                return claimed;
            };
            ctx.commit = [&](PendingShard&& item, ShardExecResult&& res, double shard_wall_ms) {
#if RSA_HAS_CUDA
                // Mandatory CUDA completion verification BEFORE committing any receipt:
                // Check the worker stream, or the whole device for executors without a dedicated stream.
                {
                    const cudaError_t launch_err = cudaGetLastError();
                    const cudaError_t sync_err = cfg_.completion_stream
                        ? cudaStreamSynchronize(cfg_.completion_stream(slot)) : cudaDeviceSynchronize();
                    const ShardOutcome post_outcome = detail::classify_cuda_completion(
                        res.outcome,
                        static_cast<int>(launch_err),
                        detail::is_fatal_cuda_error(launch_err),
                        static_cast<int>(sync_err),
                        detail::is_fatal_cuda_error(sync_err)
                    );
                    if (launch_err != cudaSuccess || sync_err != cudaSuccess) {
                        const cudaError_t first_err = (launch_err == cudaSuccess || detail::is_fatal_cuda_error(sync_err))
                            ? sync_err : launch_err;
                        res.outcome = post_outcome;
                        if (!res.error_message.empty()) res.error_message += " | ";
                        res.error_message += std::string("CUDA completion error (") +
                                             cudaGetErrorName(first_err) + "): " +
                                             cudaGetErrorString(first_err);
                    }
                }
#endif

                if (res.outcome == ShardOutcome::Success) {
                    const std::string rel = item.task.resolved_relpath();
                    const std::filesystem::path final_path = cfg_.out_dir / rel;
                    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
                    const std::filesystem::path tmp_path =
                        tmp_staging_dir /
                        ("shard_g" + std::to_string(gid) + "_a" + std::to_string(item.attempts) +
                         "_s" + std::to_string(seq) + ".tmp");

                    // Normalize certification status through the UNIFIED gate BEFORE committing
                    const char* cert_str = normalize_cert_status_str(
                        res.metrics.certification_status,
                        res.metrics.zero_tolerance_verified,
                        res.metrics.unresolved_boxes
                    );

                    std::string sha_hex;
                    const bool file_committed = atomic_commit_file(
                        tmp_path,
                        final_path,
                        res.output_bytes.data(),
                        res.output_bytes.size(),
                        sha_hex,
                        cfg_.durable_fsync
                    );

                    ReceiptRecord rec{};
                    rec.shard_id = item.task.shard_id;
                    rec.spec_sha256 = item.expected_spec_sha256;
                    rec.output_relpath = rel;
                    rec.sha256 = sha_hex;
                    rec.output_bytes = static_cast<uint64_t>(res.output_bytes.size());
                    rec.single_gpu_wall_ms = shard_wall_ms;
                    rec.single_gpu_kernel_ms = res.metrics.has_kernel_time ? res.metrics.single_gpu_kernel_ms : 0.0;
                    rec.gross_proposals = res.metrics.gross_proposals;
                    rec.accepted_moves = res.metrics.accepted_moves;
                    rec.boxes_processed = res.metrics.boxes_processed;
                    rec.certified_boxes = res.metrics.certified_boxes;
                    rec.unresolved_boxes = res.metrics.unresolved_boxes;
                    rec.realizations_completed = res.metrics.realizations_completed;
                    rec.zero_tolerance_verified = res.metrics.zero_tolerance_verified;
                    rec.has_zero_tolerance_field = true;
                    rec.has_unresolved_boxes_field = true;
                    rec.certification_status = cert_str;

                    std::string val_reason;
                    const bool receipt_valid =
                        file_committed && validate_receipt_record(rec, item.expected_spec_sha256, &val_reason);

                    bool manifest_committed = false;
                    if (receipt_valid) {
                        std::ostringstream line;
                        line << std::fixed << std::setprecision(6)
                             << "{\"shard_id\":\"" << detail::json_escape(rec.shard_id) << "\""
                             << ",\"task_type\":\"" << detail::json_escape(item.task.task_type) << "\""
                             << ",\"verifier_version\":\"" << detail::json_escape(item.task.verifier_version) << "\""
                             << ",\"spec_sha256\":\"" << rec.spec_sha256 << "\""
                             << ",\"output_relpath\":\"" << detail::json_escape(rec.output_relpath) << "\""
                             << ",\"sha256\":\"" << rec.sha256 << "\""
                             << ",\"output_bytes\":" << rec.output_bytes
                             << ",\"gpu_id\":" << gid
                             << ",\"attempt\":" << item.attempts
                             << ",\"single_gpu_wall_ms\":" << rec.single_gpu_wall_ms
                             << ",\"single_gpu_kernel_ms\":" << rec.single_gpu_kernel_ms
                             << ",\"gross_proposals\":" << rec.gross_proposals
                             << ",\"accepted_moves\":" << rec.accepted_moves
                             << ",\"boxes_processed\":" << rec.boxes_processed
                             << ",\"certified_boxes\":" << rec.certified_boxes
                             << ",\"unresolved_boxes\":" << rec.unresolved_boxes
                             << ",\"realizations_completed\":" << rec.realizations_completed
                             << ",\"zero_tolerance_verified\":" << (rec.zero_tolerance_verified ? "true" : "false")
                             << ",\"certification_status\":\"" << rec.certification_status << "\""
                             << "}\n";
                        {
                            std::lock_guard<std::mutex> lk(manifest_mu);
                            manifest_committed = append_line_fsync(manifest_path, line.str(), cfg_.durable_fsync);
                        }
                    }

                    // Increment completed / certificate counters ONLY AFTER all persistence steps succeed!
                    if (file_committed && receipt_valid && manifest_committed) {
                        {
                            std::lock_guard<std::mutex> lk(telemetry_mu);
                            if (gh.active) gh.consecutive_failures = 0;
                            gh.total_completed += 1;
                            summary.completed_shards += 1;
                            summary.executed_this_run += 1;
                            accumulate_validated_receipt(summary, rec);
                        }
                        remaining_work.fetch_sub(1, std::memory_order_acq_rel);
                        return;
                    }

                    res.outcome = ShardOutcome::TransientError;
                    if (!file_committed) {
                        res.error_message = "atomic_commit_file or directory fsync failed";
                    } else if (!receipt_valid) {
                        res.error_message = "receipt validation failed: " + val_reason;
                    } else {
                        res.error_message = "manifest.jsonl append/fsync failed";
                    }
                }

                // Failure path: update GPU health & decide quarantine + lossless shard requeue
                const bool is_hw = (res.outcome == ShardOutcome::GpuHardwareError);
                bool quarantined_now;
                {
                    std::lock_guard<std::mutex> lk(telemetry_mu);
                    gh.consecutive_failures += 1;
                    gh.total_failures += 1;
                    if (is_hw) gh.hardware_errors += 1;
                    if (gh.active && is_hw && gh.hardware_errors >= std::max(1, cfg_.hw_error_quarantine_threshold)) {
                        gh.quarantine_reason = "hardware/CUDA error: " + res.error_message;
                        quarantine();
                    } else if (gh.active && gh.consecutive_failures >= std::max(1, cfg_.gpu_failure_threshold)) {
                        gh.quarantine_reason = "consecutive_failures=" + std::to_string(gh.consecutive_failures) +
                                               ": " + res.error_message;
                        quarantine();
                    }
                    quarantined_now = !gh.active;
                }

                item.last_failed_gpu = gid;
                const int max_hw_bonus = std::max(num_devices, 2);
                if ((is_hw || quarantined_now) && item.hw_requeues < max_hw_bonus) {
                    item.hw_requeues += 1;
                }

                const int effective_attempts = item.attempts - item.hw_requeues;
                const int hard_cap = item.task.max_retries + max_hw_bonus;
                if (effective_attempts < item.task.max_retries && item.attempts < hard_cap) {
                    std::lock_guard<std::mutex> lk(retry_mu);
                    retry_queue.push_back(std::move(item));
                    retry_size.store(static_cast<uint64_t>(retry_queue.size()), std::memory_order_release);
                } else {
                    {
                        std::lock_guard<std::mutex> lk(telemetry_mu);
                        summary.failed_shards += 1;
                    }
                    remaining_work.fetch_sub(1, std::memory_order_acq_rel);
                }
            };

            wave_worker_fn(gid, slot, ctx);
        };

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_workers));
        for (int slot = 0; slot < num_workers; ++slot) {
            threads.emplace_back(worker_entry, slot);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }

        const auto wall_end = std::chrono::steady_clock::now();
        summary.cluster_wall_ms =
            std::max(1e-6, std::chrono::duration<double, std::milli>(wall_end - wall_start).count());

        // Count any stranded shards if all GPUs were quarantined before draining queue
        summary.failed_shards += remaining_work.load(std::memory_order_acquire);

        const double wall_s = summary.cluster_wall_ms / 1000.0;
        const double kern_s = summary.sum_single_gpu_kernel_ms / 1000.0;
        summary.gross_proposals_per_sec_wall = static_cast<double>(summary.gross_proposals) / wall_s;
        summary.accepted_moves_per_sec_wall = static_cast<double>(summary.accepted_moves) / wall_s;
        summary.boxes_per_sec_wall = static_cast<double>(summary.boxes_processed) / wall_s;
        summary.realizations_per_sec_wall = static_cast<double>(summary.realizations_completed) / wall_s;
        if (kern_s > 0.0) {
            summary.gross_proposals_per_sec_kernel = static_cast<double>(summary.gross_proposals) / kern_s;
            summary.accepted_moves_per_sec_kernel = static_cast<double>(summary.accepted_moves) / kern_s;
            summary.boxes_per_sec_kernel = static_cast<double>(summary.boxes_processed) / kern_s;
        }

        summary.resume_audit = std::move(audit);
        summary.gpus = std::move(gpu_states);

        if (cfg_.write_progress_json) {
            summary.progress_write_ok = write_progress_file(
                cfg_.out_dir / "progress.json",
                tmp_staging_dir,
                summary,
                cfg_.durable_fsync
            );
        }
        return summary;
    }

private:
    static std::unordered_map<std::string, ReceiptRecord> load_manifest(const std::filesystem::path& path) {
        std::unordered_map<std::string, ReceiptRecord> out;
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.size() < 2 || line.front() != '{' || line.back() != '}') continue;
            ReceiptRecord rec{};
            if (!detail::extract_json_string(line, "shard_id", rec.shard_id)) continue;
            if (!detail::extract_json_string(line, "sha256", rec.sha256)) continue;
            if (rec.sha256.size() != 64) continue;
            if (!detail::extract_json_u64(line, "output_bytes", rec.output_bytes)) continue;
            (void)detail::extract_json_string(line, "spec_sha256", rec.spec_sha256);
            (void)detail::extract_json_string(line, "output_relpath", rec.output_relpath);
            (void)detail::extract_json_double(line, "single_gpu_wall_ms", rec.single_gpu_wall_ms);
            (void)detail::extract_json_double(line, "single_gpu_kernel_ms", rec.single_gpu_kernel_ms);
            (void)detail::extract_json_u64(line, "gross_proposals", rec.gross_proposals);
            (void)detail::extract_json_u64(line, "accepted_moves", rec.accepted_moves);
            (void)detail::extract_json_u64(line, "boxes_processed", rec.boxes_processed);
            (void)detail::extract_json_u64(line, "certified_boxes", rec.certified_boxes);
            rec.has_unresolved_boxes_field = detail::extract_json_u64(line, "unresolved_boxes", rec.unresolved_boxes);
            (void)detail::extract_json_u64(line, "realizations_completed", rec.realizations_completed);
            rec.has_zero_tolerance_field =
                detail::extract_json_bool(line, "zero_tolerance_verified", rec.zero_tolerance_verified);
            (void)detail::extract_json_string(line, "certification_status", rec.certification_status);
            // Latest record for a shard_id wins (append-only manifest semantics).
            out[rec.shard_id] = std::move(rec);
        }
        return out;
    }

    static void accumulate_validated_receipt(TelemetrySummary& s, const ReceiptRecord& r) noexcept {
        s.sum_single_gpu_wall_ms += r.single_gpu_wall_ms;
        s.sum_single_gpu_kernel_ms += r.single_gpu_kernel_ms;
        s.gross_proposals += r.gross_proposals;
        s.accepted_moves += r.accepted_moves;
        s.boxes_processed += r.boxes_processed;
        s.realizations_completed += r.realizations_completed;
        accumulate_certificate_counts(s, r);
    }

    static void accumulate_certificate_counts(TelemetrySummary& s, const ReceiptRecord& r) noexcept {
        s.certified_boxes += r.certified_boxes;
        s.unresolved_boxes += r.unresolved_boxes;
        if (r.certification_status == "STRICT_SATURATED" &&
            r.zero_tolerance_verified && r.unresolved_boxes == 0ULL) {
            s.strict_saturated_count += 1;
        } else if (r.certification_status == "rejection_stall") {
            s.rejection_stall_count += 1;
        } else if (r.certification_status == "certified_complete" &&
                   r.zero_tolerance_verified && r.unresolved_boxes == 0ULL) {
            s.certified_complete_count += 1;
        } else if (r.certification_status == "certified_partial") {
            s.certified_partial_count += 1;
        }
    }

    [[nodiscard]] static bool write_progress_file(
        const std::filesystem::path& path,
        const std::filesystem::path& tmp_staging_dir,
        const TelemetrySummary& s,
        bool durable_fsync = true
    ) {
        std::ostringstream js;
        js << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"shards\": {\n"
           << "    \"total\": " << s.total_shards << ",\n"
           << "    \"completed\": " << s.completed_shards << ",\n"
           << "    \"failed\": " << s.failed_shards << ",\n"
           << "    \"skipped_resumed\": " << s.skipped_resumed_shards << ",\n"
           << "    \"executed_this_run\": " << s.executed_this_run << "\n"
           << "  },\n"
           << "  \"telemetry\": {\n"
           << "    \"cluster_wall_ms\": " << s.cluster_wall_ms << ",\n"
           << "    \"sum_single_gpu_kernel_ms\": " << s.sum_single_gpu_kernel_ms << ",\n"
           << "    \"sum_single_gpu_wall_ms\": " << s.sum_single_gpu_wall_ms << ",\n"
           << "    \"gross_proposals\": " << s.gross_proposals << ",\n"
           << "    \"accepted_moves\": " << s.accepted_moves << ",\n"
           << "    \"boxes_processed\": " << s.boxes_processed << ",\n"
           << "    \"realizations_completed\": " << s.realizations_completed << ",\n"
           << "    \"throughput_single_gpu_kernel\": {\n"
           << "      \"gross_proposals_per_sec\": " << s.gross_proposals_per_sec_kernel << ",\n"
           << "      \"accepted_moves_per_sec\": " << s.accepted_moves_per_sec_kernel << ",\n"
           << "      \"boxes_per_sec\": " << s.boxes_per_sec_kernel << "\n"
           << "    },\n"
           << "    \"throughput_cluster_wall\": {\n"
           << "      \"gross_proposals_per_sec\": " << s.gross_proposals_per_sec_wall << ",\n"
           << "      \"accepted_moves_per_sec\": " << s.accepted_moves_per_sec_wall << ",\n"
           << "      \"boxes_per_sec\": " << s.boxes_per_sec_wall << ",\n"
           << "      \"realizations_per_sec\": " << s.realizations_per_sec_wall << "\n"
           << "    },\n"
           << "    \"certification_counts\": {\n"
           << "      \"STRICT_SATURATED\": " << s.strict_saturated_count << ",\n"
           << "      \"rejection_stall\": " << s.rejection_stall_count << ",\n"
           << "      \"certified_complete\": " << s.certified_complete_count << ",\n"
           << "      \"certified_partial\": " << s.certified_partial_count << "\n"
           << "    }\n"
           << "  },\n"
           << "  \"gpus\": [\n";
        for (size_t i = 0; i < s.gpus.size(); ++i) {
            const auto& g = s.gpus[i];
            js << "    {\"gpu_id\": " << g.gpu_id
               << ", \"status\": \"" << (g.active ? "active" : "quarantined") << "\""
               << ", \"total_completed\": " << g.total_completed
               << ", \"total_failures\": " << g.total_failures
               << ", \"hardware_errors\": " << g.hardware_errors
               << ", \"quarantine_reason\": \"" << detail::json_escape(g.quarantine_reason) << "\"}"
               << (i + 1 < s.gpus.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";
        const std::string body = js.str();
        const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::filesystem::path tmp =
            tmp_staging_dir / ("progress_" + std::to_string(ts) + ".tmp");
        std::string ignored_sha;
        return atomic_commit_file(tmp, path, body.data(), body.size(), ignored_sha, durable_fsync);
    }

    RuntimeConfig cfg_;
};

using MultiGpuRunner = MultiGpuRuntime;

}  // namespace rsa_devices
