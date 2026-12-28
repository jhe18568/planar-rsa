#pragma once

// Own the CUDA stream and reusable buffers for one worker.

#if !defined(__CUDA_ARCH__) && defined(__CUDACC__)

#include <cuda_runtime.h>

#include "cuda_kernels.cuh"
#include "host_cells.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsa_voxel {

struct CudaFailure : std::runtime_error {
    cudaError_t code;
    CudaFailure(cudaError_t code_, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code_)), code(code_) {}
};

inline void check_cuda(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) throw CudaFailure(code, operation);
}

template<class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t capacity = 0;

    void release(cudaStream_t stream) {
        if (ptr) check_cuda(cudaFreeAsync(ptr, stream), "cudaFreeAsync");
        ptr = nullptr;
        capacity = 0;
    }

    T* reserve(size_t count, cudaStream_t stream) {
        if (count > capacity) {
            const size_t grown = std::max(count, capacity + capacity / 2);
            if (grown > SIZE_MAX / sizeof(T)) throw std::length_error("device allocation size overflow");
            release(stream);
            check_cuda(cudaMallocAsync(reinterpret_cast<void**>(&ptr), grown * sizeof(T), stream), "cudaMallocAsync");
            capacity = grown;
        }
        return ptr;
    }

    T* upload(const T* values, size_t count, cudaStream_t stream) {
        if (!count) return nullptr;
        reserve(count, stream);
        check_cuda(cudaMemcpyAsync(ptr, values, count * sizeof(T), cudaMemcpyHostToDevice, stream), "H2D");
        return ptr;
    }

    void download(T* values, size_t count, cudaStream_t stream) const {
        if (count) check_cuda(cudaMemcpyAsync(values, ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream), "D2H");
    }
};

// The shape is private to the worker as well: writing constant memory while a
// second stream reads it would be a race, even when both shapes are identical.
struct DeviceWorkspace {
    int device = -1;
    size_t uploaded_poses = SIZE_MAX;
    DeviceBuffer<Shape2D> shape;
    DeviceBuffer<DevicePose> poses;
    DeviceBuffer<int32_t> offsets, pids;
    DeviceBuffer<DyadicVoxel> voxels;
    DeviceBuffer<ProposalCandidate> proposals;
    DeviceBuffer<uint32_t> counts;
    DeviceBuffer<uint8_t> killed;
    DeviceBuffer<CertLeaf> leaves;
    uint32_t* host_counts = nullptr;
    ProposalCandidate* host_proposals = nullptr;
    size_t host_capacity = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    DeviceWorkspace() = default;
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;

    void begin_shard(int id, const Shape2D& sh, size_t batch_size) {
        if (device != -1 && device != id) throw std::logic_error("workspace changed device");
        check_cuda(cudaSetDevice(id), "cudaSetDevice");
        if (device == -1) {
            // This limit belongs to the device context shared by all streams.
            static std::mutex limit_mutex;
            std::lock_guard<std::mutex> lock(limit_mutex);
            constexpr size_t required_stack = 4096;
            size_t actual = 0;
            check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack");
            if (actual < required_stack) {
                check_cuda(cudaDeviceSetLimit(cudaLimitStackSize, required_stack), "cudaDeviceSetLimit stack");
                check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack readback");
                if (actual < required_stack) throw std::runtime_error("voxel device stack limit below 4 KiB");
            }
        }
        device = id;
        if (!stream) check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        if (!start) check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
        if (!stop) check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
        if (!host_counts) check_cuda(cudaMallocHost(&host_counts, 2 * sizeof(uint32_t)), "cudaMallocHost counts");
        // The host finisher may request the 512-proposal minimum even with a smaller CLI batch.
        batch_size = std::max<size_t>(512, batch_size);
        if (batch_size > host_capacity) {
            if (host_proposals) check_cuda(cudaFreeHost(host_proposals), "cudaFreeHost proposals");
            host_proposals = nullptr;
            host_capacity = 0;
            check_cuda(cudaMallocHost(&host_proposals, batch_size * sizeof(ProposalCandidate)), "cudaMallocHost proposals");
            host_capacity = batch_size;
        }
        counts.reserve(2, stream);
        proposals.reserve(batch_size, stream);
        shape.upload(&sh, 1, stream);
        uploaded_poses = SIZE_MAX;
    }

    CsrGridView grid_view(const HostCsrGrid& grid, const std::vector<DevicePose>& placed) {
        if (uploaded_poses != placed.size()) {
            poses.upload(placed.data(), placed.size(), stream);
            offsets.upload(grid.cell_offsets.data(), grid.cell_offsets.size(), stream);
            pids.upload(grid.cell_pids.data(), grid.cell_pids.size(), stream);
            uploaded_poses = placed.size();
        }
        CsrGridView view = grid.view(placed);
        view.placed = poses.ptr; view.cell_offsets = offsets.ptr; view.cell_pids = pids.ptr;
        return view;
    }

    void sync() { check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
    void start_kernel() { check_cuda(cudaEventRecord(start, stream), "cudaEventRecord start"); }
    void end_kernel() {
        check_cuda(cudaGetLastError(), "kernel launch");
        check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord stop");
    }
    double elapsed_ms() {
        sync();
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return ms;
    }

    double propose(CsrGridView g, const DyadicVoxel* active, uint32_t n,
                   uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base, uint32_t batch,
                   bool strict, RngKind rng, std::vector<ProposalCandidate>& survivors) {
        auto* act = voxels.upload(active, n, stream);
        check_cuda(cudaMemsetAsync(counts.ptr, 0, sizeof(uint32_t), stream), "clear proposal count");
        const uint32_t blocks = (batch - 1) / 128 + 1;
        start_kernel();
        if (strict) kernel_phase_a_propose<true><<<blocks, 128, 0, stream>>>(
            shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, counts.ptr, proposals.ptr, rng);
        else kernel_phase_a_propose<false><<<blocks, 128, 0, stream>>>(
            shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, counts.ptr, proposals.ptr, rng);
        end_kernel();
        counts.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const size_t k = host_counts[0];
        if (k > batch) throw std::runtime_error("invalid GPU proposal count");
        if (k) {
            proposals.download(host_proposals, k, stream);
            sync();
        }
        survivors.assign(host_proposals, host_proposals + k);
        std::sort(survivors.begin(), survivors.end(), [](const auto& a, const auto& b) {
            return a.proposal_idx < b.proposal_idx;
        });
        return ms;
    }

    double init_grid(CsrGridView g, uint32_t nx, uint32_t ny, uint32_t nt, uint8_t lx, uint8_t ly,
                     uint8_t lt, bool strict, double cutoff2, std::vector<DyadicVoxel>& active,
                     std::vector<CertLeaf>& cert) {
        // Bound the worst-case strict leaf allocation, including on large grids
        // with several simultaneous seeds. Chunks cover consecutive whole columns.
        const uint32_t ncol = nx * ny;
        const uint32_t chunk = std::min(ncol, 262144u / nt);
        const uint32_t capacity = chunk * nt;
        auto* dst = voxels.reserve(capacity, stream);
        auto* lf = strict ? leaves.reserve(capacity, stream) : nullptr;
        double ms = 0;
        auto column_order = [](const auto& a, const auto& b) {
            if (a.iy != b.iy) return a.iy < b.iy;
            if (a.ix != b.ix) return a.ix < b.ix;
            return a.it < b.it;
        };
        for (uint32_t first = 0; first < ncol; first += chunk) {
            const uint32_t nc = std::min(chunk, ncol - first);
            const uint32_t blocks = (nc + 127) / 128;
            check_cuda(cudaMemsetAsync(counts.ptr, 0, 2 * sizeof(uint32_t), stream), "clear init counts");
            start_kernel();
            if (strict) kernel_init_grid_prune<true><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, lf);
            else kernel_init_grid_prune<false><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, nullptr);
            end_kernel();
            counts.download(host_counts, 2, stream);
            ms += elapsed_ms();
            const uint32_t kept = host_counts[0], dead = host_counts[1];
            if (static_cast<uint64_t>(kept) + dead > nc * nt) throw std::runtime_error("invalid GPU init counts");
            const size_t a = active.size(), c = cert.size();
            if (kept) { active.resize(a + kept); voxels.download(active.data() + a, kept, stream); }
            if (dead) { cert.resize(c + dead); leaves.download(cert.data() + c, dead, stream); }
            sync();
            std::sort(active.begin() + a, active.end(), column_order);
            std::sort(cert.begin() + c, cert.end(), column_order);
        }
        return ms;
    }

    template<bool TierB>
    double prune(CsrGridView g, const std::vector<DyadicVoxel>& active, uint8_t lx, uint8_t ly,
                 uint8_t lt, bool strict, int32_t min_pid, std::vector<uint8_t>& flags,
                 std::vector<CertLeaf>& cert) {
        if (active.empty()) return 0;
        if (active.size() > UINT32_MAX) throw std::length_error("GPU prune index overflow");
        const uint32_t n = static_cast<uint32_t>(active.size());
        const uint32_t blocks = (n - 1) / 128 + 1;
        auto* act = voxels.upload(active.data(), n, stream);
        auto* kill = killed.reserve(n, stream);
        auto* lf = strict ? leaves.reserve(n, stream) : nullptr;
        flags.resize(n);
        if (strict) cert.resize(n);
        start_kernel();
        if constexpr (TierB) {
            kernel_tier_b_farkas_corner<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, strict, kill, lf);
        } else if (strict) {
            kernel_tier_a_prune_strict<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill, lf);
        } else {
            kernel_tier_a_prune_fp64<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
        }
        end_kernel();
        killed.download(flags.data(), n, stream);
        if (strict) leaves.download(cert.data(), n, stream);
        return elapsed_ms();
    }

    void release() {
        if (device == -1) return;
        check_cuda(cudaSetDevice(device), "cudaSetDevice on release");
        shape.release(stream); poses.release(stream); offsets.release(stream); pids.release(stream);
        voxels.release(stream); proposals.release(stream); counts.release(stream); killed.release(stream); leaves.release(stream);
        if (stream) {
            sync();
            check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
            stream = nullptr;
        }
        if (host_proposals) { check_cuda(cudaFreeHost(host_proposals), "cudaFreeHost proposals"); host_proposals = nullptr; }
        host_capacity = 0;
        if (host_counts) { check_cuda(cudaFreeHost(host_counts), "cudaFreeHost counts"); host_counts = nullptr; }
        if (start) { check_cuda(cudaEventDestroy(start), "cudaEventDestroy start"); start = nullptr; }
        if (stop) { check_cuda(cudaEventDestroy(stop), "cudaEventDestroy stop"); stop = nullptr; }
        device = -1;
    }

    ~DeviceWorkspace() {
        try { release(); }
        catch (const CudaFailure& err) { std::fprintf(stderr, "voxel workspace cleanup: %s\n", err.what()); }
    }
};

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__) && defined(__CUDACC__)
