#pragma once

// Own the CUDA stream and reusable buffers for one worker.

#if !defined(__CUDA_ARCH__) && defined(__CUDACC__)

#include <cuda_runtime.h>

#include "cuda_kernels.cuh"
#include "host_cells.cuh"
#include "host_grid.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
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
    static constexpr uint32_t kInlinePhaseA = 16u;
    static constexpr uint32_t kInlinePrefill = 256u;
    static constexpr uint32_t kMaxPackedDtBlocks = 64u; // A batch of up to 8192 proposals fits in one transfer.

    struct alignas(16) ProposePacketHeader {
        uint32_t count;
        uint32_t pad0;
        double dt_sums[kMaxPackedDtBlocks];
        uint64_t pad1;
    };

    int device = -1;
    bool stack_limit_checked = false;
    bool has_cached_shape = false;
    Shape2D cached_shape{};
    ShapeDispatch cached_kind = ShapeDispatch::Any;
    size_t uploaded_poses = SIZE_MAX;
    uint64_t uploaded_active_gen = 0;
    const DyadicVoxel* uploaded_active_ptr = nullptr;
    uint32_t uploaded_active_n = 0;

    DeviceBuffer<Shape2D> shape;
    DeviceBuffer<DevicePose> poses;
    DeviceBuffer<int32_t> csr_packed; // Send the offsets and particle indices together.
    size_t uploaded_offsets_len = 0;
    DeviceBuffer<DyadicVoxel> voxels;
    DeviceBuffer<DyadicVoxel> voxels_alt;
    DeviceBuffer<DyadicVoxel> voxels_children;
    DeviceBuffer<uint8_t> propose_packed; // contiguous [ProposePacketHeader, ProposalCandidate[cap]]
    DeviceBuffer<uint32_t> counts;
    DeviceBuffer<uint8_t> killed;
    DeviceBuffer<CertLeaf> leaves;
    DeviceBuffer<double> d_dt_sums;
    DeviceBuffer<uint32_t> scan_counts;
    DeviceBuffer<uint32_t> scan_offsets;
    DeviceBuffer<uint32_t> scan_block_sums;
    DeviceBuffer<uint32_t> scan_block_offsets;
    DeviceBuffer<uint32_t> scan_l2_sums;
    DeviceBuffer<uint32_t> scan_l2_offsets;
    DeviceBuffer<uint32_t> d_total_kept;

    uint32_t* host_counts = nullptr;
    uint8_t* host_propose_packed = nullptr;
    size_t host_capacity = 0;
    double* host_dt_sums = nullptr;
    size_t host_dt_capacity = 0;
    // Use pinned memory for asynchronous grid and pose transfers.
    DevicePose* host_poses_stage = nullptr;
    size_t host_poses_stage_cap = 0;
    int32_t* host_csr_stage = nullptr;
    size_t host_csr_stage_cap = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;

    DeviceWorkspace() = default;
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;

    static void ensure_device_stack_limit(int id) {
        static std::array<std::mutex, 64> dev_mutexes;
        static std::mutex overflow_mutex;
        static std::array<bool, 64> dev_configured{};
        const bool indexed = (id >= 0 && id < 64);
        std::mutex& mu = indexed ? dev_mutexes[static_cast<size_t>(id)] : overflow_mutex;
        std::lock_guard<std::mutex> lock(mu);
        if (indexed && dev_configured[static_cast<size_t>(id)]) return;
        constexpr size_t required_stack = 4096;
        size_t actual = 0;
        check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack");
        if (actual < required_stack) {
            check_cuda(cudaDeviceSetLimit(cudaLimitStackSize, required_stack), "cudaDeviceSetLimit stack");
            check_cuda(cudaDeviceGetLimit(&actual, cudaLimitStackSize), "cudaDeviceGetLimit stack readback");
            if (actual < required_stack) throw std::runtime_error("voxel device stack limit below 4 KiB");
        }
        if (indexed) dev_configured[static_cast<size_t>(id)] = true;
    }

    void ensure_dt_buffers(uint32_t blocks) {
        if (blocks > host_dt_capacity) {
            if (host_dt_sums) check_cuda(cudaFreeHost(host_dt_sums), "cudaFreeHost dt_sums");
            host_dt_sums = nullptr;
            host_dt_capacity = 0;
            const size_t cap = std::max<size_t>(64u, blocks);
            check_cuda(cudaMallocHost(&host_dt_sums, cap * sizeof(double)), "cudaMallocHost dt_sums");
            host_dt_capacity = cap;
        }
        d_dt_sums.reserve(blocks, stream);
    }

    void ensure_proposal_buffers(uint32_t batch) {
        const size_t bytes = sizeof(ProposePacketHeader) + static_cast<size_t>(batch) * sizeof(ProposalCandidate);
        if (batch > host_capacity) {
            if (host_propose_packed) check_cuda(cudaFreeHost(host_propose_packed), "cudaFreeHost propose_packed");
            host_propose_packed = nullptr;
            host_capacity = 0;
            check_cuda(cudaMallocHost(&host_propose_packed, bytes), "cudaMallocHost propose_packed");
            host_capacity = batch;
        }
        propose_packed.reserve(bytes, stream);
    }

    void begin_shard(int id, const Shape2D& sh, size_t batch_size, bool need_large_stack = true,
                     size_t pose_reserve = 4096u) {
        if (device != -1 && device != id) throw std::logic_error("workspace changed device");
        check_cuda(cudaSetDevice(id), "cudaSetDevice");
        if (need_large_stack && !stack_limit_checked) {
            // Configure per device without cross-GPU mutex serialization.
            ensure_device_stack_limit(id);
            stack_limit_checked = true;
        }
        device = id;
        if (!stream) check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        if (!start) check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
        if (!stop) check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
        if (!host_counts) check_cuda(cudaMallocHost(&host_counts, 4 * sizeof(uint32_t)), "cudaMallocHost counts");
        // The host finisher may request the 512-proposal minimum even with a smaller CLI batch.
        batch_size = std::max<size_t>(512, batch_size);
        ensure_proposal_buffers(static_cast<uint32_t>(batch_size));
        ensure_dt_buffers(static_cast<uint32_t>((batch_size + 127u) / 128u));
        counts.reserve(4, stream);
        d_total_kept.reserve(1, stream);
        if (pose_reserve > 0u) poses.reserve(pose_reserve, stream);
        if (!has_cached_shape || std::memcmp(&cached_shape, &sh, sizeof(Shape2D)) != 0) {
            shape.upload(&sh, 1, stream);
            cached_shape = sh;
            cached_kind = sh.is_centered_disk
                ? ShapeDispatch::Disk
                : (sh.mode == ShapeMode::ArcSpline ? ShapeDispatch::ArcSpline : ShapeDispatch::PrimUnion);
            has_cached_shape = true;
        }
        uploaded_poses = SIZE_MAX;
        uploaded_active_gen = 0;
        uploaded_active_ptr = nullptr;
        uploaded_active_n = 0;
    }

    void invalidate_uploaded_active() noexcept {
        uploaded_active_gen = 0;
        uploaded_active_ptr = nullptr;
        uploaded_active_n = 0;
    }

    const DyadicVoxel* upload_active(const DyadicVoxel* active, uint32_t n, uint64_t active_gen) {
        if (!active || !n) return nullptr;
        if (active_gen != 0 && active_gen == uploaded_active_gen &&
            active == uploaded_active_ptr && n == uploaded_active_n && voxels.ptr != nullptr) {
            return voxels.ptr;
        }
        auto* ptr = voxels.upload(active, n, stream);
        uploaded_active_gen = active_gen;
        uploaded_active_ptr = active;
        uploaded_active_n = n;
        return ptr;
    }

    void upload_active_resident(const std::vector<DyadicVoxel>& active) {
        invalidate_uploaded_active();
        if (!active.empty()) {
            voxels.upload(active.data(), active.size(), stream);
        }
    }

    void download_active(std::vector<DyadicVoxel>& active, uint32_t n) {
        active.resize(n);
        if (n > 0u) {
            voxels.download(active.data(), n, stream);
            sync();
        }
    }

    template<class T>
    static void ensure_pinned_stage(T*& ptr, size_t& cap, size_t need, const char* label) {
        if (need > cap) {
            const size_t grown = std::max<size_t>(std::max<size_t>(256u, need), cap + cap / 2);
            if (ptr) check_cuda(cudaFreeHost(ptr), "cudaFreeHost stage");
            ptr = nullptr;
            cap = 0;
            check_cuda(cudaMallocHost(&ptr, grown * sizeof(T)), label);
            cap = grown;
        }
    }

    CsrGridView grid_view(const HostCsrGrid& grid, const std::vector<DevicePose>& placed) {
        if (uploaded_poses != placed.size()) {
            const size_t n = placed.size();
            if (n > 0u) {
                if (uploaded_poses != SIZE_MAX && n > uploaded_poses &&
                    poses.ptr != nullptr && n <= poses.capacity) {
                    const size_t delta = n - uploaded_poses;
                    ensure_pinned_stage(host_poses_stage, host_poses_stage_cap, delta, "cudaMallocHost poses stage");
                    std::memcpy(host_poses_stage, placed.data() + uploaded_poses, delta * sizeof(DevicePose));
                    check_cuda(
                        cudaMemcpyAsync(
                            poses.ptr + uploaded_poses,
                            host_poses_stage,
                            delta * sizeof(DevicePose),
                            cudaMemcpyHostToDevice,
                            stream
                        ),
                        "H2D poses append"
                    );
                } else {
                    ensure_pinned_stage(host_poses_stage, host_poses_stage_cap, n, "cudaMallocHost poses stage");
                    std::memcpy(host_poses_stage, placed.data(), n * sizeof(DevicePose));
                    poses.upload(host_poses_stage, n, stream);
                }
            }
            const size_t noff = grid.cell_offsets.size();
            const size_t npid = grid.cell_pids.size();
            const size_t ntot = noff + npid;
            if (ntot > 0u) {
                ensure_pinned_stage(host_csr_stage, host_csr_stage_cap, ntot, "cudaMallocHost csr stage");
                if (noff > 0u) std::memcpy(host_csr_stage, grid.cell_offsets.data(), noff * sizeof(int32_t));
                if (npid > 0u) std::memcpy(host_csr_stage + noff, grid.cell_pids.data(), npid * sizeof(int32_t));
                csr_packed.upload(host_csr_stage, ntot, stream);
            }
            uploaded_offsets_len = noff;
            uploaded_poses = n;
        }
        CsrGridView view = grid.view(placed);
        view.placed = poses.ptr;
        view.cell_offsets = csr_packed.ptr;
        view.cell_pids = (csr_packed.ptr && grid.cell_pids.size() > 0u) ? (csr_packed.ptr + uploaded_offsets_len) : nullptr;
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

    // 1/2/3-level deterministic exclusive scan for up to 256^3 = 16,777,216 uint32 elements.
    void exclusive_scan_u32(const uint32_t* d_in, uint32_t* d_out, uint32_t* d_total_out, uint32_t n) {
        if (n == 0u) {
            if (d_total_out != nullptr) {
                check_cuda(cudaMemsetAsync(d_total_out, 0, sizeof(uint32_t), stream), "clear scan total");
            }
            return;
        }
        if (n <= 256u) {
            kernel_scan_small_serial<<<1, 1, 0, stream>>>(d_in, d_out, d_total_out, n);
            return;
        }
        const uint32_t nb = (n + 255u) / 256u;
        scan_block_sums.reserve(nb, stream);
        scan_block_offsets.reserve(nb, stream);
        kernel_scan_256_blocks<<<nb, 256, 0, stream>>>(d_in, d_out, scan_block_sums.ptr, n);
        if (nb <= 256u) {
            kernel_scan_small_serial<<<1, 1, 0, stream>>>(scan_block_sums.ptr, scan_block_offsets.ptr, d_total_out, nb);
        } else {
            const uint32_t nb2 = (nb + 255u) / 256u;
            if (nb2 > 256u) throw std::length_error("exclusive_scan_u32 exceeds 16M element limit");
            scan_l2_sums.reserve(nb2, stream);
            scan_l2_offsets.reserve(nb2, stream);
            kernel_scan_256_blocks<<<nb2, 256, 0, stream>>>(scan_block_sums.ptr, scan_block_offsets.ptr, scan_l2_sums.ptr, nb);
            kernel_scan_small_serial<<<1, 1, 0, stream>>>(scan_l2_sums.ptr, scan_l2_offsets.ptr, d_total_out, nb2);
            kernel_scan_256_add_offsets<<<nb2, 256, 0, stream>>>(scan_block_offsets.ptr, scan_l2_offsets.ptr, nb);
        }
        kernel_scan_256_add_offsets<<<nb, 256, 0, stream>>>(d_out, scan_block_offsets.ptr, n);
    }

    // Enqueue order-preserving compaction from src -> dst on the current stream (no sync).
    // Scan and scatter up to 4096 entries in one block.
    void compact_enqueue(const DyadicVoxel* src, uint32_t n, const uint8_t* d_killed, DyadicVoxel* dst) {
        d_total_kept.reserve(1, stream);
        if (n <= 4096u) {
            kernel_compact_single_block<<<1, 256, 0, stream>>>(src, d_killed, n, dst, d_total_kept.ptr);
            return;
        }
        const uint32_t nb = (n + 255u) / 256u;
        scan_counts.reserve(nb, stream);
        scan_offsets.reserve(nb, stream);
        kernel_compact_count_blocks<<<nb, 256, 0, stream>>>(d_killed, n, scan_counts.ptr);
        exclusive_scan_u32(scan_counts.ptr, scan_offsets.ptr, d_total_kept.ptr, nb);
        kernel_compact_scatter_voxels<<<nb, 256, 0, stream>>>(src, d_killed, scan_offsets.ptr, n, dst);
    }

    // Internal proposal launcher shared by resident and non-resident modes.
    // Return the count, up to 64 time sums and the first candidates together.
    double propose_device_ptr(CsrGridView g, const DyadicVoxel* act, uint32_t n,
                              uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base, uint32_t batch,
                              bool strict, RngKind rng, std::vector<ProposalCandidate>& survivors,
                              double* out_batch_dt_sum = nullptr) {
        ensure_proposal_buffers(batch);
        auto* d_hdr = reinterpret_cast<ProposePacketHeader*>(propose_packed.ptr);
        auto* d_props = reinterpret_cast<ProposalCandidate*>(propose_packed.ptr + sizeof(ProposePacketHeader));
        auto* h_hdr = reinterpret_cast<ProposePacketHeader*>(host_propose_packed);
        auto* h_props = reinterpret_cast<ProposalCandidate*>(host_propose_packed + sizeof(ProposePacketHeader));

        check_cuda(cudaMemsetAsync(&d_hdr->count, 0, sizeof(uint32_t), stream), "clear proposal count");
        const uint32_t blocks = (batch - 1u) / 128u + 1u;
        const bool packed_dt = (out_batch_dt_sum != nullptr) && (blocks <= kMaxPackedDtBlocks);
        double* dt_ptr = nullptr;
        if (out_batch_dt_sum != nullptr) {
            if (packed_dt) {
                dt_ptr = d_hdr->dt_sums;
            } else {
                ensure_dt_buffers(blocks);
                dt_ptr = d_dt_sums.ptr;
            }
        }
        const uint32_t inline_cap = (out_batch_dt_sum != nullptr) ? kInlinePhaseA : kInlinePrefill;
        const uint32_t inline_n = std::min<uint32_t>(batch, inline_cap);
        start_kernel();
        if (strict) {
            kernel_phase_a_propose<true, ShapeDispatch::Any><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, &d_hdr->count, d_props, rng, dt_ptr);
        } else if (cached_kind == ShapeDispatch::Disk) {
            kernel_phase_a_propose<false, ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, &d_hdr->count, d_props, rng, dt_ptr);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_phase_a_propose<false, ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, &d_hdr->count, d_props, rng, dt_ptr);
        } else {
            kernel_phase_a_propose<false, ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, act, n, lx, ly, lt, seed, base, batch, &d_hdr->count, d_props, rng, dt_ptr);
        }
        end_kernel();
        const size_t d2h_bytes = sizeof(ProposePacketHeader) + static_cast<size_t>(inline_n) * sizeof(ProposalCandidate);
        check_cuda(
            cudaMemcpyAsync(host_propose_packed, propose_packed.ptr, d2h_bytes, cudaMemcpyDeviceToHost, stream),
            "D2H packed propose packet"
        );
        if (dt_ptr != nullptr && !packed_dt) d_dt_sums.download(host_dt_sums, blocks, stream);
        const double ms = elapsed_ms();
        const size_t k = h_hdr->count;
        if (k > batch) throw std::runtime_error("invalid GPU proposal count");
        if (k > inline_n) {
            check_cuda(
                cudaMemcpyAsync(
                    h_props + inline_n,
                    d_props + inline_n,
                    (k - inline_n) * sizeof(ProposalCandidate),
                    cudaMemcpyDeviceToHost,
                    stream
                ),
                "D2H overflow proposals"
            );
            sync();
        }
        survivors.assign(h_props, h_props + k);
        if (k > 1u) {
            std::sort(survivors.begin(), survivors.end(), [](const auto& a, const auto& b) {
                return a.proposal_idx < b.proposal_idx;
            });
        }
        if (out_batch_dt_sum != nullptr) {
            const double* src_dt = packed_dt ? h_hdr->dt_sums : host_dt_sums;
            double sum = 0.0;
            for (uint32_t b = 0u; b < blocks; ++b) sum += src_dt[b];
            *out_batch_dt_sum = sum;
        }
        return ms;
    }

    double propose(CsrGridView g, const DyadicVoxel* active, uint32_t n,
                   uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base, uint32_t batch,
                   bool strict, RngKind rng, std::vector<ProposalCandidate>& survivors,
                   uint64_t active_gen = 0, double* out_batch_dt_sum = nullptr) {
        const auto* act = upload_active(active, n, active_gen);
        return propose_device_ptr(g, act, n, lx, ly, lt, seed, base, batch, strict, rng, survivors, out_batch_dt_sum);
    }

    double propose_resident(CsrGridView g, uint32_t n_active,
                            uint8_t lx, uint8_t ly, uint8_t lt, uint64_t seed, uint64_t base, uint32_t batch,
                            RngKind rng, std::vector<ProposalCandidate>& survivors,
                            double* out_batch_dt_sum = nullptr) {
        const auto* act = (n_active > 0u) ? voxels.ptr : nullptr;
        return propose_device_ptr(g, act, n_active, lx, ly, lt, seed, base, batch, false, rng, survivors, out_batch_dt_sum);
    }

    // GPU-resident initial grid build for non-strict FP64 mode (zero voxel D2H when kept > 64).
    double init_grid_resident(CsrGridView g, uint32_t nx, uint32_t ny, uint32_t nt, uint8_t lx, uint8_t ly,
                              uint8_t lt, double cutoff2, uint32_t& out_n_active) {
        invalidate_uploaded_active();
        const uint32_t ncol = nx * ny;
        const uint32_t chunk = std::min(ncol, std::max<uint32_t>(1u, 262144u / std::max<uint32_t>(1u, nt)));
        uint32_t total_kept = 0u;
        double ms = 0.0;
        for (uint32_t first = 0u; first < ncol; first += chunk) {
            const uint32_t nc = std::min(chunk, ncol - first);
            const size_t needed = static_cast<size_t>(total_kept) + static_cast<size_t>(nc) * nt;
            if (needed > voxels.capacity) {
                if (total_kept > 0u) {
                    const size_t grown = std::max(needed, voxels.capacity + voxels.capacity / 2);
                    voxels_alt.reserve(grown, stream);
                    check_cuda(
                        cudaMemcpyAsync(
                            voxels_alt.ptr, voxels.ptr,
                            static_cast<size_t>(total_kept) * sizeof(DyadicVoxel),
                            cudaMemcpyDeviceToDevice, stream
                        ),
                        "D2D grow init voxels"
                    );
                    std::swap(voxels, voxels_alt);
                } else {
                    voxels.reserve(needed, stream);
                }
            }
            const uint32_t blocks = (nc + 127u) / 128u;
            check_cuda(cudaMemsetAsync(counts.ptr, 0, sizeof(uint32_t), stream), "clear init count");
            start_kernel();
            if (cached_kind == ShapeDispatch::Disk) {
                kernel_init_grid_prune<false, ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, voxels.ptr + total_kept, nullptr);
            } else if (cached_kind == ShapeDispatch::ArcSpline) {
                kernel_init_grid_prune<false, ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, voxels.ptr + total_kept, nullptr);
            } else {
                kernel_init_grid_prune<false, ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, voxels.ptr + total_kept, nullptr);
            }
            end_kernel();
            counts.download(host_counts, 1, stream);
            ms += elapsed_ms();
            const uint32_t kept = host_counts[0];
            if (kept > nc * nt) throw std::runtime_error("invalid GPU resident init count");
            total_kept += kept;
        }
        // If <= 64 active cells, the top of Stage 2 skips Morton sort and relies on column order (iy, ix, it).
        if (total_kept > 1u && total_kept <= 64u) {
            std::vector<DyadicVoxel> small(total_kept);
            voxels.download(small.data(), total_kept, stream);
            sync();
            std::sort(small.begin(), small.end(), [](const DyadicVoxel& a, const DyadicVoxel& b) {
                if (a.iy != b.iy) return a.iy < b.iy;
                if (a.ix != b.ix) return a.ix < b.ix;
                return a.it < b.it;
            });
            voxels.upload(small.data(), total_kept, stream);
        }
        out_n_active = total_kept;
        return ms;
    }

    // GPU-resident stable 4-bit LSD radix sort on 63-bit Morton Z-order keys (non-strict FP64, n_charts == 1).
    // The next kernel consumes the sorted voxels on the same stream.
    double morton_sort_resident(uint32_t n, uint8_t lx, uint8_t ly, uint8_t lt) {
        if (n <= 64u) return 0.0;
        invalidate_uploaded_active();
        const uint8_t max_l = std::max(lx, std::max(ly, lt));
        if (max_l > 21u) {
            std::vector<DyadicVoxel> tmp;
            download_active(tmp, n);
            sort_voxels_morton_host(tmp, lx, ly, lt, false);
            upload_active_resident(tmp);
            return 0.0;
        }
        const uint32_t bx = (lx > 0u) ? (3u * lx - 2u) : 0u;
        const uint32_t by = (ly > 0u) ? (3u * ly - 1u) : 0u;
        const uint32_t bt = (lt > 0u) ? (3u * lt) : 0u;
        const uint32_t max_bits = std::max(bx, std::max(by, bt));
        const uint32_t n_passes = (max_bits + 3u) / 4u;
        if (n_passes == 0u) return 0.0;

        voxels_alt.reserve(n, stream);
        if (n <= 1024u) {
            kernel_radix4_morton_single_block<<<1, 256, 0, stream>>>(
                voxels.ptr, voxels_alt.ptr, n, n_passes);
            check_cuda(cudaGetLastError(), "radix4 single-block launch");
            std::swap(voxels, voxels_alt);
            return 0.0;
        }

        const uint32_t num_blocks = (n + 255u) / 256u;
        const uint32_t hist_len = 16u * num_blocks;
        scan_counts.reserve(hist_len, stream);
        scan_offsets.reserve(hist_len, stream);
        for (uint32_t pass = 0u; pass < n_passes; ++pass) {
            const int shift = static_cast<int>(pass * 4u);
            kernel_radix4_morton_hist<<<num_blocks, 256, 0, stream>>>(
                voxels.ptr, n, shift, num_blocks, scan_counts.ptr);
            exclusive_scan_u32(scan_counts.ptr, scan_offsets.ptr, nullptr, hist_len);
            kernel_radix4_morton_scatter<<<num_blocks, 256, 0, stream>>>(
                voxels.ptr, n, shift, num_blocks, scan_offsets.ptr, voxels_alt.ptr);
            std::swap(voxels, voxels_alt);
        }
        check_cuda(cudaGetLastError(), "radix4 morton launch");
        return 0.0;
    }

    double prune_tier_a_inc_resident(CsrGridView g, uint32_t& n_active,
                                     uint8_t lx, uint8_t ly, uint8_t lt, int32_t min_pid) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t blocks = (n_active - 1u) / 128u + 1u;
        auto* kill = killed.reserve(n_active, stream);
        auto* dst = voxels_alt.reserve(n_active, stream);
        const int32_t n_new = g.n_placed - min_pid;
        start_kernel();
        if (min_pid > 0 && n_new > 0 && n_new <= 64) {
            if (cached_kind == ShapeDispatch::Disk) {
                kernel_tier_a_prune_inc_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            } else if (cached_kind == ShapeDispatch::ArcSpline) {
                kernel_tier_a_prune_inc_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            } else {
                kernel_tier_a_prune_inc_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            }
        } else {
            if (cached_kind == ShapeDispatch::Disk) {
                kernel_tier_a_prune_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            } else if (cached_kind == ShapeDispatch::ArcSpline) {
                kernel_tier_a_prune_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            } else {
                kernel_tier_a_prune_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                    shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, min_pid, kill);
            }
        }
        compact_enqueue(voxels.ptr, n_active, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_active) throw std::runtime_error("invalid GPU resident Tier A kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    double subdiv_and_prune_resident(CsrGridView g, uint32_t& n_active,
                                     uint8_t nlx, uint8_t nly, uint8_t nlt, int axis) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t n_children = n_active * 2u;
        const uint32_t blocks = (n_children - 1u) / 128u + 1u;
        auto* ch = voxels_children.reserve(n_children, stream);
        auto* kill = killed.reserve(n_children, stream);
        auto* dst = voxels_alt.reserve(n_children, stream);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) {
            kernel_subdiv_tier_a_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, nlx, nly, nlt, axis, ch, kill);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_subdiv_tier_a_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, nlx, nly, nlt, axis, ch, kill);
        } else {
            kernel_subdiv_tier_a_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, nlx, nly, nlt, axis, ch, kill);
        }
        compact_enqueue(ch, n_children, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_children) throw std::runtime_error("invalid GPU resident subdiv kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    double prune_tier_b_4c_resident(CsrGridView g, uint32_t& n_active,
                                    uint8_t lx, uint8_t ly, uint8_t lt) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t blocks = (n_active - 1u) / 128u + 1u;
        auto* kill = killed.reserve(n_active, stream);
        auto* dst = voxels_alt.reserve(n_active, stream);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) {
            kernel_tier_b_four_corner_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_tier_b_four_corner_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else {
            kernel_tier_b_four_corner_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        }
        compact_enqueue(voxels.ptr, n_active, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_active) throw std::runtime_error("invalid GPU resident Tier B 4c kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    double prune_tier_b_farkas_resident(CsrGridView g, uint32_t& n_active,
                                        uint8_t lx, uint8_t ly, uint8_t lt) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t blocks = (n_active - 1u) / 128u + 1u;
        auto* kill = killed.reserve(n_active, stream);
        auto* dst = voxels_alt.reserve(n_active, stream);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) {
            kernel_tier_b_farkas_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_tier_b_farkas_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else {
            kernel_tier_b_farkas_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        }
        compact_enqueue(voxels.ptr, n_active, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_active) throw std::runtime_error("invalid GPU resident Tier B Farkas kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    double prune_tier_b_4c_farkas_resident(CsrGridView g, uint32_t& n_active,
                                           uint8_t lx, uint8_t ly, uint8_t lt) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t blocks = (n_active - 1u) / 128u + 1u;
        auto* kill = killed.reserve(n_active, stream);
        auto* dst = voxels_alt.reserve(n_active, stream);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) {
            kernel_tier_b_4c_farkas_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_tier_b_4c_farkas_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        } else {
            kernel_tier_b_4c_farkas_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, kill);
        }
        compact_enqueue(voxels.ptr, n_active, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_active) throw std::runtime_error("invalid GPU resident Tier B 4c+Farkas kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    double prune_tier_b_dfs_resident(CsrGridView g, uint32_t& n_active,
                                     uint8_t lx, uint8_t ly, uint8_t lt,
                                     int budget, int max_depth) {
        if (n_active == 0u) return 0.0;
        invalidate_uploaded_active();
        const uint32_t blocks = (n_active - 1u) / 32u + 1u;
        auto* kill = killed.reserve(n_active, stream);
        auto* dst = voxels_alt.reserve(n_active, stream);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) {
            kernel_tier_b_dfs_fp64<ShapeDispatch::Disk><<<blocks, 32, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, budget, max_depth, kill);
        } else if (cached_kind == ShapeDispatch::ArcSpline) {
            kernel_tier_b_dfs_fp64<ShapeDispatch::ArcSpline><<<blocks, 32, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, budget, max_depth, kill);
        } else {
            kernel_tier_b_dfs_fp64<ShapeDispatch::PrimUnion><<<blocks, 32, 0, stream>>>(
                shape.ptr, g, voxels.ptr, n_active, lx, ly, lt, budget, max_depth, kill);
        }
        compact_enqueue(voxels.ptr, n_active, kill, dst);
        end_kernel();
        d_total_kept.download(host_counts, 1, stream);
        const double ms = elapsed_ms();
        const uint32_t kept = host_counts[0];
        if (kept > n_active) throw std::runtime_error("invalid GPU resident Tier B DFS kept count");
        std::swap(voxels, voxels_alt);
        n_active = kept;
        return ms;
    }

    // Legacy non-resident APIs preserved for --strict-cert and host-managed paths.
    double init_grid(CsrGridView g, uint32_t nx, uint32_t ny, uint32_t nt, uint8_t lx, uint8_t ly,
                     uint8_t lt, bool strict, double cutoff2, std::vector<DyadicVoxel>& active,
                     std::vector<CertLeaf>& cert) {
        const uint32_t ncol = nx * ny;
        const uint32_t chunk = std::min(ncol, 262144u / nt);
        const uint32_t capacity = chunk * nt;
        auto* dst = voxels.reserve(capacity, stream);
        invalidate_uploaded_active();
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
            if (strict) kernel_init_grid_prune<true, ShapeDispatch::Any><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, lf);
            else if (cached_kind == ShapeDispatch::Disk) kernel_init_grid_prune<false, ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, nullptr);
            else if (cached_kind == ShapeDispatch::ArcSpline) kernel_init_grid_prune<false, ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(
                shape.ptr, g, nx, first, nc, lx, ly, lt, nt, cutoff2, counts.ptr, dst, nullptr);
            else kernel_init_grid_prune<false, ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(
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
                 std::vector<CertLeaf>& cert, uint64_t active_gen = 0, bool skip_four_corner = false) {
        if (active.empty()) return 0;
        if (active.size() > UINT32_MAX) throw std::length_error("GPU prune index overflow");
        const uint32_t n = static_cast<uint32_t>(active.size());
        const uint32_t blocks = (n - 1) / 128 + 1;
        const auto* act = upload_active(active.data(), n, active_gen);
        auto* kill = killed.reserve(n, stream);
        auto* lf = strict ? leaves.reserve(n, stream) : nullptr;
        flags.resize(n);
        if (strict) cert.resize(n);
        start_kernel();
        if constexpr (TierB) {
            kernel_tier_b_farkas_corner<<<blocks, 128, 0, stream>>>(
                shape.ptr, g, act, n, lx, ly, lt, strict, kill, lf, skip_four_corner);
        } else if (strict) {
            kernel_tier_a_prune_strict<<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill, lf);
        } else {
            const int32_t n_new = g.n_placed - min_pid;
            if (min_pid > 0 && n_new > 0 && n_new <= 64) {
                if (cached_kind == ShapeDispatch::Disk) kernel_tier_a_prune_inc_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
                else if (cached_kind == ShapeDispatch::ArcSpline) kernel_tier_a_prune_inc_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
                else kernel_tier_a_prune_inc_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
            } else {
                if (cached_kind == ShapeDispatch::Disk) kernel_tier_a_prune_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
                else if (cached_kind == ShapeDispatch::ArcSpline) kernel_tier_a_prune_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
                else kernel_tier_a_prune_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, min_pid, kill);
            }
        }
        end_kernel();
        killed.download(flags.data(), n, stream);
        if (strict) leaves.download(cert.data(), n, stream);
        return elapsed_ms();
    }

    double prune_tier_b_four_corner_fp64(CsrGridView g, const std::vector<DyadicVoxel>& active,
                                         uint8_t lx, uint8_t ly, uint8_t lt,
                                         std::vector<uint8_t>& flags, uint64_t active_gen = 0) {
        if (active.empty()) return 0;
        if (active.size() > UINT32_MAX) throw std::length_error("GPU prune index overflow");
        const uint32_t n = static_cast<uint32_t>(active.size());
        const uint32_t blocks = (n - 1) / 128 + 1;
        const auto* act = upload_active(active.data(), n, active_gen);
        auto* kill = killed.reserve(n, stream);
        flags.resize(n);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) kernel_tier_b_four_corner_fp64<ShapeDispatch::Disk><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, kill);
        else if (cached_kind == ShapeDispatch::ArcSpline) kernel_tier_b_four_corner_fp64<ShapeDispatch::ArcSpline><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, kill);
        else kernel_tier_b_four_corner_fp64<ShapeDispatch::PrimUnion><<<blocks, 128, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, kill);
        end_kernel();
        killed.download(flags.data(), n, stream);
        return elapsed_ms();
    }

    double prune_tier_b_dfs_fp64(CsrGridView g, const std::vector<DyadicVoxel>& active,
                                 uint8_t lx, uint8_t ly, uint8_t lt,
                                 int budget, int max_depth,
                                 std::vector<uint8_t>& flags, uint64_t active_gen = 0) {
        if (active.empty()) return 0;
        if (active.size() > UINT32_MAX) throw std::length_error("GPU prune index overflow");
        const uint32_t n = static_cast<uint32_t>(active.size());
        const uint32_t blocks = (n - 1) / 32 + 1;
        const auto* act = upload_active(active.data(), n, active_gen);
        auto* kill = killed.reserve(n, stream);
        flags.resize(n);
        start_kernel();
        if (cached_kind == ShapeDispatch::Disk) kernel_tier_b_dfs_fp64<ShapeDispatch::Disk><<<blocks, 32, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, budget, max_depth, kill);
        else if (cached_kind == ShapeDispatch::ArcSpline) kernel_tier_b_dfs_fp64<ShapeDispatch::ArcSpline><<<blocks, 32, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, budget, max_depth, kill);
        else kernel_tier_b_dfs_fp64<ShapeDispatch::PrimUnion><<<blocks, 32, 0, stream>>>(shape.ptr, g, act, n, lx, ly, lt, budget, max_depth, kill);
        end_kernel();
        killed.download(flags.data(), n, stream);
        return elapsed_ms();
    }

    void release() {
        if (device == -1) return;
        check_cuda(cudaSetDevice(device), "cudaSetDevice on release");
        shape.release(stream); poses.release(stream); csr_packed.release(stream);
        voxels.release(stream); voxels_alt.release(stream); voxels_children.release(stream);
        propose_packed.release(stream); counts.release(stream); killed.release(stream); leaves.release(stream);
        d_dt_sums.release(stream);
        scan_counts.release(stream); scan_offsets.release(stream);
        scan_block_sums.release(stream); scan_block_offsets.release(stream);
        scan_l2_sums.release(stream); scan_l2_offsets.release(stream);
        d_total_kept.release(stream);
        if (stream) {
            sync();
            check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
            stream = nullptr;
        }
        if (host_propose_packed) { check_cuda(cudaFreeHost(host_propose_packed), "cudaFreeHost propose_packed"); host_propose_packed = nullptr; }
        host_capacity = 0;
        if (host_dt_sums) { check_cuda(cudaFreeHost(host_dt_sums), "cudaFreeHost dt_sums"); host_dt_sums = nullptr; }
        host_dt_capacity = 0;
        if (host_poses_stage) { check_cuda(cudaFreeHost(host_poses_stage), "cudaFreeHost poses stage"); host_poses_stage = nullptr; }
        host_poses_stage_cap = 0;
        if (host_csr_stage) { check_cuda(cudaFreeHost(host_csr_stage), "cudaFreeHost csr stage"); host_csr_stage = nullptr; }
        host_csr_stage_cap = 0;
        if (host_counts) { check_cuda(cudaFreeHost(host_counts), "cudaFreeHost counts"); host_counts = nullptr; }
        if (start) { check_cuda(cudaEventDestroy(start), "cudaEventDestroy start"); start = nullptr; }
        if (stop) { check_cuda(cudaEventDestroy(stop), "cudaEventDestroy stop"); stop = nullptr; }
        device = -1;
        stack_limit_checked = false;
        has_cached_shape = false;
        cached_kind = ShapeDispatch::Any;
        uploaded_poses = SIZE_MAX;
        uploaded_offsets_len = 0;
        invalidate_uploaded_active();
    }

    ~DeviceWorkspace() {
        try { release(); }
        catch (const CudaFailure& err) { std::fprintf(stderr, "voxel workspace cleanup: %s\n", err.what()); }
    }
};

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__) && defined(__CUDACC__)
