#pragma once

// Scheduling only. The standalone verifier never imports the solver predicates.
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace rsa_voxel {

// The scheduler can pin the calling worker to a smaller CPU set.
inline int detect_affinity_cpus() noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0u ? static_cast<int>(hc) : 1;
}

// Deterministic reusable host thread pool: partitions [0, n) into P <= n_threads
// contiguous chunks [begin_p, end_p) with the caller executing chunk 0.
// Consumers merge chunk-local outputs in index order.
class HostThreadPool {
public:
    explicit HostThreadPool(int n_threads)
        : n_threads_(std::max(1, n_threads)) {}

    HostThreadPool(const HostThreadPool&) = delete;
    HostThreadPool& operator=(const HostThreadPool&) = delete;

    ~HostThreadPool() { shutdown(); }

    template <class Fn>
    void for_each_group(size_t count, Fn&& fn) {
        parallel_chunks(count, 1, [&](size_t, size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) fn(i);
        });
    }

    int size() const noexcept { return n_threads_; }

    // Invokes fn(chunk_id, begin, end) for chunk_id in [0, P), returning P.
    template <class Fn>
    size_t parallel_chunks(size_t n, size_t min_grain, Fn&& fn) {
        if (n == 0) return 0;
        const size_t grain = std::max<size_t>(1, min_grain);
        const size_t max_chunks = (n + grain - 1) / grain;
        const size_t n_chunks = std::min<size_t>(static_cast<size_t>(n_threads_), std::max<size_t>(1, max_chunks));
        if (n_chunks <= 1) {
            fn(size_t{0}, size_t{0}, n);
            return 1;
        }
        ensure_started();
        std::function<void(size_t, size_t, size_t)> task_fn = [&](size_t cid, size_t b, size_t e) {
            fn(cid, b, e);
        };
        std::exception_ptr first_exc = nullptr;
        std::mutex exc_mu;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_n_ = n;
            cur_chunks_ = n_chunks;
            cur_fn_ = &task_fn;
            cur_exc_ = &first_exc;
            cur_exc_mu_ = &exc_mu;
            remaining_ = n_chunks - 1;
            ++epoch_;
        }
        cv_start_.notify_all();

        // Execute chunk 0 on caller thread
        const size_t b0 = 0;
        const size_t e0 = n / n_chunks;
        try {
            task_fn(0, b0, e0);
        } catch (...) {
            std::lock_guard<std::mutex> elk(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
        }

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return remaining_ == 0; });
            cur_fn_ = nullptr;
            cur_exc_ = nullptr;
            cur_exc_mu_ = nullptr;
        }
        if (first_exc) std::rethrow_exception(first_exc);
        return n_chunks;
    }

private:
    void ensure_started() {
        if (started_ || n_threads_ <= 1) return;
        started_ = true;
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        try {
            for (int t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        } catch (...) {
            // A partially constructed vector of joinable threads would terminate.
            shutdown();
            throw;
        }
    }

    void shutdown() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& w : workers_) w.join();
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            std::function<void(size_t, size_t, size_t)>* fn = nullptr;
            std::exception_ptr* exc_ptr = nullptr;
            std::mutex* exc_mu = nullptr;
            size_t n = 0;
            size_t chunks = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                if (static_cast<size_t>(tid) >= cur_chunks_) continue;
                fn = cur_fn_;
                exc_ptr = cur_exc_;
                exc_mu = cur_exc_mu_;
                n = cur_n_;
                chunks = cur_chunks_;
            }
            const size_t cid = static_cast<size_t>(tid);
            const size_t b = (n * cid) / chunks;
            const size_t e = (n * (cid + 1)) / chunks;
            try {
                (*fn)(cid, b, e);
            } catch (...) {
                std::lock_guard<std::mutex> elk(*exc_mu);
                if (!*exc_ptr) *exc_ptr = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    bool started_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    size_t remaining_ = 0;
    size_t cur_n_ = 0;
    size_t cur_chunks_ = 0;
    std::function<void(size_t, size_t, size_t)>* cur_fn_ = nullptr;
    std::exception_ptr* cur_exc_ = nullptr;
    std::mutex* cur_exc_mu_ = nullptr;
};

} // namespace rsa_voxel
