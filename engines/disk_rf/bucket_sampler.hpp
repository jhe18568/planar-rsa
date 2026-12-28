#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace disk_rf {

// A cell in bucket b has a current weight at most max_w * 2^(-b).
// Draw a bucket in proportion to its size times this ceiling, then
// draw a cell uniformly in that bucket. Recompute the sum of ceilings
// from counts to avoid accumulating errors across removals.
class BucketSampler {
public:
    static constexpr int kMaxBuckets = 1024;

    void init(size_t n, double max_w) {
        n_ = n;
        max_w_ = max_w;
        inv_max_w_ = (max_w > 0.0) ? (1.0 / max_w) : 0.0;

        weights_.assign(n, max_w);
        bucket_of_.assign(n, 0);
        pos_in_bucket_.resize(n);
        for (size_t i = 0; i < n; ++i) pos_in_bucket_[i] = static_cast<int32_t>(i);

        for (int b = 0; b < kMaxBuckets; ++b) {
            buckets_[b].clear();
            v_ceil_[b] = std::ldexp(max_w, -b);
            v_ceil_ld_[b] = std::ldexp(static_cast<long double>(max_w), -b);
        }
        buckets_[0].resize(n);
        for (size_t i = 0; i < n; ++i) buckets_[0][i] = static_cast<int32_t>(i);

        total_active_ = n;
        min_b_ = (n > 0) ? 0 : kMaxBuckets;
        max_b_ = (n > 0) ? 0 : -1;
        v_tot_ld_ = static_cast<long double>(n) * static_cast<long double>(max_w);
        v_tot_ = static_cast<double>(v_tot_ld_);
    }

    inline double get_weight(size_t idx) const noexcept { return weights_[idx]; }
    inline double total_envelope() const noexcept { return v_tot_; }
    inline long double total_envelope_ld() const noexcept { return v_tot_ld_; }
    inline bool empty() const noexcept { return total_active_ == 0; }

    // Immediately remove dead item `idx` (alive == 0) in O(1).
    inline void remove(size_t idx) noexcept {
        weights_[idx] = 0.0;
        const int old_b = bucket_of_[idx];
        if (old_b < 0) return;
        auto& vec = buckets_[old_b];
        const int32_t pos = pos_in_bucket_[idx];
        const int32_t last_id = vec.back();
        vec[static_cast<size_t>(pos)] = last_id;
        pos_in_bucket_[static_cast<size_t>(last_id)] = pos;
        vec.pop_back();
        bucket_of_[idx] = -1;
        --total_active_;
        recompute_total();
    }

    // Tighten (demote or remove) item `idx` given its exact current weight `w` in [0, max_w].
    // Supports dynamic index growth for sparse clipped-node pools.
    inline void set(size_t idx, double new_w) {
        if (idx >= weights_.size()) {
            const size_t new_sz = std::max(idx + 1, weights_.size() ? (weights_.size() * 2) : size_t(64));
            weights_.resize(new_sz, 0.0);
            bucket_of_.resize(new_sz, -1);
            pos_in_bucket_.resize(new_sz, -1);
            n_ = new_sz;
        }
        if (new_w > max_w_) new_w = max_w_;
        weights_[idx] = new_w;
        const int old_b = bucket_of_[idx];
        const int new_b = (new_w > 0.0) ? bucket_for_weight(new_w) : -1;
        if (new_b == old_b) return;

        if (old_b >= 0) {
            auto& vec = buckets_[old_b];
            const int32_t pos = pos_in_bucket_[idx];
            const int32_t last_id = vec.back();
            vec[static_cast<size_t>(pos)] = last_id;
            pos_in_bucket_[static_cast<size_t>(last_id)] = pos;
            vec.pop_back();
            --total_active_;
        }
        if (new_b >= 0) {
            auto& vec = buckets_[new_b];
            pos_in_bucket_[idx] = static_cast<int32_t>(vec.size());
            vec.push_back(static_cast<int32_t>(idx));
            ++total_active_;
            if (new_b < min_b_) min_b_ = new_b;
            if (new_b > max_b_) max_b_ = new_b;
        }
        bucket_of_[idx] = static_cast<int16_t>(new_b);
        recompute_total();
    }

    // Round the active count up to a power of two to get a bucket ceiling.
    inline void set_unclipped_count(size_t idx, int n_unc, double cell_area) noexcept {
        weights_[idx] = static_cast<double>(n_unc) * cell_area;
        const int old_b = bucket_of_[idx];
        int new_b = -1;
        if (n_unc > 0) {
            new_b = (n_unc == 1) ? 8 : (__builtin_clz(static_cast<unsigned>(n_unc - 1)) - 24);
        }
        if (new_b == old_b) return;

        if (old_b >= 0) {
            auto& vec = buckets_[old_b];
            const int32_t pos = pos_in_bucket_[idx];
            const int32_t last_id = vec.back();
            vec[static_cast<size_t>(pos)] = last_id;
            pos_in_bucket_[static_cast<size_t>(last_id)] = pos;
            vec.pop_back();
            --total_active_;
        }
        if (new_b >= 0) {
            auto& vec = buckets_[new_b];
            pos_in_bucket_[idx] = static_cast<int32_t>(vec.size());
            vec.push_back(static_cast<int32_t>(idx));
            ++total_active_;
            if (new_b < min_b_) min_b_ = new_b;
            if (new_b > max_b_) max_b_ = new_b;
        }
        bucket_of_[idx] = static_cast<int16_t>(new_b);
        recompute_total();
    }

    // Dynamic slot support for heterogeneous adaptive-envelope cells whose exact
    // measure is max_w * 2^{-b} (v_ceil_[b] == exact weight => no bucket thinning!).
    inline void set_exact_bucket(size_t idx, int new_b) {
        if (idx >= weights_.size()) {
            const size_t new_sz = std::max(idx + 1, weights_.size() ? (weights_.size() * 2) : size_t(64));
            weights_.resize(new_sz, 0.0);
            bucket_of_.resize(new_sz, -1);
            pos_in_bucket_.resize(new_sz, -1);
            n_ = new_sz;
        }
        const int old_b = bucket_of_[idx];
        weights_[idx] = (new_b >= 0 && new_b < kMaxBuckets) ? v_ceil_[new_b] : 0.0;
        if (new_b == old_b) return;

        if (old_b >= 0) {
            auto& vec = buckets_[old_b];
            const int32_t pos = pos_in_bucket_[idx];
            const int32_t last_id = vec.back();
            vec[static_cast<size_t>(pos)] = last_id;
            pos_in_bucket_[static_cast<size_t>(last_id)] = pos;
            vec.pop_back();
            --total_active_;
        }
        if (new_b >= 0 && new_b < kMaxBuckets) {
            auto& vec = buckets_[new_b];
            pos_in_bucket_[idx] = static_cast<int32_t>(vec.size());
            vec.push_back(static_cast<int32_t>(idx));
            ++total_active_;
            if (new_b < min_b_) min_b_ = new_b;
            if (new_b > max_b_) max_b_ = new_b;
        }
        bucket_of_[idx] = static_cast<int16_t>(new_b);
        recompute_total();
    }

    // Sample item proportional to its current bucket ceiling V_b with exact
    // Lemire-debiased uniform index draw inside the chosen bucket (rejection to avoid modulo bias!).
    template <class Rng>
    inline bool sample_envelope_unbiased(
        Rng& rng,
        int& out_idx,
        double& out_v_ceil,
        double& out_u_weight
    ) const noexcept {
        if (total_active_ == 0 || !(v_tot_ld_ > 0.0L)) return false;

        long double target = static_cast<long double>(rng.uniform01()) * v_tot_ld_;
        int chosen_b = max_b_;
        for (int b = min_b_; b <= max_b_; ++b) {
            const size_t cnt = buckets_[b].size();
            if (!cnt) continue;
            chosen_b = b;
            const long double bw = static_cast<long double>(cnt) * v_ceil_ld_[b];
            if (target < bw) break;
            target -= bw;
        }

        const auto& vec = buckets_[chosen_b];
        const uint64_t sz = static_cast<uint64_t>(vec.size());
        unsigned __int128 prod = static_cast<unsigned __int128>(rng.next_u64()) * sz;
        uint64_t lo = static_cast<uint64_t>(prod);
        if (lo < sz) {
            const uint64_t thresh = (0ULL - sz) % sz;
            while (lo < thresh) {
                prod = static_cast<unsigned __int128>(rng.next_u64()) * sz;
                lo = static_cast<uint64_t>(prod);
            }
        }
        const size_t pos = static_cast<size_t>(prod >> 64);
        out_idx = vec[pos];
        out_v_ceil = v_ceil_[chosen_b];
        out_u_weight = weights_[static_cast<size_t>(out_idx)];
        return true;
    }

    // Legacy 2-argument interface (kept for general_rf compatibility; uses Lemire scale).
    inline bool sample_envelope(
        double u_bucket,
        uint64_t rand_u64,
        int& out_idx,
        double& out_v_ceil,
        double& out_u_weight
    ) const noexcept {
        if (total_active_ == 0 || !(v_tot_ld_ > 0.0L)) return false;

        long double target = static_cast<long double>(u_bucket) * v_tot_ld_;
        int chosen_b = max_b_;
        for (int b = min_b_; b <= max_b_; ++b) {
            const size_t cnt = buckets_[b].size();
            if (!cnt) continue;
            chosen_b = b;
            const long double bw = static_cast<long double>(cnt) * v_ceil_ld_[b];
            if (target < bw) break;
            target -= bw;
        }

        const auto& vec = buckets_[chosen_b];
        const size_t sz = vec.size();
        const size_t pos = static_cast<size_t>((static_cast<unsigned __int128>(rand_u64) * sz) >> 64);
        out_idx = vec[pos];
        out_v_ceil = v_ceil_[chosen_b];
        out_u_weight = weights_[static_cast<size_t>(out_idx)];
        return true;
    }

private:
    inline void recompute_total() noexcept {
        if (total_active_ == 0) {
            min_b_ = kMaxBuckets;
            max_b_ = -1;
            v_tot_ld_ = 0.0L;
            v_tot_ = 0.0;
            return;
        }
        while (min_b_ <= max_b_ && buckets_[min_b_].empty()) ++min_b_;
        while (max_b_ >= min_b_ && buckets_[max_b_].empty()) --max_b_;
        long double s = 0.0L;
        for (int b = max_b_; b >= min_b_; --b) {
            const size_t cnt = buckets_[b].size();
            if (cnt) s += static_cast<long double>(cnt) * v_ceil_ld_[b];
        }
        v_tot_ld_ = s;
        v_tot_ = static_cast<double>(s);
    }

    inline int bucket_for_weight(double w) const noexcept {
        const double ratio = w * inv_max_w_;
        if (ratio >= 1.0) return 0;
        const uint64_t bits = std::bit_cast<uint64_t>(ratio);
        const int raw_exp = static_cast<int>((bits >> 52) & 0x7FFULL);
        int b;
        if (raw_exp == 0) {
            b = kMaxBuckets - 1;
        } else {
            const int e = raw_exp - 1023; // 2^e <= ratio < 2^{e+1}
            b = -e - 1;                   // ratio < 2^{-b} and ratio >= 0.5 * 2^{-b}
            if (b < 0) b = 0;
            if (b >= kMaxBuckets) b = kMaxBuckets - 1;
        }
        // Strict IEEE-754 upper-bound guard: guarantee v_ceil_[b] >= w even on exact
        // power-of-2 ULP boundaries (where w * inv_max_w_ may round down) or subnormals.
        while (b > 0 && w > v_ceil_[b]) --b;
        return b;
    }

    size_t n_ = 0;
    double max_w_ = 0.0;
    double inv_max_w_ = 0.0;
    size_t total_active_ = 0;
    int min_b_ = kMaxBuckets;
    int max_b_ = -1;
    double v_tot_ = 0.0;
    long double v_tot_ld_ = 0.0L;

    std::vector<double> weights_;
    std::vector<int16_t> bucket_of_;
    std::vector<int32_t> pos_in_bucket_;
    std::vector<int32_t> buckets_[kMaxBuckets];
    double v_ceil_[kMaxBuckets] = {};
    long double v_ceil_ld_[kMaxBuckets] = {};
};

} // namespace disk_rf
