#pragma once

#include "arithmetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

// ============================================================================
// Independent Philox-4x32-10 Tile/Slab Rain Regeneration (Zero Shared Code!)
// ============================================================================

struct Params {
    uint64_t seed_base;
    double R_W, R_out, T_1, tile_size, slab_dt, B_root, delta_half_a, delta_half_b;
    uint32_t max_cover_leaves;
    uint8_t max_cover_depth, iso_lxy_coarse, iso_lt_coarse, iso_lxy_fine, iso_lt_fine;
    uint8_t iso_tile_shift, enable_stage3, enable_finisher;
    uint32_t fin_max_steps;
    uint8_t fin_max_depth, fin_refine_rej, fin_ang_shift;
};

struct RainPt {
    double time, x, y, t_half;
    uint32_t tile_id, slab_obj;
    int8_t chart;
};

struct IndPhilox {
    uint32_t k0, k1, c2, c3;
    uint64_t base_addr;
    uint32_t block_id = 0, widx = 4, buf[4] = {};
    bool exhausted = false;

    static void biject(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                       uint32_t k0, uint32_t k1, uint32_t out[4]) {
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = uint64_t(0xD2511F53u) * c0;
            const uint64_t p1 = uint64_t(0xCD9E8D57u) * c2;
            const uint32_t nc0 = uint32_t(p1 >> 32) ^ c1 ^ k0;
            const uint32_t nc1 = uint32_t(p1);
            const uint32_t nc2 = uint32_t(p0 >> 32) ^ c3 ^ k1;
            const uint32_t nc3 = uint32_t(p0);
            c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
    }

    IndPhilox(uint64_t seed_base, uint64_t pair_id, uint32_t tile, uint32_t slab, uint32_t purp, uint32_t obj)
        : k0(uint32_t(seed_base)), k1(uint32_t(seed_base >> 32)),
          c2(uint32_t(pair_id)), c3(uint32_t(pair_id >> 32)) {
        require(tile <= 16383u && slab <= 255u && purp <= 15u && obj <= 4194303u,
                "Philox counter field overflow during cold verification");
        base_addr = (uint64_t(tile) << 50) | (uint64_t(slab) << 42) |
                    (uint64_t(purp) << 38) | (uint64_t(obj) << 16);
    }

    uint64_t next_u64() {
        if (widx == 1 || widx == 3) ++widx;
        if (widx >= 4) {
            require(!exhausted, "Philox 16-bit block counter exhausted");
            const uint64_t a = base_addr | block_id;
            biject(uint32_t(a), uint32_t(a >> 32), c2, c3, k0, k1, buf);
            widx = 0;
            if (block_id == 65535u) exhausted = true;
            else ++block_id;
        }
        const uint64_t res = uint64_t(buf[widx]) | (uint64_t(buf[widx + 1]) << 32);
        widx += 2;
        return res;
    }

    double uniform01() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }
};

bool ind_haar_accept_exact(double t, double v) {
    // Exact rational comparison v*(1 + t^2) < 1 using FLINT fmpq!
    const Q qt(t), qv(v);
    return qv * (Q(1) + qt * qt) < Q(1);
}

double ind_log_fact(uint64_t k) {
    static constexpr double T[21] = {
        0.0, 0.0, 0.69314718055994530942, 1.79175946922805500081, 3.17805383034794561965,
        4.78749174278204599425, 6.57925121201010099506, 8.52516136106541430017,
        10.6046029027452502284, 12.8018274800814696112, 15.1044125730755152952,
        17.5023078458738858393, 19.9872144956618861495, 22.5521638531234228856,
        25.1912211827386815001, 27.8992713838408915661, 30.6718601060806728038,
        33.5050734501368888840, 36.3954452080330535762, 39.3398841871994940362,
        42.3356164607534850297
    };
    if (k <= 20) return T[k];
    const double n = double(k), inv = 1.0 / n, inv2 = inv * inv;
    return (n + 0.5) * std::log(n) - n + 0.91893853320467274178
         + inv * ((1.0/12.0) + inv2 * ((-1.0/360.0) + inv2 * ((1.0/1260.0) + inv2 * ((-1.0/1680.0) + inv2 * (1.0/1188.0)))));
}

double ind_poisson_log_pmf(uint64_t k, double lam) {
    const double kf = double(k);
    if (k <= 20) return (k == 0) ? -lam : (-lam + kf * std::log(lam) - ind_log_fact(k));
    const double d = kf - lam, r = d / lam;
    double dev;
    if (std::abs(r) <= 0.125) {
        const double phi = r*r*((1.0/2.0)-r*((1.0/6.0)-r*((1.0/12.0)-r*((1.0/20.0)-r*((1.0/30.0)-r*((1.0/42.0)-r*((1.0/56.0)-r*((1.0/72.0)-r*((1.0/90.0)-r*((1.0/110.0)-r*((1.0/132.0)-r*((1.0/156.0)-r*((1.0/182.0)-r*((1.0/210.0)-r*((1.0/240.0)-r*(1.0/272.0))))))))))))))));
        dev = lam * phi;
    } else dev = kf * std::log(kf / lam) - d;
    const double inv = 1.0 / kf, inv2 = inv * inv;
    const double st = inv*((1.0/12.0)+inv2*((-1.0/360.0)+inv2*((1.0/1260.0)+inv2*((-1.0/1680.0)+inv2*(1.0/1188.0)))));
    return -dev - 0.5 * std::log(kf) - 0.91893853320467274178 - st;
}

uint64_t ind_sample_poisson(IndPhilox& rng, double lam) {
    if (lam <= 0.0) return 0;
    if (lam < 10.0) {
        const double L = std::exp(-lam);
        uint64_t k = 0; double p = 1.0;
        do { ++k; p *= rng.uniform01(); } while (p > L);
        return k - 1;
    }
    const double sl = std::sqrt(lam), b = 0.931 + 2.53 * sl, a = -0.059 + 0.02483 * b;
    const double ia = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2.0);
    while (true) {
        const double U = rng.uniform01() - 0.5, V = rng.uniform01();
        const double us = 0.5 - std::abs(U);
        if (us <= 0.0) continue;
        const double kf = std::floor((2.0 * a / us + b) * U + lam + 0.43);
        if (!(kf >= 0.0 && kf < 0x1p64)) continue;
        const uint64_t k = static_cast<uint64_t>(kf);
        if (us >= 0.07 && V <= vr) return k;
        if (us < 0.013 && V > us) continue;
        if (V <= 0.0) return k;
        if (std::log(V * ia / (a / (us * us) + b)) <= ind_poisson_log_pmf(k, lam)) return k;
    }
}

// Exact FLINT fmpq disk-inclusion test (x^2 + y^2 <= R^2, ZERO rounding error!)
bool ind_point_in_closed_disk_exact(double x, double y, double R) {
    if (R < 0.0) return false;
    const double ax = std::abs(x), ay = std::abs(y);
    if (ax > R || ay > R) return false;
    if (ax == 0.0 || ay == 0.0) return true;
    if (R >= 1e-100 && R <= 1e100) {
        const double s = ax * ax + ay * ay;
        const double r2 = R * R;
        if (s < r2 * (1.0 - 1e-12)) return true;
        if (s > r2 * (1.0 + 1e-12)) return false;
    }
    const Q qx(x), qy(y), qR(R);
    const Q lhs = qx * qx + qy * qy;
    const Q rhs = qR * qR;
    return !(rhs < lhs);
}

struct RegenRain {
    std::vector<RainPt> pts;
    bool hit_slab_cap = false;
    size_t cap_prefix_len = 0; // total pts before the first slab that exceeded MG_MAX_SLAB_ARRIVALS (8192)
};

RegenRain regen_full_prefix_rain(uint64_t pair_id, const Params& p) {
    const uint32_t n_slabs = static_cast<uint32_t>(std::ceil(p.T_1 / p.slab_dt));
    const double S = p.tile_size, dt = p.slab_dt, lam = S * S * dt;
    const int32_t t_min = static_cast<int32_t>(std::floor(-p.R_out / S)) - 1;
    const int32_t t_max = static_cast<int32_t>(std::floor( p.R_out / S)) + 1;

    RegenRain res;
    for (uint32_t slab = 0; slab < n_slabs; ++slab) {
        const double t0 = double(slab) * dt;
        std::vector<RainPt> cur;
        for (int32_t ty = t_min; ty <= t_max; ++ty) {
            const double y0 = double(ty) * S, y1 = y0 + S;
            const double dyn = (y0 <= 0 && y1 >= 0) ? 0.0 : (y1 < 0 ? -y1 : y0);
            if (dyn > p.R_out) continue;
            for (int32_t tx = t_min; tx <= t_max; ++tx) {
                const double x0 = double(tx) * S, x1 = x0 + S;
                const double dxn = (x0 <= 0 && x1 >= 0) ? 0.0 : (x1 < 0 ? -x1 : x0);
                // Exact fmpq tile-disk check (NEVER drop any tile meeting closed B_{R_out})
                if (!ind_point_in_closed_disk_exact(dxn, dyn, p.R_out)) continue;
                require(tx >= -64 && tx <= 63 && ty >= -64 && ty <= 63, "tile out of range");
                const uint32_t ux = (tx >= 0) ? uint32_t(2*tx) : uint32_t(-2*tx - 1);
                const uint32_t uy = (ty >= 0) ? uint32_t(2*ty) : uint32_t(-2*ty - 1);
                const uint32_t tid = (uy << 7) | ux;

                IndPhilox rcnt(p.seed_base, pair_id, tid, slab, 0u, 0u);
                const uint64_t n = ind_sample_poisson(rcnt, lam);
                for (uint32_t k = 0; k < static_cast<uint32_t>(n); ++k) {
                    IndPhilox rxyt(p.seed_base, pair_id, tid, slab, 1u, k);
                    const double px = x0 + rxyt.uniform01() * S;
                    const double py = y0 + rxyt.uniform01() * S;
                    const double pt = t0 + rxyt.uniform01() * dt;
                    if (pt >= p.T_1) continue;
                    // Exact fmpq per-point disk check!
                    if (!ind_point_in_closed_disk_exact(px, py, p.R_out)) continue;

                    IndPhilox rang(p.seed_base, pair_id, tid, slab, 2u, k);
                    const int8_t csgn = (rang.next_u64() & 1ULL) ? int8_t(-1) : int8_t(+1);
                    double th = 0.0;
                    while (true) {
                        const double t_cand = 2.0 * rang.uniform01() - 1.0;
                        const double v_cand = rang.uniform01();
                        if (ind_haar_accept_exact(t_cand, v_cand)) { th = t_cand; break; }
                    }
                    cur.push_back({pt, px, py, th, tid, (slab << 24) | (k & 0x00FFFFFFu), csgn});
                }
            }
        }
        if (cur.size() > 8192u && !res.hit_slab_cap) {
            res.hit_slab_cap = true;
            res.cap_prefix_len = res.pts.size();
        }
        std::sort(cur.begin(), cur.end(), [](const RainPt& a, const RainPt& b) {
            if (a.time != b.time) return a.time < b.time;
            if (a.tile_id != b.tile_id) return a.tile_id < b.tile_id;
            return a.slab_obj < b.slab_obj;
        });
        res.pts.insert(res.pts.end(), cur.begin(), cur.end());
    }
    return res;
}

} // namespace
