#pragma once

// Independent integer + MPFR strict verification primitives (ZERO Atlas or naive_serial code).
// Supports disk, dimer, and nonconvex arrow across integer box lengths L in [6, 64].
// All lengths are in fixed-point units of 2^-48. Certificates succeed only via strict
// inequalities on certified integer endpoints.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <mpfr.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace exact_box {

using I = std::int64_t;
using J = __int128_t;
using U = __uint128_t;

constexpr I H = I(1) << 48;
static_assert(sizeof(long) == 8 && std::numeric_limits<double>::digits == 53);

struct Bounds {
    long long rlo, rhi, alo, ahi;
};

// Certified 224-bit Arb enclosures in units of 2^-48 matching
// Atlas compiled binary64 unit-area primitives.
inline constexpr long long twopi_floor = 1768559438007110LL;
inline constexpr Bounds disk_bound  = {158805249889499LL, 158805249889500LL, 0LL, 0LL};
inline constexpr Bounds dimer_bound = {121255661484523LL, 121255661484524LL, 72753396890714LL, 72753396890715LL};

inline void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
inline I mag(I a) noexcept { return a < 0 ? -a : a; }
inline J sq(I x) noexcept { return J(x) * x; }
inline J norm2(I x, I y) noexcept { return sq(x) + sq(y); }
inline I wrap(I d, I l) noexcept { return d > l / 2 ? d - l : (d < -l / 2 ? d + l : d); }
inline I close(I d, I pad) noexcept { return std::max<I>(0, mag(d) - pad); }
inline J down(I x, I y, I pad) noexcept { return norm2(close(x, pad), close(y, pad)); }
inline J up(I x, I y, I hx, I hy) noexcept { return norm2(mag(x) + hx, mag(y) + hy); }

inline std::string integer(U n) {
    std::string out;
    do {
        out.push_back(char('0' + n % 10));
        n /= 10;
    } while (n);
    std::reverse(out.begin(), out.end());
    return out;
}

inline I fixed(double a) {
    need(std::abs(a) < 128.0, "out of fixed point domain");
    return I(std::ldexp(a, 48)); // truncation error < 1, including negative inputs
}

struct P {
    I x, y;
};

struct Particle {
    P center, shift;
    P ball(int k) const noexcept { return {center.x + k * shift.x, center.y + k * shift.y}; }
};

struct Angles {
    mpfr_t arg, s, c, tmp;
    Angles() { mpfr_inits2(192, arg, s, c, tmp, (mpfr_ptr)nullptr); }
    Angles(const Angles&) = delete;
    Angles& operator=(const Angles&) = delete;
    ~Angles() { mpfr_clears(arg, s, c, tmp, (mpfr_ptr)nullptr); }

    I unit(mpfr_t v, I a) {
        mpfr_mul_si(tmp, v, a, MPFR_RNDD);
        I lo = mpfr_get_si(tmp, MPFR_RNDD);
        mpfr_nextabove(v);
        mpfr_mul_si(tmp, v, a, MPFR_RNDU);
        I hi = mpfr_get_si(tmp, MPFR_RNDU);
        need(hi >= lo && hi - lo <= 2, "trig interval width");
        return lo;
    }

    P shift(I a, double t) {
        if (!a) return {0, 0};
        need(std::abs(t) < 8.0, "angle out of range");
        need(!mpfr_set_d(arg, t, MPFR_RNDN), "not an exact input double");
        mpfr_sin_cos(s, c, arg, MPFR_RNDD);
        return {unit(c, a), unit(s, a)};
    }

    Particle particle(const Bounds& q, double x, double y, double t) {
        return {{fixed(x), fixed(y)}, shift(q.alo, t)};
    }
};

struct Certificate {
    Bounds q;
    const I L;
    int sign;
    I pad;
    J sep_min = J(1) << 124, margin_min = J(1) << 124;
    uint64_t nodes = 0, axial = 0, directions = 0, tests = 0, pairs = 0, ball_pairs = 0;
    int deepest = 0, max_k = 0;
    U covered = 0;
    static constexpr int depth_limit = 108;
    static constexpr uint64_t work_limit = 200000000;

    explicit Certificate(int length, bool dimer, I extra = 0)
        : q(dimer ? dimer_bound : disk_bound), L(I(length) * H), sign(dimer ? -1 : 1),
          pad(3 + q.ahi - q.alo + extra) {
        need(length >= 6 && length <= 64 && pad >= 3 && pad < H / 1024, "scope");
        need(2 * (q.ahi + q.rhi) + 4 * pad < L, "self image");
    }

    bool separate(const std::vector<Particle>& particles) {
        for (size_t i = 0; i < particles.size(); ++i) {
            const auto& a = particles[i];
            for (size_t j = 0; j < i; ++j) {
                const auto& b = particles[j];
                ++pairs;
                I dx = wrap(a.center.x - b.center.x, L);
                I dy = wrap(a.center.y - b.center.y, L);
                I far = std::max(mag(dx), mag(dy)) - 2 * (q.ahi + pad);
                if (far > 2 * q.rhi) {
                    sep_min = std::min(sep_min, sq(far) - sq(2 * q.rhi));
                    continue;
                }
                for (int m = sign; m <= 1; m += 2) {
                    for (int n = sign; n <= 1; n += 2) {
                        ++ball_pairs;
                        P u = a.ball(m), v = b.ball(n);
                        J gap = down(wrap(u.x - v.x, L), wrap(u.y - v.y, L), 2 * pad) - sq(2 * q.rhi);
                        if (gap <= 0) return false;
                        sep_min = std::min(sep_min, gap);
                    }
                }
            }
        }
        return true;
    }

    P rational(I j, int k) const {
        need(k >= 0 && k <= 36 && mag(j) <= (I(1) << k), "chart limit");
        I t = I(1) << k;
        J d = sq(t) + sq(j);
        return {I(J(q.alo) * (sq(t) - sq(j)) / d), I(J(q.alo) * 2 * j * t / d)};
    }

    bool leaf(int depth, J margin) {
        need(margin > 0, "non-strict witness");
        covered += U(1) << (depth_limit - depth);
        margin_min = std::min(margin_min, margin);
        return true;
    }

    bool visit(const std::vector<P>& old, I x, I y, I hx, I hy, I j, int k, int depth) {
        if (depth > depth_limit || k > 36 || !hx || !hy || ++nodes > work_limit) return false;
        deepest = std::max(deepest, depth);
        max_k = std::max(max_k, k);
        if (!k) {
            for (auto w : old) {
                ++tests;
                J margin = sq(2 * q.rlo) - sq(q.ahi) - up(w.x - x, w.y - y, hx + pad, hy + pad);
                if (margin > 0) {
                    ++axial;
                    return leaf(depth, margin);
                }
            }
        }
        I displacement = (2 * q.ahi + (I(1) << k) - 1) >> k;
        if (k) {
            auto o = rational(j, k);
            I shift_error = 1 + q.ahi - q.alo;
            I strength = 2 * q.rlo - displacement;
            if (strength <= 0) return false;
            for (auto w : old) {
                for (int s : {-1, 1}) {
                    ++tests;
                    J margin = sq(strength) - up(w.x - x - s * o.x, w.y - y - s * o.y,
                                                 hx + pad + shift_error, hy + pad + shift_error);
                    if (margin > 0) {
                        ++directions;
                        return leaf(depth, margin);
                    }
                }
            }
        }
        if (depth == depth_limit) return false;
        if (q.ahi && (k ? (displacement >= std::max(hx, hy)) : (std::max(hx, hy) <= H / 8))) {
            return visit(old, x, y, hx, hy, 2 * j - 1, k + 1, depth + 1) &&
                   visit(old, x, y, hx, hy, 2 * j + 1, k + 1, depth + 1);
        }
        if (hx >= hy) {
            return visit(old, x - hx / 2, y, hx / 2, hy, j, k, depth + 1) &&
                   visit(old, x + hx / 2, y, hx / 2, hy, j, k, depth + 1);
        }
        return visit(old, x, y - hy / 2, hx, hy / 2, j, k, depth + 1) &&
               visit(old, x, y + hy / 2, hx, hy / 2, j, k, depth + 1);
    }

    bool fills(const std::vector<Particle>& p) {
        int n = int(L / H);
        std::vector<std::vector<P>> cells(size_t(n) * n);
        for (auto& a : p) {
            for (int s = sign; s <= 1; s += 2) {
                P v = a.ball(s);
                if (v.x < 0) v.x += L;
                if (v.x >= L) v.x -= L;
                if (v.y < 0) v.y += L;
                if (v.y >= L) v.y -= L;
                int ix = int(v.x / H), iy = int(v.y / H);
                for (int y = iy - 2; y <= iy + 2; ++y) {
                    for (int x = ix - 2; x <= ix + 2; ++x) {
                        I dx = v.x - H * x - H / 2;
                        I dy = v.y - H * y - H / 2;
                        I reach = 2 * q.rhi + q.ahi + pad;
                        if (down(dx, dy, H / 2) < sq(reach)) {
                            cells[((y + n) % n) * n + (x + n) % n].push_back({dx, dy});
                        }
                    }
                }
            }
        }
        for (auto& cell : cells) {
            std::sort(cell.begin(), cell.end(), [](P a, P b) { return norm2(a.x, a.y) < norm2(b.x, b.y); });
            if (!visit(cell, 0, 0, H / 2, H / 2, 0, 0, 0)) return false;
        }
        return covered == U(n * n) * (U(1) << depth_limit) && nodes + uint64_t(n * n) == 2 * (axial + directions);
    }
};

} // namespace exact_box

namespace polygon_proof {

using namespace exact_box;

struct Poly {
    int n;
    P a[4];
};

// Verified 224-bit Arb enclosures (width <= 1 unit of 2^-48) for unit-area nonconvex arrow
// (matching both geometry/arrow.json compiled by Atlas and naive_serial_rsa::make_nonconvex_arrow()).
inline constexpr Poly arrow_base[2] = {
    {4, {
        { 47806147772379LL,  263682911929703LL},
        {-207159973680310LL, -150637035430916LL},
        { 47806147772379LL, -182507800612502LL},
        { 79676912953965LL,    8716790477015LL}
    }},
    {3, {
        { 47806147772379LL,  263682911929703LL},
        { 79676912953965LL,    8716790477015LL},
        { 207159973680309LL,  -55024739886158LL},
        {0, 0}
    }}
};

struct Pose {
    P center;
    Poly pieces[2];
};

inline P minus_p(P p, P q) noexcept { return {p.x - q.x, p.y - q.y}; }
inline J cross(P e, P v) noexcept { return J(e.x) * v.y - J(e.y) * v.x; }

inline Pose rotate(P loc, P u) {
    Pose p{loc, {}};
    for (int i = 0; i < 2; ++i) {
        auto& a = p.pieces[i];
        const auto& b = arrow_base[i];
        a.n = b.n;
        for (int j = 0; j < b.n; ++j) {
            auto z = b.a[j];
            a.a[j] = {I((J(z.x) * u.x - J(z.y) * u.y) / H),
                      I((J(z.x) * u.y + J(z.y) * u.x) / H)};
        }
        for (int j = 0; j < a.n; ++j) {
            int l = (j + 1) % a.n;
            P e = minus_p(a.a[l], a.a[j]);
            for (int k = 0; k < a.n; ++k) {
                if (j != k && k != l) {
                    need(cross(e, minus_p(a.a[k], a.a[j])) > 0, "rounded vertex ordering");
                }
            }
        }
    }
    return p;
}

template <int purpose>
inline bool edges(const Poly& a, const Poly& b, I dx, I dy, I hx, I hy) noexcept {
    for (int i = 0; i < a.n; ++i) {
        P z = a.a[i], e = minus_p(a.a[(i + 1) % a.n], z);
        J err = J(mag(e.y)) * hx + J(mag(e.x)) * hy;
        bool above = false;
        for (int j = 0; j < b.n; ++j) {
            P d = {dx + b.a[j].x - z.x, dy + b.a[j].y - z.y};
            J h = cross(e, d);
            if (purpose > 0 ? h > err : h >= -err) {
                above = true;
                break;
            }
        }
        if (!above) return purpose < 0;
    }
    return purpose > 0;
}

struct ArrowCert {
    const int box_len;
    const I L;
    std::vector<Pose> old;
    static constexpr I round = 32;
    static constexpr int limit = 108;
    static constexpr uint64_t work_limit = 400000000;
    U mass = 0;
    uint64_t nodes = 0, leaves = 0, pairs = 0, axes = 0, ball_pairs = 0;
    int depth = 0, maxk = 0;
    std::map<std::tuple<int, I, int>, Pose> directions;

    explicit ArrowCert(int length) : box_len(length), L(I(length) * H) {
        need(length >= 6 && length <= 64, "arrow box length scope");
        need(2 * H + 4 * round < L, "arrow self image");
    }

    const Pose& head(int sign, I j, int k) {
        auto key = std::make_tuple(sign, j, k);
        auto it = directions.find(key);
        if (it != directions.end()) return it->second;
        need(k <= 36 && mag(j) <= (I(1) << k), "chart overflow");
        I n = I(1) << k;
        J den = sq(n) + sq(j);
        P u = {sign * I(J(H) * (sq(n) - sq(j)) / den),
               sign * I(J(H) * 2 * j * n / den)};
        return directions.emplace(key, rotate({0, 0}, u)).first->second;
    }

    bool separate() {
        for (size_t i = 0; i < old.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                ++pairs;
                P t = minus_p(old[j].center, old[i].center);
                I x = wrap(t.x, L), y = wrap(t.y, L);
                if (mag(x) > 2 * H + round || mag(y) > 2 * H + round) continue;
                for (auto& a : old[i].pieces) {
                    for (auto& b : old[j].pieces) {
                        ++ball_pairs;
                        if (!edges<-1>(a, b, x, y, round, round) &&
                            !edges<-1>(b, a, -x, -y, round, round)) {
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    struct Near {
        const Pose* body;
        P v;
    };

    bool visit(const std::vector<Near>& near, int sign, I x, I y, I hx, I hy, I j, int k, int dep) {
        if (++nodes > work_limit || dep > limit || k > 36 || !hx || !hy) return false;
        depth = std::max(depth, dep);
        maxk = std::max(maxk, k);
        const I d = (2 * H) >> k;
        if (k >= 2) {
            const auto& mark = head(sign, j, k);
            for (const auto& owner : near) {
                I dx = owner.v.x - x, dy = owner.v.y - y;
                if (norm2(dx, dy) >= sq(2 * H + round)) continue;
                for (const auto& a : mark.pieces) {
                    for (const auto& b : owner.body->pieces) {
                        ++axes;
                        if (edges<1>(a, b, dx, dy, hx + d + round, hy + d + round) &&
                            edges<1>(b, a, -dx, -dy, hx + d + round, hy + d + round)) {
                            mass += U(1) << (limit - dep);
                            ++leaves;
                            return true;
                        }
                    }
                }
            }
        }
        if (dep == limit) return false;
        if (d >= std::max(hx, hy)) {
            return visit(near, sign, x, y, hx, hy, 2 * j - 1, k + 1, dep + 1) &&
                   visit(near, sign, x, y, hx, hy, 2 * j + 1, k + 1, dep + 1);
        }
        if (hx >= hy) {
            return visit(near, sign, x - hx / 2, y, hx / 2, hy, j, k, dep + 1) &&
                   visit(near, sign, x + hx / 2, y, hx / 2, hy, j, k, dep + 1);
        }
        return visit(near, sign, x, y - hy / 2, hx, hy / 2, j, k, dep + 1) &&
               visit(near, sign, x, y + hy / 2, hx, hy / 2, j, k, dep + 1);
    }

    bool fills() {
        std::vector<Near> near;
        for (int i = 0; i < box_len; ++i) {
            for (int j = 0; j < box_len; ++j) {
                near.clear();
                for (const auto& o : old) {
                    I dx = wrap(o.center.x - H * i - H / 2, L);
                    I dy = wrap(o.center.y - H * j - H / 2, L);
                    if (down(dx, dy, H / 2) < sq(2 * H + round)) {
                        near.push_back({&o, {dx, dy}});
                    }
                }
                std::sort(near.begin(), near.end(), [](const Near& a, const Near& b) {
                    return norm2(a.v.x, a.v.y) < norm2(b.v.x, b.v.y);
                });
                for (int s : {-1, 1}) {
                    if (!visit(near, s, 0, 0, H / 2, H / 2, 0, 0, 0)) return false;
                }
            }
        }
        const uint64_t roots = 2ULL * static_cast<uint64_t>(box_len) * static_cast<uint64_t>(box_len);
        return 2 * leaves == nodes + roots && mass == (U(roots) << limit);
    }
};

} // namespace polygon_proof
