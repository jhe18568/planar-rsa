#pragma once

// Direct global-clock + conservative cell-elimination Stage 2 for CPU Atlas.
//
// Invariants:
//   - Single uniform-level live voxel table, single global exponential clock,
//     immediate commit on feasible point (no local blocks, no candidate queue,
//     no speculative recheck, no post-sorting).
//   - All point tests, rotated templates, movement bounds, Stage 1 prefill,
//     kinetic quantiles, and Stage 3 all-pair exact overlap audit stay on the
//     host Atlas core.
//   - All added elimination checks (SupportScan convex-difference horizontal
//     bands, BallCover full-angle inscribed-ball paint, chord-eroded angular
//     certificates, 2-owner concave corner-combination certificates, and
//     ActiveIndex immediate revisit) are strictly one-sided sufficient proofs
//     of strict interior overlap. Uncertain cells are always retained.
//   - Standard Atlas Stage 2 remains the default (VoxelStrategy::Standard) and the
//     automatic fallback whenever certified-domain preconditions are not met.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Included inside `namespace nonconvex_rsa` in atlas.hpp after
// VoxelStrategy, TorusCellList, SimTask, Voxel, SimResult, fill_delta_safe_array,
// check_voxel_killed_by_list, and InitialVoxelGrid.

inline const char* voxel_strategy_name(VoxelStrategy s) noexcept {
    switch (s) {
        case VoxelStrategy::Standard:        return "standard";
        case VoxelStrategy::GlobalClock: return "global";
        case VoxelStrategy::IndexedClock:  return "indexed";
        case VoxelStrategy::SingleOwnerClock:  return "single_owner";
    }
    return "standard";
}

inline VoxelStrategy parse_voxel_strategy(const std::string& name) {
    if (name.empty() || name == "standard")
        return VoxelStrategy::Standard;
    if (name == "global")
        return VoxelStrategy::GlobalClock;
    if (name == "indexed")
        return VoxelStrategy::IndexedClock;
    if (name == "single_owner")
        return VoxelStrategy::SingleOwnerClock;
    throw std::runtime_error("Unknown voxel_strategy: " + name);
}

inline const char* global_clock_ineligible_reason(
    const UnionShape& sh,
    const SimTask& task,
    const TorusCellList& grid,
    const InitialVoxelGrid& initial
) noexcept {
    if (!grid.use_grid) return "no_spatial_grid";
    if (grid.nc < 4) return "grid_nc_lt_4";
    if (sh.extreme_scale) return "extreme_scale";
    if (sh.theta_period != TWO_PI) return "folded_theta_period";
    if (task.max_voxel_levels < 0) return "negative_max_voxel_levels";
    if (initial.nt > 8192) return "init_nt_gt_8192";
    if (sh.r_max < 1e-6 || sh.r_max > 1e6) return "r_max_out_of_range";
    return "";
}

inline bool can_use_global_clock(
    const UnionShape& sh,
    const SimTask& task,
    const TorusCellList& grid,
    const InitialVoxelGrid& initial
) noexcept {
    return global_clock_ineligible_reason(sh, task, grid, initial)[0] == '\0';
}

struct GlobalSlab {
    double hx = 0.0, hy = 0.0, ht = 0.0;
    double measure = 0.0, reach = 0.0, col = -1.0;
    int axis = 0;
    std::vector<double> delta;
    std::vector<double> cluster_delta;
};

struct GlobalOffer {
    double x = 0.0, y = 0.0, t = 0.0;
    int tag = -1;
};

struct GlobalClockState {
    std::vector<Voxel> live;
    int level = 0;
    size_t left = 0;
    double key = 0.0;
    GlobalOffer current;
};

struct GlobalNullHooks {
    template <typename... Args> void begin(const Args&...) const noexcept {}
    template <typename... Args> void seeded(const Args&...) const noexcept {}
    template <typename... Args> void split(const Args&...) const noexcept {}
    template <typename... Args> void removed(const Args&...) const noexcept {}
    template <typename... Args> void joint(const Args&...) const noexcept {}
    template <typename... Args> void published(const Args&...) const noexcept {}
    template <typename... Args> void decided(const Args&...) const noexcept {}
    template <typename... Args> void closed(const Args&...) const noexcept {}
    template <typename... Args> void ended(const Args&...) const noexcept {}
    bool has_unresolved_time() const noexcept { return false; }
};

struct GlobalDirectSource : GlobalNullHooks {
    Rng64& marks;
    Rng64& times;
    bool unresolved_time = false;

    GlobalDirectSource(Rng64& m, Rng64& t) noexcept : marks(m), times(t) {}

    bool has_unresolved_time() const noexcept { return unresolved_time; }

    void mark(GlobalClockState& b, const GlobalSlab& d, double L, double period) noexcept {
        const auto& v = b.live[marks.uniform_u64(b.live.size())];
        auto draw = [&](double c, double h, double r) noexcept {
            double x = c + (2.0 * marks.uniform01() - 1.0) * h;
            if (x < 0.0) x += r;
            else if (x >= r) x -= r;
            if (x >= r) x = 0.0;
            return x;
        };
        b.current = {draw(v.xc, d.hx, L), draw(v.yc, d.hy, L), draw(v.tc, d.ht, period), -1};
    }

    bool advance(GlobalClockState& b, double rate) noexcept {
        if (!advance_event_time(b.key, times.uniform01(), rate)) {
            unresolved_time = true;
            return false;
        }
        return true;
    }

    bool take(int, GlobalClockState& b, const GlobalSlab& d, double L, double period) noexcept {
        if (!advance(b, d.measure * static_cast<double>(b.live.size()))) return false;
        mark(b, d, L, period);
        return true;
    }
};

struct GlobalClockTables {
    const UnionShape& sh;
    const SimTask& task;
    InitialVoxelGrid& base;
    std::vector<GlobalSlab> slab;
    std::unordered_map<uint64_t, RotatedTemplate> cache;
    RotatedTemplate spare;

    GlobalClockTables(const UnionShape& s, const SimTask& t, InitialVoxelGrid& b)
        : sh(s), task(t), base(b) {}

    double guard(int level) const noexcept {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() *
               (4.0 * task.L + 4.0 * TWO_PI * sh.r_core_max);
    }

    void prepare(int level) {
        if (level < static_cast<int>(slab.size())) return;
        double x = base.dx * 0.5;
        double y = x;
        double a = base.dt * 0.5;
        if (level > 0) {
            const auto& prev = slab.back();
            x = prev.hx / (prev.axis == 0 ? 2.0 : 1.0);
            y = prev.hy / (prev.axis == 1 ? 2.0 : 1.0);
            a = prev.ht / (prev.axis == 2 ? 2.0 : 1.0);
        }
        slab.emplace_back();
        auto& s = slab.back();
        s.hx = x;
        s.hy = y;
        s.ht = a;
        s.col = fill_delta_safe_array(sh, x, y, a, s.delta, s.cluster_delta, guard(level));
        // Rates use the exact cell count, not products of rounded cell widths.
        s.measure = std::ldexp(
            task.L * task.L / (static_cast<double>(base.nx) * base.nx * base.nt), -level);
        const double r = std::hypot(x, y);
        const double rx = r - std::hypot(0.5 * x, y);
        const double ry = r - std::hypot(x, 0.5 * y);
        s.reach = 2.0 * sh.r_max + r + roundoff(2.0 * sh.r_max + r);
        const double ra = sh.is_centered_disk
            ? -1.0
            : 2.0 * sh.r_core_max * (std::sin(0.5 * a) - std::sin(0.25 * a));
        s.axis = (ry > rx && ry >= ra) ? 1 : ((ra > rx && ra > ry) ? 2 : 0);
    }

    const RotatedTemplate& rotation(double angle) {
        if (sh.is_centered_disk) {
            if (base.templates.empty()) {
                base.templates.resize(1);
                build_rotated_template(sh, 1.0, 0.0, base.templates.front());
            }
            return base.templates.front();
        }
        const uint64_t key = std::bit_cast<uint64_t>(angle);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        auto& tpl = (cache.size() < 8192) ? cache[key] : spare;
        build_rotated_template(sh, std::cos(angle), std::sin(angle), tpl);
        return tpl;
    }

    static size_t budget(size_t m) noexcept {
        return (m + 1) / 2;
    }
};

// Initial angular grid sweep for sharp convex polygonal cores.
// For each fixed angle, erodes each supporting half-plane of (B - A) by
// translation half-widths plus full angular lever error, then certifies
// contiguous horizontal row spans by verifying BOTH endpoints.
struct GlobalSupportScan {
    struct Edge {
        double x, y, h, inv;
    };
    struct Projection {
        const Vec2* z;
        int n;
        double y0, y1;
        Projection(const RotatedTemplate& t, int i) noexcept {
            const auto& m = t.meta[i];
            z = t.verts.data() + m.v_off;
            n = m.nv;
            y0 = y1 = z[0].y;
            for (int j = 1; j < n; ++j) {
                y0 = std::min(y0, z[j].y);
                y1 = std::max(y1, z[j].y);
            }
        }
    };

    Edge rows[2 * MAX_POLY_VERTS];
    int size = 0;
    double eps = 0.0;

    bool add(const Projection& p, const Projection& q, int sign, double hx, double hy, double d) noexcept {
        for (int j = 0; j < p.n; ++j) {
            const Vec2 z = p.z[j];
            const Vec2 e = p.z[(j + 1) % p.n] - z;
            double x = e.y;
            double y = -e.x;
            const double len = std::hypot(x, y);
            if (!(len > eps)) return false;
            double low = q.z[0].x * x + q.z[0].y * y;
            for (int k = 1; k < q.n; ++k) {
                low = std::min(low, q.z[k].x * x + q.z[k].y * y);
            }
            const double h = x * z.x + y * z.y - low - hx * std::abs(x) - hy * std::abs(y) - len * (d + eps) - eps;
            x *= sign;
            y *= sign;
            rows[size++] = {x, y, h, std::abs(x) > 0x1p-32 ? 1.0 / x : 0.0};
        }
        return true;
    }

    bool certified(double lo, double hi, double y) const noexcept {
        for (int j = 0; j < size; ++j) {
            const auto& v = rows[j];
            const double w = v.x * (v.x > 0.0 ? hi : lo) + v.y * y;
            if (!(w < v.h)) return false;
        }
        return true;
    }

    template <typename Source>
    bool sweep(GlobalClockTables& table, const TorusCellList& grid,
               const std::vector<PlacedParticle>& old,
               std::vector<Voxel>& live, Source& input) {
        const auto& sh = table.sh;
        const auto& q = table.slab[0];
        auto& g = table.base;
        if (g.nt > 32 || sh.prims.size() > 64 || sh.extreme_scale ||
            !grid.use_grid || grid.nc < 4 || sh.r_max < 1e-6 || sh.r_max > 1e6) {
            return false;
        }
        for (const auto& a : sh.prims) {
            if (a.kind != PrimKind::Poly || a.r != 0.0) return false;
        }
        const int n = g.nx;
        eps = table.guard(0) * 128.0 * (1.0 + sh.r_max);
        const int rad = static_cast<int>(std::ceil(2.0 * sh.r_max * g.inv_dx)) + 1;
        std::vector<uint32_t> killed(static_cast<size_t>(n) * n, 0);
        for (int t = 0; t < g.nt; ++t) {
            const double th = (t + 0.5) * g.dt;
            const auto& a = table.rotation(th);
            const uint32_t bit = uint32_t{1} << t;
            for (int pid = 0; pid < static_cast<int>(old.size()); ++pid) {
                const auto& o = old[pid];
                const auto& b = o.rot_tpl;
                const int cx = static_cast<int>(o.x * g.inv_dx);
                const int cy = static_cast<int>(o.y * g.inv_dx);
                for (size_t i = 0; i < a.meta.size(); ++i) {
                    const Projection moving(a, static_cast<int>(i));
                    const double delta = sh.prims[sh.cluster_order[i]].r_core * std::min(q.ht, 2.0);
                    for (size_t j = 0; j < b.meta.size(); ++j) {
                        const Projection fixed(b, static_cast<int>(j));
                        size = 0;
                        if (!add(moving, fixed, -1, q.hx, q.hy, delta) ||
                            !add(fixed, moving, 1, q.hx, q.hy, delta)) {
                            continue;
                        }
                        const double ymin = fixed.y0 - moving.y1 + q.hy + delta;
                        const double ymax = fixed.y1 - moving.y0 - q.hy - delta;
                        for (int y = cy - rad; y <= cy + rad; ++y) {
                            const double dy = (y + 0.5) * g.dx - o.y;
                            if (dy <= ymin || dy >= ymax) continue;
                            double lo = -2.0 * sh.r_max;
                            double hi = -lo;
                            for (int k = 0; k < size; ++k) {
                                const auto& e = rows[k];
                                if (e.inv == 0.0) continue;
                                const double v = (e.h - dy * e.y) * e.inv;
                                if (e.x > 0.0) hi = std::min(hi, v);
                                else lo = std::max(lo, v);
                            }
                            if (lo >= hi) continue;
                            const int l = std::max(cx - rad, static_cast<int>(std::floor((lo + o.x) * g.inv_dx - 0.5)) + 1);
                            const int r = std::min(cx + rad, static_cast<int>(std::ceil((hi + o.x) * g.inv_dx - 0.5)) - 1);
                            if (l > r) continue;
                            if (!certified((l + 0.5) * g.dx - o.x, (r + 0.5) * g.dx - o.x, dy)) continue;
                            const int iy = ((y % n) + n) % n;
                            int ix = ((l % n) + n) % n;
                            const size_t row = static_cast<size_t>(iy) * n;
                            for (int x = l; x <= r; ++x) {
                                auto& m = killed[row + ix];
                                if (!(m & bit)) {
                                    m |= bit;
                                    input.removed(-1, Voxel{(ix + 0.5) * g.dx, (iy + 0.5) * g.dx, th}, q, pid);
                                }
                                if (++ix == n) ix = 0;
                            }
                        }
                    }
                }
            }
        }
        const uint32_t all = (g.nt == 32) ? UINT32_MAX : ((uint32_t{1} << g.nt) - 1);
        for (int y = 0; y < n; ++y) {
            const size_t row = static_cast<size_t>(y) * n;
            for (int x = 0; x < n; ++x) {
                uint32_t left = all & ~killed[row + x];
                while (left) {
                    const int t = std::countr_zero(left);
                    live.push_back({(x + 0.5) * g.dx, (y + 0.5) * g.dx, (t + 0.5) * g.dt});
                    left &= left - 1;
                }
            }
        }
        return true;
    }
};

// Inscribed material-ball certificates (full-angle column, chord-eroded angular
// cells, and 2-owner concave corner combinations).
struct GlobalBallCover {
    struct Material {
        Vec2 z;
        double r, arm, rho2;
    };
    struct Chord {
        double x0, y0, x1, y1, eroded;
    };
    struct Witness {
        double x, y, r, rho2;
        int pid;
    };
    struct Slot {
        double ht = -1.0;
        std::vector<Chord> caps;
    };
    struct Plane {
        double val[8];
        unsigned weak = 0;
        int pid = -1;
    };
    struct Mix {
        int first = -1, second = -1;
        unsigned weight = 0;
    };

    const UnionShape& sh;
    const TorusCellList& grid;
    const std::vector<PlacedParticle>& old;
    std::vector<Material> shape;
    std::unordered_map<uint64_t, Slot> memory;
    std::vector<Chord> other;
    std::vector<Witness> nearby;
    std::vector<Plane> candidates;
    double slack = 0.0;
    bool enabled = false;

    GlobalBallCover(const UnionShape& s, const TorusCellList& g,
                    const std::vector<PlacedParticle>& p, const SimTask& task)
        : sh(s), grid(g), old(p),
          slack((1.0 + task.L + s.r_max) * (512.0 + 8.0 * task.max_voxel_levels) *
                std::numeric_limits<double>::epsilon()),
          enabled(s.prims.size() <= 64 && g.nc >= 4 && s.r_max >= 1e-6 && s.r_max <= 1e6) {
        if (!enabled) return;
        for (auto k : s.cluster_order) {
            const auto& a = s.prims.at(k);
            if (a.r_in_bc > slack) {
                shape.push_back({a.bc, a.r_in_bc, std::hypot(a.bc.x, a.bc.y), 0.0});
            }
        }
        enabled = !shape.empty() && (!s.all_disks || shape.size() == s.prims.size());
        if (!enabled) return;

        long double xx = 0.0L, yy = 0.0L;
        for (const auto& a : shape) {
            xx += a.z.x;
            yy += a.z.y;
        }
        const long double norm_mean = std::hypot(xx, yy) / static_cast<long double>(shape.size());
        for (auto& b : shape) {
            long double sum = 0.0L;
            for (const auto& a : shape) {
                const long double rr = static_cast<long double>(a.r) + b.r;
                sum += rr * rr - static_cast<long double>(a.z.x) * a.z.x - static_cast<long double>(a.z.y) * a.z.y;
            }
            const long double m = sum / static_cast<long double>(shape.size()) - slack * (1.0 + 8.0 * sh.r_max);
            if (m > 0.0L) {
                const double rho = static_cast<double>(std::sqrt(m + norm_mean * norm_mean) - norm_mean) - slack;
                if (rho > 0.0) b.rho2 = rho * rho;
            }
        }
        nearby.reserve(32);
    }

    static double far2(double x, double y, double hx, double hy) noexcept {
        const double a = std::abs(x) + hx;
        const double b = std::abs(y) + hy;
        return a * a + b * b;
    }

    const std::vector<Chord>& chord(double t, double h) {
        const uint64_t key = std::bit_cast<uint64_t>(t);
        auto it = memory.find(key);
        if (it != memory.end() && it->second.ht == h) return it->second.caps;
        std::vector<Chord>* result = &other;
        if (memory.size() < 8192) {
            auto& v = memory[key];
            v.ht = h;
            result = &v.caps;
        }
        auto& out = *result;
        out.clear();
        out.reserve(shape.size());
        const double c0 = std::cos(t - h), s0 = std::sin(t - h);
        const double c1 = std::cos(t + h), s1 = std::sin(t + h);
        const double sag = (h < 1.5) ? (0.5 * h * h) : 2.0;
        for (const auto& a : shape) {
            const Vec2 p = rot(a.z, c0, s0);
            const Vec2 q = rot(a.z, c1, s1);
            out.push_back({p.x, p.y, q.x, q.y, a.r - a.arm * sag - slack});
        }
        return out;
    }

    template <typename Visitor>
    void each(int pid, Visitor visit) const {
        const auto& p = old[pid];
        size_t k = 0;
        for (const auto& mat : shape) {
            const Vec2 dz = sh.all_disks ? Vec2{p.rot_tpl.rx[k], p.rot_tpl.ry[k]} : rot(mat.z, p.ct, p.st);
            visit(dz, mat);
            ++k;
        }
    }

    void add(int pid, double x, double y) {
        const auto& p = old[pid];
        const double dx = grid.min_img(p.x, x);
        const double dy = grid.min_img(p.y, y);
        each(pid, [&](Vec2 dz, const Material& m) {
            nearby.push_back({dx + dz.x, dy + dz.y, m.r, m.rho2, pid});
        });
    }

    // One-sided owner filter: omitting distant owners is conservative.
    void gather(double x, double y, double reach, std::vector<int>& nbs) {
        nearby.clear();
        nbs.clear();
        const int ix = std::clamp(static_cast<int>(x * grid.inv_cell), 0, grid.nc - 1);
        const int iy = std::clamp(static_cast<int>(y * grid.inv_cell), 0, grid.nc - 1);
        const double r2 = reach * reach;
        for (const auto& p : grid.neighborhoods[static_cast<size_t>(iy) * grid.nc + ix]) {
            const auto& o = old[p.pid];
            const double dx = grid.min_img(o.x, x);
            const double dy = grid.min_img(o.y, y);
            if (dx * dx + dy * dy > r2) continue;
            if (!sh.all_disks) nbs.push_back(p.pid);
            each(p.pid, [&](Vec2 dz, const Material& m) {
                nearby.push_back({dx + dz.x, dy + dz.y, m.r, m.rho2, p.pid});
            });
        }
    }

    int all_angles(double ox, double oy, double hx, double hy) const noexcept {
        for (const auto& w : nearby) {
            if (far2(w.x - ox, w.y - oy, hx, hy) < w.rho2) return w.pid;
        }
        return -1;
    }

    int test(const GlobalSlab& slab, const std::vector<Chord>& c, double ox = 0.0, double oy = 0.0) const noexcept {
        for (const auto& w : nearby) {
            const double dx = w.x - ox;
            const double dy = w.y - oy;
            for (const auto& a : c) {
                const double r = a.eroded + w.r;
                if (r > 0.0) {
                    const double r2 = r * r;
                    if (far2(dx - a.x0, dy - a.y0, slab.hx, slab.hy) < r2 &&
                        far2(dx - a.x1, dy - a.y1, slab.hx, slab.hy) < r2) {
                        return w.pid;
                    }
                }
            }
        }
        return -1;
    }

    int child(const Voxel& v, const GlobalSlab& q, double ox, double oy) {
        const int w = all_angles(ox, oy, q.hx, q.hy);
        if (w >= 0 || sh.is_centered_disk) return w;
        return test(q, chord(v.tc, q.ht), ox, oy);
    }

    Mix mixed(const Voxel& v, const GlobalSlab& q, double ox, double oy) {
        if (!(q.ht < 1.5)) return {};
        candidates.clear();
        const auto& c = chord(v.tc, q.ht);
        for (const auto& w : nearby) {
            for (const auto& a : c) {
                const double r = a.eroded + w.r;
                if (r <= 0.0) continue;
                const double x = w.x - ox;
                const double y = w.y - oy;
                if (std::abs(x - a.x0) > r + q.hx && std::abs(x - a.x1) > r + q.hx) continue;
                if (std::abs(y - a.y0) > r + q.hy && std::abs(y - a.y1) > r + q.hy) continue;
                Plane p{};
                p.pid = w.pid;
                for (int k = 0; k < 8; ++k) {
                    const double dx = x - ((k & 1) ? a.x1 : a.x0) + ((k & 2) ? q.hx : -q.hx);
                    const double dy = y - ((k & 1) ? a.y1 : a.y0) + ((k & 4) ? q.hy : -q.hy);
                    p.val[k] = r * r - dx * dx - dy * dy;
                    if (p.val[k] <= 0.0) p.weak |= 1u << k;
                }
                if (p.weak == 255u) continue;
                for (const auto& t : candidates) {
                    if (p.weak & t.weak) continue;
                    double l = 0.0, h = 1.0;
                    for (int k = 0; k < 8; ++k) {
                        if (p.val[k] <= 0.0) h = std::min(h, t.val[k] / (t.val[k] - p.val[k]));
                        if (t.val[k] <= 0.0) l = std::max(l, -t.val[k] / (p.val[k] - t.val[k]));
                    }
                    if (l >= h) continue;
                    const unsigned num = static_cast<unsigned>((l + h) * 524288.0);
                    if (num == 0u || num >= 1048576u) continue;
                    const double u = static_cast<double>(num) / 1048576.0;
                    bool ok = true;
                    for (int k = 0; k < 8; ++k) {
                        const double val = u * p.val[k] + (1.0 - u) * t.val[k];
                        if (!(val > slack * sh.r_max)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return {p.pid, t.pid, num};
                }
                if (candidates.size() < 32) candidates.push_back(p);
            }
        }
        return {};
    }

    void paint(const InitialVoxelGrid& g, std::vector<int>& owner) const {
        const int n = g.nx;
        owner.assign(static_cast<size_t>(n) * n, -1);
        const double h = g.dx * 0.5;
        for (int pid = 0; pid < static_cast<int>(old.size()); ++pid) {
            each(pid, [&](Vec2 dz, const Material& m) {
                if (m.rho2 <= 0.0) return;
                const double x = old[pid].x + dz.x;
                const double y = old[pid].y + dz.y;
                const int rad = static_cast<int>(std::ceil(std::sqrt(m.rho2) * g.inv_dx));
                const int x0 = static_cast<int>(std::floor(x * g.inv_dx));
                const int y0 = static_cast<int>(std::floor(y * g.inv_dx));
                for (int j = y0 - rad; j <= y0 + rad; ++j) {
                    const double dy = std::abs((j + 0.5) * g.dx - y) + h;
                    if (dy * dy >= m.rho2) continue;
                    const size_t row = static_cast<size_t>((j % n + n) % n) * n;
                    int ii = ((x0 - rad) % n + n) % n;
                    for (int i = x0 - rad; i <= x0 + rad; ++i) {
                        const double dx = std::abs((i + 0.5) * g.dx - x) + h;
                        if (dx * dx + dy * dy < m.rho2) {
                            owner[row + ii] = pid;
                        }
                        if (++ii == n) ii = 0;
                    }
                }
            });
        }
    }

    template <typename Source>
    void seed(GlobalClockTables& table, std::vector<Voxel>& live, Source& input) {
        if (GlobalSupportScan{}.sweep(table, grid, old, live, input)) return;
        const auto& s = table.slab.front();
        auto& g = table.base;
        if (!enabled) {
            g.scan(sh, grid, old, table.guard(0), &live);
            return;
        }
        std::vector<int> owner, nbs;
        paint(g, owner);
        GlobalSlab whole = s;
        whole.ht = PI;
        whole.measure *= g.nt;
        std::vector<const std::vector<Chord>*> steps;
        steps.reserve(g.nt);
        for (int t = 0; t < g.nt; ++t) {
            steps.push_back(&chord((t + 0.5) * g.dt, s.ht));
        }
        if (g.nt > 8192) throw std::runtime_error("orientation cache domain");
        const double* s_cl = sh.use_clusters ? s.cluster_delta.data() : nullptr;
        for (int y = 0; y < g.nx; ++y) {
            const size_t row = static_cast<size_t>(y) * g.nx;
            for (int x = 0; x < g.nx; ++x) {
                const double xc = (x + 0.5) * g.dx;
                const double yc = (y + 0.5) * g.dx;
                const int pid = owner[row + x];
                if (pid >= 0) {
                    input.removed(-1, Voxel{xc, yc, PI}, whole, pid);
                    continue;
                }
                if (sh.is_centered_disk) {
                    live.push_back({xc, yc, PI});
                    continue;
                }
                gather(xc, yc, s.reach, nbs);
                for (int t = 0; t < g.nt; ++t) {
                    const Voxel v{xc, yc, (t + 0.5) * g.dt};
                    int hit = test(s, *steps[t]);
                    if (hit < 0 && !sh.all_disks) {
                        int hint = -1;
                        if (check_voxel_killed_by_list(sh, grid, old, nbs, table.rotation(v.tc),
                                                       xc, yc, s.delta.data(), s_cl, s.col, hint)) {
                            hit = hint;
                        }
                    }
                    if (hit >= 0) input.removed(-1, v, s, hit);
                    else live.push_back(v);
                }
            }
        }
    }
};

// Spatial index of live cells used ONLY as a cost filter for immediate
// rechecks by a newly committed owner (indexed strategy). Uniform sampling always
// indexes the dense vector b.live directly.
struct GlobalActiveIndex {
    struct Link {
        int prev, next; // negative prev encodes -(head slot + 1)
    };
    std::vector<Link> links;
    std::vector<int> first;
    const TorusCellList& grid;

    explicit GlobalActiveIndex(const TorusCellList& cells) : grid(cells) {}

    int bin(double x) const noexcept {
        return std::clamp(static_cast<int>(x * grid.inv_cell), 0, grid.nc - 1);
    }

    void reset() noexcept {
        links.clear();
        first.clear();
    }

    void prepare(const std::vector<Voxel>& cells) {
        first.assign(static_cast<size_t>(grid.nc) * grid.nc, -1);
        links.resize(cells.size());
        for (int j = 0; j < static_cast<int>(cells.size()); ++j) {
            const auto& v = cells[j];
            const int b = bin(v.yc) * grid.nc + bin(v.xc);
            const int k = first[b];
            links[j] = {-b - 1, k};
            if (k >= 0) links[k].prev = j;
            first[b] = j;
        }
    }

    void update(int p, int new_index) noexcept {
        if (p >= 0) links[p].next = new_index;
        else first[-1 - p] = new_index;
    }

    int remove(std::vector<Voxel>& cells, int j) noexcept {
        // Unlink j first, then read moved last item's updated neighbors
        // (correctly handles the case where last is adjacent to j).
        const auto [p, k] = links[j];
        update(p, k);
        if (k >= 0) links[k].prev = p;
        const int last = static_cast<int>(cells.size() - 1);
        if (j != last) {
            cells[j] = cells[last];
            const auto moved = links[last];
            links[j] = moved;
            update(moved.prev, j);
            if (moved.next >= 0) links[moved.next].prev = j;
        }
        links.pop_back();
        cells.pop_back();
        return (k == last) ? j : k;
    }

    template <typename Source>
    void revisit(int pid, GlobalClockState& b, GlobalBallCover& cover,
                 const GlobalSlab& slab, Source& input) {
        if (links.empty()) prepare(b.live);
        const auto& p = cover.old[pid];
        const int x = bin(p.x);
        const int y = bin(p.y);
        const int n = grid.nc;
        const double d2 = 4.0 * cover.sh.r_max * cover.sh.r_max;
        for (int iy = -1; iy <= 1; ++iy) {
            for (int ix = -1; ix <= 1; ++ix) {
                const int u = ((y + iy + n) % n) * n + (x + ix + n) % n;
                for (int j = first[u]; j >= 0;) {
                    const auto& v = b.live[j];
                    const double dx = grid.min_img(p.x, v.xc);
                    const double dy = grid.min_img(p.y, v.yc);
                    if (dx * dx + dy * dy < d2) {
                        cover.nearby.clear();
                        cover.add(pid, v.xc, v.yc);
                        if (cover.child(v, slab, 0.0, 0.0) >= 0) {
                            input.removed(0, v, slab, pid);
                            j = remove(b.live, j);
                            continue;
                        }
                    }
                    j = links[j].next;
                }
            }
        }
        if (links.size() != b.live.size()) {
            throw std::runtime_error("invalid active index");
        }
    }
};

template <bool EnableDirty, bool EnableMixed, typename Source>
inline void run_global_clock(
    const UnionShape& sh,
    const SimTask& task,
    SimResult& res,
    InitialVoxelGrid& initial,
    TorusCellList& grid,
    std::vector<PlacedParticle>& placed,
    std::vector<double>& times,
    Source& input
) {
    static constexpr double kNever = std::numeric_limits<double>::infinity();
    static constexpr size_t kMixSize = 32;

    if (!can_use_global_clock(sh, task, grid, initial)) {
        throw std::runtime_error("outside global-clock certified domain");
    }

    const double L = task.L;
    GlobalClockTables table(sh, task, initial);
    table.prepare(0);
    input.begin(initial);

    GlobalClockState b;
    b.key = task.tau_prefill;

    GlobalBallCover cover(sh, grid, placed, task);
    cover.seed(table, b.live, input);
    input.seeded(b.live, table.slab[0], initial);

    size_t live = b.live.size();
    res.peak_voxels = live;
    b.left = table.budget(live);

    const size_t pre = placed.size();
    bool cap = (live > task.max_active_voxels);
    bool time_unresolved = false;

    std::vector<Voxel> spare;
    std::vector<int> nbs;
    nbs.reserve(64);
    RotatedTemplate probe;
    if (sh.is_centered_disk) {
        build_rotated_template(sh, 1.0, 0.0, probe);
    }

    auto examine = [&](const GlobalOffer& p, bool commit, double when) {
        double c = 1.0, s = 0.0;
        bool built = sh.is_centered_disk;
        const int hit = grid.find_overlap_lazy(sh, placed, probe, p.x, p.y, p.t, c, s, built);
        if (commit && hit < 0) {
            if (!built) {
                c = std::cos(p.t);
                s = std::sin(p.t);
                build_rotated_template(sh, c, s, probe);
            }
            PlacedParticle pp;
            pp.x = p.x;
            pp.y = p.y;
            pp.theta = p.t;
            pp.ct = c;
            pp.st = s;
            pp.rot_tpl = probe;
            const int pid = static_cast<int>(placed.size());
            placed.emplace_back(std::move(pp));
            times.push_back(when);
            grid.insert(pid, p.x, p.y);
        }
        return hit;
    };

    auto split = [&]() {
        const int lv = b.level;
        const auto& d_chk = table.slab[lv];
        if (lv >= task.max_voxel_levels ||
            std::hypot(d_chk.hx, d_chk.hy) + 2.0 * sh.r_core_max * std::sin(0.5 * d_chk.ht) <= table.guard(lv)) {
            cap = true;
            return;
        }
        table.prepare(lv + 1);
        const auto& d = table.slab[lv];
        const auto& q = table.slab[lv + 1];
        input.split(0, b, d);
        spare.clear();
        spare.reserve(std::min(task.max_active_voxels, b.live.size() * 2));
        double prev_x = -kNever, prev_y = -kNever;
        const double* q_cl = sh.use_clusters ? q.cluster_delta.data() : nullptr;
        for (const auto& v : b.live) {
            if (v.xc != prev_x || v.yc != prev_y) {
                if (cover.enabled) cover.gather(v.xc, v.yc, d.reach, nbs);
                else grid.gather_neighbors(placed, v.xc, v.yc, d.reach, nbs);
                prev_x = v.xc;
                prev_y = v.yc;
            }
            int hint = nbs.empty() ? -1 : nbs[0];
            for (int sign : {-1, 1}) {
                Voxel child = v;
                if (d.axis == 0) child.xc += sign * q.hx;
                if (d.axis == 1) child.yc += sign * q.hy;
                if (d.axis == 2) child.tc += sign * q.ht;
                int killer = cover.enabled ? cover.child(child, q, child.xc - v.xc, child.yc - v.yc) : -1;
                if (killer < 0 && (!cover.enabled || !sh.all_disks)) {
                    const auto& rot_tpl = table.rotation(child.tc);
                    if (check_voxel_killed_by_list(sh, grid, placed, nbs, rot_tpl,
                                                   child.xc, child.yc, q.delta.data(), q_cl, q.col, hint)) {
                        killer = hint;
                    }
                }
                if constexpr (EnableMixed) {
                    if (killer < 0 && cover.enabled && !sh.is_centered_disk &&
                        b.live.size() >= kMixSize) {
                        const auto mix = cover.mixed(child, q, child.xc - v.xc, child.yc - v.yc);
                        if (mix.first >= 0) {
                            input.joint(0, child, q, mix);
                            continue;
                        }
                    }
                }
                if (killer < 0) {
                    spare.push_back(child);
                    if (spare.size() > task.max_active_voxels) {
                        cap = true;
                        return;
                    }
                } else {
                    input.removed(0, child, q, killer);
                }
            }
        }
        live = spare.size();
        res.peak_voxels = std::max<uint64_t>(res.peak_voxels, live);
        b.live.swap(spare);
        ++b.level;
        res.final_voxel_level = std::max(res.final_voxel_level, b.level);
        b.left = table.budget(b.live.size());
    };

    GlobalActiveIndex index(grid);
    while (!cap && !b.live.empty()) {
        if (b.left == 0) {
            if constexpr (EnableDirty) index.reset();
            split();
            continue;
        }
        const auto& d = table.slab[b.level];
        if (!input.take(0, b, d, L, sh.theta_period)) {
            if (input.has_unresolved_time()) {
                time_unresolved = true;
                cap = true;
            }
            break;
        }
        ++res.voxel_proposals;
        const int hit = examine(b.current, true, b.key);
        if (hit < 0) {
            input.published(0, b);
            input.decided(0, b, -1);
            if constexpr (EnableDirty) {
                if (cover.enabled) {
                    index.revisit(static_cast<int>(placed.size() - 1), b, cover, d, input);
                    live = b.live.size();
                    b.left = std::min(b.left, table.budget(live));
                }
            }
        } else {
            --b.left;
            input.decided(0, b, hit);
        }
    }

    if (!cap) {
        input.closed(0, b);
        b.key = kNever;
    }
    const double rest = static_cast<double>(b.live.size()) * table.slab[b.level].measure;
    input.ended(cap, live);

    res.final_accepted = static_cast<int>(placed.size());
    res.voxel_inserted = static_cast<int>(placed.size() - pre);
    res.final_coverage = (static_cast<double>(placed.size()) * sh.area) / (L * L);
    res.surviving_voxels = live;
    res.residual_voxel_fraction = (live == 0) ? 0.0 : (rest / (L * L));
    res.final_voxel_level = b.level;
    if (time_unresolved) {
        res.endpoint_status = "unresolved_event_time";
    } else if (!cap && live == 0) {
        res.endpoint_status = "voxel_eliminated_fp64";
    } else {
        res.endpoint_status = "voxel_incomplete";
    }
}

template <typename Source>
inline void run_global_clock_dispatch(
    VoxelStrategy strategy,
    const UnionShape& sh,
    const SimTask& task,
    SimResult& res,
    InitialVoxelGrid& initial,
    TorusCellList& grid,
    std::vector<PlacedParticle>& placed,
    std::vector<double>& times,
    Source& input
) {
    switch (strategy) {
        case VoxelStrategy::GlobalClock:
            run_global_clock<false, true>(sh, task, res, initial, grid, placed, times, input);
            return;
        case VoxelStrategy::IndexedClock:
            run_global_clock<true, true>(sh, task, res, initial, grid, placed, times, input);
            return;
        case VoxelStrategy::SingleOwnerClock:
            run_global_clock<false, false>(sh, task, res, initial, grid, placed, times, input);
            return;
        case VoxelStrategy::Standard:
            break;
    }
    throw std::runtime_error("run_global_clock_dispatch called with Standard strategy");
}
