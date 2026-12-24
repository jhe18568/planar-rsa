// Replay Atlas global-clock proposals against the independent serial solver.
// Check cell elimination with integer and 160-bit MPFR arithmetic.

#ifndef ATLAS_HEADER
#define ATLAS_HEADER "../engines/atlas/atlas.hpp"
#endif

#include ATLAS_HEADER
#include "global_clock_cert.hpp"
#include "reference/naive_serial_rsa.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace nonconvex_rsa;

int g_pass = 0;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    ++g_pass;
}

inline bool bit_same(double a, double b) noexcept {
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

UnionShape compile_shape_from_naive(const naive_rsa::Shape& sh, bool normalize = true) {
    UnionShape out;
    out.id = sh.id;
    if (sh.id == "arrow") {
        for (const auto& v : sh.prims) {
            Primitive p;
            p.kind = PrimKind::Poly;
            p.nv = static_cast<int>(v.v.size());
            p.r = 0.0;
            for (int j = 0; j < p.nv; ++j) {
                p.v[j] = {static_cast<double>(v.v[j].x), static_cast<double>(v.v[j].y)};
            }
            out.prims.push_back(p);
        }
    } else if (sh.id == "c_ring16") {
        for (const auto& v : sh.prims) {
            Primitive p;
            p.kind = PrimKind::Capsule;
            p.nv = 2;
            p.r = static_cast<double>(v.r);
            p.v[0] = {static_cast<double>(v.p0.x), static_cast<double>(v.p0.y)};
            p.v[1] = {static_cast<double>(v.p1.x), static_cast<double>(v.p1.y)};
            out.prims.push_back(p);
        }
    } else {
        for (double x : (sh.id == "disk" ? std::vector<double>{0.0} : std::vector<double>{-0.6, 0.6})) {
            Primitive p;
            p.kind = PrimKind::Disk;
            p.nv = 1;
            p.v[0] = {x, 0.0};
            p.r = 1.0;
            out.prims.push_back(p);
        }
    }
    out.compile(normalize);
    require(out.theta_period == TWO_PI, "shape theta_period == 2*pi for " + sh.id);
    return out;
}

// Sync naive_rsa::Shape to exact compiled Atlas primitives (for compiled-vertex arrow/c_ring16 replay)
naive_rsa::Shape sync_naive_to_atlas(const naive_rsa::Shape& orig, const UnionShape& a) {
    naive_rsa::Shape sh = orig;
    sh.prims.clear();
    for (const auto& p : a.prims) {
        naive_rsa::Prim np;
        if (p.kind == PrimKind::Disk) {
            np.kind = naive_rsa::PrimKind::Disk;
            np.r = p.r;
            np.c = {p.v[0].x, p.v[0].y};
        } else if (p.kind == PrimKind::Capsule) {
            np.kind = naive_rsa::PrimKind::Capsule;
            np.r = p.r;
            np.p0 = {p.v[0].x, p.v[0].y};
            np.p1 = {p.v[1].x, p.v[1].y};
        } else {
            np.kind = naive_rsa::PrimKind::Poly;
            np.r = p.r;
            for (int j = 0; j < p.nv; ++j) np.v.push_back({p.v[j].x, p.v[j].y});
        }
        sh.prims.push_back(std::move(np));
    }
    sh.theta_period = naive_rsa::TWO_PI_LD;
    sh.finalize();
    return sh;
}

// ============================================================================
// Part 1: Fixed Raw Rain Replay & Complement Completion vs naive_serial_rsa
// ============================================================================
namespace tape_verify {

using namespace naive_rsa;
using Tape = std::vector<Proposal>;
constexpr double kGuardEps = 1e-11;

inline bool same_mark(const DecisionRecord& a, const DecisionRecord& b) noexcept {
    return a.idx == b.idx && a.has_timestamp == b.has_timestamp &&
           bit_same(a.timestamp, b.timestamp) && bit_same(a.x, b.x) &&
           bit_same(a.y, b.y) && bit_same(a.theta, b.theta);
}

inline DivergenceReport first_div(const std::vector<DecisionRecord>& a,
                                  const std::vector<DecisionRecord>& b) {
    auto d = find_first_divergence(a, b);
    const size_t n = d.identical ? a.size() : d.first_idx_pos;
    for (size_t i = 0; i < n; ++i) {
        if (!same_mark(a[i], b[i])) {
            d.identical = false;
            d.first_idx_pos = i;
            d.ref_rec = a[i];
            d.cand_rec = b[i];
            d.reason = "mark_mismatch";
            break;
        }
    }
    if (!d.identical && d.reason == "length_mismatch") {
        d.ref_rec.decision = d.cand_rec.decision = Decision::UNDECIDED;
        if (n < a.size()) d.ref_rec = a[n];
        if (n < b.size()) d.cand_rec = b[n];
    }
    return d;
}

struct Output {
    std::vector<DecisionRecord> decisions;
    std::vector<int> accepted;

    explicit Output(size_t n) : decisions(n) {
        for (auto& d : decisions) d.decision = Decision::UNDECIDED;
    }

    void emit(const Proposal& p, int obstacle) {
        auto& e = decisions.at(p.idx);
        require(e.decision == Decision::UNDECIDED, "duplicate proposal decision");
        e = {p.idx, p.has_timestamp, p.timestamp, p.x, p.y, p.theta,
             obstacle < 0 ? Decision::ACCEPT : Decision::REJECT};
        e.blocker_prop_idx = obstacle;
        if (obstacle < 0) accepted.push_back(static_cast<int>(p.idx));
    }

    size_t verify_against(const Shape& sh, const Tape& t, const RunResult& ref, double L) {
        require(!ref.n_undecided && !ref.saturated && ref.stop_reason == "finite_prefix_stop",
                "oracle finite_prefix_stop without undecided");
        require(ref.decisions.size() == t.size() && decisions.size() == t.size(), "decision length");
        size_t cnt = 0;
        size_t bad = t.size();
        for (size_t i = 0; i < t.size(); ++i) {
            auto& d = decisions[i];
            if (d.decision != Decision::REJECT) continue;
            const int j = static_cast<int>(d.blocker_prop_idx);
            if (j < 0 || static_cast<size_t>(j) >= i || decisions[j].decision != Decision::ACCEPT) {
                bad = std::min(bad, i);
                continue;
            }
            const auto& p = t[i];
            const auto& q = t[j];
            require(q.timestamp < p.timestamp || (q.timestamp == p.timestamp && q.idx < p.idx),
                    "rejecting witness must be strictly earlier");
            auto shift = [L](ld x) { return x > L / 2 ? -1 : (x < -L / 2 ? 1 : 0); };
            d.blocker_sx = shift(ld(q.x) - p.x);
            d.blocker_sy = shift(ld(q.y) - p.y);
            auto c = shapes_contact_exact(
                build_world_prims(sh, p.x, p.y, p.theta),
                build_world_prims(sh, q.x, q.y, q.theta),
                L * d.blocker_sx, L * d.blocker_sy, ld(kGuardEps));
            d.clearance = static_cast<double>(c.clearance);
            if (c.verdict != ContactVerdict::OVERLAP) {
                bad = std::min(bad, i);
                continue;
            }
            ++cnt;
        }
        auto d = first_div(ref.decisions, decisions);
        if (bad < t.size() && (d.identical || bad < d.first_idx_pos)) {
            d = {false, bad + 1, bad, ref.decisions[bad], decisions[bad], "bad_witness"};
        }
        if (!d.identical) {
            std::cerr << std::setprecision(19)
                      << "FIRST_DIVERGENCE pos=" << d.first_idx_pos << " reason=" << d.reason
                      << " ref=(" << d.ref_rec.idx << "," << decision_str(d.ref_rec.decision) << ")"
                      << " cand=(" << d.cand_rec.idx << "," << decision_str(d.cand_rec.decision)
                      << ",blocker=" << d.cand_rec.blocker_prop_idx << ")\n";
            require(false, "same-tape divergence detected");
        }
        require(bad == t.size() && cnt == ref.n_rejected, "verified reject count");
        require(accepted.size() == ref.accepted.size(), "winner count");
        for (size_t k = 0; k < accepted.size(); ++k) {
            const auto& a = ref.accepted[k];
            const auto& b = decisions.at(accepted[k]);
            require(a.proposal_idx == b.idx && a.has_timestamp &&
                    bit_same(a.timestamp, b.timestamp) && bit_same(a.x, b.x) &&
                    bit_same(a.y, b.y) && bit_same(a.theta, b.theta),
                    "winner pose & timestamp bit-identity");
        }
        return cnt;
    }
};

struct Scene {
    const UnionShape& sh;
    double L;
    TorusCellList grid;
    std::vector<PlacedParticle> old;
    std::vector<double> times;
    std::vector<int> ids;
    SimTask task;
    SimResult result;
    InitialVoxelGrid first;
    RotatedTemplate scratch;

    Scene(const UnionShape& s, double box_L, double t0)
        : sh(s), L(box_L), first(s, (task.L = box_L, task.tau_prefill = t0, task)) {
        grid.init(box_L, sh.r_max, 256);
        if (sh.is_centered_disk) build_rotated_template(sh, 1.0, 0.0, scratch);
    }

    int point(const Proposal& p, bool commit) {
        double c = 1.0, s = 0.0;
        bool built = sh.is_centered_disk;
        const int j = grid.find_overlap_lazy(sh, old, scratch, p.x, p.y, p.theta, c, s, built);
        if (j < 0 && commit) {
            if (!built) {
                c = std::cos(p.theta);
                s = std::sin(p.theta);
                build_rotated_template(sh, c, s, scratch);
            }
            PlacedParticle w;
            w.x = p.x; w.y = p.y; w.theta = p.theta; w.ct = c; w.st = s;
            w.rot_tpl = scratch;
            grid.insert(static_cast<int>(old.size()), p.x, p.y);
            old.push_back(std::move(w));
            times.push_back(p.timestamp);
            ids.push_back(static_cast<int>(p.idx));
        }
        return j;
    }

    int reject(const Proposal& p, double old_key) {
        const int j = point(p, false);
        require(j >= 0 && times[j] <= old_key && times[j] < p.timestamp,
                "skip must have a proven earlier blocking particle");
        return ids.at(j);
    }
};

size_t run_prefix(Scene& sc, const Tape& t, Output& out) {
    size_t n = 0;
    for (const auto& p : t) {
        if (p.timestamp > sc.task.tau_prefill) break;
        const int hit = sc.point(p, true);
        out.emit(p, hit < 0 ? -1 : sc.ids.at(hit));
        ++n;
    }
    sc.result.prefill_accepted = static_cast<int>(sc.old.size());
    return n;
}

// Exact membership in the frozen voxel set `cells` with strict 1e-14L face guard
// and non-overlap assertion. Uses a 1-unit integer grid filter (valid since 2*hx <= 0.25 < 1.0)
// to avoid O(|tape| * |cells|) blowup at cut=0 without skipping any nearby voxel.
struct LiveLookup {
    int n = 0;
    std::vector<std::vector<size_t>> bins;
    const std::vector<Voxel>* ref_cells = nullptr;
    size_t cached_size = 0;
    int cached_level = -1;

    void sync(double L, const std::vector<Voxel>& cells, int level) {
        if (ref_cells == &cells && cached_size == cells.size() && cached_level == level) return;
        n = std::max(1, static_cast<int>(std::ceil(L)));
        bins.assign(static_cast<size_t>(n) * n, {});
        for (size_t i = 0; i < cells.size(); ++i) {
            int ix = std::clamp(static_cast<int>(cells[i].xc), 0, n - 1);
            int iy = std::clamp(static_cast<int>(cells[i].yc), 0, n - 1);
            bins[static_cast<size_t>(iy) * n + ix].push_back(i);
        }
        ref_cells = &cells;
        cached_size = cells.size();
        cached_level = level;
    }

    bool within(double L, const Proposal& p, const std::vector<Voxel>& cells,
                const GlobalSlab& q, int level) {
        sync(L, cells, level);
        auto inside = [](double a, double c, double h) {
            const long double delta = std::abs(static_cast<long double>(a) - c) - h;
            require(std::abs(delta) > 1e-14L, "face undecided on finite tape");
            return delta < 0.0L;
        };
        const int px = std::clamp(static_cast<int>(p.x), 0, n - 1);
        const int py = std::clamp(static_cast<int>(p.y), 0, n - 1);
        bool ok = false;
        for (int dy = -1; dy <= 1; ++dy) {
            int iy = py + dy;
            if (iy < 0 || iy >= n) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int ix = px + dx;
                if (ix < 0 || ix >= n) continue;
                for (size_t idx : bins[static_cast<size_t>(iy) * n + ix]) {
                    const auto& v = cells[idx];
                    if (std::abs(p.x - v.xc) > q.hx + 1e-11 ||
                        std::abs(p.y - v.yc) > q.hy + 1e-11) {
                        continue;
                    }
                    if (inside(p.x, v.xc, q.hx) && inside(p.y, v.yc, q.hy) &&
                        inside(p.theta, v.tc, q.ht)) {
                        require(!ok, "overlapping live cells");
                        ok = true;
                    }
                }
            }
        }
        return ok;
    }
};

struct ReplaySource : GlobalNullHooks {
    Scene& sc;
    const Tape& t;
    Output& out;
    LiveLookup lookup;
    std::vector<int> ids;
    size_t cursor = 0;
    double read = 0.0;
    size_t skipped = 0, hits = 0, closed_skips = 0;

    ReplaySource(Scene& a, const Tape& b, Output& c) : sc(a), t(b), out(c) {}

    void begin(const InitialVoxelGrid&) {
        read = sc.task.tau_prefill;
        for (const auto& x : t) {
            if (x.timestamp > sc.task.tau_prefill) ids.push_back(static_cast<int>(x.idx));
        }
    }

    bool take(int, GlobalClockState& b, const GlobalSlab& q, double, double) {
        require(b.key == read, "global replay cursor continuity");
        long double elapsed = 0.0L, prev = b.key;
        while (cursor < ids.size()) {
            const auto& p = t.at(ids[cursor++]);
            require(p.timestamp > prev, "strictly increasing tape timestamps");
            elapsed += static_cast<long double>(p.timestamp) - prev;
            prev = p.timestamp;
            if (lookup.within(sc.L, p, b.live, q, b.level)) {
                require(std::abs(static_cast<long double>(b.key) + elapsed - p.timestamp) < 1e-14L,
                        "skipped waiting sum");
                ++hits;
                b.current = {p.x, p.y, p.theta, static_cast<int>(p.idx)};
                read = b.key = p.timestamp;
                return true;
            }
            out.emit(p, sc.reject(p, b.key));
            ++skipped;
        }
        return false;
    }

    void decided(int, const GlobalClockState& b, int hit) {
        const auto& p = t.at(b.current.tag);
        require(bit_same(p.x, b.current.x) && bit_same(p.y, b.current.y) &&
                bit_same(p.theta, b.current.t) && bit_same(p.timestamp, b.key),
                "no mark/time redraw");
        if (hit >= 0) {
            require(sc.times.at(hit) < b.key, "blocking witness strictly earlier");
            out.emit(p, sc.ids.at(hit));
        } else {
            require(sc.ids.size() + 1 == sc.old.size(), "winner id sync");
            sc.ids.push_back(static_cast<int>(p.idx));
            out.emit(p, -1);
        }
    }

    void closed(int, const GlobalClockState& b) {
        require(b.live.empty() || cursor == ids.size(), "sound closure");
        while (cursor < ids.size()) {
            const auto& p = t.at(ids[cursor++]);
            out.emit(p, sc.reject(p, b.key));
            ++skipped;
            ++closed_skips;
        }
    }

    void split(int, const GlobalClockState&, const GlobalSlab&) { lookup.cached_level = -1; }
    void removed(int, const Voxel&, const GlobalSlab&, int) { lookup.cached_level = -1; }

    void ended(bool cap, size_t) {
        require(!cap && cursor == ids.size(), "complete tape consumption");
    }
};

struct CompletionSource : GlobalDirectSource {
    Scene& sc;
    double horizon;
    std::mt19937_64 aux;
    LiveLookup lookup;
    struct Rec { Proposal p; int owner; };
    std::vector<Rec> unsorted;
    size_t hidden = 0, retained = 0;

    CompletionSource(Scene& scene, double T, Rng64& m, Rng64& w, uint64_t seed,
                     const Tape& pre_tape, const Output& pre_out)
        : GlobalDirectSource(m, w), sc(scene), horizon(T), aux(seed) {
        for (const auto& p : pre_tape) {
            if (p.timestamp > sc.task.tau_prefill) break;
            unsorted.push_back({p, static_cast<int>(pre_out.decisions[p.idx].blocker_prop_idx)});
        }
    }

    double u01() { return naive_rsa::u01_from_u64(aux()); }
    void split(int, const GlobalClockState&, const GlobalSlab&) { lookup.cached_level = -1; }
    void removed(int, const Voxel&, const GlobalSlab&, int) { lookup.cached_level = -1; }

    void complement(double start, double stop, const GlobalClockState& b, const GlobalSlab* q) {
        if (start >= horizon) return;
        double s = start;
        const double area = sc.L * sc.L;
        for (;;) {
            const double gap = -std::log(1.0 - u01()) / area;
            require(s + gap > s, "positive complement wait");
            s += gap;
            if (s >= std::min(stop, horizon)) return;
            Proposal p{unsorted.size(), true, s, sc.L * u01(), sc.L * u01(), TWO_PI * u01()};
            if (q && lookup.within(sc.L, p, b.live, *q, b.level)) continue;
            ++hidden;
            unsorted.push_back({p, sc.reject(p, start)});
        }
    }

    bool take(int i, GlobalClockState& b, const GlobalSlab& d, double len, double period) {
        const double old_key = b.key;
        if (!GlobalDirectSource::take(i, b, d, len, period)) return false;
        complement(old_key, b.key, b, &d);
        if (b.key <= horizon) {
            auto& z = b.current;
            z.tag = static_cast<int>(unsorted.size());
            unsorted.push_back({{unsorted.size(), true, b.key, z.x, z.y, z.t}, -2});
            ++retained;
        }
        return true;
    }

    void decided(int, const GlobalClockState& b, int hit) {
        const int id = b.current.tag;
        if (hit < 0) sc.ids.push_back(id);
        if (id < 0) return;
        auto& row = unsorted.at(id);
        require(row.owner == -2 && (hit < 0 || sc.ids.at(hit) >= 0), "completion tag");
        row.owner = hit < 0 ? -1 : sc.ids.at(hit);
    }

    void closed(int, const GlobalClockState& b) {
        require(b.live.empty(), "completion closed empty");
        complement(b.key, std::numeric_limits<double>::infinity(), b, nullptr);
    }

    Tape merge(Output& labels) {
        std::sort(unsorted.begin(), unsorted.end(),
                  [](const Rec& a, const Rec& b) { return a.p.timestamp < b.p.timestamp; });
        Tape t;
        t.reserve(unsorted.size());
        std::vector<int> rev(unsorted.size());
        for (size_t i = 0; i < unsorted.size(); ++i) {
            auto p = unsorted[i].p;
            require((!i || t.back().timestamp < p.timestamp) && p.timestamp <= horizon, "merged order");
            rev.at(p.idx) = static_cast<int>(i);
            p.idx = i;
            t.push_back(p);
        }
        labels = Output(t.size());
        for (const auto& a : unsorted) {
            require(a.owner >= -1, "resolved hidden label");
            labels.emit(t.at(rev.at(a.p.idx)), a.owner < 0 ? -1 : rev.at(a.owner));
        }
        return t;
    }
};

void run_tests(bool quick) {
    std::cout << "=== [1] Fixed Raw Rain & Complement Completion vs naive_serial_rsa ===\n";
    // Negative control first: verify first_div pinpoints exact injected errors
    {
        auto sh = make_unit_disk();
        auto t = generate_uniform_tape(16.0, double(TWO_PI_LD), 256, 24236000, true);
        auto ref = run_naive_serial_rsa(sh, 16.0, t, kGuardEps, true);
        auto bad = ref.decisions;
        bad.at(37).decision = (bad[37].decision == Decision::ACCEPT) ? Decision::REJECT : Decision::ACCEPT;
        auto d1 = first_div(ref.decisions, bad);
        require(!d1.identical && d1.first_idx_pos == 37 && d1.reason == "decision_mismatch",
                "negative control: decision flip");
        bad.at(23).theta = std::nextafter(bad[23].theta, 7.0);
        auto d2 = first_div(ref.decisions, bad);
        require(!d2.identical && d2.first_idx_pos == 23 && d2.reason == "mark_mismatch",
                "negative control: 1-ULP angle mutation");
        bad.resize(19);
        auto d3 = first_div(ref.decisions, bad);
        require(!d3.identical && d3.first_idx_pos == 19 && d3.reason == "length_mismatch",
                "negative control: truncation");
        std::cout << "  [PASS] Negative controls (decision flip, 1-ULP angle, truncation)\n";
    }

    const std::array<VoxelStrategy, 3> strats = {
        VoxelStrategy::GlobalClock, VoxelStrategy::IndexedClock, VoxelStrategy::SingleOwnerClock
    };

    // Fixed raw rain on L=16 across disk, dimer, arrow (original + compiled), c_ring16
    struct Case { Shape nsh; UnionShape ash; std::string label; size_t n_drops; uint64_t n_seeds; };
    std::vector<Case> cases;
    {
        auto disk_n = make_unit_disk();
        cases.push_back({disk_n, compile_shape_from_naive(disk_n), "disk",
                         quick ? size_t{1024} : size_t{8192}, quick ? uint64_t{1} : uint64_t{3}});
        auto dimer_n = make_unit_dimer();
        dimer_n.theta_period = TWO_PI_LD;
        cases.push_back({dimer_n, compile_shape_from_naive(dimer_n), "dimer",
                         quick ? size_t{1024} : size_t{8192}, quick ? uint64_t{1} : uint64_t{3}});
        auto arrow_n = make_nonconvex_arrow();
        auto arrow_a = compile_shape_from_naive(arrow_n);
        cases.push_back({arrow_n, arrow_a, "arrow_orig",
                         quick ? size_t{512} : size_t{8192}, uint64_t{1}});
        cases.push_back({sync_naive_to_atlas(arrow_n, arrow_a), arrow_a, "arrow_compiled",
                         quick ? size_t{512} : size_t{4096}, quick ? uint64_t{1} : uint64_t{2}});
        auto cring_n = make_c_ring16();
        auto cring_a = compile_shape_from_naive(cring_n, false);
        cases.push_back({sync_naive_to_atlas(cring_n, cring_a), cring_a, "c_ring16",
                         quick ? size_t{256} : size_t{1024}, quick ? uint64_t{1} : uint64_t{2}});
    }

    uint64_t total_compared = 0, total_skipped = 0;
    for (const auto& c : cases) {
        for (uint64_t si = 0; si < c.n_seeds; ++si) {
            const uint64_t seed = 24236000ULL + si;
            auto tape = generate_uniform_tape(16.0, double(TWO_PI_LD), c.n_drops, seed, true);
            auto ref = run_naive_serial_rsa(c.nsh, 16.0, tape, kGuardEps, true);
            for (VoxelStrategy st : strats) {
                for (double cut : {0.0, 2.0, 8.0, 24.0}) {
                    Scene sc(c.ash, 16.0, cut);
                    Output out(tape.size());
                    const size_t before = run_prefix(sc, tape, out);
                    ReplaySource reader(sc, tape, out);
                    if (before < tape.size()) {
                        run_global_clock_dispatch(st, c.ash, sc.task, sc.result, sc.first,
                                                  sc.grid, sc.old, sc.times, reader);
                    }
                    std::sort(out.accepted.begin(), out.accepted.end());
                    out.verify_against(c.nsh, tape, ref, 16.0);
                    require(sc.old.size() == out.accepted.size(), "accepted table size");
                    for (size_t i = 0; i < sc.old.size(); ++i) {
                        const auto& p = tape.at(out.accepted[i]);
                        require(bit_same(sc.old[i].x, p.x) && bit_same(sc.old[i].y, p.y) &&
                                bit_same(sc.old[i].theta, p.theta) && bit_same(sc.times[i], p.timestamp),
                                "chronological pose/time exact match");
                    }
                    require(before + reader.hits + reader.skipped == tape.size(), "label partition");
                    total_compared += tape.size();
                    total_skipped += reader.skipped;
                }
            }
        }
        std::cout << "  [PASS] Fixed raw rain (" << c.label << ", " << c.n_seeds
                  << " seeds x " << c.n_drops << " drops x 3 strats x 4 cuts): 0 divergences\n"
                  << std::flush;
    }
    std::cout << "  [INFO] Total fixed-rain proposals verified=" << total_compared
              << ", verified_skips=" << total_skipped << "\n";

    // Complement rain completion: compressed sampling -> independent complement -> naive_serial_rsa
    struct CompCase { Shape nsh; UnionShape ash; double L; double start; double horizon; };
    std::vector<CompCase> comp_cases;
    {
        auto d = make_unit_disk();
        comp_cases.push_back({d, compile_shape_from_naive(d), 6.0, 8.0, 48.0});
        auto dm = make_unit_dimer(); dm.theta_period = TWO_PI_LD;
        comp_cases.push_back({dm, compile_shape_from_naive(dm), 6.0, 8.0, 48.0});
        auto ar = make_nonconvex_arrow();
        auto ara = compile_shape_from_naive(ar);
        comp_cases.push_back({sync_naive_to_atlas(ar, ara), ara, 10.0, 8.0, 28.0});
    }
    for (const auto& cc : comp_cases) {
        for (VoxelStrategy st : strats) {
            const uint64_t n_cseeds = quick ? 1 : 2;
            for (uint64_t ci = 0; ci < n_cseeds; ++ci) {
                const uint64_t seed = 24236000ULL + ci;
                auto pre_tape = generate_uniform_tape(cc.L, double(TWO_PI_LD), 8192, seed, true);
                Scene sc(cc.ash, cc.L, cc.start);
                Output pre_out(pre_tape.size());
                const size_t before = run_prefix(sc, pre_tape, pre_out);
                Rng64 marks(seed ^ 0x6FA882ECA5359AE1ULL), waits(seed ^ 0xA12F4C32ADE2944BULL);
                CompletionSource comp(sc, cc.horizon, marks, waits, seed ^ 0xB06E9AD2D013133EULL,
                                      pre_tape, pre_out);
                run_global_clock_dispatch(st, cc.ash, sc.task, sc.result, sc.first,
                                          sc.grid, sc.old, sc.times, comp);
                require(sc.result.endpoint_status == "voxel_eliminated_fp64", "completion saturated");
                Output merged_labels(0);
                auto merged_tape = comp.merge(merged_labels);
                require(before + comp.hidden + comp.retained == merged_tape.size(), "merged count");
                auto ref = run_naive_serial_rsa(cc.nsh, cc.L, merged_tape, kGuardEps, true);
                merged_labels.verify_against(cc.nsh, merged_tape, ref, cc.L);
                const size_t w_in_horizon = static_cast<size_t>(
                    std::upper_bound(sc.times.begin(), sc.times.end(), cc.horizon) - sc.times.begin());
                require(w_in_horizon == ref.accepted.size(), "horizon winner count exact match");
            }
        }
        std::cout << "  [PASS] Complement rain completion (" << cc.ash.id << ", L=" << cc.L
                  << ", global/indexed/single_owner x 2 seeds): 0 divergences vs naive_serial_rsa\n";
    }
}

} // namespace tape_verify

// ============================================================================
// Part 2: Cell-by-Cell Independent Integer + 160-bit MPFR Ledger Audit
// ============================================================================
namespace ledger_verify {

using exact_box::I;
using exact_box::J;
using exact_box::U;
using exact_box::H;
using exact_box::P;
using exact_box::mag;
using exact_box::sq;
using exact_box::wrap;
using exact_box::up;
using exact_box::down;
using exact_box::fixed;
using exact_box::Particle;
using exact_box::need;

constexpr I kPad = 128;
constexpr I kFace = 12;
constexpr uint64_t kMant = uint64_t(1) << 53;

struct ClockBounds {
    long double lo = 0.0L, hi = 0.0L;
};

struct TimeCheck {
    mpfr_t x, y, tmp;
    long double err = 0.0L, rel = 0.0L;
    TimeCheck() { mpfr_inits2(160, x, y, tmp, (mpfr_ptr)nullptr); }
    ~TimeCheck() { mpfr_clears(x, y, tmp, (mpfr_ptr)nullptr); }

    void add(ClockBounds& b, double u, uint64_t mul, int depth, uint64_t den) {
        need(u > 0.0 && u + 0x1p-53 < 1.0 && den && mul && depth >= 0 && depth <= 90, "word endpoint");
        auto inc = [&](long double acc, double v, mpfr_rnd_t toward, mpfr_rnd_t opposite) {
            need(!mpfr_set_d(x, v, MPFR_RNDN), "binary input");
            mpfr_log(y, x, opposite);
            mpfr_neg(y, y, toward);
            mpfr_mul_ui(y, y, mul, toward);
            mpfr_mul_2si(y, y, depth, toward);
            mpfr_div_ui(y, y, den, toward);
            need(!mpfr_set_ld(tmp, acc, MPFR_RNDN), "clock register");
            mpfr_add(y, y, tmp, toward);
            return mpfr_get_ld(y, toward);
        };
        b.lo = inc(b.lo, 1.0 - u, MPFR_RNDD, MPFR_RNDU);
        b.hi = inc(b.hi, 1.0 - u - 0x1p-53, MPFR_RNDU, MPFR_RNDD);
        need(b.lo > 0.0L && b.hi >= b.lo && std::isfinite(b.hi), "clock interval");
    }

    void compare(const ClockBounds& b, double t) {
        auto nxt = [](long double v) { return std::nextafter(v, std::numeric_limits<long double>::infinity()); };
        long double delta = nxt(std::max(std::abs(b.lo - t), std::abs(b.hi - t)));
        err = std::max(err, delta);
        rel = std::max(rel, nxt(delta / b.lo));
    }
};

struct CellIdx {
    int lv;
    I x, y, t;
    auto operator<=>(const CellIdx&) const = default;
};

struct Counts {
    int lv = 0;
    I x = 0, y = 0, t = 0;
    void split(int axis) {
        need(axis >= 0 && axis <= 2 && lv < 90, "dyadic limits");
        I& v = (axis == 0) ? x : (axis == 1 ? y : t);
        need(v > 0 && v < (I(1) << 42), "too deep");
        v *= 2;
        ++lv;
    }
};

inline I coord(double center, double half, I n, I p, I e) {
    need(n > 0 && n <= (I(1) << 43) && half > 0.0, "bin bound");
    I j = I(center / (2.0 * half));
    need(j >= 0 && j < n, "index");
    auto near = [&](double val, I k) {
        I z = fixed(val);
        need(J(z - kFace + 1) * (2 * n) <= J(k) * p &&
             J(z + kFace - 1) * (2 * n) >= J(k) * (p + e), "bin rounding");
    };
    near(center, 2 * j + 1);
    near(half, 1);
    return j;
}

inline I absJ(J v) {
    need(-J(1LL << 60) < v && v < J(1LL << 60), "conversion");
    return I(v < 0 ? -v : v);
}

inline void draw_bound(double a, uint64_t word, double center, double half) {
    J z = J(fixed(a) - fixed(center)) * kMant - (2 * J(word) - kMant) * fixed(half);
    need(absJ(z) <= 8 * I(kMant), "mark not in source interval");
}

struct LedgerAudit : GlobalDirectSource {
    SimTask task;
    const SimResult& result;
    const std::vector<PlacedParticle>& actual;
    const std::vector<double>& times;
    const bool dimer, poly;
    const exact_box::Bounds q;
    const I len;
    const int sign;
    TimeCheck checks;
    exact_box::Angles trig;
    std::vector<Particle> old;
    std::vector<polygon_proof::Pose> placed_polys;
    std::vector<std::vector<int>> buckets;
    std::set<CellIdx> live_cells;
    std::vector<uint8_t> root;
    Counts first, counts;
    ClockBounds clk_bounds;
    double lower = 0.0;
    bool closed_flag = false;
    uint64_t seed_cells = 0, initial_pruned = 0, split_parents = 0, dropped = 0, mixed = 0;
    uint64_t chosen = 0, pre_reject = 0, late_reject = 0, poly_visits = 0;
    std::map<double, ClockBounds> schedule;
    struct Ends { P a, b; I erosion; };
    std::map<std::pair<double, double>, Ends> endpoints;
    std::map<I, polygon_proof::Pose> rotations;

    LedgerAudit(Rng64& m, Rng64& w, const UnionShape& sh, const SimTask& t, const SimResult& r,
                const std::vector<PlacedParticle>& placed, const std::vector<double>& clk)
        : GlobalDirectSource(m, w), task(t), result(r), actual(placed), times(clk),
          dimer(sh.id == "dimer"), poly(sh.id == "arrow"),
          q(dimer ? exact_box::dimer_bound : exact_box::disk_bound),
          len(fixed(t.L)), sign(dimer ? -1 : 1),
          buckets(static_cast<size_t>(t.L * t.L)) {
        need(t.L == int(t.L) && 6 <= t.L && t.L <= 64 && t.init_voxel_dx == 0.25 &&
             sh.theta_period == TWO_PI, "supported audit scope");
        need(2 * outer() + 4 * kPad < len, "self image");
        for (size_t i = 0; i < sh.prims.size(); ++i) {
            const auto& k = sh.prims[i];
            if (poly) {
                const auto& chk = polygon_proof::arrow_base[i];
                need(k.kind == PrimKind::Poly && k.r == 0.0 && k.nv == chk.n, "arrow prim");
                for (int j = 0; j < k.nv; ++j) {
                    auto ok = [](double z, I lo) { return double(lo) <= z * H && z * H < double(lo + 2); };
                    need(ok(k.v[j].x, chk.a[j].x) && ok(k.v[j].y, chk.a[j].y), "arrow vertex enclosure");
                }
            } else {
                auto in = [](double x, I l, I h) { return l <= x * double(H) && x * double(H) <= h; };
                need(k.v[0].y == 0.0 && in(k.r, q.rlo, q.rhi) &&
                     in(k.v[0].x * (i ? 1 : -1), q.alo, q.ahi), "disk/dimer enclosure");
            }
        }
        replay_prefill();
    }

    I outer() const noexcept { return poly ? H : q.ahi + q.rhi; }

    Particle exact_mark(const GlobalOffer& p) {
        if (poly) return {{fixed(p.x), fixed(p.y)}, trig.shift(H, p.t)};
        return trig.particle(q, p.x, p.y, p.t);
    }

    static polygon_proof::Pose convert(const Particle& z) {
        return polygon_proof::rotate(z.center, z.shift);
    }

    static bool polygons(const polygon_proof::Pose& a, const polygon_proof::Pose& b,
                         I x, I y, I dx, I dy, bool possible) noexcept {
        using polygon_proof::edges;
        for (const auto& p : a.pieces) {
            for (const auto& r : b.pieces) {
                if (possible) {
                    if (!edges<-1>(p, r, x, y, dx, dy) && !edges<-1>(r, p, -x, -y, dx, dy)) return true;
                } else {
                    if (edges<1>(p, r, x, y, dx, dy) && edges<1>(r, p, -x, -y, dx, dy)) return true;
                }
            }
        }
        return false;
    }

    bool refine_poly(int a, int b, I x, I y, I t, I hx, I hy, I ht, int d) {
        if (d > 80 || ++poly_visits > 50000000) return false;
        auto it = rotations.find(t);
        if (it == rotations.end()) {
            need(mag(t) < 8 * H, "rot limit");
            auto u = trig.shift(H, double(t) / double(H));
            it = rotations.emplace(t, polygon_proof::rotate({0, 0}, u)).first;
        }
        auto test = [&](int id) {
            const auto& z = placed_polys.at(id);
            return polygons(it->second, z, wrap(z.center.x - x, len), wrap(z.center.y - y, len),
                            hx + ht + kPad + 16, hy + ht + kPad + 16, false);
        };
        if (test(a) || (b >= 0 && test(b))) return true;
        if (std::max({hx, hy, ht}) <= 1) return false;
        if (ht >= std::max(hx, hy)) {
            I u = (ht + 1) / 2;
            return refine_poly(a, b, x, y, t - u, hx, hy, u, d + 1) &&
                   refine_poly(a, b, x, y, t + u, hx, hy, u, d + 1);
        }
        if (hx >= hy) {
            I u = (hx + 1) / 2;
            return refine_poly(a, b, x - u, y, t, u, hy, ht, d + 1) &&
                   refine_poly(a, b, x + u, y, t, u, hy, ht, d + 1);
        }
        I u = (hy + 1) / 2;
        return refine_poly(a, b, x, y - u, t, hx, u, ht, d + 1) &&
               refine_poly(a, b, x, y + u, t, hx, u, ht, d + 1);
    }

    bool poly_mask(int a, int b, const Voxel& v, const GlobalSlab& s) {
        return refine_poly(a, b, fixed(v.xc), fixed(v.yc), fixed(v.tc),
                           fixed(s.hx) + 2 * kFace, fixed(s.hy) + 2 * kFace, fixed(s.ht) + 2 * kFace, 0);
    }

    bool overlap(const Particle& z, const Particle& w, bool lower_flag) {
        I dx = wrap(z.center.x - w.center.x, len);
        I dy = wrap(z.center.y - w.center.y, len);
        if (std::max(mag(dx), mag(dy)) > 2 * (outer() + kPad)) return false;
        if (poly) return polygons(convert(z), convert(w), -dx, -dy, 2 * kPad, 2 * kPad, lower_flag);
        for (int a = sign; a <= 1; a += 2) {
            for (int b = sign; b <= 1; b += 2) {
                P v = z.ball(a), u = w.ball(b);
                I x = wrap(v.x - u.x, len), y = wrap(v.y - u.y, len);
                if (lower_flag ? down(x, y, 2 * kPad) <= sq(2 * q.rhi)
                               : up(x, y, 2 * kPad, 2 * kPad) < sq(2 * q.rlo)) {
                    return true;
                }
            }
        }
        return false;
    }

    void free_mark(const Particle& z) {
        for (const auto& w : old) need(!overlap(z, w, true), "possible overlap on accepted mark");
    }

    void commit(const Particle& z, const GlobalOffer& p, double t) {
        const size_t ix = old.size();
        const auto& o = actual.at(ix);
        need(o.x == p.x && o.y == p.y && o.theta == p.t && times.at(ix) == t, "winner record");
        const int l = int(task.L), cx = int(z.center.x / H), cy = int(z.center.y / H);
        buckets.at(cy * l + cx).push_back(int(ix));
        old.push_back(z);
        if (poly) placed_polys.push_back(convert(z));
    }

    bool prior_blocker(const Particle& z) {
        const int l = int(task.L), cx = int(z.center.x / H), cy = int(z.center.y / H);
        for (int k = 0; k < 25; ++k) {
            auto d = [](int v) { return (v % 2 ? 1 : -1) * ((v + 1) / 2); };
            int i = (cx + d(k % 5) + l) % l;
            int j = (cy + d(k / 5) + l) % l;
            for (int h : buckets[j * l + i]) {
                if (overlap(z, old[h], false)) return true;
            }
        }
        return false;
    }

    void replay_prefill() {
        Rng64 m(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
        Rng64 w(task.seed ^ 0x517CC1B727220A95ULL);
        double t = 0.0;
        ClockBounds v;
        for (uint64_t j = 0; j <= result.prefill_proposals; ++j) {
            const double u = w.uniform01();
            checks.add(v, u, 1, 0, uint64_t(task.L * task.L));
            const double s = t + (-std::log(1.0 - u)) / (task.L * task.L);
            if (j == result.prefill_proposals) {
                need(v.lo > task.tau_prefill && s > task.tau_prefill, "prefill overshoot");
                break;
            }
            need(t < s && v.hi <= task.tau_prefill, "prefill monotonicity");
            t = s;
            auto coord0 = [&](double length) {
                auto bits = m.next_u64() >> 11;
                double x = bits * 0x1p-53 * length;
                draw_bound(x, bits, length / 2, length / 2);
                return x;
            };
            GlobalOffer p{coord0(task.L), coord0(task.L), coord0(TWO_PI), -1};
            Particle z = exact_mark(p);
            if (old.size() < actual.size() && times[old.size()] == t) {
                free_mark(z);
                commit(z, p, t);
                checks.compare(v, t);
            } else {
                need(prior_blocker(z), "unexplained prefill rejection");
                ++pre_reject;
            }
        }
        need(old.size() == actual.size() && old.size() == size_t(result.prefill_accepted), "prefill count");
        for (int j = 0; j < 4; ++j) {
            need(m.s[j] == marks.s[j] && w.s[j] == GlobalDirectSource::times.s[j], "RNG cursor handoff");
        }
    }

    CellIdx identify(const Voxel& v, const GlobalSlab& s, const Counts& c) const {
        return {c.lv, coord(v.xc, s.hx, c.x, len, 0),
                coord(v.yc, s.hy, c.y, len, 0),
                coord(v.tc, s.ht, c.t, exact_box::twopi_floor, 1)};
    }

    size_t offset(const CellIdx& h) const noexcept {
        return (static_cast<size_t>(h.y) * first.x + h.x) * first.t + h.t;
    }

    void begin(const InitialVoxelGrid& g) {
        first = {0, g.nx, g.nx, g.nt};
        counts = first;
        lower = task.tau_prefill;
        clk_bounds = {task.tau_prefill, task.tau_prefill};
        root.assign(static_cast<size_t>(first.x) * first.y * first.t, 0);
        seed_cells = root.size();
    }

    void seeded(const std::vector<Voxel>& live, const GlobalSlab& s, const InitialVoxelGrid&) {
        for (const auto& v : live) {
            auto h = identify(v, s, first);
            need(++root.at(offset(h)) == 1, "double initial cell");
            need(live_cells.insert(h).second, "seed collision");
        }
        for (auto nseen : root) need(nseen == 1, "missing initial cell");
        need(seed_cells == initial_pruned + live.size(), "initial mass balance");
    }

    void split(int, const GlobalClockState& b, const GlobalSlab& s) {
        need(counts.lv == b.level && live_cells.size() == b.live.size(), "split cardinality");
        std::set<CellIdx> next;
        for (const auto& p : b.live) {
            auto h = identify(p, s, counts);
            need(live_cells.erase(h) == 1, "absent parent");
            ++split_parents;
            ++h.lv;
            I& v = (s.axis == 0) ? h.x : (s.axis == 1 ? h.y : h.t);
            v *= 2;
            need(next.insert(h).second, "first child");
            ++v;
            need(next.insert(h).second, "second child");
        }
        need(live_cells.empty(), "lost parent");
        live_cells.swap(next);
        counts.split(s.axis);
    }

    void remove_index(int i, const Voxel& v, const GlobalSlab& s) {
        if (i < 0) {
            const bool whole = s.ht > 1.0;
            Counts c = first;
            if (whole) c.t = 1;
            auto h = identify(v, s, c);
            const int count = whole ? int(first.t) : 1;
            for (int j = 0; j < count; ++j) need(++root.at(offset(h) + j) == 1, "double seed coverage");
            initial_pruned += count;
        } else {
            need(live_cells.erase(identify(v, s, counts)) == 1, "double erase after split");
            ++dropped;
        }
    }

    const Ends& dirs(const Voxel& v, const GlobalSlab& s) {
        auto key = std::make_pair(v.tc, s.ht);
        auto it = endpoints.find(key);
        if (it != endpoints.end()) return it->second;
        I h = fixed(s.ht) + kFace + 1;
        I m = I((J(q.ahi) * h + H - 1) / H);
        I shrink = s.ht < 1.5 ? I((J(m) * h + 2 * H - 1) / (2 * H)) : 2 * q.ahi;
        Ends c{trig.shift(q.alo, v.tc - s.ht), trig.shift(q.alo, v.tc + s.ht), shrink};
        return endpoints.emplace(key, c).first->second;
    }

    void past(int i, int pid) {
        need(pid >= 0 && static_cast<size_t>(pid) < old.size(), "later witness");
        need(times.at(pid) <= (i < 0 ? task.tau_prefill : lower), "reverse witness");
    }

    bool prove(const Voxel& v, const GlobalSlab& s, int pid) {
        const auto& p = old.at(pid);
        const I x = fixed(v.xc), y = fixed(v.yc), hx = fixed(s.hx), hy = fixed(s.hy);
        constexpr I E = kPad + 2 * kFace;
        for (int k = sign; k <= 1; k += 2) {
            P m = p.ball(k);
            I dx = wrap(m.x - x, len), dy = wrap(m.y - y, len);
            if (up(dx, dy, hx + E, hy + E) + sq(q.ahi) < sq(2 * q.rlo)) return true;
        }
        if (!dimer || s.ht > 1.0) return false;
        const auto& e = dirs(v, s);
        I r = 2 * q.rlo - e.erosion;
        constexpr I F = E + 32;
        if (r <= 0) return false;
        for (int k = sign; k <= 1; k += 2) {
            P m = p.ball(k);
            I dx = wrap(m.x - x, len), dy = wrap(m.y - y, len);
            for (int j = sign; j <= 1; j += 2) {
                if (up(dx - j * e.a.x, dy - j * e.a.y, hx + F, hy + F) < sq(r) &&
                    up(dx - j * e.b.x, dy - j * e.b.y, hx + F, hy + F) < sq(r)) {
                    return true;
                }
            }
        }
        return false;
    }

    void removed(int i, const Voxel& v, const GlobalSlab& s, int pid) {
        past(i, pid);
        remove_index(i, v, s);
        need(poly ? poly_mask(pid, -1, v, s) : prove(v, s, pid), "unverified single-owner mask");
    }

    void joint(int i, const Voxel& v, const GlobalSlab& s, const GlobalBallCover::Mix& c) {
        need(c.weight > 0 && c.weight < 1048576 && s.ht < 1.5, "invalid mix weights");
        past(i, c.first);
        past(i, c.second);
        remove_index(i, v, s);
        ++mixed;
        if (poly) {
            need(poly_mask(c.first, c.second, v, s), "unverified polygon joint mask");
            return;
        }
        const auto& e = dirs(v, s);
        const I x = fixed(v.xc), y = fixed(v.yc), hx = fixed(s.hx), hy = fixed(s.hy);
        const I radius = 2 * q.rlo - e.erosion;
        need(dimer && radius > 0, "mix geometry");
        constexpr I E = kPad + 2 * kFace + 32;
        auto corners = [&](int pid) {
            std::array<std::array<J, 8>, 4> out{};
            int row = 0;
            for (int a : {-1, 1}) {
                for (int b : {-1, 1}) {
                    P z = old.at(pid).ball(a);
                    I dx = wrap(z.x - x, len), dy = wrap(z.y - y, len);
                    for (int k = 0; k < 8; ++k) {
                        P r = (k & 1) ? e.b : e.a;
                        out[row][k] = sq(radius) - up(dx - b * r.x + ((k & 2) ? hx : -hx),
                                                      dy - b * r.y + ((k & 4) ? hy : -hy), E, E);
                    }
                    ++row;
                }
            }
            return out;
        };
        auto ca = corners(c.first), cb = corners(c.second);
        for (const auto& f : ca) {
            for (const auto& g : cb) {
                bool ok = true;
                for (int k = 0; k < 8; ++k) {
                    if (c.weight * f[k] + (1048576 - c.weight) * g[k] <= 0) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return;
            }
        }
        throw std::runtime_error("unverified joint mask");
    }

    bool take(int i, GlobalClockState& b, const GlobalSlab& slab, double L, double period) {
        need(!closed_flag && b.key == lower && counts.lv == b.level, "clock cursor");
        const uint64_t m = b.live.size();
        need(live_cells.size() == m && m > 0 && m <= 16000000, "live measure");
        auto rng = marks, w = GlobalDirectSource::times;
        const U range = U(1) << 64;
        uint64_t choice = 0, discard = uint64_t(range % m);
        for (;;) {
            U prod = U(rng.next_u64()) * m;
            if (prod % range >= discard) {
                choice = uint64_t(prod / range);
                break;
            }
        }
        const auto& v = b.live.at(choice);
        need(live_cells.contains(identify(v, slab, counts)), "sampled dead cell");
        checks.add(clk_bounds, w.uniform01(), uint64_t(first.x * first.y * first.t),
                   b.level, uint64_t(L * L) * m);
        need(GlobalDirectSource::take(i, b, slab, L, period), "direct advance");
        draw_bound(b.current.x, rng.next_u64() >> 11, v.xc, slab.hx);
        draw_bound(b.current.y, rng.next_u64() >> 11, v.yc, slab.hy);
        draw_bound(b.current.t, rng.next_u64() >> 11, v.tc, slab.ht);
        for (int j = 0; j < 4; ++j) {
            need(marks.s[j] == rng.s[j] && GlobalDirectSource::times.s[j] == w.s[j], "word count");
        }
        ++chosen;
        lower = b.key;
        return true;
    }

    void published(int, const GlobalClockState& b) {
        free_mark(exact_mark(b.current));
        need(schedule.emplace(b.key, clk_bounds).second, "duplicate numerical time");
        checks.compare(clk_bounds, b.key);
    }

    void decided(int, const GlobalClockState& b, int hit) {
        auto z = exact_mark(b.current);
        if (hit >= 0) {
            need(times.at(hit) < b.key && overlap(z, old.at(hit), false), "missing reject proof");
            ++late_reject;
        } else {
            free_mark(z);
            commit(z, b.current, b.key);
        }
    }

    void closed(int, const GlobalClockState& b) {
        need(!closed_flag && live_cells.empty() && b.live.empty(), "unsound close");
        closed_flag = true;
    }

    void ended(bool cap, size_t live) {
        need(!cap && live == 0 && old.size() == actual.size() && times.size() == old.size(), "complete");
        need(chosen == result.voxel_proposals &&
             late_reject + old.size() - result.prefill_accepted == chosen, "proposal count");
        need(2 * split_parents + seed_cells == initial_pruned + dropped + split_parents, "tree accounting");
        long double prev = task.tau_prefill;
        for (const auto& [t, b] : schedule) {
            need(b.lo > prev, "clock intervals non-overlapping");
            prev = b.hi;
        }
    }
};

void run_single_audit(const UnionShape& sh, double L, uint64_t seed, double tau_prefill, VoxelStrategy st) {
    SimTask task;
    task.label = sh.id;
    task.shape_id = sh.id;
    task.L = L;
    task.seed = seed;
    task.tau_prefill = tau_prefill;
    task.voxel_finish = true;
    task.init_voxel_dx = 0.25;
    task.init_voxel_nt = 32;
    task.max_voxel_levels = 108;
    task.max_active_voxels = 16000000;
    task.dump_poses = true;
    task.verify_overlap = true;
    task.voxel_strategy = st;

    // Run real production run_single_task first to compare bit-for-bit against ledger run
    const SimResult prod = run_single_task(sh, task);
    require(prod.endpoint_status == "voxel_eliminated_fp64" && prod.surviving_voxels == 0 && prod.overlap_pairs == 0,
            "prod saturated for ledger check: " + sh.id);

    // Now run Stage 1 identically + Stage 2 with LedgerAudit hook
    Rng64 rng(task.seed ^ 0xA5A5A5A55A5A5A5AULL);
    Rng64 tau_rng(task.seed ^ 0x517CC1B727220A95ULL);
    std::vector<PlacedParticle> placed;
    std::vector<double> insert_taus;
    TorusCellList grid;
    grid.init(L, sh.r_max, 512);
    InitialVoxelGrid initial(sh, task);
    auto center_guard = [&](int level) {
        return (4.0 + level) * std::numeric_limits<double>::epsilon() * (4.0 * L + 4.0 * TWO_PI * sh.r_core_max);
    };
    double mask_at = task.voxel_finish && initial.can_cache() && task.tau_prefill * sh.area >= 128
                   ? 32.0 / sh.area : std::numeric_limits<double>::infinity();
    RotatedTemplate probe_tpl;
    if (sh.is_centered_disk) build_rotated_template(sh, 1.0, 0.0, probe_tpl);

    uint64_t props = 0;
    double tau_phys = 0.0;
    while (true) {
        double u_exp = std::max(1e-16, 1.0 - tau_rng.uniform01());
        double dt_arr = -std::log(u_exp) / (L * L);
        if (tau_phys + dt_arr > task.tau_prefill) { tau_phys = task.tau_prefill; break; }
        tau_phys += dt_arr;
        ++props;
        double x = rng.uniform01() * L;
        double y = rng.uniform01() * L;
        double th = rng.uniform01() * sh.theta_period;
        double ct = 1.0, st_v = 0.0;
        if (tau_phys >= mask_at) {
            initial.scan(sh, grid, placed, center_guard(0), nullptr);
            mask_at = std::numeric_limits<double>::infinity();
        }
        if (initial.excludes(x, y, th)) continue;
        bool built = sh.is_centered_disk;
        if (grid.find_overlap_lazy(sh, placed, probe_tpl, x, y, th, ct, st_v, built) == -1) {
            if (!built) { ct = std::cos(th); st_v = std::sin(th); build_rotated_template(sh, ct, st_v, probe_tpl); }
            PlacedParticle pp;
            pp.x = x; pp.y = y; pp.theta = th; pp.ct = ct; pp.st = st_v; pp.rot_tpl = probe_tpl;
            grid.insert(static_cast<int>(placed.size()), x, y);
            placed.push_back(std::move(pp));
            insert_taus.push_back(tau_phys);
        }
    }
    SimResult res;
    res.prefill_accepted = static_cast<int>(placed.size());
    res.prefill_proposals = props;
    LedgerAudit auditor(rng, tau_rng, sh, task, res, placed, insert_taus);
    run_global_clock_dispatch(st, sh, task, res, initial, grid, placed, insert_taus, auditor);
    require(res.final_accepted == prod.final_accepted &&
            res.voxel_proposals == prod.voxel_proposals &&
            res.final_voxel_level == prod.final_voxel_level &&
            placed.size() == prod.poses.size(),
            "ledger audit bit-identity with production run");
    for (size_t i = 0; i < placed.size(); ++i) {
        require(bit_same(placed[i].x, prod.poses[i][0]) &&
                bit_same(placed[i].y, prod.poses[i][1]) &&
                bit_same(placed[i].theta, prod.poses[i][2]) &&
                bit_same(insert_taus[i], prod.arrival_taus[i]),
                "ledger pose/time exact match with prod");
    }
}

void run_tests() {
    std::cout << "=== [2] Cell-by-Cell Independent Integer + MPFR Ledger Audit ===\n";
    auto disk = compile_shape_from_naive(naive_rsa::make_unit_disk());
    auto dimer = compile_shape_from_naive(naive_rsa::make_unit_dimer());
    auto arrow = compile_shape_from_naive(naive_rsa::make_nonconvex_arrow());

    const std::array<VoxelStrategy, 3> strats = {
        VoxelStrategy::GlobalClock, VoxelStrategy::IndexedClock, VoxelStrategy::SingleOwnerClock
    };
    for (VoxelStrategy st : strats) {
        run_single_audit(disk,  16.0, 24236000ULL, 32.0, st);
        run_single_audit(disk,  16.0, 24236001ULL, 1024.0, st);
        run_single_audit(dimer, 16.0, 24236000ULL, 32.0, st);
        run_single_audit(dimer, 16.0, 24236014ULL, 32.0, st); // Known tight-slit seed
        run_single_audit(dimer, 16.0, 24236001ULL, 1024.0, st);
        run_single_audit(arrow, 16.0, 24236000ULL, 32.0, st);
        run_single_audit(arrow, 16.0, 24236001ULL, 1024.0, st);
        std::cout << "  [PASS] Cell-by-cell integer+MPFR audit (" << voxel_strategy_name(st)
                  << ": disk/dimer[incl. slit 24236014]/arrow x tau={32,1024})\n";
    }
}

} // namespace ledger_verify

// ============================================================================
// Part 3: Periodic Seams, Tiny Voids, Resource Caps, Fallback, ActiveIndex
// ============================================================================
void test_edge_cases_and_fallbacks() {
    std::cout << "=== [3] Periodic Seams, Tiny Voids, Resource Caps, Fallback, ActiveIndex ===\n";
    auto disk = compile_shape_from_naive(naive_rsa::make_unit_disk());
    auto dimer = compile_shape_from_naive(naive_rsa::make_unit_dimer());
    auto arrow = compile_shape_from_naive(naive_rsa::make_nonconvex_arrow());

    // 3a. Cross-periodic seam cell-by-cell soundness: particles placed directly on x=0/L, y=0/L, corner (0,0)
    for (const auto* shp : {&disk, &dimer, &arrow}) {
        const UnionShape& sh = *shp;
        const double L = 16.0;
        TorusCellList grid;
        grid.init(L, sh.r_max, 16);
        std::vector<PlacedParticle> placed;
        std::vector<double> times;
        const std::array<std::array<double, 3>, 4> seam_poses = {{
            {0.03, 0.04, 0.31},
            {L - 0.04, 0.05, 1.42},
            {0.06, L - 0.03, 2.53},
            {L - 0.05, L - 0.04, 4.17},
        }};
        for (size_t k = 0; k < seam_poses.size(); ++k) {
            PlacedParticle pp;
            pp.x = seam_poses[k][0]; pp.y = seam_poses[k][1]; pp.theta = seam_poses[k][2];
            pp.ct = std::cos(pp.theta); pp.st = std::sin(pp.theta);
            build_rotated_template(sh, pp.ct, pp.st, pp.rot_tpl);
            // Verify pairwise disjointness of seam setup; skip if overlapping
            if (grid.find_overlap(sh, placed, pp.rot_tpl, pp.x, pp.y) == -1) {
                grid.insert(static_cast<int>(placed.size()), pp.x, pp.y);
                placed.push_back(std::move(pp));
                times.push_back(0.1 * (k + 1));
            }
        }
        SimTask task;
        task.L = L; task.tau_prefill = 1.0; task.init_voxel_dx = 0.25; task.init_voxel_nt = 32;
        InitialVoxelGrid init_g(sh, task);
        GlobalClockTables table(sh, task, init_g);
        table.prepare(0);
        GlobalBallCover cover(sh, grid, placed, task);
        std::vector<Voxel> live;
        struct SeamCheck : GlobalNullHooks {
            const UnionShape& sh;
            const TorusCellList& grid;
            const std::vector<PlacedParticle>& placed;
            uint64_t checked_pruned = 0;
            void removed(int, const Voxel& v, const GlobalSlab& s, int pid) {
                // Verify 8 voxel corners + center are ALL strictly blocked by `pid`!
                require(pid >= 0 && static_cast<size_t>(pid) < placed.size(), "seam witness valid");
                const auto& o = placed[pid];
                RotatedTemplate probe;
                auto test_pt = [&](double x, double y, double t) {
                    if (x < 0.0) x += grid.L; else if (x >= grid.L) x -= grid.L;
                    if (y < 0.0) y += grid.L; else if (y >= grid.L) y -= grid.L;
                    if (t < 0.0) t += TWO_PI; else if (t >= TWO_PI) t -= TWO_PI;
                    build_rotated_template(sh, std::cos(t), std::sin(t), probe);
                    double dx = grid.min_img(o.x, x), dy = grid.min_img(o.y, y);
                    require(shapes_overlap(sh, probe, o, {{dx, dy}, {x, y}, &o, grid.L}),
                            "seam pruned corner must strictly overlap witness");
                };
                test_pt(v.xc, v.yc, v.tc);
                for (int sx : {-1, 1}) for (int sy : {-1, 1}) for (int st : {-1, 1}) {
                    test_pt(v.xc + sx * s.hx, v.yc + sy * s.hy, v.tc + st * s.ht);
                }
                ++checked_pruned;
            }
        } chk{{}, sh, grid, placed, 0};
        cover.seed(table, live, chk);
        require(chk.checked_pruned > 0, "seam seed pruned cells for " + sh.id);
    }
    std::cout << "  [PASS] Cross-periodic seam cell-by-cell corner verification (disk, dimer, arrow)\n";

    // 3b. Micro-void soundness: known micro-void of width delta in {1e-4, 1e-6, 1e-8}
    //     straddling periodic seam x=0/L MUST NEVER be eliminated by SupportScan, BallCover, or ActiveIndex!
    {
        const double L = 12.0;
        const double R = disk.prims[0].r;
        const double D = 2.0 * R;
        for (double delta : {1e-4, 1e-6, 1e-8}) {
            // Place 4 disks surrounding witness w = (0.01, 4.0) across the x=0/L seam
            // at exact distance D + delta along +-x and +-y!
            const double wx = 0.01, wy = 4.0;
            const std::array<std::pair<double, double>, 4> centers = {{
                {std::fmod(wx + D + delta + L, L), wy},
                {std::fmod(wx - D - delta + L, L), wy},
                {wx, wy + D + delta},
                {wx, wy - D - delta},
            }};
            TorusCellList grid;
            grid.init(L, disk.r_max, 16);
            std::vector<PlacedParticle> placed;
            std::vector<double> times;
            for (size_t k = 0; k < centers.size(); ++k) {
                PlacedParticle pp;
                pp.x = centers[k].first; pp.y = centers[k].second; pp.theta = 0.0;
                pp.ct = 1.0; pp.st = 0.0;
                build_rotated_template(disk, 1.0, 0.0, pp.rot_tpl);
                grid.insert(static_cast<int>(placed.size()), pp.x, pp.y);
                placed.push_back(std::move(pp));
                times.push_back(0.1 * (k + 1));
            }
            // Confirm witness is genuinely feasible!
            RotatedTemplate wprobe;
            build_rotated_template(disk, 1.0, 0.0, wprobe);
            require(grid.find_overlap(disk, placed, wprobe, wx, wy) == -1, "tiny void witness feasible");

            // Check that BallCover NEVER eliminates the cell containing (wx, wy) across 30 refinements!
            SimTask task;
            task.L = L; task.tau_prefill = 1.0; task.init_voxel_dx = 0.25; task.init_voxel_nt = 32;
            InitialVoxelGrid init_g(disk, task);
            GlobalClockTables table(disk, task, init_g);
            table.prepare(0);
            GlobalBallCover cover(disk, grid, placed, task);
            GlobalNullHooks nh;
            std::vector<Voxel> live;
            cover.seed(table, live, nh);
            auto contains_witness = [&](const std::vector<Voxel>& cells, const GlobalSlab& s) {
                for (const auto& v : cells) {
                    if (std::abs(v.xc - wx) <= s.hx + 1e-15 && std::abs(v.yc - wy) <= s.hy + 1e-15)
                        return true;
                }
                return false;
            };
            require(contains_witness(live, table.slab[0]), "tiny void survives initial seed");
            // Keep subdividing the voxel containing (wx, wy) down 36 levels (~1e-6 -> 1e-11)
            std::vector<Voxel> cur;
            for (const auto& v : live) {
                if (std::abs(v.xc - wx) <= table.slab[0].hx + 1e-15 &&
                    std::abs(v.yc - wy) <= table.slab[0].hy + 1e-15) {
                    cur.push_back(v);
                }
            }
            std::vector<int> nbs;
            for (int lv = 0; lv < 36; ++lv) {
                table.prepare(lv + 1);
                const auto& d = table.slab[lv];
                const auto& q = table.slab[lv + 1];
                std::vector<Voxel> next;
                for (const auto& v : cur) {
                    cover.gather(v.xc, v.yc, d.reach, nbs);
                    for (int sgn : {-1, 1}) {
                        Voxel ch = v;
                        if (d.axis == 0) ch.xc += sgn * q.hx;
                        if (d.axis == 1) ch.yc += sgn * q.hy;
                        if (cover.child(ch, q, ch.xc - v.xc, ch.yc - v.yc) < 0) next.push_back(ch);
                    }
                }
                require(contains_witness(next, q), "tiny void survives level " + std::to_string(lv + 1));
                cur.swap(next);
            }
        }
        // Also test tiny void for rotating nonconvex arrow (2 arrows almost touching witness tip-to-tip!)
        {
            const double L = 16.0;
            const double x_tip = arrow.prims[0].v[0].x;
            const double y_tip = arrow.prims[0].v[0].y;
            const double wx = 0.05, wy = 5.0, wt = 0.0;
            const double delta = 1e-5;
            // Place two inverted arrows above and below witness at separation delta
            TorusCellList grid;
            grid.init(L, arrow.r_max, 8);
            std::vector<PlacedParticle> placed;
            auto add_p = [&](double x, double y, double th) {
                PlacedParticle pp;
                pp.x = std::fmod(x + L, L); pp.y = std::fmod(y + L, L); pp.theta = th;
                pp.ct = std::cos(th); pp.st = std::sin(th);
                build_rotated_template(arrow, pp.ct, pp.st, pp.rot_tpl);
                grid.insert(static_cast<int>(placed.size()), pp.x, pp.y);
                placed.push_back(std::move(pp));
            };
            add_p(wx + 2.0 * x_tip, wy + 2.0 * y_tip + delta, PI);
            add_p(wx - 2.0 * x_tip, wy - 2.0 * y_tip - delta, PI);
            RotatedTemplate wprobe;
            build_rotated_template(arrow, std::cos(wt), std::sin(wt), wprobe);
            require(grid.find_overlap(arrow, placed, wprobe, wx, wy) == -1, "arrow tiny void feasible");
            SimTask task;
            task.L = L; task.tau_prefill = 1.0; task.init_voxel_dx = 0.25; task.init_voxel_nt = 32;
            InitialVoxelGrid init_g(arrow, task);
            GlobalClockTables table(arrow, task, init_g);
            table.prepare(0);
            GlobalBallCover cover(arrow, grid, placed, task);
            GlobalNullHooks nh;
            std::vector<Voxel> live;
            cover.seed(table, live, nh);
            bool found = false;
            for (const auto& v : live) {
                if (std::abs(v.xc - wx) <= table.slab[0].hx + 1e-15 &&
                    std::abs(v.yc - wy) <= table.slab[0].hy + 1e-15 &&
                    std::abs(v.tc - wt) <= table.slab[0].ht + 1e-15) {
                    found = true;
                    break;
                }
            }
            require(found, "arrow tiny void survives SupportScan");
        }
        std::cout << "  [PASS] Tiny voids (1e-4, 1e-6, 1e-8 across periodic seam + arrow SupportScan)\n";
    }

    // 3c. Resource-limit truncation: exact chronological prefix match + honest voxel_incomplete
    for (const auto* shp : {&disk, &dimer, &arrow}) {
        const UnionShape& sh = *shp;
        for (VoxelStrategy st : {VoxelStrategy::GlobalClock, VoxelStrategy::IndexedClock, VoxelStrategy::SingleOwnerClock}) {
            SimTask full;
            full.label = sh.id; full.shape_id = sh.id; full.L = 16.0; full.seed = 24236000ULL;
            full.tau_prefill = 32.0; full.voxel_finish = true; full.dump_poses = true;
            full.verify_overlap = true; full.voxel_strategy = st;
            const SimResult ref = run_single_task(sh, full);
            require(ref.endpoint_status == "voxel_eliminated_fp64" && ref.overlap_pairs == 0, "cap ref ok");

            // Level caps
            for (int lv_cap : {0, 1, 2, 5}) {
                if (lv_cap >= ref.final_voxel_level) continue;
                SimTask t = full;
                t.max_voxel_levels = lv_cap;
                const SimResult r = run_single_task(sh, t);
                require(r.endpoint_status == "voxel_incomplete" && r.surviving_voxels > 0 &&
                        r.residual_voxel_fraction > 0.0 && r.overlap_pairs == 0 &&
                        r.final_voxel_level == lv_cap && r.final_accepted <= ref.final_accepted,
                        "level cap incomplete semantics");
                for (size_t k = 0; k < r.poses.size(); ++k) {
                    require(bit_same(r.poses[k][0], ref.poses[k][0]) &&
                            bit_same(r.poses[k][1], ref.poses[k][1]) &&
                            bit_same(r.poses[k][2], ref.poses[k][2]) &&
                            bit_same(r.arrival_taus[k], ref.arrival_taus[k]),
                            "level cap exact chronological prefix");
                }
            }
            // Active-voxel caps
            for (size_t vox_cap : {size_t{1}, size_t{20}, size_t{200}}) {
                if (vox_cap >= ref.peak_voxels) continue;
                SimTask t = full;
                t.max_active_voxels = vox_cap;
                const SimResult r = run_single_task(sh, t);
                require(r.endpoint_status == "voxel_incomplete" && r.surviving_voxels > 0 &&
                        r.residual_voxel_fraction > 0.0 && r.overlap_pairs == 0 &&
                        r.final_accepted <= ref.final_accepted,
                        "voxel cap incomplete semantics");
                for (size_t k = 0; k < r.poses.size(); ++k) {
                    require(bit_same(r.poses[k][0], ref.poses[k][0]) &&
                            bit_same(r.poses[k][1], ref.poses[k][1]) &&
                            bit_same(r.poses[k][2], ref.poses[k][2]) &&
                            bit_same(r.arrival_taus[k], ref.arrival_taus[k]),
                            "voxel cap exact chronological prefix");
                }
            }
        }
    }
    std::cout << "  [PASS] Resource-limit truncation (level caps & active-voxel caps preserve exact prefix)\n";

    // 3d. Unresolved event time honesty
    {
        Rng64 m(1), w(2);
        GlobalDirectSource src(m, w);
        GlobalClockState st;
        st.key = 1e308;
        require(!src.advance(st, 1e-10) && src.has_unresolved_time(), "overflowing clock flagged unresolved");
        GlobalDirectSource src2(m, w);
        st.key = 1e20;
        require(!src2.advance(st, 1e10) && src2.has_unresolved_time(), "absorbed clock increment flagged unresolved");
        std::cout << "  [PASS] Unresolved event time honesty (overflow & FP absorption caught)\n";
    }

    // 3e. Automatic fallback for inapplicable shapes/boxes -> exact bit-identity with Standard + honest metadata
    {
        auto check_fallback = [&](const UnionShape& sh, double L, const std::string& tag,
                                  const std::string& expected_reason) {
            SimTask t;
            t.label = tag; t.shape_id = sh.id; t.L = L; t.seed = 42; t.tau_prefill = 16.0;
            t.voxel_finish = true; t.dump_poses = true; t.verify_overlap = true;
            t.voxel_strategy = VoxelStrategy::Standard;
            const SimResult r_leg = run_single_task(sh, t);
            require(r_leg.requested_voxel_strategy == "standard" &&
                    r_leg.actual_voxel_strategy == "standard" &&
                    !r_leg.voxel_strategy_fallback &&
                    r_leg.voxel_strategy_fallback_reason.empty(),
                    "standard strategy metadata for " + tag);
            for (VoxelStrategy st : {VoxelStrategy::GlobalClock, VoxelStrategy::IndexedClock, VoxelStrategy::SingleOwnerClock}) {
                t.voxel_strategy = st;
                const SimResult r_gc = run_single_task(sh, t);
                require(r_gc.endpoint_status == r_leg.endpoint_status &&
                        r_gc.final_accepted == r_leg.final_accepted &&
                        r_gc.voxel_proposals == r_leg.voxel_proposals &&
                        r_gc.overlap_pairs == 0 &&
                        r_gc.poses == r_leg.poses && r_gc.arrival_taus == r_leg.arrival_taus &&
                        r_gc.requested_voxel_strategy == voxel_strategy_name(st) &&
                        r_gc.actual_voxel_strategy == "standard" &&
                        r_gc.voxel_strategy_fallback &&
                        r_gc.voxel_strategy_fallback_reason == expected_reason,
                        "fallback bit-identical to standard with exact reason for " + tag);
            }
        };
        // Tiny box (!use_grid): dimer at L=1.25
        check_fallback(dimer, 1.25, "tiny_box_dimer_L1.25", "no_spatial_grid");
        // Small box (nc == 3 < 4): arrow at L=6.0
        check_fallback(arrow, 6.0, "small_box_arrow_L6_nc3", "grid_nc_lt_4");
        // Folded symmetry (theta_period = PI != 2*PI)
        UnionShape folded_dimer;
        folded_dimer.id = "dimer_c2";
        for (double x : {-0.6, 0.6}) {
            Primitive p; p.kind = PrimKind::Disk; p.nv = 1; p.v[0] = {x, 0.0}; p.r = 1.0;
            folded_dimer.prims.push_back(p);
        }
        folded_dimer.compile(true, 0.0, PI);
        require(folded_dimer.theta_period == PI, "folded dimer has PI period");
        check_fallback(folded_dimer, 12.0, "folded_symmetry_dimer_C2", "folded_theta_period");

        // Prefill-only task (!voxel_finish) reports actual_voxel_strategy == "none"
        {
            SimTask tp;
            tp.label = "prefill_only"; tp.shape_id = disk.id; tp.L = 12.0; tp.seed = 42;
            tp.tau_prefill = 16.0; tp.voxel_finish = false; tp.voxel_strategy = VoxelStrategy::GlobalClock;
            const SimResult rp = run_single_task(disk, tp);
            require(rp.endpoint_status == "rejection_stall" &&
                    rp.requested_voxel_strategy == "global" &&
                    rp.actual_voxel_strategy == "none" &&
                    !rp.voxel_strategy_fallback,
                    "prefill-only strategy metadata");
        }

        // Rounded spheropolygon (r > 0) and >64 primitives (72 disks): valid in global clock via fallback paths
        UnionShape spoly;
        spoly.id = "rounded_tri";
        {
            Primitive p; p.kind = PrimKind::Poly; p.nv = 3; p.r = 0.2;
            p.v[0] = {0.0, 0.0}; p.v[1] = {1.5, 0.0}; p.v[2] = {0.4, 1.1};
            spoly.prims.push_back(p);
            spoly.compile(true);
        }
        SimTask ts;
        ts.label = "rtri"; ts.shape_id = spoly.id; ts.L = 12.0; ts.seed = 11; ts.tau_prefill = 16.0;
        ts.voxel_strategy = VoxelStrategy::GlobalClock;
        const SimResult r_rtri = run_single_task(spoly, ts);
        require(r_rtri.endpoint_status == "voxel_eliminated_fp64" && r_rtri.overlap_pairs == 0 &&
                r_rtri.requested_voxel_strategy == "global" &&
                r_rtri.actual_voxel_strategy == "global" &&
                !r_rtri.voxel_strategy_fallback,
                "rounded spheropolygon global clock");

        UnionShape ring72;
        ring72.id = "ring72";
        for (int k = 0; k < 72; ++k) {
            double ang = TWO_PI * k / 72.0;
            Primitive p; p.kind = PrimKind::Disk; p.nv = 1;
            p.v[0] = {std::cos(ang), std::sin(ang)}; p.r = 0.15;
            ring72.prims.push_back(p);
        }
        ring72.compile(true);
        ts.label = "ring72"; ts.shape_id = ring72.id; ts.L = 12.0; ts.seed = 11; ts.tau_prefill = 16.0;
        const SimResult r_r72 = run_single_task(ring72, ts);
        require(r_r72.endpoint_status == "voxel_eliminated_fp64" && r_r72.overlap_pairs == 0,
                ">64 primitive shape global clock fallback cover");
        std::cout << "  [PASS] Inapplicable shape/box fallback (tiny box, nc<4, C2 fold, rounded poly, >64 prims)\n";
    }

    // 3f. GlobalActiveIndex linked-list bijection stress test (50,000 deletions)
    {
        TorusCellList grid;
        grid.init(16.0, 0.69, 256);
        GlobalActiveIndex idx(grid);
        std::vector<Voxel> cells;
        std::mt19937_64 gen(1234567);
        std::uniform_real_distribution<double> uL(0.0, 16.0);
        for (int k = 0; k < 50000; ++k) cells.push_back({uL(gen), uL(gen), 0.1});
        idx.prepare(cells);
        auto check_invariants = [&]() {
            require(idx.links.size() == cells.size(), "index size match");
            std::vector<int> seen(cells.size(), 0);
            size_t total = 0;
            for (int b = 0; b < grid.nc * grid.nc; ++b) {
                int prev = -b - 1;
                for (int j = idx.first[b]; j >= 0; j = idx.links[j].next) {
                    require(j < static_cast<int>(cells.size()), "index range");
                    require(idx.links[j].prev == prev, "prev link match");
                    require(idx.bin(cells[j].yc) * grid.nc + idx.bin(cells[j].xc) == b, "bucket match");
                    require(++seen[j] == 1, "unique visit");
                    prev = j;
                    ++total;
                }
            }
            require(total == cells.size(), "all items linked");
        };
        check_invariants();
        for (int round = 0; round < 50; ++round) {
            for (int d = 0; d < 1000 && !cells.empty(); ++d) {
                int j = static_cast<int>(gen() % cells.size());
                // Also explicitly test last and second-to-last elements
                if (d % 7 == 0) j = static_cast<int>(cells.size() - 1);
                if (d % 11 == 0 && cells.size() >= 2) j = static_cast<int>(cells.size() - 2);
                int next_before = idx.links[j].next;
                int last_before = static_cast<int>(cells.size() - 1);
                int ret = idx.remove(cells, j);
                require(ret == (next_before == last_before ? j : next_before), "remove return pointer");
            }
            if (round % 10 == 0 || cells.empty()) check_invariants();
        }
        require(cells.empty(), "all 50000 items cleanly unlinked");
        std::cout << "  [PASS] GlobalActiveIndex bijection stress test (50,000 removals)\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") quick = true;
    }
    tape_verify::run_tests(quick);
    ledger_verify::run_tests();
    test_edge_cases_and_fallbacks();
    std::cout << "ALL GLOBAL-CLOCK VERIFICATION TESTS PASSED (" << g_pass << " assertions)\n";
    return 0;
}
