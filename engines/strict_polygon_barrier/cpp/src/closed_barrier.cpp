#include "strict_barrier/closed_barrier.hpp"

#include <algorithm>
#include <atomic>
#include <omp.h>
#include <stdexcept>
#include <unordered_map>

namespace strict_barrier {

namespace {

mpq_class polygon_area2_exact(const Polygon& pts) {
    if (pts.size() < 3) return 0;
    mpq_class acc = 0;
    size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const QPoint& p = pts[i];
        const QPoint& q = pts[(i + 1) % n];
        acc += p.x * q.y - q.x * p.y;
    }
    return acc;
}

Polygon clip_convex_halfplane_exact(
    const Polygon& poly_pts,
    const mpq_class& nx,
    const mpq_class& ny,
    const mpq_class& rhs,
    bool keep_leq) {
    if (poly_pts.size() < 3) return {};
    auto val = [&](const QPoint& pt) -> mpq_class {
        mpq_class d = nx * pt.x + ny * pt.y - rhs;
        return keep_leq ? -d : d;
    };

    Polygon out;
    size_t n = poly_pts.size();
    out.reserve(n + 2);
    for (size_t i = 0; i < n; ++i) {
        const QPoint& a = poly_pts[i];
        const QPoint& b = poly_pts[(i + 1) % n];
        mpq_class va = val(a);
        mpq_class vb = val(b);
        bool ina = (va >= 0);
        bool inb = (vb >= 0);
        if (ina && inb) {
            out.push_back(b);
        } else if (ina && !inb) {
            mpq_class t = va / (va - vb);
            out.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
        } else if (!ina && inb) {
            mpq_class t = va / (va - vb);
            out.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
            out.push_back(b);
        }
    }

    Polygon dedup;
    dedup.reserve(out.size());
    for (const auto& p : out) {
        if (dedup.empty() || !(p == dedup.back())) dedup.push_back(p);
    }
    if (dedup.size() > 1 && dedup.front() == dedup.back()) dedup.pop_back();
    if (dedup.size() < 3 || polygon_area2_exact(dedup) <= 0) return {};
    return dedup;
}

std::vector<Polygon> subtract_minkowski_at_t_exact(
    const mpq_class& x0,
    const mpq_class& x1,
    const mpq_class& y0,
    const mpq_class& y1,
    const std::vector<const Image*>& active_imgs,
    int branch,
    const mpq_class& t_val) {
    std::vector<Polygon> pieces = {
        {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}},
    };
    mpq_class den = 1 + t_val * t_val;
    mpq_class c = mpq_class(branch) * (1 - t_val * t_val) / den;
    mpq_class s = mpq_class(branch) * (2 * t_val) / den;

    for (const Image* img : active_imgs) {
        std::vector<QPoint> rot_q;
        rot_q.reserve(img->q.size());
        for (const auto& u : img->q) {
            rot_q.push_back({c * u.x - s * u.y, s * u.x + c * u.y});
        }
        std::vector<QPoint> m_pts;
        m_pts.reserve(img->a.size() * rot_q.size());
        for (const auto& a : img->a) {
            for (const auto& q : rot_q) {
                m_pts.push_back({a.x - q.x, a.y - q.y});
            }
        }
        Polygon m_hull = convex_hull(std::move(m_pts));

        std::vector<Polygon> next_pieces;
        size_t m_sz = m_hull.size();
        for (const auto& piece : pieces) {
            Polygon rem = piece;
            for (size_t e = 0; e < m_sz; ++e) {
                if (rem.empty()) break;
                const QPoint& p = m_hull[e];
                const QPoint& q = m_hull[(e + 1) % m_sz];
                mpq_class nx = q.y - p.y;
                mpq_class ny = p.x - q.x;
                mpq_class rhs = nx * p.x + ny * p.y;
                Polygon outside = clip_convex_halfplane_exact(rem, nx, ny, rhs, false);
                if (!outside.empty()) next_pieces.push_back(std::move(outside));
                rem = clip_convex_halfplane_exact(rem, nx, ny, rhs, true);
            }
        }
        pieces = std::move(next_pieces);
        if (pieces.empty()) return {};
    }
    return pieces;
}

bool point_strictly_free_active(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const mpq_class& x,
    const mpq_class& y,
    const mpq_class& t,
    mpfr_t tmp) {
    DInterval dx = DInterval::from_mpq(x, tmp);
    DInterval dy = DInterval::from_mpq(y, tmp);
    DInterval dt = DInterval::from_mpq(t, tmp);
    for (int ok : active_owners) {
        const auto& img = world.images[static_cast<size_t>(tchart.owners[static_cast<size_t>(ok)].global_idx)];
        if (owner_blocks_point<true>(world, img, x, y, t, dx, dy, dt)) return false;
    }
    return true;
}

std::vector<int> dedup_monic_sqfree_pids(const std::vector<int>& all_pids, SturmCache& sc) {
    std::vector<int> out;
    std::unordered_map<ZPoly, bool, ZPolyHash> seen;
    out.reserve(all_pids.size());
    for (int pid : all_pids) {
        const ZPoly& zp = sc.polys[static_cast<size_t>(pid)];
        if (zp.degree() <= 0) continue;
        ZPoly sf = zp.square_free_part(false);
        if (sf.degree() <= 0) continue;
        if (seen.emplace(sf, true).second) {
            out.push_back(sc.intern(sf));
        }
    }
    return out;
}

enum class IntervalRootKind : uint8_t { Empty = 0, Single = 1, Multi = 2 };

struct IntervalRootInfo {
    IntervalRootKind kind = IntervalRootKind::Empty;
    ZPoly common;
    std::vector<int> active_sf_pids;
};

IntervalRootInfo interval_root_status_cpp(
    const std::vector<int>& sf_pids,
    const mpq_class& l,
    const mpq_class& r,
    SturmCache& sc) {
    IntervalRootInfo info;
    bool has_multi = false;
    DInterval dt{DInterval::from_mpq(l, sc.tmp).lo, DInterval::from_mpq(r, sc.tmp).hi};

    for (int pid : sf_pids) {
        if (sc.strict_sign(pid, l, r, dt) != 0) continue;
        auto ed = sc.endpoint_data(pid, l, r);
        if (ed.roots > 0) {
            info.active_sf_pids.push_back(pid);
            if (ed.roots > 1) has_multi = true;
        }
    }
    if (info.active_sf_pids.empty()) {
        info.kind = IntervalRootKind::Empty;
        return info;
    }
    if (has_multi) {
        info.kind = IntervalRootKind::Multi;
        return info;
    }
    bool has_common = false;
    ZPoly common;
    for (int pid : info.active_sf_pids) {
        const ZPoly& sf = sc.polys[static_cast<size_t>(pid)];
        if (!has_common) {
            common = sf;
            has_common = true;
        } else {
            common = ZPoly::gcd(common, sf);
            if (common.degree() <= 0) {
                info.kind = IntervalRootKind::Multi;
                return info;
            }
        }
    }
    if (SturmCache::side_sign(common, l, 1) == SturmCache::side_sign(common, r, -1)) {
        info.kind = IntervalRootKind::Multi;
        return info;
    }
    info.kind = IntervalRootKind::Single;
    info.common = std::move(common);
    return info;
}

struct OpenSector {
    mpq_class sa, sb;
    std::vector<mpq_class> samples;
};

std::vector<OpenSector> partition_open_sectors_cpp(
    const std::vector<int>& sf_pids,
    const mpq_class& lo,
    const mpq_class& hi,
    SturmCache& sc) {
    std::vector<int> root_pids;
    root_pids.reserve(sf_pids.size());
    DInterval d_all{DInterval::from_mpq(lo, sc.tmp).lo, DInterval::from_mpq(hi, sc.tmp).hi};
    for (int pid : sf_pids) {
        if (sc.strict_sign(pid, lo, hi, d_all) == 0 && sc.endpoint_data(pid, lo, hi).roots > 0) {
            root_pids.push_back(pid);
        }
    }

    std::vector<OpenSector> sectors;
    struct StackItem {
        mpq_class l, r;
        std::vector<int> act;
    };
    std::vector<StackItem> stack;
    stack.push_back({lo, hi, std::move(root_pids)});

    while (!stack.empty()) {
        StackItem cur = std::move(stack.back());
        stack.pop_back();
        IntervalRootInfo info = interval_root_status_cpp(cur.act, cur.l, cur.r, sc);
        if (info.kind == IntervalRootKind::Multi) {
            mpq_class mid = (cur.l + cur.r) / 2;
            stack.push_back({mid, cur.r, info.active_sf_pids});
            stack.push_back({cur.l, mid, std::move(info.active_sf_pids)});
            continue;
        }
        if (info.kind == IntervalRootKind::Empty) {
            sectors.push_back({cur.l, cur.r, {(cur.l + cur.r) / 2}});
            continue;
        }

        // Single common interior root in (l, r): isolate tl and tr
        int cpid = sc.intern(info.common);
        const auto& seq = sc.get_sturm(cpid);
        mpq_class tl = (cur.l + cur.r) / 2;
        bool has_exact_root = false;
        mpq_class exact_root;
        bool ok_l = false;
        for (int it = 0; it < 128; ++it) {
            int sm = info.common.eval_sgn_mpq(tl);
            if (sm == 0) {
                has_exact_root = true;
                exact_root = tl;
                ok_l = true;
                break;
            }
            if (SturmCache::count_roots(seq, cur.l, tl) == 0) {
                ok_l = true;
                break;
            }
            tl = (cur.l + tl) / 2;
        }
        if (!ok_l) throw std::runtime_error("failed to isolate left sample before single root");
        if (has_exact_root) {
            sectors.push_back({cur.l, exact_root, {(cur.l + exact_root) / 2}});
            sectors.push_back({exact_root, cur.r, {(exact_root + cur.r) / 2}});
            continue;
        }

        mpq_class tr = (cur.l + cur.r) / 2;
        bool ok_r = false;
        for (int it = 0; it < 128; ++it) {
            int sm = info.common.eval_sgn_mpq(tr);
            if (sm == 0) {
                has_exact_root = true;
                exact_root = tr;
                ok_r = true;
                break;
            }
            if (SturmCache::count_roots(seq, tr, cur.r) == 0) {
                ok_r = true;
                break;
            }
            tr = (tr + cur.r) / 2;
        }
        if (!ok_r) throw std::runtime_error("failed to isolate right sample after single root");
        if (has_exact_root) {
            sectors.push_back({cur.l, exact_root, {(cur.l + exact_root) / 2}});
            sectors.push_back({exact_root, cur.r, {(exact_root + cur.r) / 2}});
            continue;
        }
        sectors.push_back({cur.l, cur.r, {tl, tr}});
    }

    std::sort(sectors.begin(), sectors.end(),
              [](const OpenSector& a, const OpenSector& b) { return a.sa < b.sa; });
    return sectors;
}

void verify_sectors_dc_cpp(
    const std::vector<int>& active_pids,
    const std::vector<OpenSector>& sectors,
    size_t lo_idx,
    size_t hi_idx,
    const mpq_class& x0,
    const mpq_class& x1,
    const mpq_class& y0,
    const mpq_class& y1,
    const std::vector<const Image*>& active_imgs,
    int branch,
    SturmCache& sc,
    std::vector<mpq_class>* deferred_samples = nullptr) {
    if (lo_idx >= hi_idx) return;
    if (lo_idx + 1 == hi_idx) {
        const OpenSector& sec = sectors[lo_idx];
        IntervalRootInfo info = interval_root_status_cpp(active_pids, sec.sa, sec.sb, sc);
        if (info.kind == IntervalRootKind::Multi) {
            throw std::invalid_argument("sector still has multiple interior roots");
        }
        if (info.kind == IntervalRootKind::Empty) {
            if (sec.samples.size() != 1) {
                throw std::invalid_argument("expected 1 sample in root-free sector");
            }
            const mpq_class& tv = sec.samples[0];
            if (!(sec.sa < tv && tv < sec.sb)) {
                throw std::invalid_argument("sample outside open sector");
            }
            if (deferred_samples != nullptr) {
                deferred_samples->push_back(tv);
            } else if (!subtract_minkowski_at_t_exact(x0, x1, y0, y1, active_imgs, branch, tv).empty()) {
                throw std::invalid_argument("positive-area uncovered interior remnant");
            }
        } else {
            if (sec.samples.size() != 2) {
                throw std::invalid_argument("expected 2 samples around root");
            }
            const mpq_class& tl = sec.samples[0];
            const mpq_class& tr = sec.samples[1];
            if (!(sec.sa < tl && tl < tr && tr < sec.sb)) {
                throw std::invalid_argument("root samples improperly ordered");
            }
            int cpid = sc.intern(info.common);
            const auto& seq = sc.get_sturm(cpid);
            if (SturmCache::count_roots(seq, sec.sa, tl) != 0 ||
                info.common.eval_sgn_mpq(tl) == 0) {
                throw std::invalid_argument("tl not strictly left of root");
            }
            if (SturmCache::count_roots(seq, tr, sec.sb) != 0 ||
                info.common.eval_sgn_mpq(tr) == 0) {
                throw std::invalid_argument("tr not strictly right of root");
            }
            for (const auto& tv : {tl, tr}) {
                if (deferred_samples != nullptr) {
                    deferred_samples->push_back(tv);
                } else if (!subtract_minkowski_at_t_exact(x0, x1, y0, y1, active_imgs, branch, tv).empty()) {
                    throw std::invalid_argument("positive-area uncovered interior remnant");
                }
            }
        }
        return;
    }

    size_t mid_idx = (lo_idx + hi_idx) / 2;
    const mpq_class& left_lo = sectors[lo_idx].sa;
    const mpq_class& left_hi = sectors[mid_idx - 1].sb;
    const mpq_class& right_lo = sectors[mid_idx].sa;
    const mpq_class& right_hi = sectors[hi_idx - 1].sb;
    DInterval d_left{DInterval::from_mpq(left_lo, sc.tmp).lo, DInterval::from_mpq(left_hi, sc.tmp).hi};
    DInterval d_right{DInterval::from_mpq(right_lo, sc.tmp).lo, DInterval::from_mpq(right_hi, sc.tmp).hi};

    std::vector<int> left_pids, right_pids;
    for (int pid : active_pids) {
        if (sc.strict_sign(pid, left_lo, left_hi, d_left) == 0 &&
            sc.endpoint_data(pid, left_lo, left_hi).roots > 0) {
            left_pids.push_back(pid);
        }
        if (sc.strict_sign(pid, right_lo, right_hi, d_right) == 0 &&
            sc.endpoint_data(pid, right_lo, right_hi).roots > 0) {
            right_pids.push_back(pid);
        }
    }
    verify_sectors_dc_cpp(left_pids, sectors, lo_idx, mid_idx, x0, x1, y0, y1, active_imgs, branch, sc,
                          deferred_samples);
    verify_sectors_dc_cpp(right_pids, sectors, mid_idx, hi_idx, x0, x1, y0, y1, active_imgs, branch, sc,
                          deferred_samples);
}

std::vector<int> build_closed_leaf_sf_pids(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const Box& box,
    SturmCache& sc) {
    std::unordered_map<int, bool> pos_cache;
    std::unordered_map<int, bool> neg_cache;
    auto line_pos = [&](int lid) -> bool {
        auto it = pos_cache.find(lid);
        if (it != pos_cache.end()) return it->second;
        bool p = line_positive_box<false>(tchart.lines[static_cast<size_t>(lid)], box);
        pos_cache.emplace(lid, p);
        return p;
    };
    auto line_neg = [&](int lid) -> bool {
        auto it = neg_cache.find(lid);
        if (it != neg_cache.end()) return it->second;
        const LineTriple& orig = tchart.lines[static_cast<size_t>(lid)];
        LineTriple neg = orig;
        neg.a = -neg.a; neg.b = -neg.b; neg.c = -neg.c;
        for (int k = 0; k < 3; ++k) {
            neg.qa[k] = -neg.qa[k]; neg.qb[k] = -neg.qb[k]; neg.qc[k] = -neg.qc[k];
            neg.dqa[k] = -neg.dqa[k]; neg.dqb[k] = -neg.dqb[k]; neg.dqc[k] = -neg.dqc[k];
        }
        bool p = line_positive_box<false>(neg, box);
        neg_cache.emplace(lid, p);
        return p;
    };

    std::vector<std::vector<std::vector<int>>> pruned_groups;
    std::vector<int> used;
    for (int ok : active_owners) {
        const auto& src = tchart.owners[static_cast<size_t>(ok)].groups;
        bool owner_trivial_neg = false;
        for (const auto& row : src) {
            bool all_neg = true;
            for (int lid : row) {
                if (!line_neg(lid)) { all_neg = false; break; }
            }
            if (all_neg) { owner_trivial_neg = true; break; }
        }
        if (owner_trivial_neg) continue;
        std::vector<std::vector<int>> rem_rows;
        for (const auto& row : src) {
            bool any_pos = false;
            for (int lid : row) {
                if (line_pos(lid)) { any_pos = true; break; }
            }
            if (any_pos) continue;
            std::vector<int> rem_lines;
            for (int lid : row) {
                if (!line_neg(lid)) rem_lines.push_back(lid);
            }
            if (!rem_lines.empty()) {
                for (int lid : rem_lines) used.push_back(lid);
                rem_rows.push_back(std::move(rem_lines));
            }
        }
        if (!rem_rows.empty()) pruned_groups.push_back(std::move(rem_rows));
    }
    (void)world;
    if (pruned_groups.empty()) return {};

    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    const int wall = static_cast<int>(used.size());

    struct ArrLine { ZPoly a, b, c; };
    std::vector<ArrLine> lines(static_cast<size_t>(wall + 4));
    for (int i = 0; i < wall; ++i) {
        const auto& lt = tchart.lines[static_cast<size_t>(used[static_cast<size_t>(i)])];
        lines[static_cast<size_t>(i)] = {lt.a, lt.b, lt.c};
    }
    auto set_wall = [&](int idx, int ca, int cb, const mpq_class& qc) {
        const mpz_class& den = qc.get_den();
        const mpz_class& num = qc.get_num();
        if (ca != 0) lines[static_cast<size_t>(idx)].a = ZPoly{{mpz_class(ca) * den}};
        if (cb != 0) lines[static_cast<size_t>(idx)].b = ZPoly{{mpz_class(cb) * den}};
        if (num != 0) lines[static_cast<size_t>(idx)].c = ZPoly{{num}};
        lines[static_cast<size_t>(idx)].a.trim();
        lines[static_cast<size_t>(idx)].b.trim();
        lines[static_cast<size_t>(idx)].c.trim();
    };
    set_wall(wall + 0, 1, 0, -box.q[0]);
    set_wall(wall + 1, -1, 0, box.q[1]);
    set_wall(wall + 2, 0, 1, -box.q[2]);
    set_wall(wall + 3, 0, -1, box.q[3]);

    std::vector<int> raw_pids;
    DInterval d_all{box.d[4].lo, box.d[5].hi};
    auto strict_wall = [&](int pid) -> int {
        return sc.strict_sign(pid, box.q[4], box.q[5], d_all);
    };

    auto add_pair = [&](int pi, int pj) {
        const ArrLine& u = lines[static_cast<size_t>(pi)];
        const ArrLine& v = lines[static_cast<size_t>(pj)];
        ZPoly d_raw = u.a * v.b - v.a * u.b;
        if (d_raw.empty()) return;
        int d_pid = sc.intern(d_raw.primitive_pos());
        ZPoly x_raw = u.b * v.c - v.b * u.c;
        ZPoly y_raw = u.c * v.a - v.c * u.a;

        int w_pids[4];
        for (int w = 0; w < 4; ++w) {
            const ArrLine& wl = lines[static_cast<size_t>(wall + w)];
            w_pids[w] = sc.intern((wl.a * x_raw + wl.b * y_raw + wl.c * d_raw).primitive_pos());
        }
        raw_pids.push_back(d_pid);
        for (int w = 0; w < 4; ++w) raw_pids.push_back(w_pids[w]);

        int den = strict_wall(d_pid);
        bool outside_wall = false;
        if (den != 0) {
            for (int w = 0; w < 4; ++w) {
                if (strict_wall(w_pids[w]) * den < 0) { outside_wall = true; break; }
            }
        }
        if (!outside_wall) {
            for (int m = 0; m < wall; ++m) {
                const ArrLine& ml = lines[static_cast<size_t>(m)];
                raw_pids.push_back(
                    sc.intern((ml.a * x_raw + ml.b * y_raw + ml.c * d_raw).primitive_pos()));
            }
        }
    };

    for (int a = wall; a < wall + 4; ++a)
        for (int b = a + 1; b < wall + 4; ++b) add_pair(a, b);
    for (int i = 0; i < wall; ++i)
        for (int j = wall; j < wall + 4; ++j) add_pair(i, j);
    for (int i = 0; i < wall; ++i)
        for (int j = i + 1; j < wall; ++j) add_pair(i, j);

    std::sort(raw_pids.begin(), raw_pids.end());
    raw_pids.erase(std::unique(raw_pids.begin(), raw_pids.end()), raw_pids.end());
    return dedup_monic_sqfree_pids(raw_pids, sc);
}

struct InteriorWitness {
    bool found = false;
    mpq_class x, y, t;
    int branch = 1;
};

struct ClosedLeafTodo {
    int b_idx = 0;
    int branch = 1;
    int64_t tile_j = 0;
    size_t rec_idx = 0;
    Box box;
    std::vector<int> active_owners;
    std::vector<OpenSector> proof_sectors;
};

struct ClosedLeafOutput {
    InteriorWitness interior_bad;
    std::vector<OpenSector> sectors;
};

ClosedLeafOutput run_closed_leaf_check_cpp(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<Image>& tile_images,
    const std::vector<int>& active_owners,
    const Box& box,
    int branch,
    const std::vector<OpenSector>* proof_sectors,
    SturmCache& sc,
    std::vector<mpq_class>* deferred_samples = nullptr) {
    ClosedLeafOutput out;
    std::vector<const Image*> active_imgs;
    active_imgs.reserve(active_owners.size());
    for (int ok : active_owners) {
        active_imgs.push_back(&tile_images[static_cast<size_t>(ok)]);
    }

    if (proof_sectors == nullptr) {
        mpq_class t_mid = (box.q[4] + box.q[5]) / 2;
        auto rem0 = subtract_minkowski_at_t_exact(
            box.q[0], box.q[1], box.q[2], box.q[3], active_imgs, branch, t_mid);
        if (!rem0.empty()) {
            const Polygon& p0 = rem0[0];
            mpq_class cx = 0, cy = 0;
            for (const auto& pt : p0) { cx += pt.x; cy += pt.y; }
            cx /= mpq_class(static_cast<unsigned long>(p0.size()));
            cy /= mpq_class(static_cast<unsigned long>(p0.size()));
            if (point_strictly_free_active(world, tchart, active_owners, cx, cy, t_mid, sc.tmp)) {
                out.interior_bad = {true, cx, cy, t_mid, branch};
                return out;
            }
        }
    }

    std::vector<int> sf_pids = build_closed_leaf_sf_pids(world, tchart, active_owners, box, sc);

    if (proof_sectors == nullptr) {
        auto sectors = partition_open_sectors_cpp(sf_pids, box.q[4], box.q[5], sc);
        if (deferred_samples != nullptr) {
            for (const auto& sec : sectors) {
                for (const auto& tv : sec.samples) deferred_samples->push_back(tv);
            }
            out.sectors = std::move(sectors);
            return out;
        }
        for (const auto& sec : sectors) {
            for (const auto& tv : sec.samples) {
                auto rem = subtract_minkowski_at_t_exact(
                    box.q[0], box.q[1], box.q[2], box.q[3], active_imgs, branch, tv);
                if (!rem.empty()) {
                    const Polygon& p0 = rem[0];
                    mpq_class cx = 0, cy = 0;
                    for (const auto& pt : p0) { cx += pt.x; cy += pt.y; }
                    cx /= mpq_class(static_cast<unsigned long>(p0.size()));
                    cy /= mpq_class(static_cast<unsigned long>(p0.size()));
                    if (point_strictly_free_active(world, tchart, active_owners, cx, cy, tv, sc.tmp)) {
                        out.interior_bad = {true, cx, cy, tv, branch};
                        return out;
                    }
                    throw std::runtime_error("positive-area remnant centroid was not strictly free");
                }
            }
        }
        out.sectors = std::move(sectors);
        return out;
    }

    if (proof_sectors->empty()) throw std::invalid_argument("missing closed sectors");
    mpq_class cur = box.q[4];
    for (const auto& sec : *proof_sectors) {
        if (!(sec.sa == cur && sec.sa < sec.sb && sec.sb <= box.q[5])) {
            throw std::invalid_argument("sector partition gap or overlap");
        }
        cur = sec.sb;
    }
    if (cur != box.q[5]) throw std::invalid_argument("incomplete sector partition");

    std::vector<int> root_pids;
    DInterval d_all{box.d[4].lo, box.d[5].hi};
    for (int pid : sf_pids) {
        if (sc.strict_sign(pid, box.q[4], box.q[5], d_all) == 0 &&
            sc.endpoint_data(pid, box.q[4], box.q[5]).roots > 0) {
            root_pids.push_back(pid);
        }
    }
    verify_sectors_dc_cpp(root_pids, *proof_sectors, 0, proof_sectors->size(),
                          box.q[0], box.q[1], box.q[2], box.q[3], active_imgs, branch, sc,
                          deferred_samples);
    return out;
}

struct ClosedRec {
    enum class Kind : uint8_t { Split = 0, ClosedOwner = 1, OpenTraces = 2, ClosedTraces = 3, Todo = 4 };
    Kind kind = Kind::Split;
    int owner_idx = -1;
    std::vector<std::string> words;
    std::vector<OpenSector> sectors;
};

struct ClosedTileResult {
    InteriorWitness interior_bad;
    std::vector<ClosedRec> records;
    std::vector<ClosedLeafTodo> todos;
};

ClosedTileResult closed_prune_single_tile(
    const BranchWorld& world,
    const std::vector<int>& tile_imgs,
    const mpq_class& period,
    int64_t grid,
    int64_t tile_j,
    int b_idx,
    int depth_limit) {
    ClosedTileResult res;
    mpfr_t tmp;
    mpfr_init2(tmp, 53);
    Box init_box = make_tile_box(period, grid, tile_j, tmp);
    TileLocalChart tchart = build_tile_chart(world, tile_imgs);
    SturmCache sc;

    struct StackItem {
        Box box;
        std::string path;
        std::vector<int> active;
    };
    std::vector<int> root_active(tchart.owners.size());
    for (size_t i = 0; i < root_active.size(); ++i) root_active[i] = static_cast<int>(i);

    std::vector<StackItem> stack;
    stack.push_back({std::move(init_box), "", std::move(root_active)});

    while (!stack.empty()) {
        StackItem cur = std::move(stack.back());
        stack.pop_back();

        std::vector<int> next_active;
        next_active.reserve(cur.active.size());
        for (int ok : cur.active) {
            if (aabb_overlaps_box(world.images[static_cast<size_t>(tchart.owners[ok].global_idx)], cur.box)) {
                next_active.push_back(ok);
            }
        }

        mpq_class xc = (cur.box.q[0] + cur.box.q[1]) / 2;
        mpq_class yc = (cur.box.q[2] + cur.box.q[3]) / 2;
        mpq_class tc = (cur.box.q[4] + cur.box.q[5]) / 2;
        DInterval dxc = DInterval::from_mpq(xc, tmp);
        DInterval dyc = DInterval::from_mpq(yc, tmp);
        DInterval dtc = DInterval::from_mpq(tc, tmp);

        std::vector<int> blockers;
        for (int ok : next_active) {
            const auto& img = world.images[static_cast<size_t>(tchart.owners[ok].global_idx)];
            if (owner_blocks_point<true>(world, img, xc, yc, tc, dxc, dyc, dtc)) {
                blockers.push_back(ok);
            }
        }
        if (blockers.empty()) {
            res.interior_bad = {true, xc, yc, tc, world.branch};
            mpfr_clear(tmp);
            return res;
        }

        std::unordered_map<int, bool> bcache;
        int win = -1;
        for (int ok : blockers) {
            const auto& img = world.images[static_cast<size_t>(tchart.owners[ok].global_idx)];
            if (covers_box_owner<true>(world, img, cur.box, bcache, nullptr, nullptr)) {
                win = ok;
                break;
            }
        }
        if (win >= 0) {
            ClosedRec cr;
            cr.kind = ClosedRec::Kind::ClosedOwner;
            cr.owner_idx = win;
            res.records.push_back(std::move(cr));
            continue;
        }
        if (static_cast<int>(cur.path.size()) < depth_limit) {
            ClosedRec cr;
            cr.kind = ClosedRec::Kind::Split;
            res.records.push_back(std::move(cr));
            auto [a, b] = split_box_cpp(cur.box, static_cast<int>(cur.path.size()), tmp);
            stack.push_back({std::move(b), cur.path + "1", next_active});
            stack.push_back({std::move(a), cur.path + "0", std::move(next_active)});
        } else {
            std::vector<std::string> words;
            LeafWitness bad;
            const char* err = nullptr;
            run_leaf_cpp(world, tchart, next_active, cur.box, world.branch, Rule::Vertex, sc,
                         words, bad, nullptr, err);
            if (!bad.found) {
                ClosedRec cr;
                cr.kind = ClosedRec::Kind::OpenTraces;
                cr.words = std::move(words);
                res.records.push_back(std::move(cr));
            } else {
                size_t rec_idx = res.records.size();
                ClosedRec cr;
                cr.kind = ClosedRec::Kind::Todo;
                res.records.push_back(std::move(cr));
                ClosedLeafTodo todo;
                todo.b_idx = b_idx;
                todo.branch = world.branch;
                todo.tile_j = tile_j;
                todo.rec_idx = rec_idx;
                todo.box = std::move(cur.box);
                todo.active_owners = std::move(next_active);
                res.todos.push_back(std::move(todo));
            }
        }
    }

    mpfr_clear(tmp);
    return res;
}

}  // namespace

bool point_strictly_free_against_scene(
    const SceneData& sd,
    const BranchWorld& world_branch,
    const mpq_class& x,
    const mpq_class& y,
    const mpq_class& t,
    mpfr_t tmp) {
    DInterval dx = DInterval::from_mpq(x, tmp);
    DInterval dy = DInterval::from_mpq(y, tmp);
    DInterval dt = DInterval::from_mpq(t, tmp);
    for (size_t i = 0; i < sd.images.size(); ++i) {
        const auto& im = sd.images[i];
        if (im.bbox[0] <= x && x <= im.bbox[1] && im.bbox[2] <= y && y <= im.bbox[3]) {
            if (owner_blocks_point<true>(world_branch, world_branch.images[i], x, y, t, dx, dy, dt)) {
                return false;
            }
        }
    }
    return true;
}

JsonValue certify_terminal(
    const JsonValue& scene,
    int depth,
    int64_t grid_override,
    Rule rule,
    int workers,
    int closed_depth_override) {
    JsonValue open_cert = solve_open(scene, depth, grid_override, rule, workers);
    const std::string& in_digest = open_cert.at("input").as_string();
    const JsonValue& used_grid_json = open_cert.at("grid");

    if (open_cert.at("verdict").as_string() == "SATURATED") {
        JsonValue out = JsonValue::make_object();
        out.obj_val["schema"] = JsonValue::make_string("strict-rsa-terminal/v1");
        out.obj_val["input"] = JsonValue::make_string(in_digest);
        out.obj_val["terminal_status"] = JsonValue::make_string("STRICT_SATURATED");
        out.obj_val["F_empty"] = JsonValue::make_bool(true);
        out.obj_val["mu_F_zero"] = JsonValue::make_bool(true);
        out.obj_val["grid"] = used_grid_json;
        out.obj_val["depth"] = JsonValue::make_int(depth);
        out.obj_val["rule"] = JsonValue::make_string(rule_name(rule));
        out.obj_val["strict_certificate"] = std::move(open_cert);
        return out;
    }

    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    int c_depth = (closed_depth_override >= 0) ? closed_depth_override : std::min(std::max(depth, 12), 20);
    mpz_class used_grid_z(used_grid_json.str_val);
    SceneData sd = parse_and_lift_scene(scene, n_threads);
    std::vector<std::vector<int>> tile_imgs;
    auto empty = index_tiles_cpp_z(sd.period, sd.images, used_grid_z, tile_imgs);

    auto make_pos_feasible = [&](const mpq_class& ix, const mpq_class& iy, int ib, const mpq_class& it) {
        JsonValue out = JsonValue::make_object();
        out.obj_val["schema"] = JsonValue::make_string("strict-rsa-terminal/v1");
        out.obj_val["input"] = JsonValue::make_string(in_digest);
        out.obj_val["terminal_status"] = JsonValue::make_string("POSITIVE_MEASURE_FEASIBLE");
        out.obj_val["F_empty"] = JsonValue::make_bool(false);
        out.obj_val["mu_F_zero"] = JsonValue::make_bool(false);
        out.obj_val["grid"] = used_grid_json;
        out.obj_val["depth"] = JsonValue::make_int(c_depth);
        out.obj_val["rule"] = JsonValue::make_string(rule_name(rule));
        out.obj_val["tangent_witness"] = open_cert.at("witness");
        out.obj_val["interior_witness"] = JsonValue::make_array({
            mpq_to_json(ix), mpq_to_json(iy), JsonValue::make_int(ib), mpq_to_json(it),
        });
        return out;
    };

    if (empty.has_value()) {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        Box bx = make_tile_box_z(sd.period, used_grid_z, *empty, tmp);
        mpfr_clear(tmp);
        return make_pos_feasible((bx.q[0] + bx.q[1]) / 2, (bx.q[2] + bx.q[3]) / 2, 1,
                                 (bx.q[4] + bx.q[5]) / 2);
    }
    int64_t used_grid = used_grid_z.get_si();

    BranchWorld world_pos, world_neg;
    build_both_branch_worlds(sd.images, world_pos, world_neg, n_threads);

    const int64_t n_tiles = used_grid * used_grid;
    const int64_t total_tasks = 2 * n_tiles;
    std::vector<ClosedTileResult> tile_results(static_cast<size_t>(total_tasks));
    std::atomic<bool> found_free{false};

    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t task = 0; task < total_tasks; ++task) {
        if (found_free.load(std::memory_order_relaxed)) continue;
        int b_idx = static_cast<int>(task / n_tiles);
        int64_t j = task % n_tiles;
        const BranchWorld& w = (b_idx == 0) ? world_pos : world_neg;
        ClosedTileResult r = closed_prune_single_tile(w, tile_imgs[static_cast<size_t>(j)],
                                                      sd.period, used_grid, j, b_idx, c_depth);
        if (r.interior_bad.found) found_free.store(true, std::memory_order_relaxed);
        tile_results[static_cast<size_t>(task)] = std::move(r);
    }

    for (const auto& r : tile_results) {
        if (r.interior_bad.found) {
            return make_pos_feasible(r.interior_bad.x, r.interior_bad.y, r.interior_bad.branch,
                                     r.interior_bad.t);
        }
    }

    // Build tile subset image vectors & local charts once for OpenMP Stage 2 todos
    std::vector<ClosedLeafTodo> all_todos;
    for (auto& r : tile_results) {
        for (auto& td : r.todos) all_todos.push_back(std::move(td));
        r.todos.clear();
    }

    if (!all_todos.empty()) {
        std::vector<std::vector<Image>> tile_img_subsets(static_cast<size_t>(n_tiles));
        std::vector<TileLocalChart> charts_pos(static_cast<size_t>(n_tiles));
        std::vector<TileLocalChart> charts_neg(static_cast<size_t>(n_tiles));
        std::vector<bool> needed_tile(static_cast<size_t>(n_tiles), false);
        for (const auto& td : all_todos) needed_tile[static_cast<size_t>(td.tile_j)] = true;
        for (int64_t j = 0; j < n_tiles; ++j) {
            if (!needed_tile[static_cast<size_t>(j)]) continue;
            tile_img_subsets[static_cast<size_t>(j)].reserve(tile_imgs[static_cast<size_t>(j)].size());
            for (int gi : tile_imgs[static_cast<size_t>(j)]) {
                tile_img_subsets[static_cast<size_t>(j)].push_back(sd.images[static_cast<size_t>(gi)]);
            }
            charts_pos[static_cast<size_t>(j)] = build_tile_chart(world_pos, tile_imgs[static_cast<size_t>(j)]);
            charts_neg[static_cast<size_t>(j)] = build_tile_chart(world_neg, tile_imgs[static_cast<size_t>(j)]);
        }

        // Phase 2a: Parallel sector partitioning per closed leaf
        std::vector<ClosedLeafOutput> todo_outs(all_todos.size());
        std::vector<std::vector<mpq_class>> todo_samples(all_todos.size());
        std::atomic<bool> todo_found_free{false};

        #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
        for (size_t ti = 0; ti < all_todos.size(); ++ti) {
            if (todo_found_free.load(std::memory_order_relaxed)) continue;
            const auto& td = all_todos[ti];
            const BranchWorld& w = (td.b_idx == 0) ? world_pos : world_neg;
            const TileLocalChart& tc = (td.b_idx == 0) ? charts_pos[static_cast<size_t>(td.tile_j)]
                                                       : charts_neg[static_cast<size_t>(td.tile_j)];
            SturmCache sc;
            ClosedLeafOutput out = run_closed_leaf_check_cpp(
                w, tc, tile_img_subsets[static_cast<size_t>(td.tile_j)],
                td.active_owners, td.box, td.branch, nullptr, sc, &todo_samples[ti]);
            if (out.interior_bad.found) todo_found_free.store(true, std::memory_order_relaxed);
            todo_outs[ti] = std::move(out);
        }

        for (size_t ti = 0; ti < all_todos.size(); ++ti) {
            if (todo_outs[ti].interior_bad.found) {
                const auto& iw = todo_outs[ti].interior_bad;
                return make_pos_feasible(iw.x, iw.y, iw.branch, iw.t);
            }
        }

        // Phase 2b: Flatten ALL Minkowski sample checks across all closed leaves for flat 32T load balance
        struct SampleJob {
            size_t ti;
            mpq_class tv;
        };
        std::vector<SampleJob> jobs;
        for (size_t ti = 0; ti < all_todos.size(); ++ti) {
            for (auto& tv : todo_samples[ti]) jobs.push_back({ti, std::move(tv)});
        }
        std::vector<InteriorWitness> job_bads(jobs.size());
        std::vector<std::string> job_errs(jobs.size());
        std::atomic<bool> job_stop{false};

        #pragma omp parallel num_threads(n_threads)
        {
            mpfr_t ltmp;
            mpfr_init2(ltmp, 53);
            #pragma omp for schedule(dynamic, 4)
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                if (job_stop.load(std::memory_order_relaxed)) continue;
                const auto& td = all_todos[jobs[ji].ti];
                const auto& tile_imgs_sub = tile_img_subsets[static_cast<size_t>(td.tile_j)];
                std::vector<const Image*> active_imgs;
                active_imgs.reserve(td.active_owners.size());
                for (int ok : td.active_owners) {
                    active_imgs.push_back(&tile_imgs_sub[static_cast<size_t>(ok)]);
                }
                auto rem = subtract_minkowski_at_t_exact(
                    td.box.q[0], td.box.q[1], td.box.q[2], td.box.q[3],
                    active_imgs, td.branch, jobs[ji].tv);
                if (!rem.empty()) {
                    const Polygon& p0 = rem[0];
                    mpq_class cx = 0, cy = 0;
                    for (const auto& pt : p0) { cx += pt.x; cy += pt.y; }
                    cx /= mpq_class(static_cast<unsigned long>(p0.size()));
                    cy /= mpq_class(static_cast<unsigned long>(p0.size()));
                    const BranchWorld& w = (td.b_idx == 0) ? world_pos : world_neg;
                    const TileLocalChart& tc = (td.b_idx == 0) ? charts_pos[static_cast<size_t>(td.tile_j)]
                                                               : charts_neg[static_cast<size_t>(td.tile_j)];
                    if (point_strictly_free_active(w, tc, td.active_owners, cx, cy, jobs[ji].tv, ltmp)) {
                        job_bads[ji] = {true, cx, cy, jobs[ji].tv, td.branch};
                    } else {
                        job_errs[ji] = "positive-area remnant centroid was not strictly free";
                    }
                    job_stop.store(true, std::memory_order_relaxed);
                }
            }
            mpfr_clear(ltmp);
        }

        for (size_t ji = 0; ji < jobs.size(); ++ji) {
            if (!job_errs[ji].empty()) throw std::runtime_error(job_errs[ji]);
            if (job_bads[ji].found) {
                const auto& iw = job_bads[ji];
                return make_pos_feasible(iw.x, iw.y, iw.branch, iw.t);
            }
        }

        for (size_t ti = 0; ti < all_todos.size(); ++ti) {
            const auto& td = all_todos[ti];
            auto& cr = tile_results[static_cast<size_t>(td.b_idx * n_tiles + td.tile_j)].records[td.rec_idx];
            cr.kind = ClosedRec::Kind::ClosedTraces;
            cr.sectors = std::move(todo_outs[ti].sectors);
        }
    }

    std::vector<JsonValue> closed_charts_json(2);
    for (int b_idx = 0; b_idx < 2; ++b_idx) {
        std::vector<JsonValue> branch_vec(static_cast<size_t>(n_tiles));
        for (int64_t j = 0; j < n_tiles; ++j) {
            const auto& recs = tile_results[static_cast<size_t>(b_idx * n_tiles + j)].records;
            std::vector<JsonValue> recs_vec;
            recs_vec.reserve(recs.size());
            for (const auto& cr : recs) {
                if (cr.kind == ClosedRec::Kind::Split) {
                    recs_vec.push_back(JsonValue::make_array({JsonValue::make_string("split")}));
                } else if (cr.kind == ClosedRec::Kind::ClosedOwner) {
                    recs_vec.push_back(JsonValue::make_array({
                        JsonValue::make_string("closed_owner"),
                        JsonValue::make_int(cr.owner_idx),
                    }));
                } else if (cr.kind == ClosedRec::Kind::OpenTraces) {
                    std::vector<JsonValue> wvec;
                    for (const auto& w : cr.words) wvec.push_back(JsonValue::make_string(w));
                    recs_vec.push_back(JsonValue::make_array({
                        JsonValue::make_string("traces"),
                        JsonValue::make_array(std::move(wvec)),
                    }));
                } else {
                    std::vector<JsonValue> sec_arr;
                    sec_arr.reserve(cr.sectors.size());
                    for (const auto& s : cr.sectors) {
                        std::vector<JsonValue> samps;
                        for (const auto& tv : s.samples) samps.push_back(mpq_to_json(tv));
                        sec_arr.push_back(JsonValue::make_array({
                            mpq_to_json(s.sa),
                            mpq_to_json(s.sb),
                            JsonValue::make_array(std::move(samps)),
                        }));
                    }
                    recs_vec.push_back(JsonValue::make_array({
                        JsonValue::make_string("closed_traces"),
                        JsonValue::make_array(std::move(sec_arr)),
                    }));
                }
            }
            branch_vec[static_cast<size_t>(j)] = JsonValue::make_array(std::move(recs_vec));
        }
        closed_charts_json[static_cast<size_t>(b_idx)] = JsonValue::make_array(std::move(branch_vec));
    }

    JsonValue out = JsonValue::make_object();
    out.obj_val["schema"] = JsonValue::make_string("strict-rsa-terminal/v1");
    out.obj_val["input"] = JsonValue::make_string(in_digest);
    out.obj_val["terminal_status"] = JsonValue::make_string("RSA_TERMINAL");
    out.obj_val["F_empty"] = JsonValue::make_bool(false);
    out.obj_val["mu_F_zero"] = JsonValue::make_bool(true);
    out.obj_val["grid"] = used_grid_json;
    out.obj_val["depth"] = open_cert.at("depth");
    out.obj_val["closed_depth"] = JsonValue::make_int(c_depth);
    out.obj_val["rule"] = JsonValue::make_string(rule_name(rule));
    out.obj_val["tangent_witness"] = open_cert.at("witness");
    out.obj_val["closed_charts"] = JsonValue::make_array(std::move(closed_charts_json));
    return out;
}

std::string verify_terminal(const JsonValue& scene, const JsonValue& term_cert, int workers) {
    if (term_cert.at("schema").as_string() != "strict-rsa-terminal/v1" ||
        term_cert.at("input").as_string() != canonical_json_sha256(scene)) {
        throw std::invalid_argument("terminal input mismatch");
    }
    const std::string& status = term_cert.at("terminal_status").as_string();
    const JsonValue& f_empty_v = term_cert.at("F_empty");
    const JsonValue& mu_zero_v = term_cert.at("mu_F_zero");
    if (!f_empty_v.is_bool() || !mu_zero_v.is_bool()) throw std::invalid_argument("invalid flags");

    if (status == "STRICT_SATURATED") {
        if (!f_empty_v.bool_val || !mu_zero_v.bool_val) throw std::invalid_argument("flag mismatch");
        if (verify_open(scene, term_cert.at("strict_certificate"), workers) != "SATURATED") {
            throw std::invalid_argument("strict certificate not SATURATED");
        }
        return "STRICT_SATURATED";
    }

    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    SceneData sd = parse_and_lift_scene(scene, n_threads);
    const JsonValue& grid_v = term_cert.at("grid");
    if (!grid_v.is_int()) throw std::invalid_argument("invalid grid");
    Rule rule = parse_rule(term_cert.at("rule").as_string());

    if (status == "POSITIVE_MEASURE_FEASIBLE") {
        if (f_empty_v.bool_val || mu_zero_v.bool_val) throw std::invalid_argument("flag mismatch");
        const auto& iw = term_cert.at("interior_witness").as_array();
        if (iw.size() != 4) throw std::invalid_argument("invalid interior witness length");
        mpq_class x = json_to_mpq(iw[0]);
        mpq_class y = json_to_mpq(iw[1]);
        int branch = static_cast<int>(iw[2].as_int64());
        mpq_class t = json_to_mpq(iw[3]);
        if ((branch != 1 && branch != -1) || t < -1 || t > 1) {
            throw std::invalid_argument("invalid interior witness chart");
        }
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        BranchWorld world = build_branch_world(sd.images, branch, tmp);
        bool ok = point_strictly_free_against_scene(sd, world, x, y, t, tmp);
        mpfr_clear(tmp);
        if (!ok) throw std::invalid_argument("false interior witness");
        return "POSITIVE_MEASURE_FEASIBLE";
    }

    if (status != "RSA_TERMINAL" || f_empty_v.bool_val || !mu_zero_v.bool_val) {
        throw std::invalid_argument("invalid terminal status");
    }

    int64_t grid = grid_v.as_int64();
    int open_depth = static_cast<int>(term_cert.at("depth").as_int64());
    if (!verify_negative_witness(sd, term_cert.at("tangent_witness"), open_depth, grid, rule)) {
        throw std::invalid_argument("false tangent witness for F != empty");
    }

    int c_depth = static_cast<int>(term_cert.at("closed_depth").as_int64());
    std::vector<std::vector<int>> tile_imgs;
    auto empty = index_tiles_cpp(sd.period, sd.images, grid, tile_imgs);
    if (empty.has_value()) throw std::invalid_argument("empty tile contradicts Omega_closed = X");

    const auto& closed_charts = term_cert.at("closed_charts").as_array();
    if (closed_charts.size() != 2) throw std::invalid_argument("missing closed charts");
    const int64_t n_tiles = grid * grid;
    for (int b_idx = 0; b_idx < 2; ++b_idx) {
        if (!closed_charts[static_cast<size_t>(b_idx)].is_array() ||
            static_cast<int64_t>(closed_charts[static_cast<size_t>(b_idx)].as_array().size()) != n_tiles) {
            throw std::invalid_argument("missing closed tiles");
        }
    }

    BranchWorld world_pos, world_neg;
    build_both_branch_worlds(sd.images, world_pos, world_neg, n_threads);

    struct OpenTraceTodo {
        int b_idx = 0;
        int branch = 1;
        int64_t tile_j = 0;
        Box box;
        std::vector<int> active_owners;
        std::vector<std::string> words_in;
    };

    const int64_t total_tasks = 2 * n_tiles;
    std::vector<std::string> errors(static_cast<size_t>(total_tasks));
    std::vector<std::vector<OpenTraceTodo>> task_open_todos(static_cast<size_t>(total_tasks));
    std::vector<std::vector<ClosedLeafTodo>> task_todos(static_cast<size_t>(total_tasks));
    std::atomic<bool> failed{false};

    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t task = 0; task < total_tasks; ++task) {
        if (failed.load(std::memory_order_relaxed)) continue;
        int b_idx = static_cast<int>(task / n_tiles);
        int64_t j = task % n_tiles;
        const BranchWorld& w = (b_idx == 0) ? world_pos : world_neg;
        const auto& timgs = tile_imgs[static_cast<size_t>(j)];
        const JsonValue& recs_v = closed_charts[static_cast<size_t>(b_idx)].as_array()[static_cast<size_t>(j)];
        if (!recs_v.is_array()) {
            errors[static_cast<size_t>(task)] = "invalid closed chart";
            failed.store(true, std::memory_order_relaxed);
            continue;
        }
        const auto& recs = recs_v.as_array();

        mpfr_t ltmp;
        mpfr_init2(ltmp, 53);
        Box init_box = make_tile_box(sd.period, grid, j, ltmp);

        struct StackItem { Box box; std::string path; std::vector<int> active; };
        std::vector<int> root_active(timgs.size());
        for (size_t i = 0; i < root_active.size(); ++i) root_active[i] = static_cast<int>(i);
        std::vector<StackItem> stack;
        stack.push_back({std::move(init_box), "", std::move(root_active)});
        size_t idx = 0;

        bool task_ok = true;
        while (!stack.empty()) {
            StackItem cur = std::move(stack.back());
            stack.pop_back();
            if (idx >= recs.size()) {
                errors[static_cast<size_t>(task)] = "missing closed box";
                task_ok = false; break;
            }
            const JsonValue& rv = recs[idx++];
            if (!rv.is_array() || rv.as_array().empty() || !rv.as_array()[0].is_string()) {
                errors[static_cast<size_t>(task)] = "invalid closed record";
                task_ok = false; break;
            }
            const auto& rarr = rv.as_array();
            const std::string& tag = rarr[0].as_string();

            std::vector<int> next_active;
            next_active.reserve(cur.active.size());
            for (int ok : cur.active) {
                if (aabb_overlaps_box(w.images[static_cast<size_t>(timgs[static_cast<size_t>(ok)])], cur.box)) {
                    next_active.push_back(ok);
                }
            }

            if (tag == "split" && rarr.size() == 1) {
                if (static_cast<int>(cur.path.size()) >= c_depth) {
                    errors[static_cast<size_t>(task)] = "excess box depth";
                    task_ok = false; break;
                }
                auto [a, b] = split_box_cpp(cur.box, static_cast<int>(cur.path.size()), ltmp);
                stack.push_back({std::move(b), cur.path + "1", next_active});
                stack.push_back({std::move(a), cur.path + "0", std::move(next_active)});
            } else if (tag == "closed_owner" && rarr.size() == 2) {
                if (!rarr[1].is_int()) {
                    errors[static_cast<size_t>(task)] = "invalid closed owner";
                    task_ok = false; break;
                }
                int k = static_cast<int>(rarr[1].as_int64());
                if (!std::binary_search(next_active.begin(), next_active.end(), k)) {
                    errors[static_cast<size_t>(task)] = "invalid closed owner";
                    task_ok = false; break;
                }
                std::unordered_map<int, bool> cache;
                const auto& img = w.images[static_cast<size_t>(timgs[static_cast<size_t>(k)])];
                if (!covers_box_owner<true>(w, img, cur.box, cache, nullptr, nullptr)) {
                    errors[static_cast<size_t>(task)] = "false closed cover";
                    task_ok = false; break;
                }
            } else if (tag == "traces" && rarr.size() == 2) {
                if (!rarr[1].is_array()) {
                    errors[static_cast<size_t>(task)] = "invalid trace list";
                    task_ok = false; break;
                }
                OpenTraceTodo ot;
                ot.b_idx = b_idx;
                ot.branch = w.branch;
                ot.tile_j = j;
                ot.box = std::move(cur.box);
                ot.active_owners = std::move(next_active);
                ot.words_in.reserve(rarr[1].as_array().size());
                for (const auto& ws : rarr[1].as_array()) {
                    if (!ws.is_string()) {
                        errors[static_cast<size_t>(task)] = "missing trace";
                        task_ok = false; break;
                    }
                    ot.words_in.push_back(ws.as_string());
                }
                if (!task_ok) break;
                task_open_todos[static_cast<size_t>(task)].push_back(std::move(ot));
            } else if (tag == "closed_traces" && rarr.size() == 2) {
                if (!rarr[1].is_array()) {
                    errors[static_cast<size_t>(task)] = "missing closed sectors";
                    task_ok = false; break;
                }
                ClosedLeafTodo td;
                td.b_idx = b_idx;
                td.branch = w.branch;
                td.tile_j = j;
                td.box = std::move(cur.box);
                td.active_owners = std::move(next_active);
                try {
                    for (const auto& sv : rarr[1].as_array()) {
                        const auto& sa_arr = sv.as_array();
                        if (sa_arr.size() != 3 || !sa_arr[2].is_array()) {
                            throw std::invalid_argument("invalid closed sector record");
                        }
                        OpenSector os;
                        os.sa = json_to_mpq(sa_arr[0]);
                        os.sb = json_to_mpq(sa_arr[1]);
                        for (const auto& tv : sa_arr[2].as_array()) {
                            os.samples.push_back(json_to_mpq(tv));
                        }
                        td.proof_sectors.push_back(std::move(os));
                    }
                } catch (const std::exception& ex) {
                    errors[static_cast<size_t>(task)] = ex.what();
                    task_ok = false; break;
                }
                task_todos[static_cast<size_t>(task)].push_back(std::move(td));
            } else {
                errors[static_cast<size_t>(task)] = "invalid closed box record";
                task_ok = false; break;
            }
        }
        if (task_ok && idx != recs.size()) {
            errors[static_cast<size_t>(task)] = "trailing closed box records";
            task_ok = false;
        }
        mpfr_clear(ltmp);
        if (!task_ok) failed.store(true, std::memory_order_relaxed);
    }

    for (const auto& e : errors) {
        if (!e.empty()) throw std::invalid_argument(e);
    }

    std::vector<OpenTraceTodo> all_open_todos;
    for (auto& v : task_open_todos) {
        for (auto& ot : v) all_open_todos.push_back(std::move(ot));
    }
    std::vector<ClosedLeafTodo> all_todos;
    for (auto& v : task_todos) {
        for (auto& td : v) all_todos.push_back(std::move(td));
    }

    if (!all_open_todos.empty() || !all_todos.empty()) {
        std::vector<std::vector<Image>> tile_img_subsets(static_cast<size_t>(n_tiles));
        std::vector<TileLocalChart> charts_pos(static_cast<size_t>(n_tiles));
        std::vector<TileLocalChart> charts_neg(static_cast<size_t>(n_tiles));
        std::vector<bool> needed(static_cast<size_t>(n_tiles), false);
        for (const auto& ot : all_open_todos) needed[static_cast<size_t>(ot.tile_j)] = true;
        for (const auto& td : all_todos) needed[static_cast<size_t>(td.tile_j)] = true;
        for (int64_t j = 0; j < n_tiles; ++j) {
            if (!needed[static_cast<size_t>(j)]) continue;
            for (int gi : tile_imgs[static_cast<size_t>(j)]) {
                tile_img_subsets[static_cast<size_t>(j)].push_back(sd.images[static_cast<size_t>(gi)]);
            }
            charts_pos[static_cast<size_t>(j)] = build_tile_chart(world_pos, tile_imgs[static_cast<size_t>(j)]);
            charts_neg[static_cast<size_t>(j)] = build_tile_chart(world_neg, tile_imgs[static_cast<size_t>(j)]);
        }

        // Stage 1b: Flat parallel open_traces verification with pair-level tasks
        if (!all_open_todos.empty()) {
            std::vector<std::string> open_errs(all_open_todos.size());
            std::atomic<bool> open_fail{false};
            #pragma omp parallel num_threads(n_threads)
            {
                #pragma omp for schedule(dynamic, 1) nowait
                for (size_t oi = 0; oi < all_open_todos.size(); ++oi) {
                    if (open_fail.load(std::memory_order_relaxed)) continue;
                    const auto& ot = all_open_todos[oi];
                    const BranchWorld& w = (ot.b_idx == 0) ? world_pos : world_neg;
                    const TileLocalChart& tc = (ot.b_idx == 0) ? charts_pos[static_cast<size_t>(ot.tile_j)]
                                                               : charts_neg[static_cast<size_t>(ot.tile_j)];
                    std::vector<std::string> out_w;
                    LeafWitness bad;
                    const char* leaf_err = nullptr;
                    run_leaf_cpp_tasks(w, tc, ot.active_owners, ot.box, ot.branch, Rule::Vertex,
                                       nullptr, out_w, bad, &ot.words_in, leaf_err,
                                       n_threads, nullptr, &open_fail, false);
                    if (leaf_err != nullptr || bad.found) {
                        open_errs[oi] = leaf_err ? leaf_err : "unprotected closed open-trace";
                        open_fail.store(true, std::memory_order_relaxed);
                    }
                }
            }
            for (const auto& e : open_errs) {
                if (!e.empty()) throw std::invalid_argument(e);
            }
        }

        // Stage 2a: Parallel Sturm sector verification (collecting Minkowski sample checks)
        if (!all_todos.empty()) {
            std::vector<size_t> order(all_todos.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return all_todos[a].proof_sectors.size() > all_todos[b].proof_sectors.size();
            });

            std::vector<std::string> todo_errs(all_todos.size());
            std::vector<std::vector<mpq_class>> todo_samples(all_todos.size());
            std::atomic<bool> todo_fail{false};

            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
            for (size_t oi = 0; oi < order.size(); ++oi) {
                if (todo_fail.load(std::memory_order_relaxed)) continue;
                size_t ti = order[oi];
                const auto& td = all_todos[ti];
                const BranchWorld& w = (td.b_idx == 0) ? world_pos : world_neg;
                const TileLocalChart& tc = (td.b_idx == 0) ? charts_pos[static_cast<size_t>(td.tile_j)]
                                                           : charts_neg[static_cast<size_t>(td.tile_j)];
                try {
                    SturmCache sc;
                    run_closed_leaf_check_cpp(
                        w, tc, tile_img_subsets[static_cast<size_t>(td.tile_j)],
                        td.active_owners, td.box, td.branch, &td.proof_sectors, sc, &todo_samples[ti]);
                } catch (const std::exception& ex) {
                    todo_errs[ti] = ex.what();
                    todo_fail.store(true, std::memory_order_relaxed);
                }
            }
            for (const auto& e : todo_errs) {
                if (!e.empty()) throw std::invalid_argument(e);
            }

            // Stage 2b: Flat parallel exact Minkowski subtraction across ALL samples
            struct VerifySampleJob {
                size_t ti;
                mpq_class tv;
            };
            std::vector<VerifySampleJob> jobs;
            for (size_t ti = 0; ti < all_todos.size(); ++ti) {
                for (auto& tv : todo_samples[ti]) jobs.push_back({ti, std::move(tv)});
            }
            std::vector<std::string> sample_errs(jobs.size());
            std::atomic<bool> sample_fail{false};
            #pragma omp parallel for schedule(dynamic, 4) num_threads(n_threads)
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                if (sample_fail.load(std::memory_order_relaxed)) continue;
                const auto& td = all_todos[jobs[ji].ti];
                const auto& tile_imgs_sub = tile_img_subsets[static_cast<size_t>(td.tile_j)];
                std::vector<const Image*> active_imgs;
                active_imgs.reserve(td.active_owners.size());
                for (int ok : td.active_owners) {
                    active_imgs.push_back(&tile_imgs_sub[static_cast<size_t>(ok)]);
                }
                if (!subtract_minkowski_at_t_exact(
                        td.box.q[0], td.box.q[1], td.box.q[2], td.box.q[3],
                        active_imgs, td.branch, jobs[ji].tv)
                         .empty()) {
                    sample_errs[ji] = "positive-area uncovered interior remnant";
                    sample_fail.store(true, std::memory_order_relaxed);
                }
            }
            for (const auto& e : sample_errs) {
                if (!e.empty()) throw std::invalid_argument(e);
            }
        }
    }

    return "RSA_TERMINAL";
}

}  // namespace strict_barrier
