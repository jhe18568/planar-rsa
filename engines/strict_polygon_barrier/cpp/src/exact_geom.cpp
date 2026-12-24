#include "strict_barrier/exact_geom.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <omp.h>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace strict_barrier {

mpz_class floor_mpq(const mpq_class& q) {
    mpz_class out;
    mpz_fdiv_q(out.get_mpz_t(), q.get_num_mpz_t(), q.get_den_mpz_t());
    return out;
}

mpz_class ceil_mpq(const mpq_class& q) {
    mpz_class out;
    mpz_cdiv_q(out.get_mpz_t(), q.get_num_mpz_t(), q.get_den_mpz_t());
    return out;
}

mpq_class mod_period(const mpq_class& v, const mpq_class& period) {
    mpz_class k = floor_mpq(v / period);
    return v - mpq_class(k) * period;
}

mpq_class turn_cross(const QPoint& p, const QPoint& q, const QPoint& r) {
    return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
}

Polygon convex_hull(std::vector<QPoint> points) {
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());

    auto build_half = [](auto begin, auto end) {
        std::vector<QPoint> chain;
        for (auto it = begin; it != end; ++it) {
            while (chain.size() >= 2 &&
                   turn_cross(chain[chain.size() - 2], chain.back(), *it) <= 0) {
                chain.pop_back();
            }
            chain.push_back(*it);
        }
        if (!chain.empty()) chain.pop_back();
        return chain;
    };

    Polygon lower = build_half(points.begin(), points.end());
    Polygon upper = build_half(points.rbegin(), points.rend());
    lower.insert(lower.end(), upper.begin(), upper.end());
    if (lower.size() < 3) {
        throw std::invalid_argument("each convex part must have positive area");
    }
    return lower;
}

std::vector<Polygon> filled_rings(const std::vector<Polygon>& raw_rings) {
    if (raw_rings.empty()) {
        throw std::invalid_argument("each boundary ring needs at least three vertices");
    }
    for (const auto& r : raw_rings) {
        if (r.size() < 3) {
            throw std::invalid_argument("each boundary ring needs at least three vertices");
        }
    }
    if (raw_rings.size() == 1) {
        Polygon r = raw_rings[0];
        if (r.front() == r.back()) r.pop_back();
        if (r.size() >= 3) {
            Polygon h = convex_hull(r);
            if (h.size() == r.size()) {
                auto it = std::find(r.begin(), r.end(), h[0]);
                if (it != r.end()) {
                    Polygon ordered;
                    ordered.reserve(r.size());
                    ordered.insert(ordered.end(), it, r.end());
                    ordered.insert(ordered.end(), r.begin(), it);
                    Polygon rev;
                    rev.reserve(r.size());
                    rev.push_back(ordered[0]);
                    for (size_t i = ordered.size(); i > 1; --i) {
                        rev.push_back(ordered[i - 1]);
                    }
                    if (h == ordered || h == rev) {
                        return {std::move(h)};
                    }
                }
            }
        }
    }

    std::set<mpq_class> cuts_set;
    struct Edge {
        mpq_class minx, maxx, m, c;
    };
    std::vector<Edge> edges;
    for (const auto& ring : raw_rings) {
        for (const auto& p : ring) cuts_set.insert(p.x);
        size_t n = ring.size();
        for (size_t i = 0; i < n; ++i) {
            const QPoint& a = ring[i];
            const QPoint& b = ring[(i + 1) % n];
            if (a.x == b.x) continue;
            mpq_class slope = (b.y - a.y) / (b.x - a.x);
            mpq_class icpt = a.y - slope * a.x;
            edges.push_back({std::min(a.x, b.x), std::max(a.x, b.x), slope, icpt});
        }
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        for (size_t j = i + 1; j < edges.size(); ++j) {
            if (edges[i].m != edges[j].m) {
                mpq_class x = (edges[j].c - edges[i].c) / (edges[i].m - edges[j].m);
                if (std::max(edges[i].minx, edges[j].minx) < x &&
                    x < std::min(edges[i].maxx, edges[j].maxx)) {
                    cuts_set.insert(std::move(x));
                }
            }
        }
    }

    std::vector<mpq_class> cuts(cuts_set.begin(), cuts_set.end());
    std::vector<Polygon> pieces;
    for (size_t ci = 0; ci + 1 < cuts.size(); ++ci) {
        const mpq_class& l = cuts[ci];
        const mpq_class& r = cuts[ci + 1];
        mpq_class mid = (l + r) / 2;
        struct Crossing {
            mpq_class y, m, c;
        };
        std::vector<Crossing> crossings;
        for (const auto& e : edges) {
            if (e.minx < mid && mid < e.maxx) {
                crossings.push_back({e.m * mid + e.c, e.m, e.c});
            }
        }
        if (crossings.size() % 2 != 0) {
            throw std::invalid_argument("open polygonal boundary");
        }
        std::sort(crossings.begin(), crossings.end(),
                  [](const Crossing& a, const Crossing& b) {
                      if (a.y != b.y) return a.y < b.y;
                      if (a.m != b.m) return a.m < b.m;
                      return a.c < b.c;
                  });
        for (size_t i = 0; i < crossings.size(); i += 2) {
            const auto& bot = crossings[i];
            const auto& top = crossings[i + 1];
            if (bot.y != top.y) {
                std::vector<QPoint> trap = {
                    {l, bot.m * l + bot.c},
                    {l, top.m * l + top.c},
                    {r, bot.m * r + bot.c},
                    {r, top.m * r + top.c},
                };
                pieces.push_back(convex_hull(std::move(trap)));
            }
        }
    }
    if (pieces.empty()) {
        throw std::invalid_argument("empty polygon interior");
    }
    return pieces;
}

static QPoint parse_qpoint(const JsonValue& arr) {
    const auto& v = arr.as_array();
    if (v.size() != 2) throw std::invalid_argument("point must have 2 coordinates");
    return {json_to_mpq(v[0]), json_to_mpq(v[1])};
}

std::vector<Polygon> parse_parts(const JsonValue& obj, const std::string& single_key) {
    const JsonValue* p_parts = obj.find("parts");
    const JsonValue* p_rings = obj.find("rings");
    const JsonValue* p_single = obj.find(single_key);
    int present = (p_parts != nullptr) + (p_rings != nullptr) + (p_single != nullptr);
    if (present != 1) {
        throw std::invalid_argument("supply exactly one polygon representation");
    }
    if (p_parts != nullptr) {
        const auto& arr = p_parts->as_array();
        if (arr.empty()) throw std::invalid_argument("empty convex decomposition");
        std::vector<Polygon> out;
        out.reserve(arr.size());
        for (const auto& part_v : arr) {
            Polygon pts;
            for (const auto& pt : part_v.as_array()) pts.push_back(parse_qpoint(pt));
            out.push_back(convex_hull(std::move(pts)));
        }
        return out;
    }
    if (p_rings != nullptr) {
        std::vector<Polygon> rings;
        for (const auto& r_v : p_rings->as_array()) {
            Polygon pts;
            for (const auto& pt : r_v.as_array()) pts.push_back(parse_qpoint(pt));
            rings.push_back(std::move(pts));
        }
        return filled_rings(rings);
    }
    Polygon single;
    for (const auto& pt : p_single->as_array()) single.push_back(parse_qpoint(pt));
    return filled_rings({std::move(single)});
}

std::vector<Image> compute_owner_lifts_against_probes(
    const JsonValue& owner_obj,
    const std::vector<Polygon>& probes,
    const mpq_class& period,
    mpfr_t tmp) {
    QPoint center = parse_qpoint(owner_obj.at("center"));
    auto bodies = parse_parts(owner_obj, "vertices");
    std::vector<Image> images;

    for (const auto& body : bodies) {
        Polygon a;
        a.reserve(body.size());
        mpq_class min_ax = body[0].x + center.x, max_ax = min_ax;
        mpq_class min_ay = body[0].y + center.y, max_ay = min_ay;
        for (const auto& pt : body) {
            QPoint sp{pt.x + center.x, pt.y + center.y};
            if (sp.x < min_ax) min_ax = sp.x;
            if (sp.x > max_ax) max_ax = sp.x;
            if (sp.y < min_ay) min_ay = sp.y;
            if (sp.y > max_ay) max_ay = sp.y;
            a.push_back(std::move(sp));
        }
        for (const auto& q : probes) {
            mpq_class r = 0;
            for (const auto& qp : q) {
                mpq_class d = abs(qp.x) + abs(qp.y);
                if (d > r) r = d;
            }
            mpq_class low_x = min_ax - r, high_x = max_ax + r;
            mpq_class low_y = min_ay - r, high_y = max_ay + r;
            mpz_class ix0 = ceil_mpq(-high_x / period);
            mpz_class ix1 = floor_mpq((period - low_x) / period);
            mpz_class iy0 = ceil_mpq(-high_y / period);
            mpz_class iy1 = floor_mpq((period - low_y) / period);
            for (mpz_class i = ix0; i <= ix1; ++i) {
                mpq_class dx = mpq_class(i) * period;
                for (mpz_class j = iy0; j <= iy1; ++j) {
                    mpq_class dy = mpq_class(j) * period;
                    Image img;
                    img.a.reserve(a.size());
                    for (const auto& p : a) img.a.push_back({p.x + dx, p.y + dy});
                    img.q = q;
                    img.bbox[0] = low_x + dx;
                    img.bbox[1] = high_x + dx;
                    img.bbox[2] = low_y + dy;
                    img.bbox[3] = high_y + dy;
                    for (int k = 0; k < 4; ++k) {
                        img.dbbox[k] = DInterval::from_mpq(img.bbox[k], tmp);
                    }
                    images.push_back(std::move(img));
                }
            }
        }
    }
    return images;
}

SceneData parse_and_lift_scene(const JsonValue& scene, int workers) {
    const JsonValue* field_v = scene.find("field");
    if (field_v != nullptr && !field_v->is_null()) {
        throw std::invalid_argument(
            "C++ rational solver requires rational coordinates (field=null)");
    }
    SceneData sd;
    sd.period = json_to_mpq(scene.at("spatial_period"));
    if (sd.period <= 0) {
        throw std::invalid_argument("spatial_period must be positive");
    }
    sd.candidate_parts = parse_parts(scene, "candidate_polygon");
    const auto& owners = scene.at("owners").as_array();
    const size_t n_owners = owners.size();
    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();

    if (n_owners < 32 || n_threads <= 1) {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        sd.images.reserve(n_owners * sd.candidate_parts.size());
        for (const auto& ow : owners) {
            auto imgs = compute_owner_lifts_against_probes(ow, sd.candidate_parts, sd.period, tmp);
            sd.images.insert(sd.images.end(),
                             std::make_move_iterator(imgs.begin()),
                             std::make_move_iterator(imgs.end()));
        }
        mpfr_clear(tmp);
        return sd;
    }

    std::vector<std::vector<Image>> per_owner(n_owners);
    std::string first_err;
    #pragma omp parallel num_threads(n_threads)
    {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        #pragma omp for schedule(dynamic, 8)
        for (size_t oi = 0; oi < n_owners; ++oi) {
            try {
                per_owner[oi] = compute_owner_lifts_against_probes(
                    owners[oi], sd.candidate_parts, sd.period, tmp);
            } catch (const std::exception& ex) {
                #pragma omp critical
                {
                    if (first_err.empty()) first_err = ex.what();
                }
            }
        }
        mpfr_clear(tmp);
    }
    if (!first_err.empty()) throw std::invalid_argument(first_err);

    size_t total_imgs = 0;
    for (const auto& v : per_owner) total_imgs += v.size();
    sd.images.reserve(total_imgs);
    for (auto& v : per_owner) {
        sd.images.insert(sd.images.end(),
                         std::make_move_iterator(v.begin()),
                         std::make_move_iterator(v.end()));
    }
    return sd;
}

mpz_class compute_default_grid_z(const mpq_class& period, const std::vector<Polygon>& cand_parts) {
    mpq_class radius = 0;
    for (const auto& piece : cand_parts) {
        for (const auto& p : piece) {
            mpq_class d = abs(p.x) + abs(p.y);
            if (d > radius) radius = d;
        }
    }
    if (radius <= 0) throw std::invalid_argument("zero radius candidate polygon");
    mpz_class idx = floor_mpq(period / (4 * radius));
    return (idx < 1) ? mpz_class(1) : idx;
}

int64_t compute_default_grid(const mpq_class& period, const std::vector<Polygon>& cand_parts) {
    mpz_class idx = compute_default_grid_z(period, cand_parts);
    if (!mpz_fits_slong_p(idx.get_mpz_t())) {
        return std::numeric_limits<int64_t>::max();
    }
    return mpz_get_si(idx.get_mpz_t());
}

std::optional<int64_t> index_tiles_cpp_z(
    const mpq_class& period,
    const std::vector<Image>& images,
    const mpz_class& g_z,
    std::vector<std::vector<int>>& out_tile_indices) {
    if (g_z <= 0) throw std::invalid_argument("invalid grid size");
    mpq_class step = period / mpq_class(g_z);

    struct Span {
        mpz_class x0, x1, y0, y1;  // inclusive [x0, x1], [y0, y1]
    };
    std::vector<Span> spans;
    spans.reserve(images.size());
    mpz_class count = 0;
    for (const auto& img : images) {
        mpz_class x0 = ceil_mpq(img.bbox[0] / step) - 1;
        if (x0 < 0) x0 = 0;
        mpz_class x1 = floor_mpq(img.bbox[1] / step);
        if (x1 > g_z - 1) x1 = g_z - 1;

        mpz_class y0 = ceil_mpq(img.bbox[2] / step) - 1;
        if (y0 < 0) y0 = 0;
        mpz_class y1 = floor_mpq(img.bbox[3] / step);
        if (y1 > g_z - 1) y1 = g_z - 1;

        mpz_class nx = (x1 >= x0) ? (x1 - x0 + 1) : mpz_class(0);
        mpz_class ny = (y1 >= y0) ? (y1 - y0 + 1) : mpz_class(0);
        count += nx * ny;
        spans.push_back({std::move(x0), std::move(x1), std::move(y0), std::move(y1)});
    }

    mpz_class total_tiles = g_z * g_z;
    if (count < total_tiles) {
        size_t lim = static_cast<size_t>(count.get_ui()) + 1;
        std::vector<uint8_t> occupied(lim, 0);
        for (const auto& sp : spans) {
            for (mpz_class x = sp.x0; x <= sp.x1; ++x) {
                for (mpz_class y = sp.y0; y <= sp.y1; ++y) {
                    mpz_class j = x * g_z + y;
                    if (j <= count) occupied[static_cast<size_t>(j.get_ui())] = 1;
                }
            }
        }
        for (size_t i = 0; i < lim; ++i) {
            if (!occupied[i]) return static_cast<int64_t>(i);
        }
        throw std::logic_error("unreachable empty tile scan");
    }

    if (!mpz_fits_slong_p(g_z.get_mpz_t())) {
        throw std::invalid_argument("grid exceeds dense host memory");
    }
    int64_t grid = mpz_get_si(g_z.get_mpz_t());
    size_t n_tiles = static_cast<size_t>(grid) * static_cast<size_t>(grid);
    out_tile_indices.assign(n_tiles, {});
    for (int img_i = 0; img_i < static_cast<int>(images.size()); ++img_i) {
        const auto& sp = spans[img_i];
        int64_t x0 = static_cast<int64_t>(sp.x0.get_si());
        int64_t x1 = static_cast<int64_t>(sp.x1.get_si());
        int64_t y0 = static_cast<int64_t>(sp.y0.get_si());
        int64_t y1 = static_cast<int64_t>(sp.y1.get_si());
        for (int64_t x = x0; x <= x1; ++x) {
            for (int64_t y = y0; y <= y1; ++y) {
                out_tile_indices[static_cast<size_t>(x * grid + y)].push_back(img_i);
            }
        }
    }
    return std::nullopt;
}

std::optional<int64_t> index_tiles_cpp(
    const mpq_class& period,
    const std::vector<Image>& images,
    int64_t grid,
    std::vector<std::vector<int>>& out_tile_indices) {
    return index_tiles_cpp_z(period, images, mpz_class(std::to_string(grid)), out_tile_indices);
}

Box make_tile_box_z(const mpq_class& period, const mpz_class& grid_z, int64_t tile_j, mpfr_t tmp) {
    mpq_class step = period / mpq_class(grid_z);
    mpz_class tj(std::to_string(tile_j));
    mpz_class tx, ty;
    mpz_fdiv_qr(tx.get_mpz_t(), ty.get_mpz_t(), tj.get_mpz_t(), grid_z.get_mpz_t());
    Box b;
    b.q[0] = step * mpq_class(tx);
    b.q[1] = step * mpq_class(tx + 1);
    b.q[2] = step * mpq_class(ty);
    b.q[3] = step * mpq_class(ty + 1);
    b.q[4] = mpq_class(-1);
    b.q[5] = mpq_class(1);
    b.sync_intervals(tmp);
    return b;
}

Box make_tile_box(const mpq_class& period, int64_t grid, int64_t tile_j, mpfr_t tmp) {
    return make_tile_box_z(period, mpz_class(std::to_string(grid)), tile_j, tmp);
}

std::pair<Box, Box> split_box_cpp(const Box& b, int depth, mpfr_t tmp) {
    int k = 2 * (depth % 3);
    mpq_class mid = (b.q[k] + b.q[k + 1]) / 2;
    DInterval dmid = DInterval::from_mpq(mid, tmp);
    Box left = b;
    Box right = b;
    left.q[k + 1] = mid;
    left.d[k + 1] = dmid;
    right.q[k] = mid;
    right.d[k] = dmid;
    return {std::move(left), std::move(right)};
}

bool polygons_overlap_interior_exact(const Polygon& body_a, const Polygon& body_b) {
    auto test_axes = [&](const Polygon& ref) -> bool {
        size_t n = ref.size();
        for (size_t i = 0; i < n; ++i) {
            const QPoint& p = ref[i];
            const QPoint& q = ref[(i + 1) % n];
            mpq_class nx = q.y - p.y;
            mpq_class ny = p.x - q.x;
            mpq_class a_min = nx * body_a[0].x + ny * body_a[0].y;
            mpq_class a_max = a_min;
            for (size_t j = 1; j < body_a.size(); ++j) {
                mpq_class v = nx * body_a[j].x + ny * body_a[j].y;
                if (v < a_min) a_min = v;
                if (v > a_max) a_max = v;
            }
            mpq_class b_min = nx * body_b[0].x + ny * body_b[0].y;
            mpq_class b_max = b_min;
            for (size_t j = 1; j < body_b.size(); ++j) {
                mpq_class v = nx * body_b[j].x + ny * body_b[j].y;
                if (v < b_min) b_min = v;
                if (v > b_max) b_max = v;
            }
            if (a_max <= b_min || b_max <= a_min) return true;
        }
        return false;
    };
    if (test_axes(body_a)) return false;
    if (test_axes(body_b)) return false;
    return true;
}

void validate_scene_zero_overlap_linear(const JsonValue& scene) {
    const JsonValue* field_v = scene.find("field");
    if (field_v != nullptr && !field_v->is_null()) {
        throw std::invalid_argument("handoff gate requires rational scene (field=null)");
    }
    mpq_class period = json_to_mpq(scene.at("spatial_period"));
    if (period <= 0) throw std::invalid_argument("spatial_period must be positive");
    parse_parts(scene, "candidate_polygon");
    const auto& owners = scene.at("owners").as_array();
    if (owners.empty()) return;

    struct BodyRec {
        size_t owner_idx;
        Polygon shifted;
        mpq_class al, ar, ab, at;
        int64_t ix0, ix1, iy0, iy1;
    };
    std::vector<BodyRec> body_records;
    mpq_class max_span = 0;

    for (size_t oi = 0; oi < owners.size(); ++oi) {
        QPoint c = parse_qpoint(owners[oi].at("center"));
        c.x = mod_period(c.x, period);
        c.y = mod_period(c.y, period);
        for (const auto& body : parse_parts(owners[oi], "vertices")) {
            BodyRec br;
            br.owner_idx = oi;
            br.shifted.reserve(body.size());
            br.al = br.ar = body[0].x + c.x;
            br.ab = br.at = body[0].y + c.y;
            for (const auto& p : body) {
                QPoint sp{p.x + c.x, p.y + c.y};
                if (sp.x < br.al) br.al = sp.x;
                if (sp.x > br.ar) br.ar = sp.x;
                if (sp.y < br.ab) br.ab = sp.y;
                if (sp.y > br.at) br.at = sp.y;
                br.shifted.push_back(std::move(sp));
            }
            mpq_class span = std::max(br.ar - br.al, br.at - br.ab);
            if (span > max_span) max_span = span;
            body_records.push_back(std::move(br));
        }
    }

    if (body_records.size() <= 1) return;
    if (max_span <= 0) throw std::invalid_argument("degenerate zero-span polygon");

    mpz_class g_raw = floor_mpq(period / max_span);
    int64_t grid_n = (g_raw < 1) ? 1 : (mpz_fits_slong_p(g_raw.get_mpz_t()) ? g_raw.get_si() : 1048576);
    mpq_class step = period / mpq_class(mpz_class(std::to_string(grid_n)));

    struct CellKey {
        int64_t wx, wy;
        bool operator==(const CellKey& o) const noexcept { return wx == o.wx && wy == o.wy; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const noexcept {
            return static_cast<size_t>(k.wx) * 73856093ULL ^
                   static_cast<size_t>(k.wy) * 19349663ULL;
        }
    };
    auto wrap_idx = [grid_n](int64_t v) -> int64_t {
        int64_t r = v % grid_n;
        return (r < 0) ? (r + grid_n) : r;
    };

    std::unordered_map<CellKey, std::vector<size_t>, CellHash> buckets;
    buckets.reserve(body_records.size() * 4);
    for (size_t bi = 0; bi < body_records.size(); ++bi) {
        auto& br = body_records[bi];
        br.ix0 = floor_mpq(br.al / step).get_si();
        br.ix1 = floor_mpq(br.ar / step).get_si();
        br.iy0 = floor_mpq(br.ab / step).get_si();
        br.iy1 = floor_mpq(br.at / step).get_si();
        for (int64_t ix = br.ix0; ix <= br.ix1; ++ix) {
            int64_t wx = wrap_idx(ix);
            for (int64_t iy = br.iy0; iy <= br.iy1; ++iy) {
                buckets[{wx, wrap_idx(iy)}].push_back(bi);
            }
        }
    }

    struct CheckKey {
        size_t a, b;
        int64_t sx, sy;
        bool operator==(const CheckKey& o) const noexcept {
            return a == o.a && b == o.b && sx == o.sx && sy == o.sy;
        }
    };
    struct CheckHash {
        size_t operator()(const CheckKey& k) const noexcept {
            size_t h = k.a * 1000003ULL ^ k.b * 999983ULL;
            h ^= static_cast<size_t>(k.sx) * 2654435761ULL;
            h ^= static_cast<size_t>(k.sy) * 2246822519ULL;
            return h;
        }
    };
    std::unordered_set<CheckKey, CheckHash> checked;

    for (size_t ba = 0; ba < body_records.size(); ++ba) {
        const auto& rec_a = body_records[ba];
        for (int64_t ix = rec_a.ix0; ix <= rec_a.ix1; ++ix) {
            int64_t wx = wrap_idx(ix);
            for (int64_t iy = rec_a.iy0; iy <= rec_a.iy1; ++iy) {
                auto it = buckets.find({wx, wrap_idx(iy)});
                if (it == buckets.end()) continue;
                for (size_t bb : it->second) {
                    const auto& rec_b = body_records[bb];
                    if (rec_b.owner_idx <= rec_a.owner_idx) continue;
                    int64_t sx_lo = ceil_mpq((rec_a.al - rec_b.ar) / period).get_si();
                    int64_t sx_hi = floor_mpq((rec_a.ar - rec_b.al) / period).get_si();
                    int64_t sy_lo = ceil_mpq((rec_a.ab - rec_b.at) / period).get_si();
                    int64_t sy_hi = floor_mpq((rec_a.at - rec_b.ab) / period).get_si();
                    for (int64_t sx = sx_lo; sx <= sx_hi; ++sx) {
                        mpq_class dx = mpq_class(static_cast<signed long>(sx)) * period;
                        if (!(rec_b.al + dx < rec_a.ar && rec_a.al < rec_b.ar + dx)) continue;
                        for (int64_t sy = sy_lo; sy <= sy_hi; ++sy) {
                            CheckKey ck{ba, bb, sx, sy};
                            if (!checked.insert(ck).second) continue;
                            mpq_class dy = mpq_class(static_cast<signed long>(sy)) * period;
                            if (rec_b.ab + dy < rec_a.at && rec_a.ab < rec_b.at + dy) {
                                Polygon moved_b;
                                moved_b.reserve(rec_b.shifted.size());
                                for (const auto& p : rec_b.shifted) {
                                    moved_b.push_back({p.x + dx, p.y + dy});
                                }
                                if (polygons_overlap_interior_exact(rec_a.shifted, moved_b)) {
                                    throw std::invalid_argument(
                                        "initial configuration contains overlapping owners: " +
                                        std::to_string(rec_a.owner_idx) + ", " +
                                        std::to_string(rec_b.owner_idx));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

std::pair<int, mpq_class> theta_to_branch_t(double theta) {
    constexpr double PI = std::numbers::pi;
    constexpr double TWO_PI = 2.0 * PI;
    double th = std::fmod(theta, TWO_PI);
    if (th < 0.0) th += TWO_PI;
    auto exact_q = [](double val) {
        mpq_class q;
        mpq_set_d(q.get_mpq_t(), val);
        if (q < -1) q = -1;
        if (q > 1) q = 1;
        return q;
    };
    if (th <= 0.5 * PI) {
        return {1, exact_q(std::tan(0.5 * th))};
    }
    if (th >= 1.5 * PI) {
        return {1, exact_q(std::tan(0.5 * (th - TWO_PI)))};
    }
    return {-1, exact_q(std::tan(0.5 * (th - PI)))};
}

JsonValue make_rotated_owner(
    const std::vector<Polygon>& cand_parts,
    const mpq_class& x,
    const mpq_class& y,
    int branch,
    const mpq_class& t_q) {
    mpq_class den = 1 + t_q * t_q;
    mpq_class c = mpq_class(branch) * (1 - t_q * t_q) / den;
    mpq_class s = mpq_class(branch) * (2 * t_q) / den;

    JsonValue owner = JsonValue::make_object();
    std::vector<JsonValue> center_arr;
    center_arr.push_back(mpq_to_json(x));
    center_arr.push_back(mpq_to_json(y));
    owner.obj_val["center"] = JsonValue::make_array(std::move(center_arr));

    auto rot_part = [&](const Polygon& poly) {
        std::vector<JsonValue> pts;
        pts.reserve(poly.size());
        for (const auto& p : poly) {
            mpq_class rx = c * p.x - s * p.y;
            mpq_class ry = s * p.x + c * p.y;
            pts.push_back(JsonValue::make_array({mpq_to_json(rx), mpq_to_json(ry)}));
        }
        return JsonValue::make_array(std::move(pts));
    };

    if (cand_parts.size() == 1) {
        owner.obj_val["vertices"] = rot_part(cand_parts[0]);
    } else {
        std::vector<JsonValue> parts_json;
        parts_json.reserve(cand_parts.size());
        for (const auto& poly : cand_parts) parts_json.push_back(rot_part(poly));
        owner.obj_val["parts"] = JsonValue::make_array(std::move(parts_json));
    }
    return owner;
}

JsonValue convert_fp64_poses_to_rational_scene(
    const JsonValue& candidate_polygon_json,
    const std::vector<Fp64Pose>& poses,
    const mpq_class& period) {
    if (period <= 0) throw std::invalid_argument("spatial_period must be positive");
    JsonValue probe_holder = JsonValue::make_object();
    probe_holder.obj_val["candidate_polygon"] = candidate_polygon_json;
    auto cand_parts = parse_parts(probe_holder, "candidate_polygon");

    std::vector<JsonValue> owners_json;
    owners_json.reserve(poses.size());
    for (const auto& pose : poses) {
        mpq_class qx, qy;
        mpq_set_d(qx.get_mpq_t(), pose.x);
        mpq_set_d(qy.get_mpq_t(), pose.y);
        qx = mod_period(qx, period);
        qy = mod_period(qy, period);
        auto [branch, t_q] = theta_to_branch_t(pose.theta);
        owners_json.push_back(make_rotated_owner(cand_parts, qx, qy, branch, t_q));
    }
    JsonValue out = JsonValue::make_object();
    out.obj_val["spatial_period"] = mpq_to_json(period);
    out.obj_val["candidate_polygon"] = candidate_polygon_json;
    out.obj_val["owners"] = JsonValue::make_array(std::move(owners_json));
    return out;
}

}  // namespace strict_barrier
