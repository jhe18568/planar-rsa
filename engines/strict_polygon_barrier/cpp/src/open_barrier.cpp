#include "strict_barrier/open_barrier.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <omp.h>
#include <stdexcept>

namespace strict_barrier {

namespace {

mpz_class gcd_pos(const mpz_class& a, const mpz_class& b) {
    mpz_class g;
    mpz_gcd(g.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
    return g;
}

mpz_class lcm_pos(const mpz_class& a, const mpz_class& b) {
    if (a == 0 || b == 0) return mpz_class(0);
    mpz_class l;
    mpz_lcm(l.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
    if (l < 0) l = -l;
    return l;
}

}  // namespace

// -------------------- ZPoly --------------------

ZPoly ZPoly::operator+(const ZPoly& o) const {
    ZPoly r;
    size_t n = std::max(c.size(), o.c.size());
    r.c.resize(n, 0);
    for (size_t i = 0; i < c.size(); ++i) r.c[i] += c[i];
    for (size_t i = 0; i < o.c.size(); ++i) r.c[i] += o.c[i];
    r.trim();
    return r;
}

ZPoly ZPoly::operator-(const ZPoly& o) const {
    ZPoly r;
    size_t n = std::max(c.size(), o.c.size());
    r.c.resize(n, 0);
    for (size_t i = 0; i < c.size(); ++i) r.c[i] += c[i];
    for (size_t i = 0; i < o.c.size(); ++i) r.c[i] -= o.c[i];
    r.trim();
    return r;
}

ZPoly ZPoly::operator-() const {
    ZPoly r;
    r.c.reserve(c.size());
    for (const auto& v : c) r.c.push_back(-v);
    return r;
}

ZPoly ZPoly::operator*(const ZPoly& o) const {
    if (c.empty() || o.c.empty()) return {};
    ZPoly r;
    r.c.assign(c.size() + o.c.size() - 1, 0);
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i] == 0) continue;
        for (size_t j = 0; j < o.c.size(); ++j) {
            if (o.c[j] != 0) r.c[i + j] += c[i] * o.c[j];
        }
    }
    r.trim();
    return r;
}

ZPoly ZPoly::scale(const mpz_class& k) const {
    if (k == 0 || c.empty()) return {};
    ZPoly r;
    r.c.reserve(c.size());
    for (const auto& v : c) r.c.push_back(v * k);
    return r;
}

ZPoly ZPoly::derivative() const {
    if (c.size() <= 1) return {};
    ZPoly r;
    r.c.reserve(c.size() - 1);
    for (size_t i = 1; i < c.size(); ++i) {
        r.c.push_back(c[i] * static_cast<unsigned long>(i));
    }
    r.trim();
    return r;
}

mpq_class ZPoly::eval(const mpq_class& t) const {
    if (c.empty()) return mpq_class(0);
    mpq_class acc(c.back());
    for (size_t i = c.size() - 1; i > 0; --i) {
        acc = acc * t + mpq_class(c[i - 1]);
    }
    return acc;
}

int ZPoly::eval_sgn(const mpz_class& num, const mpz_class& den) const {
    if (c.empty()) return 0;
    int d = degree();
    if (d == 0) return mpz_sgn(c[0].get_mpz_t());
    mpz_class sum = 0;
    mpz_class num_pow = 1;
    std::vector<mpz_class> den_pows(static_cast<size_t>(d + 1));
    den_pows[0] = 1;
    for (int i = 1; i <= d; ++i) den_pows[i] = den_pows[i - 1] * den;
    for (int i = 0; i <= d; ++i) {
        if (c[i] != 0) sum += c[i] * num_pow * den_pows[d - i];
        if (i < d) num_pow *= num;
    }
    return mpz_sgn(sum.get_mpz_t());
}

ZPoly ZPoly::primitive_pos() const {
    if (c.empty()) return {};
    mpz_class g = 0;
    for (const auto& v : c) {
        if (v != 0) {
            g = (g == 0) ? abs(v) : gcd_pos(g, abs(v));
            if (g == 1) break;
        }
    }
    if (g <= 1) return *this;
    ZPoly r;
    r.c.reserve(c.size());
    for (const auto& v : c) r.c.push_back(v / g);
    return r;
}

ZPoly ZPoly::primitive_monic_sign() const {
    ZPoly p = primitive_pos();
    if (p.c.empty()) return p;
    if (p.c.back() < 0) return -p;
    return p;
}

ZPoly ZPoly::pos_rem(ZPoly a, const ZPoly& b) {
    a.trim();
    if (a.empty()) return {};
    int db = b.degree();
    if (db < 0) throw std::invalid_argument("division by zero polynomial");
    const mpz_class& lcb = b.c.back();
    mpz_class abs_lcb = abs(lcb);
    int sgn_lcb = (lcb > 0) ? 1 : -1;
    while (a.degree() >= db) {
        int shift = a.degree() - db;
        mpz_class lca = a.c.back();
        for (size_t i = 0; i < a.c.size(); ++i) a.c[i] *= abs_lcb;
        mpz_class factor = lca * sgn_lcb;
        for (int i = 0; i <= db; ++i) {
            a.c[static_cast<size_t>(i + shift)] -= factor * b.c[static_cast<size_t>(i)];
        }
        a.trim();
        if (!a.empty()) a = a.primitive_pos();
    }
    return a.primitive_pos();
}

ZPoly ZPoly::exact_div_pos_sign(ZPoly a, const ZPoly& b) {
    int da = a.degree(), db = b.degree();
    if (da < db) return {};
    int steps = da - db + 1;
    const mpz_class& lcb = b.c.back();
    mpz_class abs_lcb = abs(lcb);
    std::vector<mpz_class> q(static_cast<size_t>(steps), 0);
    mpz_class scale = 1;
    for (int s = 0; s < steps; ++s) scale *= abs_lcb;
    for (auto& v : a.c) v *= scale;
    for (int shift = steps - 1; shift >= 0; --shift) {
        if (static_cast<int>(a.c.size()) - 1 < db + shift) continue;
        mpz_class coeff = a.c[static_cast<size_t>(db + shift)] / lcb;
        q[static_cast<size_t>(shift)] = coeff;
        for (int i = 0; i <= db; ++i) {
            a.c[static_cast<size_t>(i + shift)] -= coeff * b.c[static_cast<size_t>(i)];
        }
    }
    ZPoly res{std::move(q)};
    res.trim();
    return res.primitive_pos();
}

ZPoly ZPoly::gcd(ZPoly a, ZPoly b) {
    a = a.primitive_monic_sign();
    b = b.primitive_monic_sign();
    if (a.empty()) return b;
    if (b.empty()) return a;
    while (!b.empty()) {
        ZPoly r = pos_rem(std::move(a), b);
        a = std::move(b);
        b = r.primitive_monic_sign();
    }
    return a.primitive_monic_sign();
}

ZPoly ZPoly::square_free_part(bool preserve_sign) const {
    if (c.empty()) return {};
    if (degree() <= 0) {
        if (preserve_sign) return primitive_pos();
        return primitive_monic_sign();
    }
    ZPoly p0 = primitive_pos();
    ZPoly der = p0.derivative();
    ZPoly g = gcd(p0, der);
    ZPoly res = (g.degree() > 0) ? exact_div_pos_sign(std::move(p0), g) : std::move(p0);
    return preserve_sign ? res.primitive_pos() : res.primitive_monic_sign();
}

size_t ZPolyHash::operator()(const ZPoly& p) const noexcept {
    size_t h = p.c.size();
    for (const auto& v : p.c) {
        size_t vh = static_cast<size_t>(mpz_get_si(v.get_mpz_t())) ^
                    (mpz_size(v.get_mpz_t()) * 0x9e3779b97f4a7c15ULL);
        h ^= vh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

size_t LineKeyHash::operator()(const LineKey& k) const noexcept {
    size_t h = 0;
    for (int i = 0; i < 9; ++i) {
        size_t vh = static_cast<size_t>(mpz_get_si(k.coeffs[i].get_num_mpz_t())) ^
                    (static_cast<size_t>(mpz_get_si(k.coeffs[i].get_den_mpz_t())) * 1315423911ULL);
        h ^= vh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

size_t DirKeyHash::operator()(const DirKey& k) const noexcept {
    size_t h = 0;
    for (int i = 0; i < 6; ++i) {
        size_t vh = static_cast<size_t>(mpz_get_si(k.coeffs[i].get_num_mpz_t())) ^
                    (static_cast<size_t>(mpz_get_si(k.coeffs[i].get_den_mpz_t())) * 2654435761ULL);
        h ^= vh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

// -------------------- BranchWorld Construction --------------------

namespace {

void add_line_from_key(BranchWorld& w, const LineKey& lk, mpfr_t tmp,
                       std::vector<int>& out_group_row) {
    auto it = w.line_map.find(lk);
    if (it != w.line_map.end()) {
        out_group_row.push_back(it->second);
        return;
    }
    DirKey dk;
    for (int i = 0; i < 6; ++i) dk.coeffs[i] = lk.coeffs[i];
    int dir_id = -1;
    auto dit = w.dir_map.find(dk);
    if (dit != w.dir_map.end()) {
        dir_id = dit->second;
    } else {
        dir_id = static_cast<int>(w.dir_a.size());
        w.dir_map.emplace(dk, dir_id);
        mpz_class lcm_ab = 1;
        for (int i = 0; i < 6; ++i) lcm_ab = lcm_pos(lcm_ab, dk.coeffs[i].get_den());
        ZPoly da, db;
        da.c.resize(3);
        db.c.resize(3);
        for (int k = 0; k < 3; ++k) {
            da.c[k] = dk.coeffs[k].get_num() * (lcm_ab / dk.coeffs[k].get_den());
            db.c[k] = dk.coeffs[3 + k].get_num() * (lcm_ab / dk.coeffs[3 + k].get_den());
        }
        da.trim();
        db.trim();
        w.dir_a.push_back(std::move(da));
        w.dir_b.push_back(std::move(db));
    }

    LineTriple lt;
    lt.dir_id = dir_id;
    mpz_class lcm_all = 1;
    for (int i = 0; i < 9; ++i) lcm_all = lcm_pos(lcm_all, lk.coeffs[i].get_den());
    lt.a.c.resize(3);
    lt.b.c.resize(3);
    lt.c.c.resize(3);
    for (int k = 0; k < 3; ++k) {
        lt.qa[k] = lk.coeffs[k];
        lt.qb[k] = lk.coeffs[3 + k];
        lt.qc[k] = lk.coeffs[6 + k];
        lt.dqa[k] = DInterval::from_mpq(lt.qa[k], tmp);
        lt.dqb[k] = DInterval::from_mpq(lt.qb[k], tmp);
        lt.dqc[k] = DInterval::from_mpq(lt.qc[k], tmp);
        lt.a.c[k] = lt.qa[k].get_num() * (lcm_all / lt.qa[k].get_den());
        lt.b.c[k] = lt.qb[k].get_num() * (lcm_all / lt.qb[k].get_den());
        lt.c.c[k] = lt.qc[k].get_num() * (lcm_all / lt.qc[k].get_den());
    }
    lt.a.trim();
    lt.b.trim();
    lt.c.trim();

    int lid = static_cast<int>(w.lines.size());
    w.lines.push_back(std::move(lt));
    w.line_dir.push_back(dir_id);
    w.line_map.emplace(lk, lid);
    out_group_row.push_back(lid);
}

// R(branch, t) numerator on u=(x,y):
// rx = branch * ((x) + (2*(-y)) t + (-x) t^2), ry = branch * ((y) + (2*x) t + (-y) t^2)
void fill_rot_coeffs(const mpq_class& ux, const mpq_class& uy, int branch,
                     mpq_class rx[3], mpq_class ry[3]) {
    mpq_class b(branch);
    rx[0] = b * ux;
    rx[1] = b * (-2 * uy);
    rx[2] = b * (-ux);
    ry[0] = b * uy;
    ry[1] = b * (2 * ux);
    ry[2] = b * (-uy);
}

}  // namespace

void add_image_to_world(BranchWorld& w, const Image& img, mpfr_t tmp) {
    ImageObstacle obs;
    for (int i = 0; i < 4; ++i) {
        obs.bbox[i] = img.bbox[i];
        obs.dbbox[i] = img.dbbox[i];
    }
    const size_t na = img.a.size();
    const size_t nq = img.q.size();
    obs.groups.reserve(na + nq);

    // Outward normals of A
    for (size_t i = 0; i < na; ++i) {
        const QPoint& v = img.a[i];
        const QPoint& v_next = img.a[(i + 1) % na];
        mpq_class nx = v_next.y - v.y;
        mpq_class ny = v.x - v_next.x;
        mpq_class dot_v = nx * v.x + ny * v.y;
        std::vector<int> row;
        row.reserve(nq);
        for (const auto& qp : img.q) {
            mpq_class rx[3], ry[3];
            fill_rot_coeffs(qp.x, qp.y, w.branch, rx, ry);
            LineKey lk;
            // (-nx*D, -ny*D, dot_v*D - nx*rx - ny*ry), where D = 1 + t^2 = [1, 0, 1]
            lk.coeffs[0] = -nx; lk.coeffs[1] = 0; lk.coeffs[2] = -nx;
            lk.coeffs[3] = -ny; lk.coeffs[4] = 0; lk.coeffs[5] = -ny;
            lk.coeffs[6] = dot_v - nx * rx[0] - ny * ry[0];
            lk.coeffs[7] = -nx * rx[1] - ny * ry[1];
            lk.coeffs[8] = dot_v - nx * rx[2] - ny * ry[2];
            add_line_from_key(w, lk, tmp, row);
        }
        obs.groups.push_back(std::move(row));
    }

    // Outward normals of Q
    for (size_t i = 0; i < nq; ++i) {
        const QPoint& wp = img.q[i];
        const QPoint& w_next = img.q[(i + 1) % nq];
        mpq_class nx = w_next.y - wp.y;
        mpq_class ny = wp.x - w_next.x;
        mpq_class rx[3], ry[3];
        fill_rot_coeffs(nx, ny, w.branch, rx, ry);
        mpq_class support = nx * wp.x + ny * wp.y;
        std::vector<int> row;
        row.reserve(na);
        for (const auto& v : img.a) {
            LineKey lk;
            for (int k = 0; k < 3; ++k) {
                lk.coeffs[k] = rx[k];
                lk.coeffs[3 + k] = ry[k];
            }
            lk.coeffs[6] = support - rx[0] * v.x - ry[0] * v.y;
            lk.coeffs[7] = -rx[1] * v.x - ry[1] * v.y;
            lk.coeffs[8] = support - rx[2] * v.x - ry[2] * v.y;
            add_line_from_key(w, lk, tmp, row);
        }
        obs.groups.push_back(std::move(row));
    }

    w.images.push_back(std::move(obs));
}

BranchWorld build_branch_world(const std::vector<Image>& images, int branch, mpfr_t tmp) {
    BranchWorld w;
    w.branch = branch;
    w.lines.reserve(images.size() * 8);
    w.images.reserve(images.size());
    for (const auto& img : images) add_image_to_world(w, img, tmp);
    return w;
}

void build_both_branch_worlds(
    const std::vector<Image>& images,
    BranchWorld& world_pos,
    BranchWorld& world_neg,
    int workers) {
    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    const size_t n_imgs = images.size();
    if (n_threads <= 1 || n_imgs < 16) {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        world_pos = build_branch_world(images, 1, tmp);
        world_neg = build_branch_world(images, -1, tmp);
        mpfr_clear(tmp);
        return;
    }

    struct LocalImgBuild {
        ImageObstacle obs;
        std::vector<LineTriple> lines;
    };

    auto make_lt = [](const LineKey& lk, mpfr_t tmp) -> LineTriple {
        LineTriple lt;
        mpz_class lcm_all = 1;
        for (int i = 0; i < 9; ++i) lcm_all = lcm_pos(lcm_all, lk.coeffs[i].get_den());
        lt.a.c.resize(3);
        lt.b.c.resize(3);
        lt.c.c.resize(3);
        for (int k = 0; k < 3; ++k) {
            lt.qa[k] = lk.coeffs[k];
            lt.qb[k] = lk.coeffs[3 + k];
            lt.qc[k] = lk.coeffs[6 + k];
            lt.dqa[k] = DInterval::from_mpq(lt.qa[k], tmp);
            lt.dqb[k] = DInterval::from_mpq(lt.qb[k], tmp);
            lt.dqc[k] = DInterval::from_mpq(lt.qc[k], tmp);
            lt.a.c[k] = lt.qa[k].get_num() * (lcm_all / lt.qa[k].get_den());
            lt.b.c[k] = lt.qb[k].get_num() * (lcm_all / lt.qb[k].get_den());
            lt.c.c[k] = lt.qc[k].get_num() * (lcm_all / lt.qc[k].get_den());
        }
        lt.a.trim();
        lt.b.trim();
        lt.c.trim();
        return lt;
    };

    const size_t total_items = 2 * n_imgs;
    std::vector<LocalImgBuild> built(total_items);

    #pragma omp parallel num_threads(n_threads)
    {
        mpfr_t tmp;
        mpfr_init2(tmp, 53);
        #pragma omp for schedule(dynamic, 8)
        for (size_t item = 0; item < total_items; ++item) {
            const int branch = (item < n_imgs) ? 1 : -1;
            const Image& img = images[item % n_imgs];
            LocalImgBuild lb;
            for (int i = 0; i < 4; ++i) {
                lb.obs.bbox[i] = img.bbox[i];
                lb.obs.dbbox[i] = img.dbbox[i];
            }
            const size_t na = img.a.size();
            const size_t nq = img.q.size();
            lb.obs.groups.reserve(na + nq);
            lb.lines.reserve(2 * na * nq);

            for (size_t i = 0; i < na; ++i) {
                const QPoint& v = img.a[i];
                const QPoint& v_next = img.a[(i + 1) % na];
                mpq_class nx = v_next.y - v.y;
                mpq_class ny = v.x - v_next.x;
                mpq_class dot_v = nx * v.x + ny * v.y;
                std::vector<int> row;
                row.reserve(nq);
                for (const auto& qp : img.q) {
                    mpq_class rx[3], ry[3];
                    fill_rot_coeffs(qp.x, qp.y, branch, rx, ry);
                    LineKey lk;
                    lk.coeffs[0] = -nx; lk.coeffs[1] = 0; lk.coeffs[2] = -nx;
                    lk.coeffs[3] = -ny; lk.coeffs[4] = 0; lk.coeffs[5] = -ny;
                    lk.coeffs[6] = dot_v - nx * rx[0] - ny * ry[0];
                    lk.coeffs[7] = -nx * rx[1] - ny * ry[1];
                    lk.coeffs[8] = dot_v - nx * rx[2] - ny * ry[2];
                    row.push_back(static_cast<int>(lb.lines.size()));
                    lb.lines.push_back(make_lt(lk, tmp));
                }
                lb.obs.groups.push_back(std::move(row));
            }
            for (size_t i = 0; i < nq; ++i) {
                const QPoint& wp = img.q[i];
                const QPoint& w_next = img.q[(i + 1) % nq];
                mpq_class nx = w_next.y - wp.y;
                mpq_class ny = wp.x - w_next.x;
                mpq_class rx[3], ry[3];
                fill_rot_coeffs(nx, ny, branch, rx, ry);
                mpq_class support = nx * wp.x + ny * wp.y;
                std::vector<int> row;
                row.reserve(na);
                for (const auto& v : img.a) {
                    LineKey lk;
                    for (int k = 0; k < 3; ++k) {
                        lk.coeffs[k] = rx[k];
                        lk.coeffs[3 + k] = ry[k];
                    }
                    lk.coeffs[6] = support - rx[0] * v.x - ry[0] * v.y;
                    lk.coeffs[7] = -rx[1] * v.x - ry[1] * v.y;
                    lk.coeffs[8] = support - rx[2] * v.x - ry[2] * v.y;
                    row.push_back(static_cast<int>(lb.lines.size()));
                    lb.lines.push_back(make_lt(lk, tmp));
                }
                lb.obs.groups.push_back(std::move(row));
            }
            built[item] = std::move(lb);
        }
        mpfr_clear(tmp);
    }

    auto flatten_branch = [&](int b_idx, BranchWorld& w) {
        w = BranchWorld{};
        w.branch = (b_idx == 0) ? 1 : -1;
        const size_t base = static_cast<size_t>(b_idx) * n_imgs;
        size_t total_l = 0;
        for (size_t ii = 0; ii < n_imgs; ++ii) total_l += built[base + ii].lines.size();
        w.lines.reserve(total_l);
        w.images.reserve(n_imgs);
        for (size_t ii = 0; ii < n_imgs; ++ii) {
            auto& lb = built[base + ii];
            int offset = static_cast<int>(w.lines.size());
            for (auto& lt : lb.lines) w.lines.push_back(std::move(lt));
            for (auto& row : lb.obs.groups) {
                for (int& lid : row) lid += offset;
            }
            w.images.push_back(std::move(lb.obs));
        }
    };

    #pragma omp parallel sections num_threads(2)
    {
        #pragma omp section
        flatten_branch(0, world_pos);
        #pragma omp section
        flatten_branch(1, world_neg);
    }
}

// -------------------- Point & Box Exact Cover Templates --------------------

template <bool Closed>
bool line_positive_point(const LineTriple& ln, const mpq_class& x, const mpq_class& y,
                         const mpq_class& t, const DInterval& dx, const DInterval& dy,
                         const DInterval& dt) {
    DInterval dt2 = dt * dt;
    auto eval_d = [&](const DInterval d[3]) {
        return d[0] + d[1] * dt + d[2] * dt2;
    };
    DInterval val = eval_d(ln.dqa) * dx + eval_d(ln.dqb) * dy + eval_d(ln.dqc);
    if constexpr (Closed) {
        if (val.lo >= 0.0) return true;
        if (val.hi < 0.0) return false;
    } else {
        if (val.strictly_pos()) return true;
        if (val.lo <= 0.0 && val.hi <= 0.0) return false;  // conservatively skip only hi < 0
        if (val.hi < 0.0) return false;
    }
    mpq_class t2 = t * t;
    mpq_class exact_v =
        (ln.qa[0] + ln.qa[1] * t + ln.qa[2] * t2) * x +
        (ln.qb[0] + ln.qb[1] * t + ln.qb[2] * t2) * y +
        (ln.qc[0] + ln.qc[1] * t + ln.qc[2] * t2);
    if constexpr (Closed) {
        return exact_v >= 0;
    } else {
        return exact_v > 0;
    }
}

template <bool Closed>
bool line_positive_box(const LineTriple& ln, const Box& box) {
    const DInterval& dlo = box.d[4];
    const DInterval& dhi = box.d[5];
    DInterval dlo2 = dlo * dlo;
    DInterval dhi2 = dhi * dhi;
    DInterval dsum = dlo + dhi;
    DInterval dprod = dlo * dhi;

    auto corner_d = [&](const DInterval& dx, const DInterval& dy) -> bool {
        DInterval p0 = ln.dqa[0] * dx + ln.dqb[0] * dy + ln.dqc[0];
        DInterval p1 = ln.dqa[1] * dx + ln.dqb[1] * dy + ln.dqc[1];
        DInterval p2 = ln.dqa[2] * dx + ln.dqb[2] * dy + ln.dqc[2];
        DInterval b0 = p0 + p1 * dlo + p2 * dlo2;
        DInterval b2 = p0 + p1 * dhi + p2 * dhi2;
        DInterval b1 = (p0 * 2.0) + p1 * dsum + (p2 * dprod) * 2.0;
        if constexpr (Closed) {
            if (b0.lo >= 0.0 && b2.lo >= 0.0 && b1.lo >= 0.0) return true;
            if (b0.hi < 0.0 || b2.hi < 0.0 || b1.hi < 0.0) return false;
        } else {
            if (b0.strictly_pos() && b2.strictly_pos() && b1.strictly_pos()) return true;
            if (b0.hi <= 0.0 || b2.hi <= 0.0 || b1.hi <= 0.0) return false;
        }
        return false;  // undecided by float intervals -> exact check needed
    };

    // Fast all-pass / quick-fail double screening across 4 corners
    auto quick_reject = [&](const DInterval& dx, const DInterval& dy) -> int {
        DInterval p0 = ln.dqa[0] * dx + ln.dqb[0] * dy + ln.dqc[0];
        DInterval p1 = ln.dqa[1] * dx + ln.dqb[1] * dy + ln.dqc[1];
        DInterval p2 = ln.dqa[2] * dx + ln.dqb[2] * dy + ln.dqc[2];
        DInterval b0 = p0 + p1 * dlo + p2 * dlo2;
        DInterval b2 = p0 + p1 * dhi + p2 * dhi2;
        DInterval b1 = (p0 * 2.0) + p1 * dsum + (p2 * dprod) * 2.0;
        if constexpr (Closed) {
            if (b0.hi < 0.0 || b2.hi < 0.0 || b1.hi < 0.0) return -1;
            if (b0.lo >= 0.0 && b2.lo >= 0.0 && b1.lo >= 0.0) return 1;
        } else {
            if (b0.hi <= 0.0 || b2.hi <= 0.0 || b1.hi <= 0.0) return -1;
            if (b0.strictly_pos() && b2.strictly_pos() && b1.strictly_pos()) return 1;
        }
        return 0;
    };

    int s00 = quick_reject(box.d[0], box.d[2]);
    if (s00 < 0) return false;
    int s01 = quick_reject(box.d[0], box.d[3]);
    if (s01 < 0) return false;
    int s10 = quick_reject(box.d[1], box.d[2]);
    if (s10 < 0) return false;
    int s11 = quick_reject(box.d[1], box.d[3]);
    if (s11 < 0) return false;
    (void)corner_d;
    if (s00 == 1 && s01 == 1 && s10 == 1 && s11 == 1) return true;

    const mpq_class& lo = box.q[4];
    const mpq_class& hi = box.q[5];
    mpq_class lo2 = lo * lo;
    mpq_class hi2 = hi * hi;
    mpq_class sum_lh = lo + hi;
    mpq_class two_lohi = 2 * lo * hi;
    const mpq_class xs[2] = {box.q[0], box.q[1]};
    const mpq_class ys[2] = {box.q[2], box.q[3]};
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            int s_cached = (ix == 0) ? (iy == 0 ? s00 : s01) : (iy == 0 ? s10 : s11);
            if (s_cached == 1) continue;
            mpq_class p0 = ln.qa[0] * xs[ix] + ln.qb[0] * ys[iy] + ln.qc[0];
            mpq_class p1 = ln.qa[1] * xs[ix] + ln.qb[1] * ys[iy] + ln.qc[1];
            mpq_class p2 = ln.qa[2] * xs[ix] + ln.qb[2] * ys[iy] + ln.qc[2];
            mpq_class b0 = p0 + p1 * lo + p2 * lo2;
            mpq_class b2 = p0 + p1 * hi + p2 * hi2;
            mpq_class b1_x2 = 2 * p0 + p1 * sum_lh + p2 * two_lohi;
            if constexpr (Closed) {
                if (b0 < 0 || b2 < 0 || b1_x2 < 0) return false;
            } else {
                if (b0 <= 0 || b2 <= 0 || b1_x2 <= 0) return false;
            }
        }
    }
    return true;
}

template <bool Closed>
bool owner_blocks_point(const BranchWorld& world, const ImageObstacle& img,
                        const mpq_class& xc, const mpq_class& yc, const mpq_class& tc,
                        const DInterval& dxc, const DInterval& dyc, const DInterval& dtc) {
    for (const auto& row : img.groups) {
        bool row_pos = false;
        for (int lid : row) {
            if (line_positive_point<Closed>(world.lines[lid], xc, yc, tc, dxc, dyc, dtc)) {
                row_pos = true;
                break;
            }
        }
        if (!row_pos) return false;
    }
    return true;
}

template <bool Closed>
bool covers_box_owner(const BranchWorld& world, const ImageObstacle& img, const Box& box,
                      std::unordered_map<int, bool>& line_cache,
                      const std::vector<uint8_t>* parent_rows,
                      std::vector<uint8_t>* out_rows) {
    const size_t n_rows = img.groups.size();
    if (out_rows) {
        if (parent_rows) *out_rows = *parent_rows;
        else out_rows->assign(n_rows, 0);
    }
    auto test_line = [&](int lid) -> bool {
        auto it = line_cache.find(lid);
        if (it != line_cache.end()) return it->second;
        bool p = line_positive_box<Closed>(world.lines[lid], box);
        line_cache.emplace(lid, p);
        return p;
    };
    for (size_t r = 0; r < n_rows; ++r) {
        if (parent_rows && (*parent_rows)[r]) continue;
        bool row_ok = false;
        for (int lid : img.groups[r]) {
            if (test_line(lid)) {
                row_ok = true;
                break;
            }
        }
        if (!row_ok) return false;
        if (out_rows) (*out_rows)[r] = 1;
    }
    return true;
}

// Explicit template instantiations for Closed={false, true}
template bool line_positive_point<false>(const LineTriple&, const mpq_class&, const mpq_class&, const mpq_class&, const DInterval&, const DInterval&, const DInterval&);
template bool line_positive_point<true>(const LineTriple&, const mpq_class&, const mpq_class&, const mpq_class&, const DInterval&, const DInterval&, const DInterval&);
template bool line_positive_box<false>(const LineTriple&, const Box&);
template bool line_positive_box<true>(const LineTriple&, const Box&);
template bool owner_blocks_point<false>(const BranchWorld&, const ImageObstacle&, const mpq_class&, const mpq_class&, const mpq_class&, const DInterval&, const DInterval&, const DInterval&);
template bool owner_blocks_point<true>(const BranchWorld&, const ImageObstacle&, const mpq_class&, const mpq_class&, const mpq_class&, const DInterval&, const DInterval&, const DInterval&);
template bool covers_box_owner<false>(const BranchWorld&, const ImageObstacle&, const Box&, std::unordered_map<int, bool>&, const std::vector<uint8_t>*, std::vector<uint8_t>*);
template bool covers_box_owner<true>(const BranchWorld&, const ImageObstacle&, const Box&, std::unordered_map<int, bool>&, const std::vector<uint8_t>*, std::vector<uint8_t>*);

// -------------------- SturmCache --------------------

size_t SturmCache::EndKeyHash::operator()(const EndKey& k) const noexcept {
    size_t h = static_cast<size_t>(k.poly_id) * 1000003ULL;
    h ^= static_cast<size_t>(mpz_get_si(k.l.get_num_mpz_t())) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(mpz_get_si(k.r.get_num_mpz_t())) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
}

SturmCache::SturmCache() { mpfr_init2(tmp, 53); }
SturmCache::~SturmCache() { mpfr_clear(tmp); }

int SturmCache::intern(const ZPoly& p) {
    auto it = poly_ids.find(p);
    if (it != poly_ids.end()) return it->second;
    int id = static_cast<int>(polys.size());
    poly_ids.emplace(p, id);
    polys.push_back(p);
    std::vector<DInterval> dp;
    dp.reserve(p.c.size());
    for (const auto& v : p.c) dp.push_back(DInterval::from_mpz(v, tmp));
    dpolys.push_back(std::move(dp));
    sturms.emplace_back();
    return id;
}

const std::vector<ZPoly>& SturmCache::get_sturm(int pid) {
    auto& seq = sturms[static_cast<size_t>(pid)];
    if (!seq.empty()) return seq;
    const ZPoly& p0 = polys[static_cast<size_t>(pid)];
    if (p0.degree() <= 0) {
        seq.push_back(p0);
        return seq;
    }
    ZPoly p = p0.square_free_part(true);
    seq.push_back(p);
    seq.push_back(p.derivative().primitive_pos());
    while (true) {
        ZPoly rem = -ZPoly::pos_rem(seq[seq.size() - 2], seq.back());
        if (rem.empty()) break;
        seq.push_back(std::move(rem));
    }
    return seq;
}

int SturmCache::side_sign(const ZPoly& p, const mpq_class& x, int direction) {
    ZPoly cur = p;
    int parity = 1;
    while (!cur.empty()) {
        int v = cur.eval_sgn_mpq(x);
        if (v != 0) return parity * v;
        parity *= direction;
        cur = cur.derivative();
    }
    return 0;
}

int SturmCache::count_roots(const std::vector<ZPoly>& seq, const mpq_class& l, const mpq_class& r) {
    auto variations = [&](const mpq_class& x, int dir) -> int {
        int prev = side_sign(seq[0], x, dir);
        int ch = 0;
        for (size_t i = 1; i < seq.size(); ++i) {
            int cur = side_sign(seq[i], x, dir);
            if (cur != prev) ++ch;
            prev = cur;
        }
        return ch;
    };
    return variations(l, 1) - variations(r, -1);
}

int SturmCache::fast_strict_interval(int pid, const DInterval& dt) const noexcept {
    const auto& dp = dpolys[static_cast<size_t>(pid)];
    if (dp.empty()) return 0;
    if (dp.size() == 1) return (dp[0].lo > 0.0) ? 1 : (dp[0].hi < 0.0 ? -1 : 0);
    DInterval acc = dp.back();
    for (int i = static_cast<int>(dp.size()) - 2; i >= 0; --i) {
        acc = acc * dt + dp[static_cast<size_t>(i)];
    }
    if (acc.lo > 0.0) return 1;
    if (acc.hi < 0.0) return -1;
    return 0;
}

SturmCache::EndData SturmCache::endpoint_data(int pid, const mpq_class& l, const mpq_class& r) {
    EndKey ek{pid, l, r};
    auto it = end_cache.find(ek);
    if (it != end_cache.end()) return it->second;
    const ZPoly& p = polys[static_cast<size_t>(pid)];
    int s_lo = p.eval_sgn_mpq(l);
    int s_hi = p.eval_sgn_mpq(r);
    int s_left = side_sign(p, l, 1);
    int s_right = side_sign(p, r, -1);
    int roots = (p.degree() >= 1) ? count_roots(get_sturm(pid), l, r) : 0;
    EndData ed{s_lo, s_hi, s_left, s_right, roots};
    end_cache.emplace(std::move(ek), ed);
    return ed;
}

SturmCache::EndData SturmCache::endpoint_data_fast(
    int pid, const mpq_class& l, const mpq_class& r, const DInterval& dt) {
    int f = fast_strict_interval(pid, dt);
    if (f != 0) return EndData{f, f, f, f, 0};
    return endpoint_data(pid, l, r);
}

int SturmCache::strict_sign(int pid, const mpq_class& l, const mpq_class& r, const DInterval& dt) {
    int f = fast_strict_interval(pid, dt);
    if (f != 0) return f;
    const ZPoly& p = polys[static_cast<size_t>(pid)];
    if (p.empty()) return 0;
    if (p.degree() == 0) return mpz_sgn(p.c[0].get_mpz_t());
    int s_lo = p.eval_sgn_mpq(l);
    if (s_lo == 0) return 0;
    int s_hi = p.eval_sgn_mpq(r);
    if (s_hi != s_lo) return 0;
    mpq_class mid = (l + r) / 2;
    if (p.eval_sgn_mpq(mid) != s_lo) return 0;
    EndData ed = endpoint_data(pid, l, r);
    return (ed.s_lo == ed.s_hi && ed.roots == 0) ? ed.s_lo : 0;
}

// -------------------- Tile Chart & Open Traces --------------------

TileLocalChart build_tile_chart(const BranchWorld& world, const std::vector<int>& tile_imgs) {
    TileLocalChart chart;
    std::unordered_map<LineKey, int, LineKeyHash> lk2l;
    std::unordered_map<DirKey, int, DirKeyHash> dk2l;
    chart.owners.resize(tile_imgs.size());
    for (size_t k = 0; k < tile_imgs.size(); ++k) {
        int img_id = tile_imgs[k];
        const auto& img = world.images[static_cast<size_t>(img_id)];
        auto& lo = chart.owners[k];
        lo.global_idx = img_id;
        lo.groups.resize(img.groups.size());
        for (size_t r = 0; r < img.groups.size(); ++r) {
            lo.groups[r].resize(img.groups[r].size());
            for (size_t c = 0; c < img.groups[r].size(); ++c) {
                int gid = img.groups[r][c];
                const LineTriple& glt = world.lines[static_cast<size_t>(gid)];
                LineKey lk;
                for (int m = 0; m < 3; ++m) {
                    lk.coeffs[m] = glt.qa[m];
                    lk.coeffs[3 + m] = glt.qb[m];
                    lk.coeffs[6 + m] = glt.qc[m];
                }
                auto it = lk2l.find(lk);
                if (it == lk2l.end()) {
                    int lid = static_cast<int>(chart.lines.size());
                    lk2l.emplace(lk, lid);
                    chart.lines.push_back(glt);
                    DirKey dk;
                    for (int m = 0; m < 6; ++m) dk.coeffs[m] = lk.coeffs[m];
                    auto dit = dk2l.find(dk);
                    int ldir = -1;
                    if (dit == dk2l.end()) {
                        ldir = static_cast<int>(chart.dirs.size());
                        dk2l.emplace(dk, ldir);
                        mpz_class lcm_ab = 1;
                        for (int m = 0; m < 6; ++m) lcm_ab = lcm_pos(lcm_ab, dk.coeffs[m].get_den());
                        ZPoly da, db;
                        da.c.resize(3);
                        db.c.resize(3);
                        for (int m = 0; m < 3; ++m) {
                            da.c[m] = dk.coeffs[m].get_num() * (lcm_ab / dk.coeffs[m].get_den());
                            db.c[m] = dk.coeffs[3 + m].get_num() * (lcm_ab / dk.coeffs[3 + m].get_den());
                        }
                        da.trim();
                        db.trim();
                        chart.dirs.push_back({std::move(da), std::move(db)});
                    } else {
                        ldir = dit->second;
                    }
                    chart.line_dir.push_back(ldir);
                    lo.groups[r][c] = lid;
                } else {
                    lo.groups[r][c] = it->second;
                }
            }
        }
    }
    return chart;
}

void run_leaf_cpp_tasks(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const Box& box,
    int branch,
    Rule rule,
    SturmCache* sc_serial,
    std::vector<std::string>& out_words,
    LeafWitness& out_bad,
    const std::vector<std::string>* proof_words,
    const char*& err_msg,
    int n_threads,
    std::atomic<int>* active_subtasks,
    std::atomic<bool>* abort_flag,
    bool collect_words) {
    (void)world;
    err_msg = nullptr;
    out_words.clear();
    out_bad = LeafWitness{};

    std::vector<int> used;
    used.reserve(64);
    for (int ok : active_owners) {
        for (const auto& row : tchart.owners[static_cast<size_t>(ok)].groups) {
            for (int lid : row) used.push_back(lid);
        }
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());

    const int wall = static_cast<int>(used.size());
    std::unordered_map<int, int> l2arr;
    l2arr.reserve(static_cast<size_t>(wall) * 2 + 4);
    for (int i = 0; i < wall; ++i) l2arr[used[static_cast<size_t>(i)]] = i;

    struct ArrLine {
        ZPoly a, b, c;
    };
    std::vector<ArrLine> lines(static_cast<size_t>(wall + 4));
    for (int i = 0; i < wall; ++i) {
        const auto& lt = tchart.lines[static_cast<size_t>(used[static_cast<size_t>(i)])];
        lines[static_cast<size_t>(i)].a = lt.a;
        lines[static_cast<size_t>(i)].b = lt.b;
        lines[static_cast<size_t>(i)].c = lt.c;
    }
    auto set_wall_line = [&](int idx, int ca, int cb, const mpq_class& qc) {
        const mpz_class& den = qc.get_den();
        const mpz_class& num = qc.get_num();
        if (ca != 0) lines[static_cast<size_t>(idx)].a = ZPoly{{mpz_class(ca) * den}};
        if (cb != 0) lines[static_cast<size_t>(idx)].b = ZPoly{{mpz_class(cb) * den}};
        if (num != 0) lines[static_cast<size_t>(idx)].c = ZPoly{{num}};
        lines[static_cast<size_t>(idx)].a.trim();
        lines[static_cast<size_t>(idx)].b.trim();
        lines[static_cast<size_t>(idx)].c.trim();
    };
    set_wall_line(wall + 0, 1, 0, -box.q[0]);
    set_wall_line(wall + 1, -1, 0, box.q[1]);
    set_wall_line(wall + 2, 0, 1, -box.q[2]);
    set_wall_line(wall + 3, 0, -1, box.q[3]);

    std::vector<std::vector<std::vector<int>>> arr_owners(active_owners.size());
    for (size_t oi = 0; oi < active_owners.size(); ++oi) {
        const auto& src = tchart.owners[static_cast<size_t>(active_owners[oi])].groups;
        arr_owners[oi].resize(src.size());
        for (size_t r = 0; r < src.size(); ++r) {
            arr_owners[oi][r].resize(src[r].size());
            for (size_t c = 0; c < src[r].size(); ++c) {
                arr_owners[oi][r][c] = l2arr[src[r][c]];
            }
        }
    }

    const bool is_balanced = (rule == Rule::Balanced);
    std::vector<int> normal_of(static_cast<size_t>(wall), -1);
    int n_dirs = 0;
    std::vector<std::pair<ZPoly, ZPoly>> test_polys;
    if (is_balanced) {
        std::unordered_map<int, int> ldir_map;
        std::vector<int> dir_ids;
        for (int i = 0; i < wall; ++i) {
            int ldir = tchart.line_dir[static_cast<size_t>(used[static_cast<size_t>(i)])];
            auto it = ldir_map.find(ldir);
            if (it == ldir_map.end()) {
                int nid = n_dirs++;
                ldir_map.emplace(ldir, nid);
                dir_ids.push_back(ldir);
                normal_of[static_cast<size_t>(i)] = nid;
            } else {
                normal_of[static_cast<size_t>(i)] = it->second;
            }
        }
        test_polys.resize(static_cast<size_t>(n_dirs * n_dirs));
        for (int di = 0; di < n_dirs; ++di) {
            const auto& u = tchart.dirs[static_cast<size_t>(dir_ids[static_cast<size_t>(di)])];
            for (int dj = di + 1; dj < n_dirs; ++dj) {
                const auto& v = tchart.dirs[static_cast<size_t>(dir_ids[static_cast<size_t>(dj)])];
                test_polys[static_cast<size_t>(di * n_dirs + dj)] = {
                    (u.a * v.b - u.b * v.a).primitive_pos(),
                    (u.a * v.a + u.b * v.b).primitive_pos(),
                };
            }
        }
    }

    const bool has_anchor = is_balanced && branch == 1 && box.q[4] <= 0 && 0 <= box.q[5];

    // Shift origin to exact box center (xc, yc) in mpq_class BEFORE outward DInterval conversion!
    // Eliminates catastrophic cancellation at large box coordinates (x, y ~ L) and yields ~1e-8 tight enclosures:
    //   a(t) x + b(t) y + c(t) === a(t) u + b(t) v + c_sh(t),  where u = x - xc in [-hx, hx], v = y - yc in [-hy, hy].
    mpq_class box_xc = (box.q[0] + box.q[1]) / 2;
    mpq_class box_yc = (box.q[2] + box.q[3]) / 2;
    mpq_class box_hx_q = (box.q[1] - box.q[0]) / 2;
    mpq_class box_hy_q = (box.q[3] - box.q[2]) / 2;

    mpfr_t ltmp_sh;
    mpfr_init2(ltmp_sh, 53);
    const DInterval dhx = DInterval::from_mpq(box_hx_q, ltmp_sh);
    const DInterval dhy = DInterval::from_mpq(box_hy_q, ltmp_sh);

    struct ShiftedDLine {
        DInterval a[3], b[3], c_sh[3];
    };
    std::vector<ShiftedDLine> sdlines(static_cast<size_t>(wall + 4));
    for (int i = 0; i < wall; ++i) {
        const auto& lt = tchart.lines[static_cast<size_t>(used[static_cast<size_t>(i)])];
        for (int k = 0; k < 3; ++k) {
            sdlines[static_cast<size_t>(i)].a[k] = lt.dqa[k];
            sdlines[static_cast<size_t>(i)].b[k] = lt.dqb[k];
            mpq_class c_sh_q = lt.qa[k] * box_xc + lt.qb[k] * box_yc + lt.qc[k];
            sdlines[static_cast<size_t>(i)].c_sh[k] = DInterval::from_mpq(c_sh_q, ltmp_sh);
        }
    }
    mpfr_clear(ltmp_sh);
    // Shifted walls: u + hx >= 0, -u + hx >= 0, v + hy >= 0, -v + hy >= 0
    sdlines[static_cast<size_t>(wall + 0)].a[0] = DInterval::from_double(1.0);
    sdlines[static_cast<size_t>(wall + 0)].c_sh[0] = dhx;
    sdlines[static_cast<size_t>(wall + 1)].a[0] = DInterval::from_double(-1.0);
    sdlines[static_cast<size_t>(wall + 1)].c_sh[0] = dhx;
    sdlines[static_cast<size_t>(wall + 2)].b[0] = DInterval::from_double(1.0);
    sdlines[static_cast<size_t>(wall + 2)].c_sh[0] = dhy;
    sdlines[static_cast<size_t>(wall + 3)].b[0] = DInterval::from_double(-1.0);
    sdlines[static_cast<size_t>(wall + 3)].c_sh[0] = dhy;

    auto eval_sdline = [](const ShiftedDLine& sl, const DInterval& dt, const DInterval& dt2,
                          DInterval& oa, DInterval& ob, DInterval& oc) noexcept {
        oa = sl.a[0] + sl.a[1] * dt + sl.a[2] * dt2;
        ob = sl.b[0] + sl.b[1] * dt + sl.b[2] * dt2;
        oc = sl.c_sh[0] + sl.c_sh[1] * dt + sl.c_sh[2] * dt2;
    };

    const DInterval root_dt{box.d[4].lo, box.d[5].hi};
    const DInterval root_dt2 = root_dt * root_dt;
    std::vector<DInterval> line_da(static_cast<size_t>(wall + 4));
    std::vector<DInterval> line_db(static_cast<size_t>(wall + 4));
    std::vector<DInterval> line_dc(static_cast<size_t>(wall + 4));
    for (int i = 0; i < wall + 4; ++i) {
        eval_sdline(sdlines[static_cast<size_t>(i)], root_dt, root_dt2,
                    line_da[static_cast<size_t>(i)], line_db[static_cast<size_t>(i)],
                    line_dc[static_cast<size_t>(i)]);
    }

    auto fast_root_p_screen = [&](int pi, int pj) -> int {
        // Returns:
        //   1 = proved non-parallel AND strictly excluded on [lo, hi] (word == "p" guaranteed!)
        //   0 = undecided -> exact ZPoly check required
        const DInterval dd = line_da[static_cast<size_t>(pi)] * line_db[static_cast<size_t>(pj)] -
                             line_da[static_cast<size_t>(pj)] * line_db[static_cast<size_t>(pi)];
        int sgn_dd = 0;
        if (dd.strictly_pos()) sgn_dd = 1;
        else if (dd.strictly_neg()) sgn_dd = -1;
        else return 0;

        const DInterval du = line_db[static_cast<size_t>(pi)] * line_dc[static_cast<size_t>(pj)] -
                             line_db[static_cast<size_t>(pj)] * line_dc[static_cast<size_t>(pi)];
        const DInterval dv = line_dc[static_cast<size_t>(pi)] * line_da[static_cast<size_t>(pj)] -
                             line_dc[static_cast<size_t>(pj)] * line_da[static_cast<size_t>(pi)];

        auto neg_signed = [sgn_dd](const DInterval& v) noexcept -> bool {
            return (sgn_dd > 0) ? v.strictly_neg() : v.strictly_pos();
        };
        auto pos_signed = [sgn_dd](const DInterval& v) noexcept -> bool {
            return (sgn_dd > 0) ? v.strictly_pos() : v.strictly_neg();
        };

        // 1. Shifted box wall exclusion check (u in [-hx, hx], v in [-hy, hy])
        const DInterval hx_dd = dhx * dd;
        const DInterval hy_dd = dhy * dd;
        if (neg_signed(du + hx_dd) || neg_signed(hx_dd - du) ||
            neg_signed(dv + hy_dd) || neg_signed(hy_dd - dv)) {
            return 1;
        }
        // 2. Single-owner strict protection check on [lo, hi]
        for (const auto& groups : arr_owners) {
            bool g_ok = true;
            for (const auto& row : groups) {
                bool r_ok = false;
                for (int idx : row) {
                    const DInterval sv = line_da[static_cast<size_t>(idx)] * du +
                                         line_db[static_cast<size_t>(idx)] * dv +
                                         line_dc[static_cast<size_t>(idx)] * dd;
                    if (pos_signed(sv)) {
                        r_ok = true;
                        break;
                    }
                }
                if (!r_ok) {
                    g_ok = false;
                    break;
                }
            }
            if (g_ok) return 1;
        }
        return 0;
    };

    struct ExactPairJob {
        size_t word_idx = 0;
        int pi = 0;
        int pj = 0;
        ZPoly d_raw;
    };
    size_t total_nonparallel = 0;
    std::vector<ExactPairJob> exact_jobs;
    exact_jobs.reserve(256);

    auto visit_pair = [&](int pi, int pj) -> bool {
        if (fast_root_p_screen(pi, pj) == 1) {
            size_t wi = total_nonparallel++;
            if (proof_words != nullptr) {
                if (proof_words->size() <= wi) {
                    err_msg = "missing trace";
                    return false;
                }
                if ((*proof_words)[wi] != "p") {
                    err_msg = "invalid whole-interval protection";
                    return false;
                }
            } else if (collect_words) {
                out_words.emplace_back("p");
            }
            return true;
        }
        const ArrLine& u = lines[static_cast<size_t>(pi)];
        const ArrLine& v = lines[static_cast<size_t>(pj)];
        ZPoly d_raw = u.a * v.b - v.a * u.b;
        if (d_raw.empty()) return true;
        size_t wi = total_nonparallel++;
        if (proof_words == nullptr && collect_words) {
            out_words.emplace_back();  // placeholder filled by exact_jobs
        }
        exact_jobs.push_back({wi, pi, pj, std::move(d_raw)});
        return true;
    };

    const size_t max_pairs = static_cast<size_t>(6 + 4 * wall + (wall * (wall - 1)) / 2);
    if (proof_words == nullptr && collect_words) out_words.reserve(max_pairs);

    bool screen_ok = true;
    for (int a = wall; a < wall + 4 && screen_ok; ++a)
        for (int b = a + 1; b < wall + 4 && screen_ok; ++b) screen_ok = visit_pair(a, b);
    for (int i = 0; i < wall && screen_ok; ++i)
        for (int j = wall; j < wall + 4 && screen_ok; ++j) screen_ok = visit_pair(i, j);
    for (int i = 0; i < wall && screen_ok; ++i)
        for (int j = i + 1; j < wall && screen_ok; ++j) screen_ok = visit_pair(i, j);
    if (!screen_ok) {
        out_words.clear();
        return;
    }

    auto init_balanced_cache = [&](SturmCache& sc_loc,
                                   std::vector<std::pair<int, int>>& test_cd,
                                   std::vector<int>& all_tpids) {
        if (!is_balanced) return;
        test_cd.assign(static_cast<size_t>(n_dirs * n_dirs), {-1, -1});
        for (int di = 0; di < n_dirs; ++di) {
            for (int dj = di + 1; dj < n_dirs; ++dj) {
                const auto& [cr, dt] = test_polys[static_cast<size_t>(di * n_dirs + dj)];
                int cpid = sc_loc.intern(cr);
                int dpid = sc_loc.intern(dt);
                test_cd[static_cast<size_t>(di * n_dirs + dj)] = {cpid, dpid};
                all_tpids.push_back(cpid);
                all_tpids.push_back(dpid);
            }
        }
        std::sort(all_tpids.begin(), all_tpids.end());
        all_tpids.erase(std::unique(all_tpids.begin(), all_tpids.end()), all_tpids.end());
    };

    auto eval_pair = [&](const ExactPairJob& ap,
                         SturmCache& sc_loc,
                         const std::vector<std::pair<int, int>>& test_cd,
                         const std::vector<int>& all_tpids,
                         const std::string* instr,
                         std::string& word_out,
                         LeafWitness& bad_out,
                         const char*& err_out) -> bool {
        const int pi = ap.pi;
        const int pj = ap.pj;
        const ArrLine& u = lines[static_cast<size_t>(pi)];
        const ArrLine& v = lines[static_cast<size_t>(pj)];
        const ZPoly& d_raw = ap.d_raw;

        ZPoly d_poly = d_raw.primitive_pos();
        ZPoly x_raw = u.b * v.c - v.b * u.c;
        ZPoly y_raw = u.c * v.a - v.c * u.a;
        int d_pid = sc_loc.intern(d_poly);

        int wall_pids[4];
        for (int w = 0; w < 4; ++w) {
            const ArrLine& wl = lines[static_cast<size_t>(wall + w)];
            ZPoly s_raw = (wl.a * x_raw + wl.b * y_raw + wl.c * d_raw).primitive_pos();
            wall_pids[w] = sc_loc.intern(s_raw);
        }

        // Lazy per-line slack computation avoids computing all `wall` GCDs when an early owner protects!
        std::vector<int> slack_pids(static_cast<size_t>(wall + 4), -1);
        for (int w = 0; w < 4; ++w) slack_pids[static_cast<size_t>(wall + w)] = wall_pids[w];
        auto get_slack = [&](int m) -> int {
            int& slot = slack_pids[static_cast<size_t>(m)];
            if (slot >= 0) return slot;
            const ArrLine& ml = lines[static_cast<size_t>(m)];
            ZPoly s_raw = (ml.a * x_raw + ml.b * y_raw + ml.c * d_raw).primitive_pos();
            slot = sc_loc.intern(s_raw);
            return slot;
        };

        auto eval_at_zero = [&](int pid) -> int {
            const ZPoly& zp = sc_loc.polys[static_cast<size_t>(pid)];
            return zp.c.empty() ? 0 : mpz_sgn(zp.c[0].get_mpz_t());
        };

        auto obstruction = [&](const auto& sign_of, bool anchor_mode) -> bool {
            int den = sign_of(d_pid);
            if (den == 0) return false;
            for (int w = 0; w < 4; ++w) {
                if (den * sign_of(wall_pids[w]) < 0) return false;
            }
            std::vector<int> active_dirs;
            for (const auto& groups : arr_owners) {
                int min_max = 2;
                bool has_zero = false;
                for (const auto& row : groups) {
                    int mx = -2;
                    for (int idx : row) {
                        int sv = den * sign_of(get_slack(idx));
                        if (sv > mx) mx = sv;
                    }
                    if (mx < min_max) min_max = mx;
                    if (mx == 0) has_zero = true;
                }
                if (min_max > 0) return false;
                if (is_balanced && min_max == 0 && has_zero) {
                    for (const auto& row : groups) {
                        int mx = -2;
                        for (int idx : row) {
                            int sv = den * sign_of(get_slack(idx));
                            if (sv > mx) mx = sv;
                        }
                        if (mx == 0) active_dirs.push_back(normal_of[static_cast<size_t>(row[0])]);
                    }
                }
            }
            if (!is_balanced || anchor_mode) return true;
            std::sort(active_dirs.begin(), active_dirs.end());
            active_dirs.erase(std::unique(active_dirs.begin(), active_dirs.end()), active_dirs.end());
            const int na = static_cast<int>(active_dirs.size());
            for (int a = 0; a < na; ++a) {
                for (int b = a + 1; b < na; ++b) {
                    auto [cpid, dpid] =
                        test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[b])];
                    if (sign_of(cpid) == 0 && sign_of(dpid) < 0) return true;
                }
            }
            for (int a = 0; a < na; ++a) {
                for (int b = a + 1; b < na; ++b) {
                    int sa = sign_of(
                        test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[b])].first);
                    if (sa == 0) continue;
                    for (int c = b + 1; c < na; ++c) {
                        int sb = sign_of(
                            test_cd[static_cast<size_t>(active_dirs[b] * n_dirs + active_dirs[c])].first);
                        if (sb != sa) continue;
                        int sc_sgn = -sign_of(
                            test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[c])].first);
                        if (sc_sgn == sa) return true;
                    }
                }
            }
            return false;
        };

        if (has_anchor) {
            int d0 = eval_at_zero(d_pid);
            if (d0 != 0) {
                bool walls_ok = true;
                for (int w = 0; w < 4; ++w) {
                    if (d0 * eval_at_zero(wall_pids[w]) < 0) {
                        walls_ok = false;
                        break;
                    }
                }
                if (walls_ok && obstruction(eval_at_zero, true)) {
                    bad_out = {true, pi, pj, "", "anchor"};
                    return false;
                }
            }
        }

        struct Frame {
            mpq_class lo, hi;
            DInterval dlo, dhi;
            std::string path;
        };
        std::vector<Frame> st;
        st.push_back({box.q[4], box.q[5], box.d[4], box.d[5], ""});
        word_out.clear();
        size_t pos = 0;

        while (!st.empty()) {
            Frame f = std::move(st.back());
            st.pop_back();
            DInterval dt{f.dlo.lo, f.dhi.hi};

            // Fast sub-frame shifted DInterval check avoids building ZPoly slacks/Sturm chains for ~98% of lines!
            const DInterval dt2 = dt * dt;
            DInterval u_a, u_b, u_c, v_a, v_b, v_c;
            eval_sdline(sdlines[static_cast<size_t>(pi)], dt, dt2, u_a, u_b, u_c);
            eval_sdline(sdlines[static_cast<size_t>(pj)], dt, dt2, v_a, v_b, v_c);
            const DInterval f_dd = u_a * v_b - v_a * u_b;
            const DInterval f_du = u_b * v_c - v_b * u_c;
            const DInterval f_dv = u_c * v_a - v_c * u_a;

            auto fast_line_sgn = [&](int m) noexcept -> int {
                DInterval ma, mb, mc;
                eval_sdline(sdlines[static_cast<size_t>(m)], dt, dt2, ma, mb, mc);
                DInterval sv = ma * f_du + mb * f_dv + mc * f_dd;
                if (sv.strictly_pos()) return 1;
                if (sv.strictly_neg()) return -1;
                return 0;
            };

            bool excl = false;
            int den = 0;
            if (f_dd.strictly_pos()) den = 1;
            else if (f_dd.strictly_neg()) den = -1;
            else den = sc_loc.strict_sign(d_pid, f.lo, f.hi, dt);

            if (den != 0) {
                for (int w = 0; w < 4; ++w) {
                    int ws = fast_line_sgn(wall + w);
                    if (ws == 0) ws = sc_loc.strict_sign(wall_pids[w], f.lo, f.hi, dt);
                    if (ws * den < 0) {
                        excl = true;
                        break;
                    }
                }
                if (!excl) {
                    for (const auto& groups : arr_owners) {
                        bool g_ok = true;
                        for (const auto& row : groups) {
                            bool r_ok = false;
                            for (int idx : row) {
                                int ls = fast_line_sgn(idx);
                                if (ls == 0) ls = sc_loc.strict_sign(get_slack(idx), f.lo, f.hi, dt);
                                if (ls * den > 0) {
                                    r_ok = true;
                                    break;
                                }
                            }
                            if (!r_ok) {
                                g_ok = false;
                                break;
                            }
                        }
                        if (g_ok) {
                            excl = true;
                            break;
                        }
                    }
                }
            }

            if (excl) {
                if (instr != nullptr && (pos >= instr->size() || (*instr)[pos] != 'p')) {
                    err_out = "invalid whole-interval protection";
                    return false;
                }
                if (collect_words && instr == nullptr) word_out.push_back('p');
                ++pos;
                continue;
            }

            // Build exact sign rows across d_pid, all wall+4 lines, and (if balanced) all_tpids,
            // short-circuiting any line whose shifted DInterval already proves constant strict sign on [f.lo, f.hi]!
            const size_t n_lines_all = static_cast<size_t>(wall + 4);
            std::vector<int> s_lo(n_lines_all), s_hi(n_lines_all), s_left(n_lines_all),
                s_right(n_lines_all), s_root(n_lines_all);
            int d_lo = 0, d_hi = 0, d_left = 0, d_right = 0, d_root = 0;
            bool has_common = false;
            ZPoly common;
            bool multiple_roots = false;

            auto absorb_ed = [&](int kpid, const SturmCache::EndData& ed, int& o_root) -> bool {
                if (ed.roots > 1) return false;
                if (ed.roots == 1) {
                    const ZPoly& sf = sc_loc.get_sturm(kpid)[0];
                    if (!has_common) {
                        common = sf;
                        has_common = true;
                    } else {
                        common = ZPoly::gcd(common, sf);
                        if (common.degree() <= 0) return false;
                        if (SturmCache::side_sign(common, f.lo, 1) ==
                            SturmCache::side_sign(common, f.hi, -1)) {
                            return false;
                        }
                    }
                    o_root = 0;
                } else {
                    o_root = ed.s_left;
                }
                return true;
            };

            {
                SturmCache::EndData ed_d =
                    (den != 0) ? SturmCache::EndData{den, den, den, den, 0}
                               : sc_loc.endpoint_data_fast(d_pid, f.lo, f.hi, dt);
                d_lo = ed_d.s_lo; d_hi = ed_d.s_hi; d_left = ed_d.s_left; d_right = ed_d.s_right;
                if (!absorb_ed(d_pid, ed_d, d_root)) multiple_roots = true;
            }

            for (size_t m = 0; m < n_lines_all && !multiple_roots; ++m) {
                int fs = fast_line_sgn(static_cast<int>(m));
                if (fs != 0) {
                    s_lo[m] = s_hi[m] = s_left[m] = s_right[m] = s_root[m] = fs;
                    continue;
                }
                int kpid = (m < static_cast<size_t>(wall)) ? get_slack(static_cast<int>(m))
                                                           : wall_pids[m - static_cast<size_t>(wall)];
                auto ed = sc_loc.endpoint_data_fast(kpid, f.lo, f.hi, dt);
                s_lo[m] = ed.s_lo; s_hi[m] = ed.s_hi; s_left[m] = ed.s_left; s_right[m] = ed.s_right;
                if (!absorb_ed(kpid, ed, s_root[m])) multiple_roots = true;
            }

            std::vector<int> t_lo, t_hi, t_left, t_right, t_root;
            if (is_balanced && !multiple_roots) {
                const size_t nt = all_tpids.size();
                t_lo.resize(nt); t_hi.resize(nt); t_left.resize(nt); t_right.resize(nt); t_root.resize(nt);
                for (size_t ti = 0; ti < nt; ++ti) {
                    int kpid = all_tpids[ti];
                    auto ed = sc_loc.endpoint_data_fast(kpid, f.lo, f.hi, dt);
                    t_lo[ti] = ed.s_lo; t_hi[ti] = ed.s_hi; t_left[ti] = ed.s_left; t_right[ti] = ed.s_right;
                    if (!absorb_ed(kpid, ed, t_root[ti])) {
                        multiple_roots = true;
                        break;
                    }
                }
            }

            char bit = multiple_roots ? '1' : '0';
            if (instr != nullptr && (pos >= instr->size() || (*instr)[pos] != bit)) {
                err_out = "invalid Sturm leaf or split";
                return false;
            }
            if (collect_words && instr == nullptr) word_out.push_back(bit);
            ++pos;

            if (multiple_roots) {
                mpq_class mid = (f.lo + f.hi) / 2;
                DInterval dmid = DInterval::from_mpq(mid, sc_loc.tmp);
                st.push_back({mid, f.hi, dmid, f.dhi, f.path + "1"});
                st.push_back({f.lo, mid, f.dlo, dmid, f.path + "0"});
            } else {
                auto check_row_direct = [&](int rd, const std::vector<int>& rs,
                                            const std::vector<int>& rt, const char* lbl) -> bool {
                    if (rd == 0) return false;
                    for (int w = 0; w < 4; ++w) {
                        if (rd * rs[static_cast<size_t>(wall + w)] < 0) return false;
                    }
                    std::vector<int> active_dirs;
                    for (const auto& groups : arr_owners) {
                        int min_max = 2;
                        bool has_zero = false;
                        for (const auto& row : groups) {
                            int mx = -2;
                            for (int idx : row) {
                                int sv = rd * rs[static_cast<size_t>(idx)];
                                if (sv > mx) mx = sv;
                            }
                            if (mx < min_max) min_max = mx;
                            if (mx == 0) has_zero = true;
                        }
                        if (min_max > 0) return false;
                        if (is_balanced && min_max == 0 && has_zero) {
                            for (const auto& row : groups) {
                                int mx = -2;
                                for (int idx : row) {
                                    int sv = rd * rs[static_cast<size_t>(idx)];
                                    if (sv > mx) mx = sv;
                                }
                                if (mx == 0) active_dirs.push_back(normal_of[static_cast<size_t>(row[0])]);
                            }
                        }
                    }
                    bool obs_hit = true;
                    if (is_balanced) {
                        obs_hit = false;
                        auto t_sgn = [&](int pid) -> int {
                            auto it = std::lower_bound(all_tpids.begin(), all_tpids.end(), pid);
                            return rt[static_cast<size_t>(it - all_tpids.begin())];
                        };
                        std::sort(active_dirs.begin(), active_dirs.end());
                        active_dirs.erase(std::unique(active_dirs.begin(), active_dirs.end()),
                                          active_dirs.end());
                        const int na = static_cast<int>(active_dirs.size());
                        for (int a = 0; a < na && !obs_hit; ++a) {
                            for (int b = a + 1; b < na; ++b) {
                                auto [cpid, dpid] =
                                    test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[b])];
                                if (t_sgn(cpid) == 0 && t_sgn(dpid) < 0) { obs_hit = true; break; }
                            }
                        }
                        for (int a = 0; a < na && !obs_hit; ++a) {
                            for (int b = a + 1; b < na && !obs_hit; ++b) {
                                int sa = t_sgn(
                                    test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[b])].first);
                                if (sa == 0) continue;
                                for (int c = b + 1; c < na; ++c) {
                                    int sb = t_sgn(
                                        test_cd[static_cast<size_t>(active_dirs[b] * n_dirs + active_dirs[c])].first);
                                    if (sb != sa) continue;
                                    int sc_s = -t_sgn(
                                        test_cd[static_cast<size_t>(active_dirs[a] * n_dirs + active_dirs[c])].first);
                                    if (sc_s == sa) { obs_hit = true; break; }
                                }
                            }
                        }
                    }
                    if (obs_hit) {
                        bad_out = {true, pi, pj, f.path, lbl};
                        return true;
                    }
                    return false;
                };
                if (check_row_direct(d_lo, s_lo, t_lo, "lo") ||
                    check_row_direct(d_hi, s_hi, t_hi, "hi") ||
                    check_row_direct(d_left, s_left, t_left, "left")) {
                    return false;
                }
                if (has_common) {
                    if (check_row_direct(d_root, s_root, t_root, "root") ||
                        check_row_direct(d_right, s_right, t_right, "right")) {
                        return false;
                    }
                }
            }
        }
        if (instr != nullptr && instr->size() != pos) {
            err_out = "trailing Sturm records";
            return false;
        }
        return true;
    };

    const size_t n_ej = exact_jobs.size();
    const bool pool_busy =
        (active_subtasks != nullptr &&
         active_subtasks->load(std::memory_order_relaxed) >= 2 * n_threads);
    const bool use_parallel = (n_threads > 1 && n_ej >= 64 && !pool_busy);

    if (!use_parallel) {
        std::unique_ptr<SturmCache> owned_sc;
        SturmCache* sc_use = sc_serial;
        if (sc_use == nullptr) {
            owned_sc = std::make_unique<SturmCache>();
            sc_use = owned_sc.get();
        }
        std::vector<std::pair<int, int>> test_cd;
        std::vector<int> all_tpids;
        if (n_ej > 0) init_balanced_cache(*sc_use, test_cd, all_tpids);
        for (size_t ei = 0; ei < n_ej; ++ei) {
            if (abort_flag != nullptr && abort_flag->load(std::memory_order_relaxed)) return;
            const auto& job = exact_jobs[ei];
            const std::string* instr = nullptr;
            if (proof_words != nullptr) {
                if (proof_words->size() <= job.word_idx) {
                    err_msg = "missing trace";
                    return;
                }
                instr = &(*proof_words)[job.word_idx];
            }
            std::string w;
            LeafWitness b;
            const char* e = nullptr;
            if (!eval_pair(job, *sc_use, test_cd, all_tpids, instr, w, b, e)) {
                err_msg = e;
                out_bad = std::move(b);
                out_words.clear();
                return;
            }
            if (proof_words == nullptr && collect_words) {
                out_words[job.word_idx] = std::move(w);
            }
        }
        if (proof_words != nullptr) {
            if (proof_words->size() < total_nonparallel) err_msg = "missing trace";
            else if (proof_words->size() > total_nonparallel) err_msg = "trace count mismatch";
        }
        return;
    }

    const size_t chunk_sz = std::clamp<size_t>(
        n_ej / static_cast<size_t>(std::max(1, n_threads)),
        static_cast<size_t>(64),
        static_cast<size_t>(256));
    const size_t n_chunks = (n_ej + chunk_sz - 1) / chunk_sz;

    std::vector<size_t> chunk_bad_idx(n_chunks, total_nonparallel + 1);
    std::vector<LeafWitness> chunk_bad(n_chunks);
    std::vector<size_t> chunk_err_idx(n_chunks, total_nonparallel + 1);
    std::vector<const char*> chunk_err(n_chunks, nullptr);
    std::atomic<size_t> min_stop_idx{total_nonparallel + 1};

    auto run_chunk = [&](size_t ci) {
        const size_t c_start = ci * chunk_sz;
        const size_t c_end = std::min(n_ej, c_start + chunk_sz);
        if ((abort_flag != nullptr && abort_flag->load(std::memory_order_relaxed)) ||
            exact_jobs[c_start].word_idx >= min_stop_idx.load(std::memory_order_relaxed)) {
            return;
        }
        SturmCache sc_loc;
        std::vector<std::pair<int, int>> test_cd;
        std::vector<int> all_tpids;
        init_balanced_cache(sc_loc, test_cd, all_tpids);

        for (size_t ei = c_start; ei < c_end; ++ei) {
            const auto& job = exact_jobs[ei];
            if ((abort_flag != nullptr && abort_flag->load(std::memory_order_relaxed)) ||
                job.word_idx >= min_stop_idx.load(std::memory_order_relaxed)) {
                break;
            }
            const std::string* instr = nullptr;
            if (proof_words != nullptr) {
                if (proof_words->size() <= job.word_idx) {
                    size_t stop_val = job.word_idx;
                    size_t cur_m = min_stop_idx.load(std::memory_order_relaxed);
                    while (stop_val < cur_m &&
                           !min_stop_idx.compare_exchange_weak(cur_m, stop_val, std::memory_order_relaxed)) {
                    }
                    chunk_err_idx[ci] = job.word_idx;
                    chunk_err[ci] = "missing trace";
                    break;
                }
                instr = &(*proof_words)[job.word_idx];
            }
            std::string w;
            LeafWitness b;
            const char* e = nullptr;
            if (!eval_pair(job, sc_loc, test_cd, all_tpids, instr, w, b, e)) {
                size_t stop_val = (e != nullptr || collect_words || proof_words != nullptr) ? job.word_idx : 0;
                size_t cur_m = min_stop_idx.load(std::memory_order_relaxed);
                while (stop_val < cur_m &&
                       !min_stop_idx.compare_exchange_weak(cur_m, stop_val, std::memory_order_relaxed)) {
                }
                if (e != nullptr) {
                    chunk_err_idx[ci] = job.word_idx;
                    chunk_err[ci] = e;
                } else {
                    chunk_bad_idx[ci] = job.word_idx;
                    chunk_bad[ci] = std::move(b);
                }
                break;
            }
            if (proof_words == nullptr && collect_words) {
                out_words[job.word_idx] = std::move(w);
            }
        }
    };

    if (omp_in_parallel()) {
        #pragma omp taskgroup
        {
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                if (active_subtasks != nullptr) active_subtasks->fetch_add(1, std::memory_order_relaxed);
                #pragma omp task shared(run_chunk, active_subtasks) firstprivate(ci)
                {
                    struct Guard {
                        std::atomic<int>* p;
                        ~Guard() { if (p) p->fetch_sub(1, std::memory_order_relaxed); }
                    } guard{active_subtasks};
                    run_chunk(ci);
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            run_chunk(ci);
        }
    }

    size_t best_err_idx = total_nonparallel + 1;
    const char* best_err = nullptr;
    size_t best_bad_idx = total_nonparallel + 1;
    size_t best_bad_ci = 0;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        if (chunk_err_idx[ci] < best_err_idx) {
            best_err_idx = chunk_err_idx[ci];
            best_err = chunk_err[ci];
        }
        if (chunk_bad_idx[ci] < best_bad_idx) {
            best_bad_idx = chunk_bad_idx[ci];
            best_bad_ci = ci;
        }
    }
    if (best_err_idx <= best_bad_idx && best_err_idx < total_nonparallel) {
        err_msg = best_err;
        out_words.clear();
        return;
    }
    if (best_bad_idx < total_nonparallel) {
        out_bad = std::move(chunk_bad[best_bad_ci]);
        out_words.clear();
        return;
    }
    if (proof_words != nullptr) {
        if (proof_words->size() < total_nonparallel) {
            err_msg = "missing trace";
        } else if (proof_words->size() > total_nonparallel) {
            err_msg = "trace count mismatch";
        }
    }
}

void run_leaf_cpp(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const Box& box,
    int branch,
    Rule rule,
    SturmCache& sc,
    std::vector<std::string>& out_words,
    LeafWitness& out_bad,
    const std::vector<std::string>* proof_words,
    const char*& err_msg) {
    run_leaf_cpp_tasks(world, tchart, active_owners, box, branch, rule, &sc,
                       out_words, out_bad, proof_words, err_msg, 1, nullptr, nullptr, true);
}

namespace {

struct ThreadMpfr {
    mpfr_t v;
    ThreadMpfr() { mpfr_init2(v, 53); }
    ~ThreadMpfr() { mpfr_clear(v); }
    ThreadMpfr(const ThreadMpfr&) = delete;
    ThreadMpfr& operator=(const ThreadMpfr&) = delete;
};

mpfr_t& tl_mpfr() {
    thread_local ThreadMpfr holder;
    return holder.v;
}

struct FlatBoolCache {
    std::vector<uint32_t> stamp;
    std::vector<uint8_t> val;
    uint32_t gen = 0;

    void reset(size_t n) {
        if (stamp.size() < n) {
            stamp.assign(n, 0);
            val.assign(n, 0);
        }
        if (++gen == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            gen = 1;
        }
    }
};

FlatBoolCache& tl_bcache() {
    thread_local FlatBoolCache cache;
    return cache;
}

template <bool Closed>
bool covers_box_owner_fast(const BranchWorld& world, const ImageObstacle& img, const Box& box,
                           FlatBoolCache& line_cache,
                           const std::vector<uint8_t>* parent_rows,
                           std::vector<uint8_t>* out_rows) {
    const size_t n_rows = img.groups.size();
    if (out_rows) {
        if (parent_rows) *out_rows = *parent_rows;
        else out_rows->assign(n_rows, 0);
    }
    const uint32_t g = line_cache.gen;
    for (size_t r = 0; r < n_rows; ++r) {
        if (parent_rows && (*parent_rows)[r]) continue;
        bool row_ok = false;
        for (int lid : img.groups[r]) {
            const size_t ulid = static_cast<size_t>(lid);
            bool p;
            if (line_cache.stamp[ulid] == g) {
                p = (line_cache.val[ulid] != 0);
            } else {
                p = line_positive_box<Closed>(world.lines[ulid], box);
                line_cache.stamp[ulid] = g;
                line_cache.val[ulid] = p ? 1 : 0;
            }
            if (p) {
                row_ok = true;
                break;
            }
        }
        if (!row_ok) return false;
        if (out_rows) (*out_rows)[r] = 1;
    }
    return true;
}

struct LazyTileChart {
    const BranchWorld& world;
    const std::vector<int>& tile_imgs;
    mutable std::once_flag flag;
    mutable std::unique_ptr<TileLocalChart> chart;

    LazyTileChart(const BranchWorld& w, const std::vector<int>& imgs)
        : world(w), tile_imgs(imgs) {}

    const TileLocalChart& get() const {
        std::call_once(flag, [&]() {
            chart = std::make_unique<TileLocalChart>(build_tile_chart(world, tile_imgs));
        });
        return *chart;
    }
};

struct ProofRecord {
    enum class Kind : uint8_t { Split = 0, Owner = 1, Traces = 2 };
    Kind kind = Kind::Split;
    int owner_idx = -1;
    std::vector<std::string> words;
};

struct TileSolveResult {
    bool is_insertable = false;
    int branch = 1;
    int64_t tile = -1;
    std::string path;
    bool is_center = false;
    LeafWitness leaf_bad;
    std::vector<ProofRecord> records;
};

struct SolveTileCtx {
    const BranchWorld& world;
    const std::vector<int>& tile_imgs;
    const LazyTileChart& lazy_chart;
    int depth_limit = 42;
    Rule rule = Rule::Vertex;
    int n_threads = 1;
    int64_t total_tasks = 1;
    int64_t orig_task_id = 0;
    std::atomic<int64_t>& next_root;
    std::atomic<int>& active_subtasks;
    std::atomic<int64_t>& min_insertable_task;
};

void solve_subtree_rec(
    const SolveTileCtx& ctx,
    const Box& box,
    const std::string& path,
    const std::vector<int>& active_in,
    const std::vector<std::vector<uint8_t>>& masks_in,
    std::atomic<bool>* ancestor_left_won,
    int64_t& local_nodes,
    TileSolveResult& out) {
    if (ctx.orig_task_id >= ctx.min_insertable_task.load(std::memory_order_relaxed)) return;
    if (ancestor_left_won != nullptr && ancestor_left_won->load(std::memory_order_relaxed)) return;

    ++local_nodes;
    const size_t n_in = active_in.size();
    std::vector<int> next_active;
    std::vector<std::vector<uint8_t>> next_masks;
    next_active.reserve(n_in);
    next_masks.reserve(n_in);
    for (size_t i = 0; i < n_in; ++i) {
        int ok = active_in[i];
        int gidx = ctx.tile_imgs[static_cast<size_t>(ok)];
        if (aabb_overlaps_box(ctx.world.images[static_cast<size_t>(gidx)], box)) {
            next_active.push_back(ok);
            next_masks.push_back(masks_in[i]);
        }
    }

    if (next_active.empty()) {
        out.is_insertable = true;
        out.path = path;
        out.is_center = true;
        return;
    }

    mpfr_t& tmp = tl_mpfr();
    mpq_class xc = (box.q[0] + box.q[1]) / 2;
    mpq_class yc = (box.q[2] + box.q[3]) / 2;
    mpq_class tc = (box.q[4] + box.q[5]) / 2;
    DInterval dxc = DInterval::from_mpq(xc, tmp);
    DInterval dyc = DInterval::from_mpq(yc, tmp);
    DInterval dtc = DInterval::from_mpq(tc, tmp);

    std::vector<size_t> blocker_pos;
    blocker_pos.reserve(next_active.size());
    for (size_t pos = 0; pos < next_active.size(); ++pos) {
        int gidx = ctx.tile_imgs[static_cast<size_t>(next_active[pos])];
        if (owner_blocks_point<false>(ctx.world, ctx.world.images[static_cast<size_t>(gidx)],
                                      xc, yc, tc, dxc, dyc, dtc)) {
            blocker_pos.push_back(pos);
        }
    }
    if (blocker_pos.empty()) {
        out.is_insertable = true;
        out.path = path;
        out.is_center = true;
        return;
    }

    FlatBoolCache& bcache = tl_bcache();
    bcache.reset(ctx.world.lines.size());
    int win = -1;
    std::vector<uint8_t> upd;
    for (size_t pos : blocker_pos) {
        int ok = next_active[pos];
        int gidx = ctx.tile_imgs[static_cast<size_t>(ok)];
        if (covers_box_owner_fast<false>(ctx.world, ctx.world.images[static_cast<size_t>(gidx)],
                                         box, bcache, &next_masks[pos], &upd)) {
            win = ok;
            break;
        }
        next_masks[pos].swap(upd);
    }
    if (win >= 0) {
        ProofRecord pr;
        pr.kind = ProofRecord::Kind::Owner;
        pr.owner_idx = win;
        out.records.push_back(std::move(pr));
        return;
    }

    const int depth_here = static_cast<int>(path.size());
    if (depth_here < ctx.depth_limit) {
        ProofRecord pr;
        pr.kind = ProofRecord::Kind::Split;
        out.records.push_back(std::move(pr));

        auto [box_a, box_b] = split_box_cpp(box, depth_here, tmp);
        const int64_t rem_roots = ctx.total_tasks - ctx.next_root.load(std::memory_order_relaxed);
        const int cur_sub = ctx.active_subtasks.load(std::memory_order_relaxed);
        const bool allow_spawn =
            (ctx.n_threads > 1) &&
            (depth_here < ctx.depth_limit - 1) &&
            ((rem_roots <= 4 * ctx.n_threads && cur_sub < 8 * ctx.n_threads) ||
             (local_nodes >= 16 && cur_sub < 3 * ctx.n_threads));

        if (!allow_spawn) {
            solve_subtree_rec(ctx, box_a, path + "0", next_active, next_masks,
                              ancestor_left_won, local_nodes, out);
            if (!out.is_insertable) {
                solve_subtree_rec(ctx, box_b, path + "1", next_active, next_masks,
                                  ancestor_left_won, local_nodes, out);
            }
            return;
        }

        TileSolveResult right_out;
        right_out.branch = out.branch;
        right_out.tile = out.tile;
        std::atomic<bool> right_abort{false};
        Box b_box = std::move(box_b);
        std::string b_path = path + "1";
        std::vector<int> b_active = next_active;
        auto b_masks = next_masks;

        ctx.active_subtasks.fetch_add(1, std::memory_order_relaxed);
        #pragma omp taskgroup
        {
            #pragma omp task shared(ctx, right_out, right_abort, ancestor_left_won) \
                firstprivate(b_box, b_path, b_active, b_masks)
            {
                struct Guard {
                    std::atomic<int>& c;
                    ~Guard() { c.fetch_sub(1, std::memory_order_relaxed); }
                } guard{ctx.active_subtasks};
                int64_t child_nodes = 0;
                if (ancestor_left_won == nullptr || !ancestor_left_won->load(std::memory_order_relaxed)) {
                    solve_subtree_rec(ctx, b_box, b_path, b_active, b_masks,
                                      &right_abort, child_nodes, right_out);
                }
            }

            solve_subtree_rec(ctx, box_a, path + "0", next_active, next_masks,
                              ancestor_left_won, local_nodes, out);
            if (out.is_insertable ||
                (ancestor_left_won != nullptr && ancestor_left_won->load(std::memory_order_relaxed))) {
                right_abort.store(true, std::memory_order_relaxed);
            }
        }

        if (!out.is_insertable) {
            if (right_out.is_insertable) {
                out.is_insertable = true;
                out.path = std::move(right_out.path);
                out.is_center = right_out.is_center;
                out.leaf_bad = std::move(right_out.leaf_bad);
                out.records.clear();
            } else {
                out.records.reserve(out.records.size() + right_out.records.size());
                out.records.insert(out.records.end(),
                                   std::make_move_iterator(right_out.records.begin()),
                                   std::make_move_iterator(right_out.records.end()));
            }
        }
        return;
    }

    std::vector<std::string> words;
    LeafWitness bad;
    const char* err = nullptr;
    run_leaf_cpp_tasks(ctx.world, ctx.lazy_chart.get(), next_active, box, ctx.world.branch,
                       ctx.rule, nullptr, words, bad, nullptr, err,
                       ctx.n_threads, &ctx.active_subtasks, ancestor_left_won, true);
    if (bad.found) {
        out.is_insertable = true;
        out.path = path;
        out.is_center = false;
        out.leaf_bad = std::move(bad);
        return;
    }
    ProofRecord pr;
    pr.kind = ProofRecord::Kind::Traces;
    pr.words = std::move(words);
    out.records.push_back(std::move(pr));
}

struct ProofTreeIndex {
    std::vector<uint32_t> right_idx;
    std::vector<uint32_t> sub_sz;
    std::vector<uint32_t> trace_cnt;
    uint32_t total_traces = 0;
    std::string err;
};

ProofTreeIndex scan_proof_tree(const JsonValue& py_recs_json) {
    ProofTreeIndex ti;
    if (!py_recs_json.is_array()) {
        ti.err = "missing chart proof";
        return ti;
    }
    const auto& arr = py_recs_json.as_array();
    const size_t n = arr.size();
    ti.right_idx.assign(n, 0);
    ti.sub_sz.assign(n, 1);
    ti.trace_cnt.assign(n, 0);

    struct Pending {
        size_t split_pos;
        uint8_t child_done;
    };
    std::vector<Pending> pend;
    size_t idx = 0;

    auto finish_node = [&](uint32_t node_sz, uint32_t node_tr) {
        while (!pend.empty()) {
            auto& top = pend.back();
            if (top.child_done == 0) {
                top.child_done = 1;
                ti.sub_sz[top.split_pos] += node_sz;
                ti.trace_cnt[top.split_pos] += node_tr;
                ti.right_idx[top.split_pos] = static_cast<uint32_t>(idx);
                return;
            }
            ti.sub_sz[top.split_pos] += node_sz;
            ti.trace_cnt[top.split_pos] += node_tr;
            node_sz = ti.sub_sz[top.split_pos];
            node_tr = ti.trace_cnt[top.split_pos];
            pend.pop_back();
        }
    };

    bool need_node = true;
    while (need_node || !pend.empty()) {
        need_node = false;
        if (idx >= n) {
            ti.err = "missing box";
            return ti;
        }
        const JsonValue& rv = arr[idx];
        if (!rv.is_array() || rv.as_array().empty() || !rv.as_array()[0].is_string()) {
            ti.err = "invalid record";
            return ti;
        }
        const auto& rec = rv.as_array();
        const std::string& tag = rec[0].as_string();
        const size_t cur = idx++;
        if (tag == "split" && rec.size() == 1) {
            pend.push_back({cur, 0});
            need_node = true;
        } else if (tag == "owner" && rec.size() == 2) {
            finish_node(1, 0);
        } else if (tag == "traces" && rec.size() == 2) {
            ti.trace_cnt[cur] = 1;
            ti.total_traces += 1;
            finish_node(1, 1);
        } else {
            ti.err = "invalid box record";
            return ti;
        }
    }
    if (idx != n) {
        ti.err = "trailing box records";
        return ti;
    }
    return ti;
}

struct VerifyTileCtx {
    const BranchWorld& world;
    const std::vector<int>& tile_imgs;
    const LazyTileChart& lazy_chart;
    const std::vector<JsonValue>& proof_arr;
    const ProofTreeIndex& tree;
    int depth_limit = 42;
    Rule rule = Rule::Vertex;
    int n_threads = 1;
    std::atomic<int>& active_subtasks;
    std::atomic<bool>& failed;
    std::mutex& err_mtx;
    std::string& tile_err;
};

void record_verify_err(const VerifyTileCtx& ctx, const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(ctx.err_mtx);
        if (ctx.tile_err.empty()) ctx.tile_err = msg;
    }
    ctx.failed.store(true, std::memory_order_relaxed);
}

void verify_subtree_rec(
    const VerifyTileCtx& ctx,
    size_t idx,
    const Box& box,
    const std::string& path,
    const std::vector<int>& active_in) {
    if (ctx.failed.load(std::memory_order_relaxed)) return;

    std::vector<int> next_active;
    next_active.reserve(active_in.size());
    for (int ok : active_in) {
        int gidx = ctx.tile_imgs[static_cast<size_t>(ok)];
        if (aabb_overlaps_box(ctx.world.images[static_cast<size_t>(gidx)], box)) {
            next_active.push_back(ok);
        }
    }

    const auto& rec = ctx.proof_arr[idx].as_array();
    const std::string& tag = rec[0].as_string();

    if (tag == "split") {
        const int depth_here = static_cast<int>(path.size());
        if (depth_here >= ctx.depth_limit) {
            record_verify_err(ctx, "excess box depth");
            return;
        }
        auto [box_a, box_b] = split_box_cpp(box, depth_here, tl_mpfr());
        const size_t left_i = idx + 1;
        const size_t right_i = static_cast<size_t>(ctx.tree.right_idx[idx]);
        const uint32_t tr_l = ctx.tree.trace_cnt[left_i];
        const uint32_t tr_r = ctx.tree.trace_cnt[right_i];
        const uint32_t sz_l = ctx.tree.sub_sz[left_i];
        const uint32_t sz_r = ctx.tree.sub_sz[right_i];

        const bool split_traces = (tr_l > 0 && tr_r > 0);
        const bool split_heavy =
            (sz_l >= 64 && sz_r >= 64 && ctx.active_subtasks.load(std::memory_order_relaxed) < 8 * ctx.n_threads);
        if (ctx.n_threads > 1 && (split_traces || split_heavy)) {
            Box b_box = std::move(box_b);
            std::string b_path = path + "1";
            std::vector<int> b_active = next_active;
            ctx.active_subtasks.fetch_add(1, std::memory_order_relaxed);
            #pragma omp taskgroup
            {
                #pragma omp task shared(ctx) firstprivate(right_i, b_box, b_path, b_active)
                {
                    struct Guard {
                        std::atomic<int>& c;
                        ~Guard() { c.fetch_sub(1, std::memory_order_relaxed); }
                    } guard{ctx.active_subtasks};
                    verify_subtree_rec(ctx, right_i, b_box, b_path, b_active);
                }
                verify_subtree_rec(ctx, left_i, box_a, path + "0", next_active);
            }
        } else {
            verify_subtree_rec(ctx, left_i, box_a, path + "0", next_active);
            if (!ctx.failed.load(std::memory_order_relaxed)) {
                verify_subtree_rec(ctx, right_i, box_b, path + "1", next_active);
            }
        }
        return;
    }

    if (tag == "owner") {
        if (!rec[1].is_int()) {
            record_verify_err(ctx, "invalid owner");
            return;
        }
        int k = static_cast<int>(rec[1].as_int64());
        if (!std::binary_search(next_active.begin(), next_active.end(), k)) {
            record_verify_err(ctx, "invalid owner");
            return;
        }
        FlatBoolCache& bcache = tl_bcache();
        bcache.reset(ctx.world.lines.size());
        int gidx = ctx.tile_imgs[static_cast<size_t>(k)];
        if (!covers_box_owner_fast<false>(ctx.world, ctx.world.images[static_cast<size_t>(gidx)],
                                          box, bcache, nullptr, nullptr)) {
            record_verify_err(ctx, "false strict cover");
            return;
        }
        return;
    }

    // tag == "traces"
    if (!rec[1].is_array()) {
        record_verify_err(ctx, "invalid trace list");
        return;
    }
    const auto& raw_words = rec[1].as_array();
    std::vector<std::string> words_in;
    words_in.reserve(raw_words.size());
    for (const auto& ws : raw_words) {
        if (!ws.is_string()) {
            record_verify_err(ctx, "missing trace");
            return;
        }
        words_in.push_back(ws.as_string());
    }
    std::vector<std::string> out_words;
    LeafWitness bad;
    const char* leaf_err = nullptr;
    run_leaf_cpp_tasks(ctx.world, ctx.lazy_chart.get(), next_active, box, ctx.world.branch,
                       ctx.rule, nullptr, out_words, bad, &words_in, leaf_err,
                       ctx.n_threads, &ctx.active_subtasks, &ctx.failed, false);
    if (leaf_err != nullptr) {
        record_verify_err(ctx, leaf_err);
        return;
    }
    if (bad.found) {
        record_verify_err(ctx, "unprotected contact");
        return;
    }
}

}  // namespace

JsonValue solve_open(const JsonValue& scene, int depth, int64_t grid_override, Rule rule, int workers) {
    if (depth < 0 || depth > 60) throw std::invalid_argument("depth must be in [0,60]");
    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    SceneData sd = parse_and_lift_scene(scene, n_threads);
    mpz_class grid_z = (grid_override > 0)
                           ? mpz_class(std::to_string(grid_override))
                           : compute_default_grid_z(sd.period, sd.candidate_parts);
    std::vector<std::vector<int>> tile_imgs;
    auto empty = index_tiles_cpp_z(sd.period, sd.images, grid_z, tile_imgs);

    JsonValue out = JsonValue::make_object();
    out.obj_val["schema"] = JsonValue::make_string("strict-raw-polygons/v1");
    out.obj_val["input"] = JsonValue::make_string(canonical_json_sha256(scene));
    out.obj_val["depth"] = JsonValue::make_int(depth);
    out.obj_val["grid"] = JsonValue::make_int_str(grid_z.get_str());
    out.obj_val["rule"] = JsonValue::make_string(rule_name(rule));

    if (empty.has_value()) {
        out.obj_val["verdict"] = JsonValue::make_string("INSERTABLE");
        out.obj_val["witness"] = JsonValue::make_array({
            JsonValue::make_int(*empty),
            JsonValue::make_int(1),
            JsonValue::make_string(""),
            JsonValue::make_string("center"),
        });
        return out;
    }
    int64_t grid = grid_z.get_si();

    BranchWorld world_pos, world_neg;
    build_both_branch_worlds(sd.images, world_pos, world_neg, n_threads);

    const int64_t n_tiles = grid * grid;
    const int64_t total_tasks = 2 * n_tiles;
    std::vector<TileSolveResult> results(static_cast<size_t>(total_tasks));
    std::atomic<int64_t> min_insertable_task{total_tasks + 1};

    // Sort root tasks in descending active-image count (LPT) for early scheduling of dense tiles
    std::vector<int64_t> order(static_cast<size_t>(total_tasks));
    for (int64_t t = 0; t < total_tasks; ++t) order[static_cast<size_t>(t)] = t;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return tile_imgs[static_cast<size_t>(a % n_tiles)].size() >
               tile_imgs[static_cast<size_t>(b % n_tiles)].size();
    });

    std::atomic<int64_t> next_root{0};
    std::atomic<int> active_subtasks{0};

    #pragma omp parallel num_threads(n_threads)
    {
        while (true) {
            int64_t ord_idx = next_root.fetch_add(1, std::memory_order_relaxed);
            if (ord_idx >= total_tasks) break;
            int64_t task = order[static_cast<size_t>(ord_idx)];
            if (task >= min_insertable_task.load(std::memory_order_relaxed)) continue;
            int b_idx = static_cast<int>(task / n_tiles);
            int64_t j = task % n_tiles;
            const BranchWorld& w = (b_idx == 0) ? world_pos : world_neg;
            const auto& timgs = tile_imgs[static_cast<size_t>(j)];

            LazyTileChart lazy_chart(w, timgs);
            Box init_box = make_tile_box(sd.period, grid, j, tl_mpfr());

            std::vector<int> root_active(timgs.size());
            std::vector<std::vector<uint8_t>> root_masks(timgs.size());
            for (size_t i = 0; i < timgs.size(); ++i) {
                root_active[i] = static_cast<int>(i);
                root_masks[i].assign(w.images[static_cast<size_t>(timgs[i])].groups.size(), 0);
            }

            TileSolveResult r;
            r.branch = w.branch;
            r.tile = j;
            SolveTileCtx ctx{
                w, timgs, lazy_chart, depth, rule, n_threads, total_tasks, task,
                next_root, active_subtasks, min_insertable_task,
            };
            int64_t local_nodes = 0;
            solve_subtree_rec(ctx, init_box, "", root_active, root_masks, nullptr, local_nodes, r);
            if (r.is_insertable) {
                int64_t cur_min = min_insertable_task.load(std::memory_order_relaxed);
                while (task < cur_min &&
                       !min_insertable_task.compare_exchange_weak(cur_min, task, std::memory_order_relaxed)) {
                }
            }
            results[static_cast<size_t>(task)] = std::move(r);
        }
    }

    int64_t win_task = min_insertable_task.load();
    if (win_task < total_tasks) {
        const auto& r = results[static_cast<size_t>(win_task)];
        std::vector<JsonValue> wit;
        wit.push_back(JsonValue::make_int(r.tile));
        wit.push_back(JsonValue::make_int(r.branch));
        wit.push_back(JsonValue::make_string(r.path));
        if (r.is_center) {
            wit.push_back(JsonValue::make_string("center"));
        } else {
            wit.push_back(JsonValue::make_int(r.leaf_bad.i));
            wit.push_back(JsonValue::make_int(r.leaf_bad.j));
            wit.push_back(JsonValue::make_string(r.leaf_bad.address));
            wit.push_back(JsonValue::make_string(r.leaf_bad.label));
        }
        out.obj_val["verdict"] = JsonValue::make_string("INSERTABLE");
        out.obj_val["witness"] = JsonValue::make_array(std::move(wit));
        return out;
    }

    // Parallel per-tile JsonValue assembly for large SATURATED certificates
    std::vector<JsonValue> flat_tiles(static_cast<size_t>(total_tasks));
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int64_t task = 0; task < total_tasks; ++task) {
        const auto& recs = results[static_cast<size_t>(task)].records;
        std::vector<JsonValue> recs_vec;
        recs_vec.reserve(recs.size());
        for (const auto& pr : recs) {
            if (pr.kind == ProofRecord::Kind::Split) {
                recs_vec.push_back(JsonValue::make_array({JsonValue::make_string("split")}));
            } else if (pr.kind == ProofRecord::Kind::Owner) {
                recs_vec.push_back(JsonValue::make_array({
                    JsonValue::make_string("owner"),
                    JsonValue::make_int(pr.owner_idx),
                }));
            } else {
                std::vector<JsonValue> wvec;
                wvec.reserve(pr.words.size());
                for (const auto& w : pr.words) wvec.push_back(JsonValue::make_string(w));
                recs_vec.push_back(JsonValue::make_array({
                    JsonValue::make_string("traces"),
                    JsonValue::make_array(std::move(wvec)),
                }));
            }
        }
        flat_tiles[static_cast<size_t>(task)] = JsonValue::make_array(std::move(recs_vec));
    }

    std::vector<JsonValue> charts_arr(2);
    for (int b_idx = 0; b_idx < 2; ++b_idx) {
        std::vector<JsonValue> branch_vec(static_cast<size_t>(n_tiles));
        for (int64_t j = 0; j < n_tiles; ++j) {
            branch_vec[static_cast<size_t>(j)] =
                std::move(flat_tiles[static_cast<size_t>(b_idx * n_tiles + j)]);
        }
        charts_arr[static_cast<size_t>(b_idx)] = JsonValue::make_array(std::move(branch_vec));
    }

    out.obj_val["verdict"] = JsonValue::make_string("SATURATED");
    out.obj_val["charts"] = JsonValue::make_array(std::move(charts_arr));
    return out;
}

bool verify_negative_witness_z(
    const SceneData& sd,
    const JsonValue& witness_v,
    int depth,
    const mpz_class& grid_z,
    Rule rule) {
    if (!witness_v.is_array()) throw std::invalid_argument("invalid witness");
    const auto& warr = witness_v.as_array();
    if (warr.size() < 4) throw std::invalid_argument("invalid witness length");
    int64_t tile = warr[0].as_int64();
    if (tile < 0) return false;
    mpz_class g_sq = grid_z * grid_z;
    if (mpz_class(std::to_string(tile)) >= g_sq) throw std::invalid_argument("invalid tile");

    int64_t branch64 = warr[1].as_int64();
    if (branch64 != 1 && branch64 != -1) throw std::invalid_argument("invalid chart");
    int branch = static_cast<int>(branch64);

    const std::string& path = warr[2].as_string();
    if (static_cast<int>(path.size()) > depth) throw std::invalid_argument("invalid box address");
    for (char c : path) {
        if (c != '0' && c != '1') throw std::invalid_argument("invalid box address");
    }

    mpfr_t tmp;
    mpfr_init2(tmp, 53);
    Box init_box = make_tile_box_z(sd.period, grid_z, tile, tmp);
    Box box = init_box;
    for (int d = 0; d < static_cast<int>(path.size()); ++d) {
        auto [a, b] = split_box_cpp(box, d, tmp);
        box = (path[static_cast<size_t>(d)] == '0') ? std::move(a) : std::move(b);
    }

    // Tile subset = images whose bbox overlaps tile_box[:4]
    std::vector<Image> subset;
    std::vector<int> sub_idx;
    for (size_t i = 0; i < sd.images.size(); ++i) {
        const auto& im = sd.images[i];
        if (im.bbox[0] <= init_box.q[1] && im.bbox[1] >= init_box.q[0] &&
            im.bbox[2] <= init_box.q[3] && im.bbox[3] >= init_box.q[2]) {
            subset.push_back(im);
            sub_idx.push_back(static_cast<int>(subset.size()) - 1);
        }
    }
    BranchWorld world = build_branch_world(subset, branch, tmp);
    TileLocalChart tchart = build_tile_chart(world, sub_idx);

    std::vector<int> active;
    for (size_t i = 0; i < world.images.size(); ++i) {
        if (aabb_overlaps_box(world.images[i], box)) active.push_back(static_cast<int>(i));
    }

    if (warr.size() == 4 && warr[3].is_string() && warr[3].as_string() == "center") {
        mpq_class xc = (box.q[0] + box.q[1]) / 2;
        mpq_class yc = (box.q[2] + box.q[3]) / 2;
        mpq_class tc = (box.q[4] + box.q[5]) / 2;
        DInterval dxc = DInterval::from_mpq(xc, tmp);
        DInterval dyc = DInterval::from_mpq(yc, tmp);
        DInterval dtc = DInterval::from_mpq(tc, tmp);
        mpfr_clear(tmp);
        for (int ok : active) {
            if (owner_blocks_point<false>(world, world.images[static_cast<size_t>(ok)],
                                          xc, yc, tc, dxc, dyc, dtc)) {
                return false;
            }
        }
        return true;
    }
    mpfr_clear(tmp);

    if (warr.size() != 7) throw std::invalid_argument("invalid trace witness");
    int wi = static_cast<int>(warr[3].as_int64());
    int wj = static_cast<int>(warr[4].as_int64());
    const std::string& addr = warr[5].as_string();
    const std::string& label = warr[6].as_string();

    // Build Arrangement(lines, active, box, rule) matching kernel.negative()!
    std::vector<int> used;
    for (int ok : active) {
        for (const auto& row : tchart.owners[static_cast<size_t>(ok)].groups) {
            for (int lid : row) used.push_back(lid);
        }
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    const int wall = static_cast<int>(used.size());
    const int n_lines = wall + 4;
    if (!(0 <= wi && wi < wj && wj < n_lines)) throw std::invalid_argument("invalid lines");

    std::unordered_map<int, int> l2arr;
    for (int i = 0; i < wall; ++i) l2arr[used[static_cast<size_t>(i)]] = i;
    struct ArrLine { ZPoly a, b, c; };
    std::vector<ArrLine> lines(static_cast<size_t>(n_lines));
    for (int i = 0; i < wall; ++i) {
        const auto& lt = tchart.lines[static_cast<size_t>(used[static_cast<size_t>(i)])];
        lines[i] = {lt.a, lt.b, lt.c};
    }
    auto set_wall = [&](int idx, int ca, int cb, const mpq_class& qc) {
        const mpz_class& den = qc.get_den();
        const mpz_class& num = qc.get_num();
        if (ca != 0) lines[idx].a = ZPoly{{mpz_class(ca) * den}};
        if (cb != 0) lines[idx].b = ZPoly{{mpz_class(cb) * den}};
        if (num != 0) lines[idx].c = ZPoly{{num}};
        lines[idx].a.trim(); lines[idx].b.trim(); lines[idx].c.trim();
    };
    set_wall(wall + 0, 1, 0, -box.q[0]);
    set_wall(wall + 1, -1, 0, box.q[1]);
    set_wall(wall + 2, 0, 1, -box.q[2]);
    set_wall(wall + 3, 0, -1, box.q[3]);

    std::vector<std::vector<std::vector<int>>> arr_owners(active.size());
    for (size_t oi = 0; oi < active.size(); ++oi) {
        const auto& src = tchart.owners[static_cast<size_t>(active[oi])].groups;
        arr_owners[oi].resize(src.size());
        for (size_t r = 0; r < src.size(); ++r)
            for (int lid : src[r]) arr_owners[oi][r].push_back(l2arr[lid]);
    }

    const bool is_bal = (rule == Rule::Balanced);
    SturmCache sc;
    std::vector<int> normal_of(static_cast<size_t>(wall), -1);
    int n_dirs = 0;
    std::vector<std::pair<int, int>> test_cross_dot;
    std::vector<int> all_test_pids;
    if (is_bal) {
        std::unordered_map<int, int> ldm;
        std::vector<int> dids;
        for (int i = 0; i < wall; ++i) {
            int ld = tchart.line_dir[static_cast<size_t>(used[static_cast<size_t>(i)])];
            auto it = ldm.find(ld);
            if (it == ldm.end()) {
                int nid = n_dirs++;
                ldm.emplace(ld, nid);
                dids.push_back(ld);
                normal_of[i] = nid;
            } else {
                normal_of[i] = it->second;
            }
        }
        test_cross_dot.assign(static_cast<size_t>(n_dirs * n_dirs), {-1, -1});
        for (int di = 0; di < n_dirs; ++di) {
            const auto& u = tchart.dirs[static_cast<size_t>(dids[di])];
            for (int dj = di + 1; dj < n_dirs; ++dj) {
                const auto& v = tchart.dirs[static_cast<size_t>(dids[dj])];
                int cp = sc.intern((u.a * v.b - u.b * v.a).primitive_pos());
                int dp = sc.intern((u.a * v.a + u.b * v.b).primitive_pos());
                test_cross_dot[static_cast<size_t>(di * n_dirs + dj)] = {cp, dp};
                all_test_pids.push_back(cp);
                all_test_pids.push_back(dp);
            }
        }
        std::sort(all_test_pids.begin(), all_test_pids.end());
        all_test_pids.erase(std::unique(all_test_pids.begin(), all_test_pids.end()), all_test_pids.end());
    }

    const ArrLine& u = lines[static_cast<size_t>(wi)];
    const ArrLine& v = lines[static_cast<size_t>(wj)];
    ZPoly d_raw = u.a * v.b - v.a * u.b;
    if (d_raw.empty()) return false;
    int d_pid = sc.intern(d_raw.primitive_pos());
    ZPoly x_raw = u.b * v.c - v.b * u.c;
    ZPoly y_raw = u.c * v.a - v.c * u.a;
    std::vector<int> slack_pids(static_cast<size_t>(n_lines));
    for (int m = 0; m < n_lines; ++m) {
        const ArrLine& ml = lines[static_cast<size_t>(m)];
        slack_pids[static_cast<size_t>(m)] = sc.intern((ml.a * x_raw + ml.b * y_raw + ml.c * d_raw).primitive_pos());
    }
    std::vector<int> keys = slack_pids;
    keys.push_back(d_pid);
    if (is_bal) keys.insert(keys.end(), all_test_pids.begin(), all_test_pids.end());
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    auto eval_obs = [&](const auto& sign_of, bool anchor_mode) -> bool {
        int den = sign_of(d_pid);
        if (den == 0) return false;
        for (int w = wall; w < n_lines; ++w) {
            if (den * sign_of(slack_pids[static_cast<size_t>(w)]) < 0) return false;
        }
        std::vector<int> act_dirs;
        for (const auto& groups : arr_owners) {
            int min_max = 2;
            bool has_zero = false;
            for (const auto& row : groups) {
                int mx = -2;
                for (int idx : row) {
                    int sv = den * sign_of(slack_pids[static_cast<size_t>(idx)]);
                    if (sv > mx) mx = sv;
                }
                if (mx < min_max) min_max = mx;
                if (mx == 0) has_zero = true;
            }
            if (min_max > 0) return false;
            if (is_bal && min_max == 0 && has_zero) {
                for (const auto& row : groups) {
                    int mx = -2;
                    for (int idx : row) {
                        int sv = den * sign_of(slack_pids[static_cast<size_t>(idx)]);
                        if (sv > mx) mx = sv;
                    }
                    if (mx == 0) act_dirs.push_back(normal_of[static_cast<size_t>(row[0])]);
                }
            }
        }
        if (!is_bal || anchor_mode) return true;
        std::sort(act_dirs.begin(), act_dirs.end());
        act_dirs.erase(std::unique(act_dirs.begin(), act_dirs.end()), act_dirs.end());
        int na = static_cast<int>(act_dirs.size());
        for (int a = 0; a < na; ++a)
            for (int b = a + 1; b < na; ++b) {
                auto [cp, dp] = test_cross_dot[static_cast<size_t>(act_dirs[a] * n_dirs + act_dirs[b])];
                if (sign_of(cp) == 0 && sign_of(dp) < 0) return true;
            }
        for (int a = 0; a < na; ++a)
            for (int b = a + 1; b < na; ++b) {
                int sa = sign_of(test_cross_dot[static_cast<size_t>(act_dirs[a] * n_dirs + act_dirs[b])].first);
                if (sa == 0) continue;
                for (int c = b + 1; c < na; ++c) {
                    int sb = sign_of(test_cross_dot[static_cast<size_t>(act_dirs[b] * n_dirs + act_dirs[c])].first);
                    if (sb == sa &&
                        -sign_of(test_cross_dot[static_cast<size_t>(act_dirs[a] * n_dirs + act_dirs[c])].first) == sa)
                        return true;
                }
            }
        return false;
    };

    mpq_class lo = box.q[4], hi = box.q[5];
    if (label == "anchor") {
        if (!(is_bal && addr.empty() && branch == 1 && lo <= 0 && 0 <= hi)) return false;
        return eval_obs([&](int pid) {
            const auto& z = sc.polys[static_cast<size_t>(pid)];
            return z.c.empty() ? 0 : mpz_sgn(z.c[0].get_mpz_t());
        }, true);
    }

    for (char c : addr) {
        if (c != '0' && c != '1') throw std::invalid_argument("invalid root address");
    }

    auto compute_rows = [&](const mpq_class& l, const mpq_class& r,
                            std::unordered_map<std::string, std::unordered_map<int, int>>& out_rows) -> bool {
        out_rows.clear();
        std::unordered_map<int, int> starts, ends, left, right, middle;
        bool has_common = false;
        ZPoly common;
        for (int kpid : keys) {
            auto ed = sc.endpoint_data(kpid, l, r);
            if (ed.roots > 1) return false;
            starts[kpid] = ed.s_lo;
            ends[kpid] = ed.s_hi;
            left[kpid] = ed.s_left;
            right[kpid] = ed.s_right;
            if (ed.roots == 1) {
                const ZPoly& sf = sc.get_sturm(kpid)[0];
                if (!has_common) {
                    common = sf;
                    has_common = true;
                } else {
                    common = ZPoly::gcd(common, sf);
                    if (common.degree() <= 0) return false;
                    if (SturmCache::side_sign(common, l, 1) ==
                        SturmCache::side_sign(common, r, -1))
                        return false;
                }
                middle[kpid] = 0;
            } else {
                middle[kpid] = ed.s_left;
            }
        }
        out_rows["lo"] = std::move(starts);
        out_rows["hi"] = std::move(ends);
        out_rows["left"] = std::move(left);
        if (has_common) {
            out_rows["root"] = std::move(middle);
            out_rows["right"] = std::move(right);
        }
        return true;
    };

    std::unordered_map<std::string, std::unordered_map<int, int>> rows;
    for (char bit : addr) {
        if (compute_rows(lo, hi, rows)) throw std::invalid_argument("excess root depth");
        mpq_class mid = (lo + hi) / 2;
        if (bit == '0') hi = std::move(mid);
        else lo = std::move(mid);
    }
    if (!compute_rows(lo, hi, rows)) return false;
    auto rit = rows.find(label);
    if (rit == rows.end()) return false;
    const auto& rmap = rit->second;
    return eval_obs([&](int pid) { return rmap.at(pid); }, false);
}

bool verify_negative_witness(
    const SceneData& sd,
    const JsonValue& witness_v,
    int depth,
    int64_t grid,
    Rule rule) {
    return verify_negative_witness_z(sd, witness_v, depth, mpz_class(std::to_string(grid)), rule);
}

std::string verify_open(const JsonValue& scene, const JsonValue& cert, int workers) {
    if (cert.at("schema").as_string() != "strict-raw-polygons/v1" ||
        cert.at("input").as_string() != canonical_json_sha256(scene)) {
        throw std::invalid_argument("input mismatch");
    }
    int depth = static_cast<int>(cert.at("depth").as_int64());
    if (depth < 0 || depth > 60) throw std::invalid_argument("invalid depth");
    const JsonValue& grid_v = cert.at("grid");
    if (!grid_v.is_int()) throw std::invalid_argument("invalid grid");
    mpz_class grid_z(grid_v.str_val);
    if (grid_z <= 0) throw std::invalid_argument("invalid grid");
    Rule rule = parse_rule(cert.at("rule").as_string());

    const int n_threads = (workers > 0) ? workers : omp_get_max_threads();
    SceneData sd = parse_and_lift_scene(scene, n_threads);
    const std::string& verdict = cert.at("verdict").as_string();
    if (verdict == "INSERTABLE") {
        if (!verify_negative_witness_z(sd, cert.at("witness"), depth, grid_z, rule)) {
            throw std::invalid_argument("false insertion");
        }
        return "INSERTABLE";
    }
    if (!mpz_fits_slong_p(grid_z.get_mpz_t())) throw std::invalid_argument("grid exceeds host range");
    int64_t grid = mpz_get_si(grid_z.get_mpz_t());
    if (verdict != "SATURATED") throw std::invalid_argument("invalid verdict");
    const auto& charts = cert.at("charts").as_array();
    if (charts.size() != 2) throw std::invalid_argument("invalid verdict/charts");

    std::vector<std::vector<int>> tile_imgs;
    auto empty = index_tiles_cpp(sd.period, sd.images, grid, tile_imgs);
    if (empty.has_value()) throw std::invalid_argument("empty tile contradicts saturation");

    int64_t n_tiles = grid * grid;
    for (int b_idx = 0; b_idx < 2; ++b_idx) {
        if (!charts[static_cast<size_t>(b_idx)].is_array() ||
            static_cast<int64_t>(charts[static_cast<size_t>(b_idx)].as_array().size()) != n_tiles) {
            throw std::invalid_argument("missing tiles");
        }
    }

    const int64_t total_tasks = 2 * n_tiles;
    std::vector<ProofTreeIndex> trees(static_cast<size_t>(total_tasks));
    #pragma omp parallel for schedule(dynamic, 8) num_threads(n_threads)
    for (int64_t task = 0; task < total_tasks; ++task) {
        int b_idx = static_cast<int>(task / n_tiles);
        int64_t j = task % n_tiles;
        trees[static_cast<size_t>(task)] =
            scan_proof_tree(charts[static_cast<size_t>(b_idx)].as_array()[static_cast<size_t>(j)]);
    }
    for (const auto& ti : trees) {
        if (!ti.err.empty()) throw std::invalid_argument(ti.err);
    }

    BranchWorld world_pos, world_neg;
    build_both_branch_worlds(sd.images, world_pos, world_neg, n_threads);

    // LPT order: trace-heavy tiles first, then largest proof-record tiles first
    std::vector<int64_t> order(static_cast<size_t>(total_tasks));
    for (int64_t t = 0; t < total_tasks; ++t) order[static_cast<size_t>(t)] = t;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        const auto& ta = trees[static_cast<size_t>(a)];
        const auto& tb = trees[static_cast<size_t>(b)];
        if (ta.total_traces != tb.total_traces) return ta.total_traces > tb.total_traces;
        return ta.sub_sz[0] > tb.sub_sz[0];
    });

    std::vector<std::string> errors(static_cast<size_t>(total_tasks));
    std::atomic<bool> failed{false};
    std::atomic<int64_t> next_root{0};
    std::atomic<int> active_subtasks{0};
    std::mutex err_mtx;

    #pragma omp parallel num_threads(n_threads)
    {
        while (true) {
            if (failed.load(std::memory_order_relaxed)) break;
            int64_t ord_idx = next_root.fetch_add(1, std::memory_order_relaxed);
            if (ord_idx >= total_tasks) break;
            int64_t task = order[static_cast<size_t>(ord_idx)];
            int b_idx = static_cast<int>(task / n_tiles);
            int64_t j = task % n_tiles;
            const BranchWorld& w = (b_idx == 0) ? world_pos : world_neg;
            const auto& timgs = tile_imgs[static_cast<size_t>(j)];
            const auto& proof_arr =
                charts[static_cast<size_t>(b_idx)].as_array()[static_cast<size_t>(j)].as_array();

            LazyTileChart lazy_chart(w, timgs);
            Box init_box = make_tile_box(sd.period, grid, j, tl_mpfr());
            std::vector<int> root_active(timgs.size());
            for (size_t i = 0; i < timgs.size(); ++i) root_active[i] = static_cast<int>(i);

            VerifyTileCtx ctx{
                w, timgs, lazy_chart, proof_arr, trees[static_cast<size_t>(task)],
                depth, rule, n_threads, active_subtasks, failed, err_mtx,
                errors[static_cast<size_t>(task)],
            };
            verify_subtree_rec(ctx, 0, init_box, "", root_active);
        }
    }

    for (const auto& e : errors) {
        if (!e.empty()) throw std::invalid_argument(e);
    }
    return "SATURATED";
}

}  // namespace strict_barrier
