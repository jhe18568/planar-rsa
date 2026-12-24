// Single-seed three-arm RSA, local Eq. (3) audits, and common-rain pure continuations.
// Arc traversal, conservative size bounds, periodic cell list, Poisson clock and
// trajectory finishing are taken from the sealed v2_analytic_bounds engine.
#include <deque>
#include <charconv>
#include <bit>
#include <boost/json/src.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884;
static constexpr double TWO_PI = 2.0 * PI;
static constexpr char ENGINE_VERSION[] = "v2_analytic_bounds";
struct Arc {
    double cx, cy, r, a0, a1;
};

struct ArcSpline {
    std::string id;
    std::vector<Arc> arcs; // sorted, partitioning [0, 2pi)
    double r_max = 0.0;
    double r_in = 0.0;
    double area = 1.0;
    double perim = 0.0;
    double axis_angle = 0.0;  // Body-fixed direction of the largest-radius arc's center.
    double geometry_scale = 1.0; // Scale of intermediate support arithmetic, including cancellation.
};

static inline double wrap_2pi(double x) noexcept {
    double a = std::fmod(x, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    return a == TWO_PI ? 0.0 : a;
}

// Enclose an endpoint normal without relying on a platform libm error estimate.
// Reduction to |z| <= pi/4 uses at most four rounded pi/2's. The 24th
// degree Taylor remainder is < 1e-25. Fewer than 100 elementary operations
// sum terms of total absolute magnitude < 2; 256 eps bounds both errors.
static std::array<long double, 2> endpoint_normal(double a) {
    static constexpr long double half_pi = 1.570796326794896619231321691639751442L;
    const int quadrant = static_cast<int>(std::round(a / half_pi));
    const long double z = a - quadrant * half_pi;
    const long double zz = -z * z;
    long double sn = z, cs = 1, st = z, ct = 1;
    for (int n = 2; n <= 24; n += 2) {
        st *= zz / (n * (n + 1));
        ct *= zz / ((n - 1) * n);
        sn += st;
        cs += ct;
    }
    switch (quadrant % 4) {
        case 0: return {cs, sn};
        case 1: return {-sn, cs};
        case 2: return {-cs, -sn};
        default: return {sn, -cs};
    }
}

static long double integrated_support(const Arc& a, long double lo, long double hi) {
    const long double mid = (lo + hi) / 2, half = (hi - lo) / 2;
    return a.r * (hi - lo) + 2 * std::sin(half)
         * (a.cx * std::cos(mid) + a.cy * std::sin(mid));
}

// Minimal robust JSON parser for {"id": "...", "arcs": [[cx,cy,r,a0,a1], ...]}
static ArcSpline load_arc_spline(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();

    ArcSpline sh;
    // Extract id
    auto pos_id = s.find("\"id\"");
    if (pos_id != std::string::npos) {
        auto q1 = s.find('"', pos_id + 4);
        if (q1 != std::string::npos) {
            auto q2 = s.find('"', q1 + 1);
            if (q2 != std::string::npos) sh.id = s.substr(q1 + 1, q2 - q1 - 1);
        }
    }
    auto pos_arcs = s.find("\"arcs\"");
    if (pos_arcs == std::string::npos) {
        std::cerr << "ERROR: no arcs key in " << path << "\n";
        std::exit(1);
    }
    size_t i = s.find('[', pos_arcs);
    if (i == std::string::npos) std::exit(1);
    ++i; // inside outer [

    std::vector<Arc> raw;
    while (i < s.size()) {
        while (i < s.size() && s[i] != '[' && s[i] != ']') ++i;
        if (i >= s.size() || s[i] == ']') break;
        ++i; // inside inner [
        double vals[5];
        for (int k = 0; k < 5; ++k) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) ++i;
            char* endp = nullptr;
            vals[k] = std::strtod(s.c_str() + i, &endp);
            if (endp == s.c_str() + i || !std::isfinite(vals[k]))
                throw std::runtime_error("invalid arc coordinate in " + path);
            i = static_cast<size_t>(endp - s.c_str());
        }
        while (i < s.size() && s[i] != ']') ++i;
        if (i < s.size()) ++i;

        double cx = vals[0], cy = vals[1], r = vals[2], a0 = vals[3], a1 = vals[4];
        if (r <= 0 || a1 <= a0 || a1 - a0 > TWO_PI + 1e-13)
            throw std::runtime_error("invalid arc radius or span in " + path);
        if (a0 < 0 || a0 >= TWO_PI) {
            double start = wrap_2pi(a0);
            a1 = start + (a1 - a0);
            a0 = start;
        }
        raw.push_back({cx, cy, r, a0, std::min(a1, TWO_PI)});
        if (a1 > TWO_PI) raw.push_back({cx, cy, r, 0.0, a1 - TWO_PI});
    }
    std::sort(raw.begin(), raw.end(), [](const Arc& u, const Arc& v) { return u.a0 < v.a0; });
    // Shape writers round the two copies of a seam independently. Take the
    // next arc's start as the shared normal. A genuine thin arc retains BOTH
    // of its starts, even when its width is less than the seam tolerance.
    constexpr double seam_tol = 32 * std::numeric_limits<double>::epsilon() * TWO_PI;
    if (raw.empty() || raw.front().a0 > seam_tol)
        throw std::runtime_error("incomplete normal partition in " + path);
    raw.front().a0 = 0;
    for (size_t k = 0; k < raw.size(); ++k) {
        double end = k + 1 == raw.size() ? TWO_PI : raw[k+1].a0;
        if (end <= raw[k].a0 || std::abs(raw[k].a1 - end) > seam_tol)
            throw std::runtime_error("gap or overlap in normal partition in " + path);
        raw[k].a1 = end;
    }
    sh.arcs = std::move(raw);

    long double area = 0, perim = 0, rmax = 0, rin = INFINITY;
    constexpr long double eps = std::numeric_limits<long double>::epsilon();
    const auto& reference = *std::max_element(sh.arcs.begin(), sh.arcs.end(),
        [](const Arc& a, const Arc& b) { return a.r < b.r; });
    sh.axis_angle = std::atan2(reference.cy, reference.cx);
    for (const auto& a : sh.arcs) {
        const long double x = a.cx, y = a.cy, r = a.r;
        const long double width = static_cast<long double>(a.a1) - a.a0;
        area += r * integrated_support(a, a.a0, a.a1) / 2;
        perim += r * width;
        const auto u = endpoint_normal(a.a0), v = endpoint_normal(a.a1);
        const long double scale = std::max(1.L, std::abs(x) + std::abs(y) + r);
        sh.geometry_scale = std::max(sh.geometry_scale, static_cast<double>(scale));
        // Dot products, rotated points and norms are 1-Lipschitz in the
        // inputs up to this absolute scale. Allow for both endpoint-normal
        // errors, square/sqrt rounding, and the rounded 2*pi seam.
        const long double err = (1024 * eps + 4 * std::numeric_limits<double>::epsilon()) * scale;
        for (const auto& n : {u, v}) {
            const long double px = x + r * n[0], py = y + r * n[1];
            rmax = std::max(rmax, std::sqrt(px * px + py * py) + err);
            rin = std::min(rin, r + x * n[0] + y * n[1] - err);
        }
        const long double cnorm = std::sqrt(x*x + y*y);
        // Stationary normals arg(c) and arg(c)+pi. Directed cross products
        // test closed angular containment without an uncertain atan2 cut.
        auto contains = [&](long double dx, long double dy) {
            bool after = u[0]*dy - u[1]*dx >= -err;
            bool before = dx*v[1] - dy*v[0] >= -err;
            return width < 3.141592653589793238462643383279502884L - 8*eps
                 ? after && before : after || before;
        };
        if (contains(x, y)) rmax = std::max(rmax, cnorm + r + err);
        if (contains(-x, -y)) rin = std::min(rin, r - cnorm - err);
    }
    sh.area = static_cast<double>(area);
    sh.perim = static_cast<double>(perim);
    // Outward binary rounding also gives the same conservative envelope to
    // the independently serialized mirror endpoints of the input shapes.
    const double quantum = std::ldexp(1.0, std::ilogb(sh.geometry_scale) - 48);
    sh.r_max = std::nextafter(static_cast<double>(std::ceil(rmax / quantum) * quantum), INFINITY);
    // A negative lower support bound disables the centered-inscribed-disk shortcut.
    sh.r_in = std::nextafter(static_cast<double>(std::floor(rin / quantum) * quantum), -INFINITY);
    return sh;
}

static bool same_circle(const Arc& a, const Arc& b) {
    return a.r == b.r && a.cx == b.cx && a.cy == b.cy;
}

// True changes of curvature, independent of a split at the file's angular seam.
static std::vector<Arc> registration_arcs(const ArcSpline& shape, bool reflect) {
    std::vector<Arc> arcs;
    const Arc* previous = &shape.arcs.back();
    for (const auto& a : shape.arcs) {
        if (!same_circle(a, *previous)) arcs.push_back(a);
        previous = &a;
    }
    if (arcs.empty()) arcs.push_back(shape.arcs.front());
    for (size_t i = 0; i < arcs.size(); ++i)
        arcs[i].a1 = i+1 < arcs.size() ? arcs[i+1].a0 : arcs.front().a0 + TWO_PI;
    if (reflect) {
        for (auto& a : arcs) {
            a.cx = -a.cx;
            a.a0 = wrap_2pi(PI - a.a1);
        }
        std::sort(arcs.begin(),arcs.end(),[](const Arc& a,const Arc& b){return a.a0<b.a0;});
    }
    return arcs;
}

// Compare every circle and every directed curvature change under a rigid rotation.
// Radii are invariant binary64 data; the centers and angles may have undergone
// rounding when a rotated file was written. Both shapes retain their own geometry.
static std::optional<double> registered_rotation(const std::vector<Arc>& a,
                                                 const std::vector<Arc>& b) {
    if (a.size() != b.size()) return {};
    constexpr double eps = std::numeric_limits<double>::epsilon();
    for (size_t offset=0; offset<b.size(); ++offset) {
        if (a.front().r != b[offset].r) continue;
        double angle = std::remainder(b[offset].a0-a.front().a0,TWO_PI);
        if (a.size()==1)
            angle = std::remainder(std::atan2(b[0].cy,b[0].cx)-std::atan2(a[0].cy,a[0].cx),TWO_PI);
        if (std::abs(angle)<16*eps) angle=0;
        const double co=std::cos(angle), si=std::sin(angle);
        bool match=true;
        for (size_t i=0; i<a.size(); ++i) {
            const auto& x=a[i]; const auto& y=b[(i+offset)%b.size()];
            const double scale=std::max({std::abs(x.cx),std::abs(x.cy),std::abs(y.cx),std::abs(y.cy)});
            const double err=32*eps*scale + 4*std::numeric_limits<double>::denorm_min();
            if (x.r!=y.r || std::abs((co*x.cx-si*x.cy)-y.cx)>err ||
                std::abs((si*x.cx+co*x.cy)-y.cy)>err ||
                (a.size()>1 && std::abs(std::remainder(y.a0-x.a0-angle,TWO_PI))>32*eps)) {
                match=false;
                break;
            }
        }
        if (match) return angle;
    }
    return {};
}

struct PairFrame {
    double right_offset;
    bool share_grid, identical_geometry, matched_shape;
    explicit PairFrame(const ArcSpline sh[2]) {
        auto r=registration_arcs(sh[1],false);
        auto same=registered_rotation(registration_arcs(sh[0],false),r);
        identical_geometry=sh[0].arcs.size()==sh[1].arcs.size() &&
            std::equal(sh[0].arcs.begin(),sh[0].arcs.end(),sh[1].arcs.begin(),
                [](const Arc& a,const Arc& b){return same_circle(a,b) && a.a0==b.a0 && a.a1==b.a1;});
        matched_shape=share_grid=same.has_value();
        if (same) right_offset=-*same;
        else {
            auto mirror=registered_rotation(registration_arcs(sh[0],true),r);
            matched_shape=mirror.has_value();
            right_offset=mirror ? -*mirror : std::remainder(PI-sh[0].axis_angle-sh[1].axis_angle,TWO_PI);
        }
    }
};

enum class WalkResult { complete, stopped, invalid };

// Merge the two sorted sets of Gauss-map boundaries. origin is the body-B
// normal corresponding to normal zero on A. Break ties only on exact equality;
// a coincident rounded breakpoint still consumes the corresponding event.
template <class Visit>
static inline WalkResult walk_arc_pairs(const ArcSpline& A, const ArcSpline& B,
                                        double origin, Visit visit) noexcept {
    if (!std::isfinite(origin) || A.arcs.empty() || B.arcs.empty() ||
        A.arcs.front().a0 != 0 || B.arcs.front().a0 != 0 ||
        A.arcs.back().a1 != TWO_PI || B.arcs.back().a1 != TWO_PI)
        return WalkResult::invalid;
    auto first = std::upper_bound(B.arcs.begin(), B.arcs.end(), origin,
        [](double normal, const Arc& a) { return normal < a.a0; });
    size_t ia = 0, ib = static_cast<size_t>(first - B.arcs.begin() - 1);
    bool wrapped = false;
    double cur = 0;
    const size_t limit = A.arcs.size() + B.arcs.size() + 2;
    for (size_t step = 0; step < limit; ++step) {
        const Arc& a = A.arcs[ia];
        const Arc& b = B.arcs[ib];
        const double bend = (b.a1 - origin) + (wrapped ? TWO_PI : 0.0);
        const double end = std::min(a.a1, bend);
        if (!std::isfinite(end) || end < cur || a.a1 <= a.a0 || b.a1 <= b.a0 ||
            (ia + 1 < A.arcs.size() && a.a1 != A.arcs[ia+1].a0) ||
            (ib + 1 < B.arcs.size() && b.a1 != B.arcs[ib+1].a0))
            return WalkResult::invalid;
        if (end > cur && !visit(a, b, cur, end)) return WalkResult::stopped;
        if (end == TWO_PI) return WalkResult::complete;
        if (end == a.a1 && ++ia == A.arcs.size()) return WalkResult::invalid;
        if (end == bend && ++ib == B.arcs.size()) {
            if (wrapped) return WalkResult::invalid;
            ib = 0;
            wrapped = true;
        }
        cur = end;
    }
    return WalkResult::invalid;
}

// min_u [h_A(u) + h_B(-u) - d.u]. A finite threshold is a decision query:
// it may return a bound on the same side of the threshold as the true PD.
static inline double arc_spline_pair_pd(
    const ArcSpline& A, const ArcSpline& B, double dx, double dy,
    double t1, double c1, double s1, double t2, double c2, double s2,
    double early_thresh, bool* traversal_ok = nullptr) noexcept {
    if (traversal_ok) *traversal_ok = true;
    const double d2 = dx * dx + dy * dy;
    const double rsum = A.r_max + B.r_max;
    const double reach = rsum - std::min(0.0, early_thresh);
    if (std::isfinite(early_thresh) && d2 > reach * reach) return rsum - std::sqrt(d2);
    const double rin = A.r_in + B.r_in;
    if (early_thresh == 0.0 && A.r_in > 0 && B.r_in > 0 && d2 < rin * rin)
        return rin - std::sqrt(d2);

    const double lx = c1 * dx + s1 * dy, ly = -s1 * dx + c1 * dy;
    const double cr = c1 * c2 + s1 * s2, sr = c1 * s2 - s1 * c2;
    double result = INFINITY;
    const auto status = walk_arc_pairs(A, B, wrap_2pi(t1 - t2 + PI),
        [&](const Arc& a, const Arc& b, double lo, double hi) {
            const double x = a.cx - lx - (cr * b.cx - sr * b.cy);
            const double y = a.cy - ly - (sr * b.cx + cr * b.cy);
            const double r = a.r + b.r;
            const double p0 = r + (x * std::cos(lo) + y * std::sin(lo));
            const double p1 = r + (x * std::cos(hi) + y * std::sin(hi));
            result = std::min({result, p0, p1});
            if (result <= early_thresh) return false;
            const double stationary = r - std::hypot(x, y);
            if (stationary < result) {
                double angle = std::atan2(-y, -x);
                if (angle < 0) angle += TWO_PI;
                if (lo < angle && angle < hi) result = stationary;
            }
            return result > early_thresh;
        });
    if (status == WalkResult::invalid || !std::isfinite(result)) {
        if (traversal_ok) *traversal_ok = false;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return result;
}

struct Rng {
    uint64_t s[4];
    static inline uint64_t sm64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    explicit Rng(uint64_t seed) noexcept {
        for (int i = 0; i < 4; ++i) s[i] = sm64(seed);
    }
    static inline uint64_t rotl(uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return result;
    }
    // Lemire's multiply-high map, rejecting the incomplete interval at the low end.
    uint64_t bounded(uint64_t bound) noexcept {
        for (;;) {
            const __uint128_t product = static_cast<__uint128_t>(next_u64()) * bound;
            const uint64_t low = static_cast<uint64_t>(product);
            if (low >= bound || low >= (-bound) % bound) return product >> 64;
        }
    }
    inline double uniform() noexcept { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline double exp1() noexcept {
        double u = uniform();
        while (u == 0.0) u = uniform();
        return -std::log(u);
    }
};

struct Particle {
    double x, y, t, ct, st;
    int sp; // 0 = L, 1 = R
};

struct Voxel {
    double x0, y0, t0;
    double hx, hy, ht;
    int sp; // 0 = L, 1 = R
};

struct PeriodicCellList {
    double L;
    int ng;
    double inv_cell;
    std::vector<int> head;
    std::vector<int> next;
    std::vector<Particle> pts;

    void init(double box_L, double max_diam) {
        L = box_L;
        ng = std::max(1, static_cast<int>(std::floor(L / max_diam)));
        inv_cell = ng / L;
        head.assign(ng * ng, -1);
        next.clear();
        pts.clear();
        pts.reserve(static_cast<size_t>(L * L));
        next.reserve(static_cast<size_t>(L * L));
    }

    inline int cell_idx(double x, double y) const noexcept {
        int ix = static_cast<int>(std::floor(x * inv_cell)) % ng;
        int iy = static_cast<int>(std::floor(y * inv_cell)) % ng;
        if (ix < 0) ix += ng;
        if (iy < 0) iy += ng;
        return iy * ng + ix;
    }

    inline void add(const Particle& p) {
        int id = static_cast<int>(pts.size());
        pts.push_back(p);
        int c = cell_idx(p.x, p.y);
        next.push_back(head[c]);
        head[c] = id;
    }

    inline double wrap_delta(double d) const noexcept {
        if (d > 0.5 * L) d -= L;
        else if (d < -0.5 * L) d += L;
        return d;
    }

    // Visit each distinct periodic cell in the square stencil exactly once.
    template <class Visit>
    bool visit_nearby(double x, double y, int pad, Visit visit) const noexcept {
        const int cell = cell_idx(x, y);
        const int x0 = (cell % ng - pad % ng + ng) % ng;
        const int y0 = (cell / ng - pad % ng + ng) % ng;
        const int width = std::min(ng, 2 * pad + 1);
        for (int iy = 0; iy < width; ++iy)
            for (int ix = 0; ix < width; ++ix)
                for (int j = head[((y0 + iy) % ng) * ng + (x0 + ix) % ng]; j >= 0; j = next[j])
                    if (!visit(j, pts[j])) return false;
        return true;
    }

    // For L > 2*max(r_max), a pair can meet its neighbor's nearest or
    // adjacent periodic copies. Most boxes have only one candidate image.
    // The positional half-widths enlarge the test for a whole voxel.
    template <class Visit>
    bool visit_images(double dx, double dy, double rx, double ry, Visit visit) const noexcept {
        dx = wrap_delta(dx);
        dy = wrap_delta(dy);
        if (!visit(dx, dy)) return false;
        if (std::abs(dx) + rx < L && std::abs(dy) + ry < L) return true;
        for (int iy = -1; iy <= 1; ++iy) {
            const double y = dy + iy * L;
            if (std::abs(y) > ry) continue;
            for (int ix = -1; ix <= 1; ++ix) {
                const double x = dx + ix * L;
                if ((ix || iy) && std::abs(x) <= rx && !visit(x, y)) return false;
            }
        }
        return true;
    }

    bool collides_point(const ArcSpline shapes[2], double x, double y, double t,
                        double ct, double st, int sp) const noexcept {
        return !visit_nearby(x, y, 1, [&](int, const Particle& q) {
            const double reach = shapes[sp].r_max + shapes[q.sp].r_max;
            return visit_images(q.x - x, q.y - y, reach, reach, [&](double dx, double dy) {
                return arc_spline_pair_pd(shapes[sp], shapes[q.sp], dx, dy,
                    t, ct, st, q.t, q.ct, q.st, 0) <= 0;
            });
        });
    }

    double voxel_displacement(const ArcSpline shapes[2], const Voxel& v) const noexcept {
        const double scale = shapes[0].geometry_scale + shapes[1].geometry_scale + L;
        const double margin = 1e-11 + 64 * std::numeric_limits<double>::epsilon() * scale;
        return std::hypot(v.hx, v.hy) + 2 * shapes[v.sp].r_max *
               std::sin(0.5 * std::min(PI, v.ht)) + margin;
    }

    bool voxel_killed(const ArcSpline shapes[2], const Voxel& v) const noexcept {
        const double ct = std::cos(v.t0), st = std::sin(v.t0);
        const double delta = voxel_displacement(shapes, v);
        const int pad = 1 + static_cast<int>(std::ceil(std::max(v.hx, v.hy) * inv_cell));
        bool killed = false;
        visit_nearby(v.x0, v.y0, pad, [&](int, const Particle& q) {
            const double reach = shapes[v.sp].r_max + shapes[q.sp].r_max;
            return visit_images(q.x - v.x0, q.y - v.y0, reach, reach, [&](double dx, double dy) {
                bool ok = false;
                const double pd = arc_spline_pair_pd(shapes[v.sp], shapes[q.sp], dx, dy,
                    v.t0, ct, st, q.t, q.ct, q.st, delta, &ok);
                if (!ok) return false; // Incomplete traversal: keep the voxel.
                killed = pd > delta;
                return !killed;
            });
        });
        return killed;
    }

    // A separating normal with margin for every owner certifies every pose
    // in this voxel free, including neighboring periodic images in small boxes.
    bool voxel_free(const ArcSpline shapes[2], const Voxel& v) const noexcept {
        const double ct = std::cos(v.t0), st = std::sin(v.t0);
        const double delta = voxel_displacement(shapes, v);
        const int pad = 1 + static_cast<int>(std::ceil(std::max(v.hx, v.hy) * inv_cell));
        return visit_nearby(v.x0, v.y0, pad, [&](int, const Particle& q) {
            const double reach = shapes[v.sp].r_max + shapes[q.sp].r_max;
            return visit_images(q.x - v.x0, q.y - v.y0, reach + v.hx, reach + v.hy,
                [&](double dx, double dy) {
                    bool ok = false;
                    const double pd = arc_spline_pair_pd(shapes[v.sp], shapes[q.sp], dx, dy,
                        v.t0, ct, st, q.t, q.ct, q.st, -delta, &ok);
                    return ok && pd < -delta;
                });
        });
    }

    int audit_overlaps(const ArcSpline shapes[2], double& max_pd_out) const noexcept {
        int overlaps = 0;
        double max_pd = -INFINITY;
        for (size_t i = 0; i < pts.size(); ++i) {
            const Particle& p = pts[i];
            visit_nearby(p.x, p.y, 1, [&](int j, const Particle& q) {
                if (static_cast<size_t>(j) > i) {
                    const double reach = shapes[p.sp].r_max + shapes[q.sp].r_max;
                    bool collision = false;
                    visit_images(q.x - p.x, q.y - p.y, reach, reach, [&](double dx, double dy) {
                        const double pd = arc_spline_pair_pd(shapes[p.sp], shapes[q.sp], dx, dy,
                            p.t, p.ct, p.st, q.t, q.ct, q.st, -INFINITY);
                        max_pd = std::max(max_pd, pd);
                        collision |= !(pd <= 0);
                        return true;
                    });
                    overlaps += collision;
                }
                return true;
            });
        }
        max_pd_out = max_pd;
        return overlaps;
    }
};

using Counts = std::array<int, 2>;
constexpr std::array<double, 9> TAU_CKPTS{1, 2, 5, 10, 30, 100, 300, 1000, 10000};
constexpr int MAX_ROUNDS = 96;
constexpr size_t VOXEL_CAP = 12000000;

struct Finish {
    size_t surviving = 0;
    std::string reason = "ZERO_VOXELS";
};

static std::array<Voxel,2> children(const Voxel& v, double rmax) {
    Voxel a=v, b=v;
    if (v.hx >= v.hy && v.hx >= rmax*v.ht) {
        a.hx = b.hx = v.hx/2; a.x0 -= a.hx; b.x0 += b.hx;
    } else if (v.hy >= rmax*v.ht) {
        a.hy = b.hy = v.hy/2; a.y0 -= a.hy; b.y0 += b.hy;
    } else {
        a.ht = b.ht = v.ht/2; a.t0 -= a.ht; b.t0 += b.ht;
    }
    return {a,b};
}

// Keep counting the entire live cover after hitting the storage cap. No
// omitted subtree may turn an incomplete frontier into a zero-voxel result.
struct Frontier {
    std::vector<Voxel> cells;
    size_t surviving = 0;
    void add(const Voxel& v, size_t cap) {
        ++surviving;
        if (cells.size() < cap) {
            if (cells.size() == cells.capacity() && cells.capacity() > cap/2) cells.reserve(cap);
            cells.push_back(v);
        }
    }
};

struct Box {
    const ArcSpline* sh;
    PeriodicCellList cl;
    double L, tau = 0;
    Rng pose, species, fin;
    Counts n{};
    std::array<Counts, TAU_CKPTS.size()> checkpoint{};
    size_t recorded = 0;
    PairFrame frame;
    int nxy;
    static constexpr int nt = 32;

    Box(const ArcSpline shapes[2], double box, uint64_t seed)
        : sh(shapes), L(box), pose(seed ^ 0xA1B2C3D4E5F60718ULL),
          species(seed ^ 0x55AA55AA12345678ULL), fin(seed ^ 0x9988776655443322ULL),
          frame(shapes),
          nxy(std::max(16, int(std::ceil(L/0.25)))) {
        cl.init(L, 2*std::max(sh[0].r_max, sh[1].r_max) + 1e-6);
    }
    std::vector<double> accepted_times;
    void record(double until) {
        while (recorded < TAU_CKPTS.size() && TAU_CKPTS[recorded] <= until) {
            checkpoint[recorded] = n;
            ++recorded;
        }
    }
    bool insert(double x, double y, double t, int sp) {
        double ct = std::cos(t), st = std::sin(t);
        if (cl.collides_point(sh,x,y,t,ct,st,sp)) return false;
        cl.add({x,y,t,ct,st,sp}); ++n[sp]; accepted_times.push_back(tau);
        return true;
    }
    int choose_species(int mode) { return mode < 2 ? mode : int(species.next_u64() & 1); }

    void prefill(int mode, double end, int target = std::numeric_limits<int>::max()) {
        while (tau < end && n[0]+n[1] < target) {
            double next = tau + pose.exp1()/(L*L);
            record(std::min(next,end));
            if (next >= end) { tau = end; break; }
            tau = next;
            double x = pose.uniform()*L, y = pose.uniform()*L, t = pose.uniform()*TWO_PI;
            int sp=choose_species(mode);
            insert(x,y,t+(sp ? frame.right_offset : 0.0),sp);
        }
    }

    bool killed(int mode, const Voxel& v) const {
        if (!cl.voxel_killed(sh,v)) return false;
        if (mode!=2 || !frame.share_grid || frame.identical_geometry) return true;
        // Registration couples the proposals. A cell in the shared grid may
        // be removed only when BOTH independently loaded species are blocked.
        Voxel right=v;
        right.sp=1; right.t0+=frame.right_offset;
        return cl.voxel_killed(sh,right);
    }

    uint64_t root_count() const { return uint64_t(nxy)*nxy*nt; }
    Frontier grid(int mode, size_t cap = VOXEL_CAP) const {
        Frontier frontier;
        double h = L/(2*nxy), ht = PI/nt;
        for (int sp=0; sp<2; ++sp) {
            if ((mode!=2 && sp!=mode) || (mode==2 && frame.share_grid && sp==1)) continue;
            for (int y=0; y<nxy; ++y) for (int x=0; x<nxy; ++x) for (int t=0; t<nt; ++t) {
                Voxel v{(2*x+1)*h,(2*y+1)*h,(2*t+1)*ht+(sp ? frame.right_offset : 0),h,h,ht,sp};
                if (!killed(mode,v)) frontier.add(v,cap);
            }
        }
        return frontier;
    }

    Finish finish(int mode, Frontier frontier, int target = std::numeric_limits<int>::max(),
                  int max_rounds = MAX_ROUNDS, size_t cap = VOXEL_CAP) {
        if (frontier.surviving > cap || frontier.surviving != frontier.cells.size())
            return {frontier.surviving,"VOXEL_CAP"};
        auto cells = std::move(frontier.cells);
        uint64_t roots = root_count() * (mode==2 && !frame.share_grid ? 2 : 1);
        for (int level=0; !cells.empty(); ++level) {
            if (level == max_rounds) return {cells.size(),"MAX_ROUNDS"};
            // All leaves at this level have the same measure regardless of split direction.
            double per_cell_rate = std::ldexp(L*L/roots,-level);
            size_t proposals = std::min<size_t>(cells.size()*6 + 128,100000);
            int accepted=0;
            for (size_t i=0; i<proposals && !cells.empty(); ++i) {
                tau += fin.exp1()/(per_cell_rate*cells.size()); record(tau);
                const auto& v = cells[fin.bounded(cells.size())];
                double x = v.x0+(2*fin.uniform()-1)*v.hx;
                double y = v.y0+(2*fin.uniform()-1)*v.hy;
                double t = v.t0+(2*fin.uniform()-1)*v.ht;
                int sp = mode==2 && frame.share_grid ? choose_species(mode) : v.sp;
                if (sp!=v.sp) t+=frame.right_offset;
                if (!insert(x,y,wrap_2pi(t),sp)) continue;
                if (n[0]+n[1] == target) return {cells.size(),"TEMPLATE_READY"};
                if (++accepted % 8 == 0 || cells.size() <= 4096)
                    std::erase_if(cells,[&](const Voxel& w) { return killed(mode,w); });
            }
            Frontier next;
            next.cells.reserve(std::min(cells.size()*2,cap));
            for (const auto& v : cells) {
                if (killed(mode,v)) continue;
                for (const auto& child : children(v,sh[v.sp].r_max))
                    if (!killed(mode,child)) next.add(child,cap);
            }
            if (next.surviving > cap) return {next.surviving,"VOXEL_CAP"};
            cells.swap(next.cells);
        }
        record(std::numeric_limits<double>::infinity());
        return {};
    }
};

namespace json = boost::json;

static Particle particle(double x, double y, double angle, int sp) {
    return {x,y,angle,std::cos(angle),std::sin(angle),sp};
}

static double wrap_position(double x, double length) {
    double y = std::fmod(x,length);
    return y < 0 ? y + length : y;
}

struct LocalAudit {
    std::string status = "UNRESOLVED";
    size_t visited = 0, blocked = 0, separated = 0, pending = 0;
    std::optional<Particle> witness;
};

// True iff every candidate periodic image of Q is strictly separated from
// the ENTIRE voxel. The center signed penetration depth is 1-Lipschitz in
// translation and changes by at most the rotating body's Hausdorff displacement.
static bool separated_from_q(const PeriodicCellList& pre, const ArcSpline sh[2],
                             const Voxel& v, const Particle& q) {
    const double delta = pre.voxel_displacement(sh,v);
    const double reach = sh[v.sp].r_max + sh[q.sp].r_max;
    const double ct=std::cos(v.t0), st=std::sin(v.t0);
    return pre.visit_images(q.x-v.x0,q.y-v.y0,reach+v.hx,reach+v.hy,[&](double dx,double dy){
        bool ok;
        double pd=arc_spline_pair_pd(sh[v.sp],sh[q.sp],dx,dy,v.t0,ct,st,q.t,q.ct,q.st,-delta,&ok);
        return ok && pd < -delta;
    });
}

static bool competing_pose(const PeriodicCellList& pre,const ArcSpline sh[2],
                           const Particle& q, const Particle& trial) {
    const Voxel point{trial.x,trial.y,trial.t,0,0,0,trial.sp};
    if (!pre.voxel_free(sh,point)) return false;
    const double margin=pre.voxel_displacement(sh,point);
    const double reach=sh[trial.sp].r_max+sh[q.sp].r_max;
    return !pre.visit_images(q.x-trial.x,q.y-trial.y,reach,reach,[&](double dx,double dy) {
        bool ok;
        double pd=arc_spline_pair_pd(sh[trial.sp],sh[q.sp],dx,dy,trial.t,trial.ct,trial.st,
                                     q.t,q.ct,q.st,margin,&ok);
        return !(ok && pd > margin);
    });
}

static LocalAudit local_audit(const PeriodicCellList& pre,const ArcSpline sh[2],
                              const Particle& q, const PairFrame& frame, size_t budget) {
    LocalAudit audit;
    const int opp=1-q.sp;
    auto witness = [&](double x,double y,double t) {
        auto p=particle(x,y,wrap_2pi(t),opp);
        if (!competing_pose(pre,sh,q,p)) return false;
        audit.witness=p;
        audit.status="COMPETING";
        return true;
    };
    // Try registered opposite hand first, then deterministic central orientations.
    // Each shortcut still has to supply both signed, margin-guarded point tests.
    const double t0=q.t+(opp ? frame.right_offset : -frame.right_offset);
    for (int i=0; i<24; ++i)
        if (witness(q.x,q.y,t0+i*(TWO_PI/24))) return audit;

    const double eps=pre.voxel_displacement(sh,{q.x,q.y,q.t,0,0,0,opp});
    const double reach=std::min(pre.L/2,sh[q.sp].r_max+sh[opp].r_max+eps);
    // A square centered at Q contains its whole conflict disk; once it spans
    // the torus, [-L/2,L/2]^2 already represents every relative translation.
    std::deque<Voxel> queue{{q.x,q.y,PI,reach,reach,PI,opp}};
    while (!queue.empty() && audit.visited < budget) {
        Voxel v=queue.front(); queue.pop_front(); ++audit.visited;
        v.x0=wrap_position(v.x0,pre.L); v.y0=wrap_position(v.y0,pre.L);
        if (pre.voxel_killed(sh,v)) { ++audit.blocked; continue; }
        if (separated_from_q(pre,sh,v,q)) { ++audit.separated; continue; }
        if (witness(v.x0,v.y0,v.t0)) return audit;
        for (const auto& child : children(v,sh[opp].r_max)) queue.push_back(child);
    }
    audit.pending=queue.size();
    if (queue.empty()) audit.status="EQ3_CERTIFIED";
    return audit;
}

struct BranchResult {
    int with, without, overlap_with, overlap_without;
    Finish finish;
    uint64_t poisson_proposals, union_proposals;
};

// Cache only root voxels that survive a prefix of the ORIGINAL mixed trajectory.
// Prefix states grow monotonically. Both branches inherit that prefix. Dropping
// a cell here therefore preserves both free sets for this event and later events.
struct BranchRootCache {
    std::array<std::vector<Voxel>,2> cells;
    std::array<bool,2> initialized{};
    int xy, nt=12;
    explicit BranchRootCache(double L): xy(std::max(4,int(std::ceil(L/0.55)))) {}
    const std::vector<Voxel>& at(const PeriodicCellList& pre,const ArcSpline sh[2],int sp) {
        auto& live=cells[sp];
        if (initialized[sp]) {
            std::erase_if(live,[&](const Voxel& v){return pre.voxel_killed(sh,v);});
        } else {
            double h=pre.L/(2*xy), ht=PI/nt;
            for (int y=0;y<xy;++y) for (int x=0;x<xy;++x) for (int t=0;t<nt;++t) {
                Voxel v{(2*x+1)*h,(2*y+1)*h,(2*t+1)*ht,h,h,ht,sp};
                if (!pre.voxel_killed(sh,v)) {
                    if (live.size()==VOXEL_CAP) throw std::runtime_error("branch prefix root cap");
                    live.push_back(v);
                }
            }
            initialized[sp]=true;
        }
        return live;
    }
};

static BranchResult paired_branch(const PeriodicCellList& pre,const ArcSpline sh[2],
                                  const Particle& q,uint64_t seed,double poisson_tau,
                                  const std::vector<Voxel>& prefix_roots) {
    PeriodicCellList with=pre, without=pre;
    with.add(q);
    int sp=1-q.sp;
    Rng rain(seed);
    bool common_future=true;
    uint64_t np=0,nu=0;
    auto propose = [&](double x,double y,double t) {
        Particle p=particle(x,y,t,sp);
        bool b=!without.collides_point(sh,x,y,t,p.ct,p.st,sp);
        // Until the first disagreement, the with-arm has exactly one extra obstacle.
        bool a = (!common_future || b) && !with.collides_point(sh,x,y,t,p.ct,p.st,sp);
        if (a) with.add(p);
        if (b) without.add(p);
        if (a!=b) common_future=false;
        return a || b;
    };
    for (double t=rain.exp1()/(pre.L*pre.L);t<poisson_tau;t+=rain.exp1()/(pre.L*pre.L)) {
        ++np;
        double x=rain.uniform()*pre.L, y=rain.uniform()*pre.L, phi=rain.uniform()*TWO_PI;
        propose(x,y,phi);
    }
    // At a fixed level all dyadic leaves have equal Haar measure. This is the
    // thinning of ONE homogeneous physical rain to cells live in EITHER arm.
    // Omitted Poisson interarrival times integrate out of this terminal-count law.
    auto dead_both = [&](const Voxel& v) {
        return without.voxel_killed(sh,v) && (common_future || with.voxel_killed(sh,v));
    };
    std::vector<Voxel> live;
    for (const auto& v : prefix_roots) if (!dead_both(v)) live.push_back(v);
    Finish stop;
    for (int level=0;!live.empty();++level) {
        if (level==MAX_ROUNDS) {stop={live.size(),"MAX_ROUNDS"}; break;}
        const size_t attempts=std::min<size_t>(live.size()*6+128,100000);
        int accepted=0;
        for (size_t i=0;i<attempts && !live.empty();++i) {
            ++nu;
            const Voxel& v=live[rain.bounded(live.size())];
            double x=v.x0+(2*rain.uniform()-1)*v.hx;
            double y=v.y0+(2*rain.uniform()-1)*v.hy;
            double t=v.t0+(2*rain.uniform()-1)*v.ht;
            if (propose(x,y,t) && (++accepted%8==0 || live.size()<=4096))
                std::erase_if(live,dead_both);
        }
        Frontier next;
        for (const auto& v:live) if (!dead_both(v))
            for (const auto& child:children(v,sh[sp].r_max))
                if (!dead_both(child)) next.add(child,VOXEL_CAP);
        if (next.surviving>VOXEL_CAP) { stop={next.surviving,"VOXEL_CAP"}; break; }
        live.swap(next.cells);
    }
    double worst;
    return {int(with.pts.size()),int(without.pts.size()),with.audit_overlaps(sh,worst),
            without.audit_overlaps(sh,worst),stop,np,nu};
}

static json::object branch_record(const BranchResult& b,uint64_t seed) {
    json::object o{{"seed",seed},{"N_with",b.with},{"N_without",b.without},
        {"ov_with",b.overlap_with},{"ov_without",b.overlap_without},
        {"surv_union",b.finish.surviving},{"stop",b.finish.reason},
        {"poisson_proposals",b.poisson_proposals},{"union_proposals",b.union_proposals}};
    if (!b.finish.surviving) { o["surv_with"]=0; o["surv_without"]=0; }
    bool valid=!(b.overlap_with || b.overlap_without || b.finish.surviving);
    o["dividend"]=valid ? json::value(b.with-b.without) : json::value(nullptr);
    return o;
}

static json::object pose_record(const Particle& p) {
    return {{"x",p.x},{"y",p.y},{"phi",p.t},{"hand",p.sp}};
}

static void audit_record(json::object& out,const LocalAudit& a) {
    out["status"]=a.status;
    out["visited"]=a.visited; out["blocked_leaves"]=a.blocked;
    out["separated_leaves"]=a.separated; out["pending_voxels"]=a.pending;
    if (a.witness) out["witness"]=pose_record(*a.witness);
}

struct Options {
    std::string mode, out;
    double L=16,tau=800,branch_tau=4,cage_angle=0,cage_gap=0.0001;
    uint64_t seed=1;
    int K=1, threads=1;
    size_t budget=50000;
    std::array<double,4> prob{0.05,0.2,0.5,1};
    bool validate=false;
};

// Reject partial parses, signed unsigned arguments, non-finite values and truncation.
static uint64_t unsigned_arg(const std::string& s) {
    uint64_t v{};
    auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),v);
    if (ec!=std::errc{} || p!=s.data()+s.size()) throw std::runtime_error("bad integer: "+s);
    return v;
}
static int int_arg(const std::string& s) {
    auto v=unsigned_arg(s);
    if (v>uint64_t(std::numeric_limits<int>::max())) throw std::runtime_error("integer out of range");
    return static_cast<int>(v);
}
static double real_arg(const std::string& s) {
    size_t n=0; double d=std::stod(s,&n);
    if (n!=s.size() || !std::isfinite(d)) throw std::runtime_error("bad real: "+s);
    return d;
}
static Options options(int argc,char** argv) {
    if (argc<4) throw std::runtime_error("usage: prl_causal_engine rsa|causal|cage L.json R.json --L B --seed N --out file [--tau T --threads N --prob p0,p1,p2,p3 --K K --eq3-budget V --branch-tau T --validate-eq3]");
    Options o; o.mode=argv[1];
    if (o.mode!="rsa" && o.mode!="causal" && o.mode!="cage") throw std::runtime_error("unknown mode");
    for (int i=4;i<argc;++i) {
        std::string key=argv[i];
        if (key=="--validate-eq3") {o.validate=true; continue;}
        if (i+1>=argc) throw std::runtime_error("missing value: "+key);
        std::string v=argv[++i];
        if (key=="--L") o.L=real_arg(v);
        else if (key=="--tau") o.tau=real_arg(v);
        else if (key=="--seed") o.seed=unsigned_arg(v);
        else if (key=="--threads") o.threads=int_arg(v);
        else if (key=="--K") o.K=int_arg(v);
        else if (key=="--out") o.out=v;
        else if (key=="--branch-tau") o.branch_tau=real_arg(v);
        else if (key=="--eq3-budget") o.budget=unsigned_arg(v);
        else if (key=="--cage-angle") o.cage_angle=real_arg(v);
        else if (key=="--cage-gap") o.cage_gap=real_arg(v);
        else if (key=="--prob") {
            size_t start=0;
            for (size_t j=0;j<4;++j) {
                size_t end=v.find(',',start);
                if ((end==std::string::npos)!=(j==3)) throw std::runtime_error("need four probabilities");
                o.prob[j]=real_arg(v.substr(start,end-start));
                if (!(o.prob[j]>0 && o.prob[j]<=1)) throw std::runtime_error("p must be in (0,1]");
                start=end+1;
            }
        } else throw std::runtime_error("unknown option: "+key);
    }
    if (o.out.empty() || o.L<=0 || o.K<1 || o.threads<1 || o.threads>4 ||
        o.branch_tau<0 || o.tau<0 || o.cage_gap<0)
        throw std::runtime_error("require output path, positive L,K, threads in [1,4], nonnegative times/gap");
    return o;
}

static bool bernoulli(Rng& rng,double p) {
    // Compare independent base-2^53 digits against the exact binary64 p.
    while (p>0 && p<1) {
        double scaled=std::ldexp(p,53);
        uint64_t cut=static_cast<uint64_t>(scaled), u=rng.next_u64()>>11;
        if (u!=cut) return u<cut;
        p=scaled-double(cut);
    }
    return p==1;
}

static uint64_t update_hash(uint64_t h,const Particle& q) {
    auto byte=[&](uint8_t b){h=(h^b)*1099511628211ULL;};
    for (double d:{q.x,q.y,q.t}) {
        uint64_t u=std::bit_cast<uint64_t>(d);
        for (int i=0;i<8;++i) { byte(uint8_t(u)); u>>=8; }
    }
    byte(uint8_t(q.sp));
    return h;
}

struct Totals { size_t ov=0, surv=0; };

// Equation (2) uses one particle area in both endpoint and jump terms.
// Match the sealed engine's midpoint convention for serialized mirror pairs.
static double coverage_per_particle(const ArcSpline sh[2], double L) {
    return std::midpoint(sh[0].area/(L*L),sh[1].area/(L*L));
}

static void ledger(json::object& out,const Box& mix,const Options& opt,Totals& totals) {
    const ArcSpline* sh=mix.sh;
    PeriodicCellList pre;
    pre.init(opt.L,2*std::max(sh[0].r_max,sh[1].r_max)+1e-6);
    BranchRootCache cache(opt.L);
    uint64_t hash=14695981039346656037ULL;
    Rng sampling(opt.seed ^ 0x66147e1986ee012bULL), branches(opt.seed ^ 0xf7e393e4b524a966ULL);
    unsigned certs=0,competing=0,unresolved=0;
    double cascade=0, ambiguous=0;
    json::array events;
    for (size_t i=0;i<mix.cl.pts.size();++i) {
        const Particle& q=mix.cl.pts[i];
        double tau=mix.accepted_times.at(i);
        size_t h=tau<=300 ? 0 : tau<=1000 ? 1 : tau<=10000 ? 2 : 3;
        LocalAudit a=local_audit(pre,sh,q,mix.frame,opt.budget);
        bool exact=a.status=="EQ3_CERTIFIED";
        if (exact) ++certs;
        else if (a.status=="COMPETING") ++competing;
        else ++unresolved;
        double inclusion=exact ? 1.0 : opt.prob[h];
        bool selected=exact || bernoulli(sampling,inclusion);
        bool ok=true;
        double dividend=exact ? 1.0 : 0.0;
        json::object row=pose_record(q);
        row["index"]=i; row["tau"]=tau; row["pre_count"]=i; row["pre_hash"]=hash;
        row["stratum"]=h; row["probability"]=inclusion; row["selected"]=selected;
        audit_record(row,a);
        if (selected && (!exact || opt.validate)) {
            const auto& roots=cache.at(pre,sh,1-q.sp);
            json::array repeats;
            for (int k=0;k<opt.K;++k) {
                uint64_t seed=branches.next_u64();
                BranchResult b=paired_branch(pre,sh,q,seed,opt.branch_tau,roots);
                totals.ov+=b.overlap_with+b.overlap_without; totals.surv+=b.finish.surviving;
                if (b.overlap_with || b.overlap_without || b.finish.surviving) ok=false;
                else if (exact && b.with-b.without!=1) throw std::runtime_error("Eq3 validation diverged");
                if (!exact) dividend+=double(b.with-b.without)/opt.K;
                repeats.push_back(branch_record(b,seed));
            }
            row["branches"]=std::move(repeats);
        }
        row["dividend"]=selected && ok ? json::value(dividend) : json::value(nullptr);
        double term=selected ? dividend/inclusion : 0;
        row["ht_term"]=ok ? json::value(term) : json::value(nullptr);
        if (!exact) {
            cascade+=term;
            if (a.status=="UNRESOLVED") ambiguous+=term;
        }
        events.push_back(std::move(row));
        pre.add(q);
        hash=update_hash(hash,q);
    }
    bool complete=!(totals.ov || totals.surv);
    double unit=coverage_per_particle(sh,opt.L)/2;
    out["event_hash"]=hash; out["events"]=std::move(events);
    out["eq3_count"]=certs; out["competing_count"]=competing; out["unresolved_count"]=unresolved;
    out["eq3_exact_plus1_share"]=unit*certs;
    // The residual includes sampled unresolved cases. The nested unresolved
    // share allows a separate breakdown without silently dropping HT mass.
    out["competing_crowding_share"]=complete ? json::value(unit*cascade) : json::value(nullptr);
    out["unresolved_branch_share"]=complete ? json::value(unit*ambiguous) : json::value(nullptr);
    out["eq2_sum"]=complete ? json::value(unit*(certs+cascade)) : json::value(nullptr);
}

static void three_arm(json::object& out,const ArcSpline sh[2],const Options& opt,Totals& totals) {
    json::object arms;
    std::array<double,3> theta{};
    Box mixed(sh,opt.L,opt.seed);
    for (int mode=0;mode<3;++mode) {
        Box pure(sh,opt.L,opt.seed);
        Box& b=mode==2 ? mixed : pure;
        b.prefill(mode,opt.tau);
        Finish f=b.finish(mode,b.grid(mode));
        double worst;
        int ov=b.cl.audit_overlaps(sh,worst);
        theta[mode]=(b.n[0]+b.n[1])*coverage_per_particle(sh,opt.L);
        totals.ov+=ov; totals.surv+=f.surviving;
        arms[std::array<const char*,3>{"L","R","M"}[mode]]=json::object{
            {"n",b.n[0]+b.n[1]},{"n_L",b.n[0]},{"n_R",b.n[1]},{"ov",ov},
            {"surv",f.surviving},{"stop",f.reason},{"theta",theta[mode]}};
    }
    out["arms"]=std::move(arms);
    bool complete=!(totals.ov || totals.surv);
    out["direct_delta"]=complete ? json::value(theta[2]-(theta[0]+theta[1])/2) : json::value(nullptr);
    if (opt.mode=="causal" && complete) ledger(out,mixed,opt,totals);
}

// Reflect the central rounded scalene triangle in each of its three outward
// supporting side lines. R(2 alpha) composed with the y-axis reflection is
// the reflection in the line with normal alpha. A gap translates the reflected
// copy outward. The ordinary torus geometry and local certifier audit this fixture.
static void cage(json::object& out,const ArcSpline sh[2],const Options& opt,Totals& totals) {
    PeriodicCellList pre;
    pre.init(opt.L,2*std::max(sh[0].r_max,sh[1].r_max)+1e-6);
    Particle q=particle(opt.L/2,opt.L/2,opt.cage_angle,0);
    auto arcs=registration_arcs(sh[0],false);
    json::array obstacles;
    for (const auto& a:arcs) {
        if (a.a1-a.a0>=0.01) continue;
        double alpha=(a.a0+a.a1)/2;
        double support=a.r+a.cx*std::cos(alpha)+a.cy*std::sin(alpha);
        double d=2*support+opt.cage_gap, n=alpha+opt.cage_angle;
        auto p=particle(wrap_position(q.x+d*std::cos(n),opt.L),
                        wrap_position(q.y+d*std::sin(n),opt.L),wrap_2pi(2*alpha+opt.cage_angle),1);
        pre.add(p); obstacles.push_back(pose_record(p));
    }
    if (pre.pts.size()!=3) throw std::runtime_error("expected three rounded triangle sides");
    double worst;
    if (pre.audit_overlaps(sh,worst) || pre.collides_point(sh,q.x,q.y,q.t,q.ct,q.st,q.sp))
        throw std::runtime_error("overlapping reflected cage at this angle/box size");
    out["Q"]=pose_record(q); out["obstacles"]=std::move(obstacles);
    auto audit=local_audit(pre,sh,q,PairFrame(sh),opt.budget);
    audit_record(out,audit);
    BranchRootCache cache(opt.L);
    const auto& roots=cache.at(pre,sh,1);
    json::array runs;
    Rng seeds(opt.seed);
    for (int k=0;k<opt.K;++k) {
        auto seed=seeds.next_u64();
        auto b=paired_branch(pre,sh,q,seed,opt.branch_tau,roots);
        totals.ov+=b.overlap_with+b.overlap_without; totals.surv+=b.finish.surviving;
        if (audit.status=="EQ3_CERTIFIED" && b.with-b.without!=1 && !b.finish.surviving)
            throw std::runtime_error("certified cage branch disagreement");
        runs.push_back(branch_record(b,seed));
    }
    out["branches"]=std::move(runs);
}

int main(int argc,char** argv) try {
    auto opt=options(argc,argv);
    omp_set_num_threads(opt.threads);
    const ArcSpline sh[2]={load_arc_spline(argv[2]),load_arc_spline(argv[3])};
    if (opt.L<=2*std::max(sh[0].r_max,sh[1].r_max)) throw std::runtime_error("box too small for periodic self images");
    if (std::abs(sh[0].area-sh[1].area)>1e-10*std::max(sh[0].area,sh[1].area) || sh[0].area<=0)
        throw std::runtime_error("Eq2 requires equal positive particle areas");
    PairFrame frame(sh);
    if (!frame.matched_shape) throw std::runtime_error("input hands must be registered mirrors or identical controls");
    json::object out{{"mode",opt.mode},{"engine_version",ENGINE_VERSION},{"causal_version",1},
        {"verification_method","fp64_single_owner_voxel_elimination"},{"L",opt.L},{"seed",opt.seed},
        {"shape_L",sh[0].id},{"shape_R",sh[1].id},{"area",std::midpoint(sh[0].area,sh[1].area)},{"prefill_tau",opt.tau},
        {"branch_tau",opt.branch_tau},{"K",opt.K},{"eq3_budget",opt.budget},
        {"probabilities",json::array(opt.prob.begin(),opt.prob.end())},{"validate_eq3",opt.validate}};
    Totals totals;
    if (opt.mode=="cage") cage(out,sh,opt,totals); else three_arm(out,sh,opt,totals);
    out["total_overlaps"]=totals.ov; out["total_surviving_voxels"]=totals.surv;
    std::ofstream file(opt.out);
    file << out << '\n'; file.close();
    if (!file) throw std::runtime_error("cannot write "+opt.out);
    return totals.ov || totals.surv ? 2 : 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
