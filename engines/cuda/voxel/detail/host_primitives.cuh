#pragma once

// Source primitives and bounds used when compiling a compact Shape2D.

#if !defined(__CUDA_ARCH__)

#include "capsule_contact.cuh"

#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace rsa_voxel {

namespace detail_host {

struct RawArc {
    double cx, cy, R, a0, a1;
};

struct HostPrim {
    PrimKind kind = PrimKind::Disk;
    double r = 0.0;
    int nv = 0;
    std::array<Vec2, MAX_SINGLE_POLY_VERTS> v{};
    std::array<Vec2, MAX_SINGLE_POLY_VERTS> n{};
    Vec2 bc{};
    double br = 0.0;
    double r_in_bc = 0.0;
    double r_core = 0.0;
    double r_outer = 0.0;

    // Caller holds FE_UPWARD. For a capsule, any verified point on the
    // segment carries a material disk; the projection only chooses a witness.
    double inscribed_at(Vec2 center) const {
        const Iv x(center.x), y(center.y);
        if (kind == PrimKind::Poly) {
            double depth = std::numeric_limits<double>::infinity();
            for (int i = 0; i < nv; ++i) {
                const Vec2 a = v[i], b = v[(i+1) % nv];
                const Iv dx = rsa_iv::sub(Iv(b.x),Iv(a.x)), dy = rsa_iv::sub(Iv(b.y),Iv(a.y));
                const Iv cross = rsa_iv::sub(rsa_iv::mul(dx,rsa_iv::sub(y,Iv(a.y))),
                                             rsa_iv::mul(dy,rsa_iv::sub(x,Iv(a.x))));
                const Iv length = rsa_iv::hypot_iv(dx,dy);
                if (!(length.lo > 0 && cross.lo >= 0)) return 0.0;
                depth = std::min(depth, rsa_iv::div(cross,length).lo);
            }
            return rsa_iv::add(Iv(depth),Iv(r)).lo;
        }
        IvVec2 point{Iv(v[0].x), Iv(v[0].y)};
        if (kind == PrimKind::Capsule) {
            const Vec2 e = v2_sub(v[1], v[0]);
            const double u = std::clamp(v2_dot(v2_sub(center,v[0]),e) / v2_norm2(e), 0.0, 1.0);
            if (std::isfinite(u))
                point = iv_seg_point(point, {Iv(v[1].x), Iv(v[1].y)}, u);
        }
        const Iv d = rsa_iv::hypot_iv(rsa_iv::sub(x,point.x), rsa_iv::sub(y,point.y));
        return std::max(0.0, rsa_iv::sub(Iv(r),d).lo);
    }

    void finalize() {
        if (!(r >= 0.0) || !std::isfinite(r) || nv < 1 || nv > MAX_SINGLE_POLY_VERTS)
            throw std::runtime_error("Invalid primitive radius or count");
        for (int i = 0; i < nv; ++i)
            if (!std::isfinite(v[i].x) || !std::isfinite(v[i].y))
                throw std::runtime_error("Nonfinite primitive vertex");
        if (kind == PrimKind::Disk) {
            nv = 1;
            if (!(r > 0.0)) throw std::runtime_error("Disk radius must be > 0");
            bc = v[0];
        } else if (kind == PrimKind::Capsule) {
            nv = 2;
            if (!(r > 0.0)) throw std::runtime_error("Capsule radius must be > 0");
            const Vec2 e = v2_sub(v[1], v[0]);
            const double len = std::hypot(e.x, e.y);
            if (len == 0.0) {
                kind = PrimKind::Disk;
                nv = 1;
                bc = v[0];
            } else {
                n[0] = {e.y / len, -e.x / len};
                n[1] = {-e.y / len, e.x / len};
                bc = {0.5 * (v[0].x + v[1].x), 0.5 * (v[0].y + v[1].y)};
            }
        } else {
            if (nv < 3 || nv > MAX_SINGLE_POLY_VERTS) {
                throw std::runtime_error("Poly vertex count out of [3, 64]");
            }
            if (r < 0.0) throw std::runtime_error("Poly radius must be >= 0");
            double area2 = 0.0;
            for (int i = 0; i < nv; ++i) {
                area2 += v2_cross(v[i], v[(i + 1) % nv]);
            }
            if (area2 < 0.0) {
                std::reverse(v.begin(), v.begin() + nv);
                area2 = -area2;
            }
            if (area2 <= 1e-18) throw std::runtime_error("Degenerate zero-area Poly");
            // Every oriented edge must support the entire polygon. Local turns alone
            // also accept self-intersecting star orderings. Coordinates are exact dyadics.
            using Q = boost::multiprecision::cpp_rational;
            for (int i = 0; i < nv; ++i) {
                const Vec2 a = v[i], b = v[(i+1) % nv];
                const Q dx = Q(b.x) - Q(a.x), dy = Q(b.y) - Q(a.y);
                for (int j = 0; j < nv; ++j) {
                    if (j == i) continue;
                    const Vec2 q = v[j];
                    if ((q.x == a.x && q.y == a.y) ||
                        dx * (Q(q.y) - Q(a.y)) < dy * (Q(q.x) - Q(a.x)))
                        throw std::runtime_error("Non-convex or degenerate Poly primitive");
                }
            }
            Vec2 c{0.0, 0.0};
            for (int i = 0; i < nv; ++i) {
                const Vec2 e = v2_sub(v[(i + 1) % nv], v[i]);
                const double el = std::hypot(e.x, e.y);
                n[i] = {e.y / el, -e.x / el};
                c.x += v[i].x;
                c.y += v[i].y;
            }
            bc = {c.x / static_cast<double>(nv), c.y / static_cast<double>(nv)};
        }
        rsa_iv::FpuRoundUpGuard guard;
        r_in_bc = inscribed_at(bc);
        if (r_in_bc == 0.0) {
            bc = v[0];
            r_in_bc = r;
        }
        br = r_core = 0.0;
        for (int i = 0; i < nv; ++i) {
            const Iv vx(v[i].x), vy(v[i].y);
            r_core = std::max(r_core, rsa_iv::hypot_iv(vx,vy).hi);
            const Iv dist = rsa_iv::hypot_iv(rsa_iv::sub(vx,Iv(bc.x)), rsa_iv::sub(vy,Iv(bc.y)));
            br = std::max(br, rsa_iv::add(dist,Iv(r)).hi);
        }
        r_outer = rsa_iv::add(Iv(r_core),Iv(r)).hi;
        if (!std::isfinite(r_outer) || !std::isfinite(br))
            throw std::runtime_error("Primitive bounds exceed binary64 range");
    }
};

inline void set_shape_name(Shape2D& sh, const std::string& id) noexcept {
    std::memset(sh.name, 0, sizeof(sh.name));
    const size_t n = std::min(id.size(), sizeof(sh.name) - 1);
    std::memcpy(sh.name, id.data(), n);
}

} // namespace detail_host

} // namespace rsa_voxel

#endif // !defined(__CUDA_ARCH__)
