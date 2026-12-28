#pragma once

#include "geometry_math.cuh"

#include <cstdint>

namespace rsa_voxel {

// ============================================================================
// Compact 12-Byte Dyadic Voxel, 3D Morton Z-Order & Certificate PODs
// ============================================================================

struct DyadicVoxel {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
};
static_assert(sizeof(DyadicVoxel) == 12, "DyadicVoxel must be exactly 12 bytes!");

VX_HD VX_INLINE uint64_t split_by_3_u21(uint32_t v) noexcept {
    uint64_t x = static_cast<uint64_t>(v) & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

VX_HD VX_INLINE uint64_t morton3d(uint32_t ix, uint32_t iy, uint32_t it) noexcept {
    return split_by_3_u21(ix) | (split_by_3_u21(iy) << 1) | (split_by_3_u21(it) << 2);
}

enum class WitnessKind : uint8_t {
    SingleOwner = 0,
    MultiBodyFarkas = 1,
    FourCornerConvex = 2,
    ExactRationalFallback = 3,
};

struct CertPose {
    double x;
    double y;
    double t;          // exact half-angle t in [-1, 1] in strict mode, or angle theta in FP64 mode
    int32_t chart_sign; // +1 or -1 (always +1 in ThetaAngle mode or disk)
    int32_t pad;
};
static_assert(sizeof(CertPose) == 32);

struct CertLeaf {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
    uint8_t lx;
    uint8_t ly;
    uint8_t lt;
    uint8_t witness_kind; // WitnessKind
    uint8_t k;            // 1 for SingleOwner/FourCorner, 2..4 for Farkas
    uint8_t sub_kind;     // 0=single, 1=four-corner, 2=farkas (used by ExactRationalFallback)
    uint8_t owner_mode[4]; // 0=material_ball, 1=polygon, 2=arc_inscribed_poly
    uint8_t cut_idx[4];    // selected facet index per owner in Farkas
    int8_t sx[4];
    int8_t sy[4];
    uint16_t pa[4];       // primitive index on probe A (0xFFFF = ArcSpline / inscribed-circle)
    uint16_t pb[4];       // primitive index on placed B (0xFFFF = ArcSpline / inscribed-circle)
    uint32_t pid[4];      // placed particle indices
    double weight[4];     // nonnegative Farkas dual weights
};

struct CertHeader {
    char magic[8];        // "RSACERT2"
    uint32_t version;     // 1
    uint32_t n_charts;    // 1 or 2
    uint32_t is_centered_disk;
    uint32_t shape_bytes; // sizeof(Shape2D)
    double L;
    uint64_t seed;
    uint32_t n_placed;
    uint32_t reserved;
    uint64_t n_leaves;
    uint64_t n_single_owner_leaves;
    uint64_t n_farkas_leaves;
    uint64_t n_corner_leaves;
    uint64_t n_exact_fallback_leaves;
    double final_coverage;
};

// Exact outward-rounded dyadic box bounds for (ix, iy, it) at levels (lx, ly, lt)
// in HalfAngleRational mode:
//   x in [L * ix / 2^lx, L * (ix+1) / 2^lx]
//   y in [L * iy / 2^ly, L * (iy+1) / 2^ly]
//   chart_idx = (it >> lt) in {0, 1}, chart_sign = (chart_idx == 0 ? +1 : -1)
//   local_it  = it & ((1u << lt) - 1)
//   t in [-1 + 2 * local_it / 2^lt, -1 + 2 * (local_it+1) / 2^lt]  (100% EXACT in FP64!)
struct DyadicBoxIv {
    Iv x;
    Iv y;
    Iv t;
    int chart_sign;
};

VX_HD VX_INLINE DyadicBoxIv dyadic_box_half_angle_iv(
    uint32_t ix, uint32_t iy, uint32_t it,
    uint8_t lx, uint8_t ly, uint8_t lt,
    double L, bool is_disk
) noexcept {
    const double sx = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(lx));
    const double sy = rsa_iv::detail::pow2_normal_exact(-static_cast<int>(ly));
    const Iv xb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(ix), sx)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(ix + 1u), sx)));
    const Iv yb(rsa_iv::detail::mul_rd(L, rsa_iv::detail::mul_rd(static_cast<double>(iy), sy)),
                rsa_iv::detail::mul_ru(L, rsa_iv::detail::mul_ru(static_cast<double>(iy + 1u), sy)));
    if (is_disk) {
        return DyadicBoxIv{xb, yb, Iv(0.0, 0.0), +1};
    }
    const uint32_t mask = (lt == 0u) ? 0u : ((1u << lt) - 1u);
    const uint32_t chart_idx = it >> lt;
    const uint32_t lit = it & mask;
    const double st = rsa_iv::detail::pow2_normal_exact(1 - static_cast<int>(lt));
    // Exact in FP64 for lt <= 30 (pure binary fractions in [-1, 1]):
    const double t_lo = rsa_iv::detail::add_rd(-1.0, rsa_iv::detail::mul_rd(static_cast<double>(lit), st));
    const double t_hi = rsa_iv::detail::add_ru(-1.0, rsa_iv::detail::mul_ru(static_cast<double>(lit + 1u), st));
    return DyadicBoxIv{xb, yb, Iv(t_lo, t_hi), (chart_idx == 0u) ? +1 : -1};
}

// Exact algebraic upper bound on rotational chord distance 2*sin(|theta(t) - theta(t_mid)|/2)
// over t in t_box around t_mid = t_box.mid():
//   exact identity: chord(t, tm) = 2 * |t - tm| / sqrt((1 + t^2) * (1 + tm^2))
//   ZERO transcendentals! 100% outward-rounded in rsa_iv::Iv!
VX_HD VX_INLINE Iv half_angle_rot_chord_iv(Iv t_box) noexcept {
    if (t_box.lo == t_box.hi) return Iv(0.0, 0.0);
    const double tm = t_box.mid();
    const double rad = t_box.radius();
    const double tmin = t_box.mig();
    const Iv den = rsa_iv::sqrt_iv(rsa_iv::mul(
        rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tmin))),
        rsa_iv::add(Iv(1.0), rsa_iv::sqr(Iv(tm)))
    ));
    const Iv chord = rsa_iv::div(rsa_iv::mul(Iv(2.0), Iv(rad)), den);
    return Iv(0.0, rsa_iv::detail::min_nan(2.0, chord.hi));
}

} // namespace rsa_voxel
