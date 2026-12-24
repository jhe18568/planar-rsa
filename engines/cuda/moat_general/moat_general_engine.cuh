#pragma once

// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// File 4: Complete 3-Stage Dual CPU/CUDA Engine
//   - Stage 1: Exact 3-State {R, A, U} Causal Prefix (Euclidean multi-element grid)
//   - Stage 2: Non-Periodic W x S^1 3D Voxel Direct Cover (SingleOwner + 4-Corner)
//   - Stage 3: 3D Lazy Tile-On-Demand Reverse BFS Isolation + Coupled Exact
//              Haar-Thinned Finisher (with bit-exact replay op log for FLINT Arb!)
//
// Zero dynamic memory inside __device__ / MG_HD code paths!
// Strict FE_TONEAREST (rain) vs FE_UPWARD (certified Iv geometry) separation on CPU!
// ============================================================================

#include "moat_general_types.cuh"
#include "moat_general_rain.cuh"
#include "moat_general_shapes.cuh"

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cfenv>
#include <cmath>
#endif

namespace moat_gen {

// Host-only RAII guard to temporarily switch to FE_TONEAREST for bit-exact RNG
// coordinate construction when inside an active FpuRoundUpGuard scope.
struct HostRoundNearestGuard {
#if !defined(__CUDA_ARCH__)
    int prev_mode_;
#endif
    MG_HD MG_INLINE HostRoundNearestGuard() noexcept {
#if !defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");
        prev_mode_ = std::fegetround();
        std::fesetround(FE_TONEAREST);
        asm volatile("" ::: "memory");
#endif
    }
    MG_HD MG_INLINE ~HostRoundNearestGuard() noexcept {
#if !defined(__CUDA_ARCH__)
        asm volatile("" ::: "memory");
        std::fesetround(prev_mode_);
        asm volatile("" ::: "memory");
#endif
    }
};

// Compiler-proof FE_TONEAREST dyadic voxel coordinate interpolation:
//   lo + u * (hi - lo), bit-exact across CPU (inside FpuRoundUpGuard), CUDA, and FLINT cold verifier!
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ double fin_interp_rn(double lo, double hi, double u) noexcept {
    return __dadd_rn(lo, __dmul_rn(u, __dsub_rn(hi, lo)));
}
#else
__attribute__((noinline)) inline double fin_interp_rn(double lo, double hi, double u) noexcept {
    HostRoundNearestGuard rn;
    volatile double vlo = lo, vhi = hi, vu = u;
    const volatile double d = vhi - vlo;
    const volatile double prod = vu * d;
    const volatile double out = vlo + prod;
    return out;
}
#endif

// ============================================================================
// 1. Flat Pre-Allocated Per-Arm & Per-Pair Scratch Memory (CUDA)
// ============================================================================

struct ArmScratch {
    PlacedParticle    acc[MG_MAX_ACC];
    PlacedParticle    fin_acc[MG_MAX_FIN_ACC];
    UncertainParticle unc[MG_MAX_UNC];

    int32_t acc_head[MG_MAX_GRID_CELLS];
    int32_t unc_head[MG_MAX_GRID_CELLS];

    // Stage 2 candidate blockers in W + 2*r_max & DFS stack
    int32_t       cand_ids[MG_MAX_ACC];
    DyadicVoxel3D cover_stack[MG_MAX_COVER_STACK];

    // Stage 3 Lazy Tile-On-Demand 3D Reverse BFS buffers
    int32_t       iso_tile_head[MG_MAX_ISO_TILES];
    uint8_t       iso_tile_exp[MG_MAX_ISO_TILES];
    DyadicVoxel3D iso_vox[MG_MAX_ISO_VOXELS];
    int32_t       iso_vox_next[MG_MAX_ISO_VOXELS];
    uint8_t       iso_vox_in_C[MG_MAX_ISO_VOXELS];
    int32_t       iso_queue[MG_MAX_ISO_ACTIVE];
    DyadicVoxel3D iso_expand_stack[MG_MAX_COVER_STACK];
};

struct FinisherScratch {
    DyadicVoxel3D C[MG_MAX_FIN_VOXELS];
    uint64_t      cum_w[MG_MAX_FIN_VOXELS];
};

struct SingleRealizationScratch {
    RainArrival     slab_buf[MG_MAX_SLAB_ARRIVALS];
    ArmScratch      arm;
    FinisherScratch fin;
};

struct PairRealizationScratch {
    RainArrival     slab_buf[MG_MAX_SLAB_ARRIVALS];
    ArmScratch      arm[2];
    FinisherScratch fin;
};

// ============================================================================
// 2. Per-Arm Causal State with Multi-Element Euclidean Spatial Linked-List Grid
//    (Safe for interlocking non-convex shapes like C-rings: NO 1-slot-per-cell!)
// ============================================================================

struct ArmState {
    ArmScratch*          sc         = nullptr;
    const Shape2D*       sh         = nullptr;
    const ShapeCertMeta* meta       = nullptr;
    double               R_out      = 0.0;
    double               delta_half = 0.0;

    double   grid_origin = 0.0;
    double   grid_cell   = 1.0;
    double   inv_cell    = 1.0;
    int32_t  grid_nx     = 0;

    int32_t  n_acc       = 0;
    int32_t  n_unc       = 0;
    int32_t  n_fin_acc   = 0;
    uint64_t n_arrivals  = 0;
    uint64_t n_rej       = 0;
    uint32_t flags       = FLAG_NONE;

    MG_HD MG_INLINE bool has_fatal_prefix_error() const noexcept {
        return (flags & (FLAG_RNG_OVERFLOW | FLAG_TILE_OVERFLOW | FLAG_SLAB_OVERFLOW |
                         FLAG_SLAB_ARRIVAL_CAP | FLAG_ACC_CAP | FLAG_UNC_CAP | FLAG_BAD_PARAMS)) != 0u;
    }

    MG_HD MG_INLINE void init(
        ArmScratch* scratch,
        const Shape2D* shape,
        const ShapeCertMeta* cert_meta,
        double r_out,
        double delta_h
    ) noexcept {
        sc         = scratch;
        sh         = shape;
        meta       = cert_meta;
        R_out      = r_out;
        delta_half = delta_h;

        const double pad = 2.0 * meta->r_max_cert + 1.0;
        const double half_span = R_out + pad;
        grid_origin = -half_span;
        const double full_span = 2.0 * half_span;
        double cell = meta->r_max_cert;
        if (cell < 0.25) cell = 0.25;
        const double min_cell = full_span / static_cast<double>(MG_MAX_GRID_SIDE - 2);
        if (cell < min_cell) cell = min_cell;
        grid_cell = cell;
        inv_cell  = 1.0 / grid_cell;
        int32_t nx = static_cast<int32_t>(rain_math::ceil_d(full_span * inv_cell)) + 1;
        if (nx > MG_MAX_GRID_SIDE) nx = MG_MAX_GRID_SIDE;
        if (nx < 1) nx = 1;
        grid_nx = nx;

        const int32_t ncells = grid_nx * grid_nx;
        for (int32_t i = 0; i < ncells; ++i) {
            sc->acc_head[i] = -1;
            sc->unc_head[i] = -1;
        }
        n_acc      = 0;
        n_unc      = 0;
        n_fin_acc  = 0;
        n_arrivals = 0;
        n_rej      = 0;
        flags      = FLAG_NONE;
    }

    MG_HD MG_INLINE int32_t gcoord(double v) const noexcept {
        int32_t c = static_cast<int32_t>(rain_math::floor_d((v - grid_origin) * inv_cell));
        if (c < 0) c = 0;
        if (c >= grid_nx) c = grid_nx - 1;
        return c;
    }

    MG_HD MG_INLINE int32_t gidx(int32_t ix, int32_t iy) const noexcept {
        return iy * grid_nx + ix;
    }

    MG_HD MG_INLINE int32_t search_rad_cells(double dist) const noexcept {
        // Outward-safe integer cell radius covering any true separation <= dist (+2 guards FE_UPWARD boundary shift)
        const double ratio = rsa_iv::detail::div_ru(dist, grid_cell);
        int32_t r = static_cast<int32_t>(rain_math::ceil_d(ratio)) + 2;
        if (r < 2) r = 2;
        if (r >= grid_nx) r = grid_nx - 1;
        return r;
    }

    MG_HD MG_INLINE void insert_acc(
        double x, double y, double t_half, int32_t chart_sign, const IvSinCos& cs
    ) noexcept {
        if (n_acc >= MG_MAX_ACC) {
            flags |= FLAG_ACC_CAP;
            return;
        }
        const int32_t id = n_acc++;
        PlacedParticle& p = sc->acc[id];
        p.x = x; p.y = y; p.t_half = t_half;
        p.c_lo = cs.c.lo; p.c_hi = cs.c.hi;
        p.s_lo = cs.s.lo; p.s_hi = cs.s.hi;
        p.chart_sign = chart_sign;
        const int32_t cell = gidx(gcoord(x), gcoord(y));
        p.next = sc->acc_head[cell];
        sc->acc_head[cell] = id;
    }

    MG_HD MG_INLINE void insert_unc(double x, double y, double t_half, int32_t chart_sign) noexcept {
        if (n_unc >= MG_MAX_UNC) {
            flags |= FLAG_UNC_CAP;
            return;
        }
        const int32_t id = n_unc++;
        UncertainParticle& u = sc->unc[id];
        u.x = x; u.y = y; u.t_half = t_half; u.chart_sign = chart_sign;
        const int32_t cell = gidx(gcoord(x), gcoord(y));
        u.next = sc->unc_head[cell];
        sc->unc_head[cell] = id;
    }

    // Strict Stage 1 3-state update:
    //   1. R: strictly overlaps ANY earlier A (even in boundary strip!)
    //   2. A: exterior-safe M(p)+R_* <= R_out AND strictly disjoint from ALL earlier A and U
    //   3. U: everything else
    // Returns 0=A, 1=R, 2=U, or 3=CAP_ABORT (uncommitted overflow arrival!). MUST run inside FpuRoundUpGuard on CPU!
    MG_HD MG_INLINE uint8_t add_arrival_3state(const RainArrival& arr) noexcept {
        if (has_fatal_prefix_error()) return 3u;
        ++n_arrivals;

        const IvSinCos cs = sh->is_centered_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : arm_sincos_iv(arr.t_half, static_cast<int>(arr.chart_sign), delta_half);

        const double reach = rsa_iv::detail::mul_ru(2.0, meta->r_max_cert);
        const int32_t rad = search_rad_cells(reach);
        const int32_t cx = gcoord(arr.x);
        const int32_t cy = gcoord(arr.y);
        const int32_t x0 = (cx - rad > 0) ? (cx - rad) : 0;
        const int32_t x1 = (cx + rad < grid_nx - 1) ? (cx + rad) : (grid_nx - 1);
        const int32_t y0 = (cy - rad > 0) ? (cy - rad) : 0;
        const int32_t y1 = (cy + rad < grid_nx - 1) ? (cy + rad) : (grid_nx - 1);

        // Rule 1: Check all earlier A in neighborhood -> strict overlap => R!
        bool any_acc_ambig = false;
        for (int32_t iy = y0; iy <= y1; ++iy) {
            const int32_t row = iy * grid_nx;
            for (int32_t ix = x0; ix <= x1; ++ix) {
                for (int32_t id = sc->acc_head[row + ix]; id >= 0; id = sc->acc[id].next) {
                    const PlacedParticle& a = sc->acc[id];
                    const IvSinCos acs{Iv(a.c_lo, a.c_hi), Iv(a.s_lo, a.s_hi)};
                    const TriBool r = poses_overlap_iv(*sh, *meta, arr.x, arr.y, cs, a.x, a.y, acs);
                    if (r == TriBool::CertainTrue) {
                        ++n_rej;
                        return 1u; // R
                    }
                    if (r == TriBool::Ambiguous) {
                        any_acc_ambig = true;
                    }
                }
            }
        }

        // Rule 2a: Exterior check BEFORE scanning U (saves 99% of outer-strip U scans!)
        if (any_acc_ambig || !exterior_safe_pose_iv(*sh, *meta, arr.x, arr.y, cs, R_out)) {
            insert_unc(arr.x, arr.y, arr.t_half, static_cast<int32_t>(arr.chart_sign));
            if (has_fatal_prefix_error()) { --n_arrivals; return 3u; }
            return 2u; // U
        }

        // Rule 2b: Check all earlier U in neighborhood -> any non-disjoint => U!
        for (int32_t iy = y0; iy <= y1; ++iy) {
            const int32_t row = iy * grid_nx;
            for (int32_t ix = x0; ix <= x1; ++ix) {
                for (int32_t id = sc->unc_head[row + ix]; id >= 0; id = sc->unc[id].next) {
                    const UncertainParticle& u = sc->unc[id];
                    const Iv dx = rsa_iv::sub(Iv(u.x), Iv(arr.x));
                    const Iv dy = rsa_iv::sub(Iv(u.y), Iv(arr.y));
                    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
                    if (d2.lo >= rsa_iv::sqr(Iv(reach)).hi) continue;
                    const IvSinCos ucs = sh->is_centered_disk
                        ? IvSinCos{Iv(1.0), Iv(0.0)}
                        : arm_sincos_iv(u.t_half, static_cast<int>(u.chart_sign), delta_half);
                    const TriBool r = poses_overlap_iv(*sh, *meta, arr.x, arr.y, cs, u.x, u.y, ucs);
                    if (r != TriBool::CertainFalse) {
                        insert_unc(arr.x, arr.y, arr.t_half, static_cast<int32_t>(arr.chart_sign));
                        if (has_fatal_prefix_error()) { --n_arrivals; return 3u; }
                        return 2u; // U
                    }
                }
            }
        }

        // Rule 2c: Strictly exterior-safe & strictly disjoint from all A and U => A!
        insert_acc(arr.x, arr.y, arr.t_half, static_cast<int32_t>(arr.chart_sign), cs);
        if (has_fatal_prefix_error()) { --n_arrivals; return 3u; }
        return 0u; // A
    }

    // Check if voxel (xm, ym, cs1m, h_xy, chord) is strictly eliminated by ANY A in spatial grid
    // (or optionally also A_fin!). Outputs witness info for receipt emission.
    MG_HD MG_INLINE bool voxel_eliminated_by_A_grid(
        const Box3DIv& box,
        double xm, double ym,
        const IvSinCos& cs1m,
        Iv h_xy, Iv chord,
        bool include_fin_acc,
        LeafKind& out_kind,
        uint8_t& out_blocker_fin,
        uint32_t& out_pid,
        uint16_t& out_pa,
        uint16_t& out_pb
    ) const noexcept {
        const double reach = rsa_iv::detail::add_ru(rsa_iv::detail::mul_ru(2.0, meta->r_max_cert), h_xy.hi);
        const int32_t rad = search_rad_cells(reach);
        const int32_t cx = gcoord(xm);
        const int32_t cy = gcoord(ym);
        const int32_t x0 = (cx - rad > 0) ? (cx - rad) : 0;
        const int32_t x1 = (cx + rad < grid_nx - 1) ? (cx + rad) : (grid_nx - 1);
        const int32_t y0 = (cy - rad > 0) ? (cy - rad) : 0;
        const int32_t y1 = (cy + rad < grid_nx - 1) ? (cy + rad) : (grid_nx - 1);

        // Pass 1: Fast SingleOwner check over A_T1 and A_fin
        if (include_fin_acc) {
            for (int32_t f = 0; f < n_fin_acc; ++f) {
                uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
                if (voxel_killed_single_owner_iv(*sh, *meta, xm, ym, cs1m, h_xy, chord, sc->fin_acc[f], pa, pb)) {
                    out_kind = LeafKind::SINGLE_OWNER;
                    out_blocker_fin = 1u;
                    out_pid = static_cast<uint32_t>(f);
                    out_pa = pa; out_pb = pb;
                    return true;
                }
            }
        }
        for (int32_t iy = y0; iy <= y1; ++iy) {
            const int32_t row = iy * grid_nx;
            for (int32_t ix = x0; ix <= x1; ++ix) {
                for (int32_t id = sc->acc_head[row + ix]; id >= 0; id = sc->acc[id].next) {
                    uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
                    if (voxel_killed_single_owner_iv(*sh, *meta, xm, ym, cs1m, h_xy, chord, sc->acc[id], pa, pb)) {
                        out_kind = LeafKind::SINGLE_OWNER;
                        out_blocker_fin = 0u;
                        out_pid = static_cast<uint32_t>(id);
                        out_pa = pa; out_pb = pb;
                        return true;
                    }
                }
            }
        }

        // Pass 2: 4-Corner Convexity check (only when spatial box is reasonably sized)
        if (box.x.radius() <= meta->r_max_cert && box.y.radius() <= meta->r_max_cert) {
            if (include_fin_acc) {
                for (int32_t f = 0; f < n_fin_acc; ++f) {
                    uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
                    if (voxel_killed_4corner_iv(*sh, *meta, box, xm, ym, cs1m, h_xy, chord, sc->fin_acc[f], pa, pb)) {
                        out_kind = LeafKind::FOUR_CORNER_CONVEX;
                        out_blocker_fin = 1u;
                        out_pid = static_cast<uint32_t>(f);
                        out_pa = pa; out_pb = pb;
                        return true;
                    }
                }
            }
            for (int32_t iy = y0; iy <= y1; ++iy) {
                const int32_t row = iy * grid_nx;
                for (int32_t ix = x0; ix <= x1; ++ix) {
                    for (int32_t id = sc->acc_head[row + ix]; id >= 0; id = sc->acc[id].next) {
                        uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
                        if (voxel_killed_4corner_iv(*sh, *meta, box, xm, ym, cs1m, h_xy, chord, sc->acc[id], pa, pb)) {
                            out_kind = LeafKind::FOUR_CORNER_CONVEX;
                            out_blocker_fin = 0u;
                            out_pid = static_cast<uint32_t>(id);
                            out_pa = pa; out_pb = pb;
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Check if voxel v is CONTAMINATED:
    //   - Fails exterior safety M(v) + R_* <= R_out, OR
    //   - NOT certified disjoint from EVERY u in U_T1!
    MG_HD MG_INLINE bool voxel_is_contaminated(
        double xm, double ym,
        const IvSinCos& cs1m,
        Iv h_xy, Iv chord
    ) const noexcept {
        if (!exterior_safe_voxel_iv(*sh, *meta, xm, ym, cs1m, h_xy, chord, R_out)) {
            return true;
        }
        const double sweep = rsa_iv::add(h_xy, rsa_iv::mul(Iv(meta->r_max_cert), chord)).hi;
        const double reach = rsa_iv::detail::add_ru(rsa_iv::detail::mul_ru(2.0, meta->r_max_cert), sweep);
        const int32_t rad = search_rad_cells(reach);
        const int32_t cx = gcoord(xm);
        const int32_t cy = gcoord(ym);
        const int32_t x0 = (cx - rad > 0) ? (cx - rad) : 0;
        const int32_t x1 = (cx + rad < grid_nx - 1) ? (cx + rad) : (grid_nx - 1);
        const int32_t y0 = (cy - rad > 0) ? (cy - rad) : 0;
        const int32_t y1 = (cy + rad < grid_nx - 1) ? (cy + rad) : (grid_nx - 1);

        for (int32_t iy = y0; iy <= y1; ++iy) {
            const int32_t row = iy * grid_nx;
            for (int32_t ix = x0; ix <= x1; ++ix) {
                for (int32_t id = sc->unc_head[row + ix]; id >= 0; id = sc->unc[id].next) {
                    const UncertainParticle& u = sc->unc[id];
                    const Iv dx = rsa_iv::sub(Iv(u.x), Iv(xm));
                    const Iv dy = rsa_iv::sub(Iv(u.y), Iv(ym));
                    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
                    if (d2.lo >= rsa_iv::sqr(Iv(reach)).hi) continue;
                    const IvSinCos ucs = sh->is_centered_disk
                        ? IvSinCos{Iv(1.0), Iv(0.0)}
                        : arm_sincos_iv(u.t_half, static_cast<int>(u.chart_sign), delta_half);
                    if (!voxels_certified_disjoint_iv(*sh, *meta, xm, ym, cs1m, h_xy, chord,
                                                      u.x, u.y, ucs, Iv(0.0), Iv(0.0))) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Test a point pose (x, y, cs) against ALL A_T1 (via grid) and ALL A_fin!
    MG_HD MG_INLINE TriBool pose_blocked_by_A_and_fin(
        double x, double y, const IvSinCos& cs
    ) const noexcept {
        bool any_ambig = false;
        for (int32_t f = 0; f < n_fin_acc; ++f) {
            const PlacedParticle& a = sc->fin_acc[f];
            const IvSinCos acs{Iv(a.c_lo, a.c_hi), Iv(a.s_lo, a.s_hi)};
            const TriBool r = poses_overlap_iv(*sh, *meta, x, y, cs, a.x, a.y, acs);
            if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
            if (r == TriBool::Ambiguous) any_ambig = true;
        }
        const double reach = rsa_iv::detail::mul_ru(2.0, meta->r_max_cert);
        const int32_t rad = search_rad_cells(reach);
        const int32_t cx = gcoord(x);
        const int32_t cy = gcoord(y);
        const int32_t x0 = (cx - rad > 0) ? (cx - rad) : 0;
        const int32_t x1 = (cx + rad < grid_nx - 1) ? (cx + rad) : (grid_nx - 1);
        const int32_t y0 = (cy - rad > 0) ? (cy - rad) : 0;
        const int32_t y1 = (cy + rad < grid_nx - 1) ? (cy + rad) : (grid_nx - 1);

        for (int32_t iy = y0; iy <= y1; ++iy) {
            const int32_t row = iy * grid_nx;
            for (int32_t ix = x0; ix <= x1; ++ix) {
                for (int32_t id = sc->acc_head[row + ix]; id >= 0; id = sc->acc[id].next) {
                    const PlacedParticle& a = sc->acc[id];
                    const IvSinCos acs{Iv(a.c_lo, a.c_hi), Iv(a.s_lo, a.s_hi)};
                    const TriBool r = poses_overlap_iv(*sh, *meta, x, y, cs, a.x, a.y, acs);
                    if (r == TriBool::CertainTrue) return TriBool::CertainTrue;
                    if (r == TriBool::Ambiguous) any_ambig = true;
                }
            }
        }
        return any_ambig ? TriBool::Ambiguous : TriBool::CertainFalse;
    }
};

// ============================================================================
// 3. Stage 2: Non-Periodic W x S^1 3D Voxel Direct Cover (MUST hold FE_UPWARD!)
// ============================================================================

struct DirectCoverResult {
    bool     closed   = false;
    uint32_t n_leaves = 0;
    uint32_t flags    = FLAG_NONE;
};

MG_HD MG_NOINLINE DirectCoverResult run_direct_cover(
    ArmState& st,
    const MoatGenParams& params
#if !defined(__CUDA_ARCH__)
    , AuditReceiptArm* audit = nullptr
#endif
) noexcept {
    DirectCoverResult res{};
    auto* sc = st.sc;
    const Shape2D& sh = *st.sh;
    const bool is_disk = (sh.is_centered_disk != 0);

    // Collect compact candidate blocker list in W + 2*r_max
    int32_t n_cand = 0;
    const double cand_r = rsa_iv::detail::add_ru(params.R_W, rsa_iv::detail::mul_ru(2.0, st.meta->r_max_cert));
    const double cand_r2 = rsa_iv::detail::mul_ru(cand_r, cand_r);
    for (int32_t i = 0; i < st.n_acc; ++i) {
        const PlacedParticle& a = sc->acc[i];
        const double r2_lo = rsa_iv::detail::add_rd(rsa_iv::detail::mul_rd(a.x, a.x),
                                                    rsa_iv::detail::mul_rd(a.y, a.y));
        if (r2_lo <= cand_r2) {
            sc->cand_ids[n_cand++] = i;
        }
    }

#if !defined(__CUDA_ARCH__)
    if (audit) audit->direct_leaves.clear();
#endif

    int top = 0;
    if (is_disk) {
        sc->cover_stack[top++] = DyadicVoxel3D{0u, 0u, 0u, 0u, 0u, 0u, 1u};
    } else {
        sc->cover_stack[top++] = DyadicVoxel3D{0u, 0u, 1u, 0u, 0u, 0u, 1u}; // chart -1
        sc->cover_stack[top++] = DyadicVoxel3D{0u, 0u, 0u, 0u, 0u, 0u, 1u}; // chart +1
    }

    while (top > 0) {
        const DyadicVoxel3D v = sc->cover_stack[--top];
        const Box3DIv box = dyadic_voxel_box_iv(v, params.B_root, is_disk);

        // 1. OutOfWindow check (strictly disjoint from closed W = B_{R_W}(0))
        if (box_out_of_window_iv(box.x, box.y, params.R_W)) {
            ++res.n_leaves;
#if !defined(__CUDA_ARCH__)
            if (audit) {
                audit->direct_leaves.push_back(ReceiptLeaf{
                    v.ix, v.iy, v.it, v.lx, v.ly, v.lt,
                    static_cast<uint8_t>(LeafKind::OUT_OF_WINDOW), 0u, 0u, 0xFFFFu, 0xFFFFu, 0u
                });
            }
#endif
            continue;
        }

        const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
        const double hx = box.x.radius(), hy = box.y.radius();
        const Iv h_xy = rsa_iv::hypot_iv(Iv(hx), Iv(hy));
        const Iv chord = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(box.t);
        const IvSinCos cs1m = is_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : arm_sincos_iv(tm, box.chart_sign, st.delta_half);

        // 2. SingleOwner elimination against cand_A
        bool killed = false;
        for (int32_t ci = 0; ci < n_cand; ++ci) {
            const int32_t pid = sc->cand_ids[ci];
            uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
            if (voxel_killed_single_owner_iv(sh, *st.meta, xm, ym, cs1m, h_xy, chord, sc->acc[pid], pa, pb)) {
                ++res.n_leaves;
#if !defined(__CUDA_ARCH__)
                if (audit) {
                    audit->direct_leaves.push_back(ReceiptLeaf{
                        v.ix, v.iy, v.it, v.lx, v.ly, v.lt,
                        static_cast<uint8_t>(LeafKind::SINGLE_OWNER), 0u, 0u, pa, pb, static_cast<uint32_t>(pid)
                    });
                }
#endif
                killed = true;
                break;
            }
        }
        if (killed) continue;

        // 3. FourCornerConvex elimination against cand_A (fixed (pa,pb) for C-ring!)
        if (hx <= st.meta->r_max_cert && hy <= st.meta->r_max_cert) {
            for (int32_t ci = 0; ci < n_cand; ++ci) {
                const int32_t pid = sc->cand_ids[ci];
                uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
                if (voxel_killed_4corner_iv(sh, *st.meta, box, xm, ym, cs1m, h_xy, chord, sc->acc[pid], pa, pb)) {
                    ++res.n_leaves;
#if !defined(__CUDA_ARCH__)
                    if (audit) {
                        audit->direct_leaves.push_back(ReceiptLeaf{
                            v.ix, v.iy, v.it, v.lx, v.ly, v.lt,
                            static_cast<uint8_t>(LeafKind::FOUR_CORNER_CONVEX), 0u, 0u, pa, pb, static_cast<uint32_t>(pid)
                        });
                    }
#endif
                    killed = true;
                    break;
                }
            }
            if (killed) continue;
        }

        // 4. Fast open-pocket early witness check (only when Stage 3 is enabled!)
        if (params.enable_stage3 && hx <= st.meta->r_max_cert &&
            center_in_window_iv(xm, ym, params.R_W) == TriBool::CertainTrue) {
            bool all_disjoint = true;
            for (int32_t ci = 0; ci < n_cand; ++ci) {
                const PlacedParticle& a = sc->acc[sc->cand_ids[ci]];
                const IvSinCos acs{Iv(a.c_lo, a.c_hi), Iv(a.s_lo, a.s_hi)};
                if (poses_overlap_iv(sh, *st.meta, xm, ym, cs1m, a.x, a.y, acs) != TriBool::CertainFalse) {
                    all_disjoint = false;
                    break;
                }
            }
            if (all_disjoint) {
                res.closed = false;
                res.flags |= FLAG_DIRECT_OPEN_WITNESS;
#if !defined(__CUDA_ARCH__)
                if (audit) audit->direct_leaves.clear();
#endif
                return res;
            }
        }

        // 5. Binary split along largest effective sweep axis
        if (res.n_leaves + static_cast<uint32_t>(top) + 2u > params.max_cover_leaves) {
            res.closed = false;
            res.flags |= FLAG_COVER_LEAF_CAP;
#if !defined(__CUDA_ARCH__)
            if (audit) audit->direct_leaves.clear();
#endif
            return res;
        }
        const uint32_t depth = static_cast<uint32_t>(v.lx) + static_cast<uint32_t>(v.ly) + static_cast<uint32_t>(v.lt);
        if (depth >= params.max_cover_depth || top + 2 > MG_MAX_COVER_STACK) {
            res.closed = false;
            res.flags |= FLAG_COVER_DEPTH_CAP;
#if !defined(__CUDA_ARCH__)
            if (audit) audit->direct_leaves.clear();
#endif
            return res;
        }

        const double ex = hx;
        const double ey = hy;
        const double et = is_disk ? -1.0 : rsa_iv::detail::mul_ru(st.meta->r_max_cert, chord.hi);
        int axis = 0;
        if (ey >= ex && ey >= et) axis = 1;
        else if (et > ex && et > ey) axis = 2;

        DyadicVoxel3D c0, c1;
        split_dyadic_voxel(v, axis, c0, c1);
        sc->cover_stack[top++] = c1;
        sc->cover_stack[top++] = c0;
    }

    res.closed = true;
    return res;
}

// ============================================================================
// 4. Stage 3a/3b: 3D Lazy Tile-On-Demand Reverse BFS Active-Voxel Isolation
//    (MUST hold FpuRoundUpGuard on CPU!)
// ============================================================================

struct IsolationResult {
    bool     isolated        = false;
    uint8_t  l_xy            = 0;
    uint8_t  l_t             = 0;
    uint8_t  tile_shift      = 3;
    uint32_t n_tiles_exp     = 0;
    uint32_t n_active_C      = 0; // Stored in sc->iso_queue[0 .. n_active_C - 1] (indices into sc->iso_vox)
    uint32_t n_moat_leaves   = 0;
    uint32_t n_disjoint_surv = 0;
    uint32_t flags           = FLAG_NONE;
};

MG_HD MG_NOINLINE IsolationResult run_isolation_bfs_single_res(
    ArmState& st,
    const MoatGenParams& params,
    uint8_t l_xy,
    uint8_t l_t_in
#if !defined(__CUDA_ARCH__)
    , AuditReceiptArm* audit = nullptr
#endif
) noexcept {
    IsolationResult res{};
    auto* sc = st.sc;
    const Shape2D& sh = *st.sh;
    const bool is_disk = (sh.is_centered_disk != 0);
    const uint8_t l_t = is_disk ? 0u : l_t_in;

    // Choose tile level l_tile <= 6 so n_tiles_side <= 64 => n_tiles <= 4096 = MG_MAX_ISO_TILES!
    const uint8_t l_tile = (l_xy > 6u) ? 6u : l_xy;
    const uint8_t tile_shift = static_cast<uint8_t>(l_xy - l_tile);
    const uint32_t n_tiles_side = 1u << l_tile;
    const uint32_t n_tiles = n_tiles_side * n_tiles_side;

    res.l_xy = l_xy;
    res.l_t = l_t;
    res.tile_shift = tile_shift;

    for (uint32_t i = 0; i < n_tiles; ++i) {
        sc->iso_tile_head[i] = -1;
        sc->iso_tile_exp[i]  = 0u;
    }

#if !defined(__CUDA_ARCH__)
    if (audit) {
        audit->iso_tiles.clear();
        audit->iso_moat_leaves.clear();
        audit->iso_active.clear();
        audit->iso_disjoint_surv.clear();
    }
#endif

    // Quick Step 0: check if any u in U has center inside W? Note: a u in U in W can still
    // be strictly blocked by A (if conservative 3-state), OR if not blocked it will contaminate
    // the surviving voxel covering u! Checking directly via voxel contamination is 100% exact.

    int32_t n_vox = 0;
    bool overflow_vox = false;

    auto expand_tile = [&](uint32_t tx, uint32_t ty) noexcept {
        const uint32_t tidx = ty * n_tiles_side + tx;
        if (sc->iso_tile_exp[tidx]) return;
        sc->iso_tile_exp[tidx] = 1u;
        ++res.n_tiles_exp;
#if !defined(__CUDA_ARCH__)
        if (audit) {
            audit->iso_tiles.push_back(ReceiptTileCoord{static_cast<uint16_t>(tx), static_cast<uint16_t>(ty)});
        }
#endif

        int top = 0;
        if (is_disk) {
            sc->iso_expand_stack[top++] = DyadicVoxel3D{tx, ty, 0u, l_tile, l_tile, 0u, 1u};
        } else {
            sc->iso_expand_stack[top++] = DyadicVoxel3D{tx, ty, 1u, l_tile, l_tile, 0u, 1u};
            sc->iso_expand_stack[top++] = DyadicVoxel3D{tx, ty, 0u, l_tile, l_tile, 0u, 1u};
        }

        while (top > 0) {
            const DyadicVoxel3D v = sc->iso_expand_stack[--top];
            const Box3DIv box = dyadic_voxel_box_iv(v, params.B_root, is_disk);
            const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
            const Iv h_xy = rsa_iv::hypot_iv(Iv(box.x.radius()), Iv(box.y.radius()));
            const Iv chord = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(box.t);
            const IvSinCos cs1m = is_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : arm_sincos_iv(tm, box.chart_sign, st.delta_half);

            LeafKind lk = LeafKind::SINGLE_OWNER;
            uint8_t bfin = 0u;
            uint32_t pid = 0u;
            uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
            if (st.voxel_eliminated_by_A_grid(box, xm, ym, cs1m, h_xy, chord, false,
                                              lk, bfin, pid, pa, pb)) {
                ++res.n_moat_leaves;
#if !defined(__CUDA_ARCH__)
                if (audit) {
                    audit->iso_moat_leaves.push_back(ReceiptLeaf{
                        v.ix, v.iy, v.it, v.lx, v.ly, v.lt,
                        static_cast<uint8_t>(lk), bfin, 0u, pa, pb, pid
                    });
                }
#endif
                continue;
            }

            if (v.lx == l_xy && v.ly == l_xy && v.lt == l_t) {
                if (n_vox >= MG_MAX_ISO_VOXELS) {
                    overflow_vox = true;
                    return;
                }
                const int32_t vid = n_vox++;
                sc->iso_vox[vid] = v;
                sc->iso_vox_in_C[vid] = 0u;
                sc->iso_vox_next[vid] = sc->iso_tile_head[tidx];
                sc->iso_tile_head[tidx] = vid;
                continue;
            }

            // Pick an unrefined axis with largest effective sweep
            const double ex = (v.lx < l_xy) ? box.x.radius() : -1.0;
            const double ey = (v.ly < l_xy) ? box.y.radius() : -1.0;
            const double et = (!is_disk && v.lt < l_t) ? rsa_iv::detail::mul_ru(st.meta->r_max_cert, chord.hi) : -1.0;
            int axis = 0;
            if (ey >= ex && ey >= et) axis = 1;
            else if (et > ex && et > ey) axis = 2;

            if (top + 2 > MG_MAX_COVER_STACK) {
                overflow_vox = true;
                return;
            }
            DyadicVoxel3D c0, c1;
            split_dyadic_voxel(v, axis, c0, c1);
            sc->iso_expand_stack[top++] = c1;
            sc->iso_expand_stack[top++] = c0;
        }
    };

    const double S_root = 2.0 * params.B_root;
    const double tile_side = S_root * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(l_tile));
    const double inv_tile = 1.0 / tile_side;
    const double fine_h = S_root * rsa_iv::detail::pow2_normal_exact(-static_cast<int>(l_xy));
    const double fine_hxy_ub = rsa_iv::detail::mul_ru(fine_h, 0.7071067811865476); // h/sqrt(2) upper

    // Step 1: Expand all tiles intersecting closed W = B_{R_W}(0), seed BFS queue C!
    int32_t q_tail = 0;
    {
        const double rw_pad = rsa_iv::detail::add_ru(params.R_W, 1e-6);
        int32_t tx_lo = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_rd(rsa_iv::detail::add_rd(-rw_pad, params.B_root), inv_tile))) - 1;
        int32_t tx_hi = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_ru(rsa_iv::detail::add_ru( rw_pad, params.B_root), inv_tile))) + 1;
        if (tx_lo < 0) tx_lo = 0;
        if (tx_hi >= static_cast<int32_t>(n_tiles_side)) tx_hi = static_cast<int32_t>(n_tiles_side) - 1;

        for (int32_t ty = tx_lo; ty <= tx_hi; ++ty) {
            for (int32_t tx = tx_lo; tx <= tx_hi; ++tx) {
                // Only expand tiles that might touch closed W
                const DyadicVoxel3D tv{static_cast<uint32_t>(tx), static_cast<uint32_t>(ty), 0u, l_tile, l_tile, 0u, 1u};
                const Box3DIv tbox = dyadic_voxel_box_iv(tv, params.B_root, true);
                if (box_out_of_window_iv(tbox.x, tbox.y, params.R_W)) continue;

                expand_tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
                if (overflow_vox) {
                    res.flags |= FLAG_ISO_ACTIVE_CAP;
                    return res;
                }

                const uint32_t tidx = static_cast<uint32_t>(ty) * n_tiles_side + static_cast<uint32_t>(tx);
                for (int32_t vid = sc->iso_tile_head[tidx]; vid >= 0; vid = sc->iso_vox_next[vid]) {
                    const DyadicVoxel3D& v = sc->iso_vox[vid];
                    const Box3DIv vbox = dyadic_voxel_box_iv(v, params.B_root, is_disk);
                    if (box_out_of_window_iv(vbox.x, vbox.y, params.R_W)) continue;

                    const double xm = vbox.x.mid(), ym = vbox.y.mid(), tm = vbox.t.mid();
                    const Iv h_xy = rsa_iv::hypot_iv(Iv(vbox.x.radius()), Iv(vbox.y.radius()));
                    const Iv chord = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(vbox.t);
                    const IvSinCos cs1m = is_disk
                        ? IvSinCos{Iv(1.0), Iv(0.0)}
                        : arm_sincos_iv(tm, vbox.chart_sign, st.delta_half);

                    if (st.voxel_is_contaminated(xm, ym, cs1m, h_xy, chord)) {
                        res.flags |= FLAG_ISO_CONTAM;
                        return res;
                    }
                    if (q_tail >= MG_MAX_ISO_ACTIVE) {
                        res.flags |= FLAG_ISO_ACTIVE_CAP;
                        return res;
                    }
                    sc->iso_vox_in_C[vid] = 1u;
                    sc->iso_queue[q_tail++] = vid;
                }
            }
        }
    }

    // Step 2: Lazy Tile-On-Demand Reverse BFS over 3D voxel conflict graph!
    const double R_reach = rsa_iv::detail::add_ru(
        rsa_iv::detail::mul_ru(2.0, st.meta->r_max_cert),
        rsa_iv::detail::add_ru(rsa_iv::detail::mul_ru(2.0, fine_hxy_ub), 1e-6));

    int32_t q_head = 0;
    while (q_head < q_tail) {
        const int32_t vid = sc->iso_queue[q_head++];
        const DyadicVoxel3D& v = sc->iso_vox[vid];
        const Box3DIv vbox = dyadic_voxel_box_iv(v, params.B_root, is_disk);
        const double x1m = vbox.x.mid(), y1m = vbox.y.mid(), t1m = vbox.t.mid();
        const Iv h1 = rsa_iv::hypot_iv(Iv(vbox.x.radius()), Iv(vbox.y.radius()));
        const Iv ch1 = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(vbox.t);
        const IvSinCos cs1m = is_disk
            ? IvSinCos{Iv(1.0), Iv(0.0)}
            : arm_sincos_iv(t1m, vbox.chart_sign, st.delta_half);

        // Compute outward-safe conservative tile bounding box covering all poses within R_reach of (x1m, y1m)
        const double x_lo = rsa_iv::detail::sub_rd(x1m, R_reach);
        const double x_hi = rsa_iv::detail::add_ru(x1m, R_reach);
        const double y_lo = rsa_iv::detail::sub_rd(y1m, R_reach);
        const double y_hi = rsa_iv::detail::add_ru(y1m, R_reach);

        const int32_t tx0 = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_rd(rsa_iv::detail::add_rd(x_lo, params.B_root), inv_tile)));
        const int32_t tx1 = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_ru(rsa_iv::detail::add_ru(x_hi, params.B_root), inv_tile)));
        const int32_t ty0 = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_rd(rsa_iv::detail::add_rd(y_lo, params.B_root), inv_tile)));
        const int32_t ty1 = static_cast<int32_t>(rain_math::floor_d(
            rsa_iv::detail::mul_ru(rsa_iv::detail::add_ru(y_hi, params.B_root), inv_tile)));

        // Any omitted tile outside [-B_root, B_root]^2 is treated as CONTAMINATED!
        if (tx0 < 0 || tx1 >= static_cast<int32_t>(n_tiles_side) ||
            ty0 < 0 || ty1 >= static_cast<int32_t>(n_tiles_side)) {
            res.flags |= FLAG_ISO_CONTAM;
            return res;
        }

        for (int32_t ty = ty0; ty <= ty1; ++ty) {
            for (int32_t tx = tx0; tx <= tx1; ++tx) {
                expand_tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
                if (overflow_vox) {
                    res.flags |= FLAG_ISO_ACTIVE_CAP;
                    return res;
                }
                const uint32_t tidx = static_cast<uint32_t>(ty) * n_tiles_side + static_cast<uint32_t>(tx);
                for (int32_t wid = sc->iso_tile_head[tidx]; wid >= 0; wid = sc->iso_vox_next[wid]) {
                    if (sc->iso_vox_in_C[wid]) continue;
                    const DyadicVoxel3D& w = sc->iso_vox[wid];
                    const Box3DIv wbox = dyadic_voxel_box_iv(w, params.B_root, is_disk);
                    const double x2m = wbox.x.mid(), y2m = wbox.y.mid(), t2m = wbox.t.mid();
                    const Iv dx = rsa_iv::sub(Iv(x2m), Iv(x1m));
                    const Iv dy = rsa_iv::sub(Iv(y2m), Iv(y1m));
                    const Iv d2 = rsa_iv::add(rsa_iv::sqr(dx), rsa_iv::sqr(dy));
                    if (d2.lo >= rsa_iv::sqr(Iv(R_reach)).hi) continue;

                    const Iv h2 = rsa_iv::hypot_iv(Iv(wbox.x.radius()), Iv(wbox.y.radius()));
                    const Iv ch2 = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(wbox.t);
                    const IvSinCos cs2m = is_disk
                        ? IvSinCos{Iv(1.0), Iv(0.0)}
                        : arm_sincos_iv(t2m, wbox.chart_sign, st.delta_half);

                    if (!voxels_certified_disjoint_iv(sh, *st.meta, x1m, y1m, cs1m, h1, ch1,
                                                      x2m, y2m, cs2m, h2, ch2)) {
                        // Conflict edge (v, w) exists! Check if w is contaminated!
                        if (st.voxel_is_contaminated(x2m, y2m, cs2m, h2, ch2)) {
                            res.flags |= FLAG_ISO_CONTAM;
                            return res;
                        }
                        if (q_tail >= MG_MAX_ISO_ACTIVE) {
                            res.flags |= FLAG_ISO_ACTIVE_CAP;
                            return res;
                        }
                        sc->iso_vox_in_C[wid] = 1u;
                        sc->iso_queue[q_tail++] = wid;
                    }
                }
            }
        }
    }

    // BFS succeeded with ZERO contamination! All 4 Exact Isolation conditions hold!
    res.isolated = true;
    res.n_active_C = static_cast<uint32_t>(q_tail);
    res.n_disjoint_surv = static_cast<uint32_t>(n_vox - q_tail);

#if !defined(__CUDA_ARCH__)
    if (audit) {
        audit->iso_lxy = l_xy;
        audit->iso_lt  = l_t;
        audit->iso_tile_shift = tile_shift;
        audit->iso_active.reserve(static_cast<size_t>(q_tail));
        for (int32_t i = 0; i < q_tail; ++i) {
            audit->iso_active.push_back(sc->iso_vox[sc->iso_queue[i]]);
        }
        audit->iso_disjoint_surv.reserve(static_cast<size_t>(n_vox - q_tail));
        for (int32_t vid = 0; vid < n_vox; ++vid) {
            if (!sc->iso_vox_in_C[vid]) {
                audit->iso_disjoint_surv.push_back(sc->iso_vox[vid]);
            }
        }
    }
#endif
    return res;
}

// Two-stage isolation driver: tries coarse (iso_lxy_coarse, iso_lt_coarse),
// then fine (iso_lxy_fine, iso_lt_fine) if coarse fails!
MG_HD MG_INLINE IsolationResult run_isolation_bfs_2stage(
    ArmState& st,
    const MoatGenParams& params,
    uint8_t& out_used_fine
#if !defined(__CUDA_ARCH__)
    , AuditReceiptArm* audit = nullptr
#endif
) noexcept {
    out_used_fine = 0u;
    IsolationResult r = run_isolation_bfs_single_res(
        st, params, params.iso_lxy_coarse, params.iso_lt_coarse
#if !defined(__CUDA_ARCH__)
        , audit
#endif
    );
    if (r.isolated) return r;
    if (params.iso_lxy_fine > params.iso_lxy_coarse || params.iso_lt_fine > params.iso_lt_coarse) {
        out_used_fine = 1u;
        return run_isolation_bfs_single_res(
            st, params, params.iso_lxy_fine, params.iso_lt_fine
#if !defined(__CUDA_ARCH__)
            , audit
#endif
        );
    }
    return r;
}

// ============================================================================
// 5. Stage 3c: Exact Haar-Thinned Finisher (Supports BOTH Single-Arm & Coupled 2-Arm!)
//    - Uses exact integer power-of-2 weights + rejection-unbiased 128-bit voxel selection
//    - Runs inside FpuRoundUpGuard on CPU, using HostRoundNearestGuard ONLY around
//      the 3 dyadic coordinate interpolation additions for 100% bit-exact CPU == GPU == Arb!
//    - Emits exact ReceiptFinOp log (when audit != nullptr) for bit-exact cold replay!
// ============================================================================

struct FinisherRunResult {
    bool     finished[2]     = {false, false};
    uint64_t thin_steps      = 0;
    uint64_t geom_proposals[2] = {0, 0};
    uint32_t flags[2]        = {FLAG_NONE, FLAG_NONE};
    uint32_t n_ops           = 0;
};

// Unbiased uniform integer in [0, bound) using 64x64->128 multiply-high rejection!
MG_HD MG_INLINE uint64_t unbiased_u64_below(ScopedPhilox& rng, uint64_t bound) noexcept {
    if (bound <= 1ULL) return 0ULL;
    const uint64_t threshold = (0ULL - bound) % bound;
    while (!rng.overflow) {
        const uint64_t x = rng.next_u64();
        if (rng.overflow) return 0ULL;
        const uint64_t lo = x * bound;
        const uint64_t hi = mg_mulhi64(x, bound);
        if (lo >= threshold) return hi;
    }
    return 0ULL;
}

// Refine a voxel list in-place from coarse (lxy_src, lt_src) to match finer (lxy_dst, lt_dst)
// so arm A and arm B active lists can be merged on the exact same dyadic grid!
MG_HD MG_INLINE bool append_refined_voxels(
    FinisherScratch& fsc,
    int32_t& n_C,
    const DyadicVoxel3D& src,
    uint8_t dst_lxy,
    uint8_t dst_lt,
    uint8_t arm_bit,
    bool is_disk
) noexcept {
    const uint32_t sx = 1u << (dst_lxy - src.lx);
    const uint32_t sy = 1u << (dst_lxy - src.ly);
    const uint32_t st = is_disk ? 1u : (1u << (dst_lt - src.lt));
    const uint32_t chart_idx = is_disk ? 0u : (src.it >> src.lt);
    const uint32_t lit_mask = (src.lt == 0u) ? 0u : ((1u << src.lt) - 1u);
    const uint32_t base_lit = is_disk ? 0u : ((src.it & lit_mask) << (dst_lt - src.lt));

    for (uint32_t dy = 0; dy < sy; ++dy) {
        for (uint32_t dx = 0; dx < sx; ++dx) {
            for (uint32_t dt = 0; dt < st; ++dt) {
                DyadicVoxel3D nv{};
                nv.ix = (src.ix << (dst_lxy - src.lx)) | dx;
                nv.iy = (src.iy << (dst_lxy - src.ly)) | dy;
                nv.it = is_disk ? 0u : ((chart_idx << dst_lt) | (base_lit | dt));
                nv.lx = dst_lxy;
                nv.ly = dst_lxy;
                nv.lt = is_disk ? 0u : dst_lt;
                nv.mask = arm_bit;

                // Deduplicate against existing entries (if already added by Arm A, OR the mask!)
                bool found = false;
                for (int32_t k = 0; k < n_C; ++k) {
                    if (fsc.C[k].ix == nv.ix && fsc.C[k].iy == nv.iy && fsc.C[k].it == nv.it &&
                        fsc.C[k].lx == nv.lx && fsc.C[k].ly == nv.ly && fsc.C[k].lt == nv.lt) {
                        fsc.C[k].mask |= arm_bit;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (n_C >= MG_MAX_FIN_VOXELS) return false;
                    fsc.C[n_C++] = nv;
                }
            }
        }
    }
    return true;
}

// Canonical deterministic total order on DyadicVoxel3D (lx, ly, lt, it, iy, ix)
// Used by BOTH engine (CPU & CUDA) and cold verifier so finisher Philox mapping
// is 100% independent of BFS discovery order or ELIM_ARM swap order!
MG_HD MG_INLINE bool voxel_key_less(const DyadicVoxel3D& a, const DyadicVoxel3D& b) noexcept {
    if (a.lx != b.lx) return a.lx < b.lx;
    if (a.ly != b.ly) return a.ly < b.ly;
    if (a.lt != b.lt) return a.lt < b.lt;
    if (a.it != b.it) return a.it < b.it;
    if (a.iy != b.iy) return a.iy < b.iy;
    return a.ix < b.ix;
}

MG_HD MG_INLINE void sort_voxels_canonical(DyadicVoxel3D* arr, int32_t n) noexcept {
    if (n <= 1) return;
    auto sift_down = [&](int32_t root, int32_t end) noexcept {
        while (true) {
            const int32_t left = 2 * root + 1;
            if (left >= end) break;
            int32_t largest = root;
            if (voxel_key_less(arr[largest], arr[left])) largest = left;
            const int32_t right = left + 1;
            if (right < end && voxel_key_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const DyadicVoxel3D tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    };
    for (int32_t i = n / 2 - 1; i >= 0; --i) sift_down(i, n);
    for (int32_t end = n - 1; end > 0; --end) {
        const DyadicVoxel3D tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        sift_down(0, end);
    }
}

MG_HD MG_NOINLINE FinisherRunResult run_finisher(
    uint64_t pair_id,
    uint32_t fin_stream_tag,
    const MoatGenParams& params,
    FinisherScratch& fsc,
    int32_t n_C,
    ArmState* arm0,
    ArmState* arm1, // nullptr for single-arm mode!
    bool active0,
    bool active1
#if !defined(__CUDA_ARCH__)
    , std::vector<ReceiptFinOp>* out_ops = nullptr
    , AuditReceiptArm* audit0 = nullptr
    , AuditReceiptArm* audit1 = nullptr
#endif
) noexcept {
    FinisherRunResult res{};
    ArmState* arms[2] = {arm0, arm1};
    bool arm_alive[2] = {active0 && (arm0 != nullptr), active1 && (arm1 != nullptr)};
    const bool is_disk = (arm0 != nullptr) ? (arm0->sh->is_centered_disk != 0)
                                           : (arm1 != nullptr && arm1->sh->is_centered_disk != 0);

    auto emit_op = [&](const ReceiptFinOp& op) noexcept {
        ++res.n_ops;
#if !defined(__CUDA_ARCH__)
        if (out_ops) out_ops->push_back(op);
#else
        (void)op;
#endif
    };

    auto arm_has_window_voxel = [&](int a) noexcept -> bool {
        const uint8_t bit = static_cast<uint8_t>(1u << a);
        for (int32_t i = 0; i < n_C; ++i) {
            if ((fsc.C[i].mask & bit) == 0u) continue;
            const Box3DIv box = dyadic_voxel_box_iv(fsc.C[i], params.B_root, is_disk);
            if (!box_out_of_window_iv(box.x, box.y, params.R_W)) return true;
        }
        return false;
    };

    auto clear_arm_done = [&](int a) noexcept {
        const uint8_t bit = static_cast<uint8_t>(1u << a);
        arm_alive[a] = false;
        res.finished[a] = true;
        emit_op(ReceiptFinOp{static_cast<uint8_t>(FinOpKind::CLEAR_ARM_DONE), static_cast<uint8_t>(a),
                             0u, 0u, 0u, 0xFFFFu, 0xFFFFu, 0u, 0u});
        int32_t i = 0;
        while (i < n_C) {
            fsc.C[i].mask = static_cast<uint8_t>(fsc.C[i].mask & ~bit);
            if (fsc.C[i].mask == 0u) {
                fsc.C[i] = fsc.C[--n_C];
            } else {
                ++i;
            }
        }
    };

    auto prune_C_for_arm = [&](int a, bool only_newest_fin) noexcept {
        ArmState& st = *arms[a];
        const uint8_t bit = static_cast<uint8_t>(1u << a);
        const int32_t f_new = st.n_fin_acc - 1;
        int32_t i = 0;
        while (i < n_C) {
            if ((fsc.C[i].mask & bit) == 0u) { ++i; continue; }
            const DyadicVoxel3D v = fsc.C[i];
            const Box3DIv box = dyadic_voxel_box_iv(v, params.B_root, is_disk);
            const double xm = box.x.mid(), ym = box.y.mid(), tm = box.t.mid();
            const Iv h_xy = rsa_iv::hypot_iv(Iv(box.x.radius()), Iv(box.y.radius()));
            const Iv chord = is_disk ? Iv(0.0) : rsa_voxel::half_angle_rot_chord_iv(box.t);
            const IvSinCos cs1m = is_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : arm_sincos_iv(tm, box.chart_sign, st.delta_half);

            LeafKind lk = LeafKind::SINGLE_OWNER;
            uint8_t bfin = 0u;
            uint32_t pid = 0u;
            uint16_t pa = 0xFFFFu, pb = 0xFFFFu;
            bool killed = false;

            if (only_newest_fin && f_new >= 0) {
                if (voxel_killed_single_owner_iv(*st.sh, *st.meta, xm, ym, cs1m, h_xy, chord, st.sc->fin_acc[f_new], pa, pb)) {
                    lk = LeafKind::SINGLE_OWNER; bfin = 1u; pid = static_cast<uint32_t>(f_new); killed = true;
                } else if (box.x.radius() <= st.meta->r_max_cert && box.y.radius() <= st.meta->r_max_cert &&
                           voxel_killed_4corner_iv(*st.sh, *st.meta, box, xm, ym, cs1m, h_xy, chord, st.sc->fin_acc[f_new], pa, pb)) {
                    lk = LeafKind::FOUR_CORNER_CONVEX; bfin = 1u; pid = static_cast<uint32_t>(f_new); killed = true;
                }
            } else {
                killed = st.voxel_eliminated_by_A_grid(box, xm, ym, cs1m, h_xy, chord, true,
                                                       lk, bfin, pid, pa, pb);
            }

            if (killed) {
                emit_op(ReceiptFinOp{
                    static_cast<uint8_t>(FinOpKind::ELIM_ARM), static_cast<uint8_t>(a),
                    static_cast<uint8_t>(lk), bfin, static_cast<uint16_t>(i), pa, pb, 0u, pid
                });
                fsc.C[i].mask = static_cast<uint8_t>(fsc.C[i].mask & ~bit);
                if (fsc.C[i].mask == 0u) {
                    fsc.C[i] = fsc.C[--n_C];
                    continue; // Re-inspect swapped element at index i!
                }
            }
            ++i;
        }
    };

    // Initial canonical sort & termination check (e.g., if C was already empty or disjoint from W!)
    sort_voxels_canonical(fsc.C, n_C);
    for (int a = 0; a < 2; ++a) {
        if (arm_alive[a] && !arm_has_window_voxel(a)) {
            clear_arm_done(a);
        }
    }

    uint32_t fin_step = 0u;
    uint32_t consec_rej = 0u;

    while ((arm_alive[0] || arm_alive[1]) && n_C > 0 && fin_step < params.fin_max_steps) {
        // 1. Canonical sort C BEFORE computing weights & Philox draw so witness order
        //    has ZERO effect on voxel selection (independently re-sorted by cold verifier!)
        sort_voxels_canonical(fsc.C, n_C);

        uint32_t d_min = 999u, d_max = 0u;
        for (int32_t i = 0; i < n_C; ++i) {
            const uint32_t d = static_cast<uint32_t>(fsc.C[i].lx) +
                               static_cast<uint32_t>(fsc.C[i].ly) +
                               static_cast<uint32_t>(fsc.C[i].lt);
            if (d < d_min) d_min = d;
            if (d > d_max) d_max = d;
        }
        if (d_max - d_min > 48u) {
            for (int a = 0; a < 2; ++a) if (arm_alive[a]) res.flags[a] |= FLAG_FIN_WEIGHT_OVERFLOW;
            return res;
        }
        uint64_t total_w = 0ULL;
        bool w_ovf = false;
        for (int32_t i = 0; i < n_C; ++i) {
            const uint32_t d = static_cast<uint32_t>(fsc.C[i].lx) +
                               static_cast<uint32_t>(fsc.C[i].ly) +
                               static_cast<uint32_t>(fsc.C[i].lt);
            const uint64_t w = 1ULL << (d_max - d);
            if (total_w > (~uint64_t{0} - w)) { w_ovf = true; break; }
            total_w += w;
            fsc.cum_w[i] = total_w;
        }
        if (w_ovf || total_w == 0ULL) {
            for (int a = 0; a < 2; ++a) if (arm_alive[a]) res.flags[a] |= FLAG_FIN_WEIGHT_OVERFLOW;
            return res;
        }

        // 2. Draw proposal at `fin_step` from PURPOSE_FINISHER_RAIN!
        ScopedPhilox rng(params.seed_base, pair_id, fin_stream_tag, 0u, PURPOSE_FINISHER_RAIN, fin_step);
        const uint64_t target_w = unbiased_u64_below(rng, total_w);
        const double ux = rng.uniform01();
        const double uy = rng.uniform01();
        const double ut = is_disk ? 0.0 : rng.uniform01();
        const double uv = is_disk ? 0.0 : rng.uniform01();
        if (rng.overflow) {
            for (int a = 0; a < 2; ++a) if (arm_alive[a]) res.flags[a] |= FLAG_RNG_OVERFLOW;
            return res;
        }

        emit_op(ReceiptFinOp{static_cast<uint8_t>(FinOpKind::DRAW_STEP), 0u, 0u, 0u, 0u, 0xFFFFu, 0xFFFFu, 0u, fin_step});
        ++fin_step;
        ++res.thin_steps;

        // Binary search cum_w for selected voxel j (first j with cum_w[j] > target_w)
        int32_t lo = 0, hi = n_C - 1;
        while (lo < hi) {
            const int32_t mid = (lo + hi) >> 1;
            if (fsc.cum_w[mid] <= target_w) lo = mid + 1;
            else hi = mid;
        }
        const DyadicVoxel3D v = fsc.C[lo];
        const Box3DIv box = dyadic_voxel_box_iv(v, params.B_root, is_disk);

        // Compute exact FE_TONEAREST coordinates inside voxel v (100% bit-exact CPU == GPU == Arb!)
        const double px = fin_interp_rn(box.x.lo, box.x.hi, ux);
        const double py = fin_interp_rn(box.y.lo, box.y.hi, uy);
        const double pt_half = is_disk ? 0.0 : fin_interp_rn(box.t.lo, box.t.hi, ut);

        // Exact 192-bit integer Haar thinning check: accept iff v*(1 + t^2) < 1!
        if (!is_disk && !haar_accept_strict(pt_half, uv)) {
            continue;
        }

        // 3. Test proposal against each active arm owning voxel v!
        bool any_accepted = false;
        for (int a = 0; a < 2; ++a) {
            if (!arm_alive[a]) continue;
            const uint8_t bit = static_cast<uint8_t>(1u << a);
            if ((v.mask & bit) == 0u) continue;

            ArmState& st = *arms[a];
            ++res.geom_proposals[a];
            const IvSinCos cs = is_disk
                ? IvSinCos{Iv(1.0), Iv(0.0)}
                : arm_sincos_iv(pt_half, box.chart_sign, st.delta_half);

            const TriBool blk = st.pose_blocked_by_A_and_fin(px, py, cs);
            if (blk == TriBool::Ambiguous) {
                res.flags[a] |= FLAG_AMBIGUOUS_PRED;
                return res; // Clean replayable stop: both arms preserve all verified A_fin so far!
            }
            if (blk == TriBool::CertainFalse) {
                // ACCEPTED into A_fin for arm a!
                if (st.n_fin_acc >= MG_MAX_FIN_ACC) {
                    res.flags[a] |= FLAG_FIN_ACC_CAP;
                    return res; // Clean replayable stop!
                }
                const int32_t fid = st.n_fin_acc++;
                PlacedParticle& fp = st.sc->fin_acc[fid];
                fp.x = px; fp.y = py; fp.t_half = pt_half;
                fp.c_lo = cs.c.lo; fp.c_hi = cs.c.hi;
                fp.s_lo = cs.s.lo; fp.s_hi = cs.s.hi;
                fp.chart_sign = box.chart_sign;
                fp.next = -1;
#if !defined(__CUDA_ARCH__)
                AuditReceiptArm* au = (a == 0) ? audit0 : audit1;
                if (au) {
                    au->fin_accepted.push_back(ReceiptFinAccPose{
                        px, py, pt_half, box.chart_sign, fin_step - 1u
                    });
                }
#endif
                any_accepted = true;
                prune_C_for_arm(a, true);
                if (!arm_has_window_voxel(a)) {
                    clear_arm_done(a);
                }
            }
        }

        if (any_accepted) {
            consec_rej = 0u;
        } else {
            ++consec_rej;
        }

        // 4. 100% Pure-Integer Deterministic Adaptive Refinement!
        //    Fires if and only if consec_rej == params.fin_refine_rej; splits canonical-sorted
        //    coarsest-layer voxels along pure-integer coarsest effective axis (lx, ly, lt + fin_ang_shift).
        //    Zero heuristic or FP-rounding discretion: independently verified by cold verifier!
        if ((arm_alive[0] || arm_alive[1]) && n_C > 0 && consec_rej >= params.fin_refine_rej) {
            consec_rej = 0u;
            sort_voxels_canonical(fsc.C, n_C);

            uint32_t cur_dmin = 999u;
            for (int32_t i = 0; i < n_C; ++i) {
                const uint32_t d = static_cast<uint32_t>(fsc.C[i].lx) +
                                   static_cast<uint32_t>(fsc.C[i].ly) +
                                   static_cast<uint32_t>(fsc.C[i].lt);
                if (d < cur_dmin) cur_dmin = d;
            }
            const int32_t snap_n = n_C;
            const uint32_t max_split_d = (snap_n <= 128) ? (cur_dmin + 1u) : cur_dmin;
            for (int32_t i = 0; i < snap_n; ++i) {
                if (n_C >= MG_MAX_FIN_VOXELS) break;
                const DyadicVoxel3D cur = fsc.C[i];
                const uint32_t d = static_cast<uint32_t>(cur.lx) +
                                   static_cast<uint32_t>(cur.ly) +
                                   static_cast<uint32_t>(cur.lt);
                if (d >= params.fin_max_depth || d > max_split_d || d > cur_dmin + 40u) continue;

                const uint32_t ex_lvl = static_cast<uint32_t>(cur.lx);
                const uint32_t ey_lvl = static_cast<uint32_t>(cur.ly);
                const uint32_t et_lvl = is_disk ? 255u
                                                : (static_cast<uint32_t>(cur.lt) + static_cast<uint32_t>(params.fin_ang_shift));
                int axis = 0;
                if (ex_lvl <= ey_lvl && ex_lvl <= et_lvl) axis = 0;
                else if (ey_lvl <= et_lvl) axis = 1;
                else axis = 2;
                if (axis == 2 && cur.lt >= 28u) {
                    axis = (ex_lvl <= ey_lvl) ? 0 : 1;
                }

                DyadicVoxel3D c0, c1;
                split_dyadic_voxel(cur, axis, c0, c1);
                fsc.C[i] = c0;
                fsc.C[n_C++] = c1;
                emit_op(ReceiptFinOp{
                    static_cast<uint8_t>(FinOpKind::SPLIT), static_cast<uint8_t>(axis),
                    0u, 0u, static_cast<uint16_t>(i), 0xFFFFu, 0xFFFFu, 0u, 0u
                });
            }

            // Prune newly split voxels against all A_T1 + A_fin for each alive arm!
            for (int a = 0; a < 2; ++a) {
                if (!arm_alive[a]) continue;
                prune_C_for_arm(a, false);
                if (!arm_has_window_voxel(a)) {
                    clear_arm_done(a);
                }
            }
        }
    }

    if (fin_step >= params.fin_max_steps) {
        for (int a = 0; a < 2; ++a) if (arm_alive[a]) res.flags[a] |= FLAG_FIN_STEP_CAP;
    }
    return res;
}

// ============================================================================
// 6. Final Accounting Helper: Exact Integer L_int, U_int & Density Interval [X_lo, X_hi]
//    MUST run inside FpuRoundUpGuard on CPU!
// ============================================================================

MG_HD MG_INLINE void finalize_arm_record(
    uint64_t pair_id,
    uint8_t arm_idx,
    const MoatGenParams& params,
    const ArmState& st,
    SealStatus status,
    uint8_t iso_used_fine,
    uint32_t extra_flags,
    uint32_t direct_leaves,
    uint32_t iso_tiles_exp,
    uint32_t iso_active_init,
    uint32_t iso_moat_leaves,
    uint32_t iso_disjoint_surv,
    uint64_t fin_thin_steps,
    uint64_t fin_proposals,
    uint32_t fin_ops_count,
    MoatGenArmRecord& rec
) noexcept {
    rec = {};
    rec.pair_id           = pair_id;
    rec.arm_idx           = arm_idx;
    rec.iso_used_fine     = iso_used_fine;
    rec.flags             = st.flags | extra_flags;
    rec.n_arrivals        = st.n_arrivals;
    rec.n_acc_p1          = static_cast<uint64_t>(st.n_acc);
    rec.n_rej_p1          = st.n_rej;
    rec.n_unc_p1          = static_cast<uint64_t>(st.n_unc);
    rec.n_fin_thin_steps  = fin_thin_steps;
    rec.n_fin_proposals   = fin_proposals;
    rec.n_fin_acc         = static_cast<uint32_t>(st.n_fin_acc);
    rec.direct_leaves     = direct_leaves;
    rec.iso_tiles_exp     = iso_tiles_exp;
    rec.iso_active_init   = iso_active_init;
    rec.iso_moat_leaves   = iso_moat_leaves;
    rec.iso_disjoint_surv = iso_disjoint_surv;
    rec.fin_ops_count     = fin_ops_count;

    // Count A_T1, U_T1, and A_fin centers inside closed W = B_{R_W}(0) with strict boundary check
    uint32_t n_A_in = 0u, n_U_in = 0u, n_fin_in = 0u;
    bool bdy_ambig = false;
    for (int32_t i = 0; i < st.n_acc; ++i) {
        const TriBool m = center_in_window_iv(st.sc->acc[i].x, st.sc->acc[i].y, params.R_W);
        if (m == TriBool::CertainTrue) ++n_A_in;
        else if (m == TriBool::Ambiguous) bdy_ambig = true;
    }
    for (int32_t i = 0; i < st.n_unc; ++i) {
        const TriBool m = center_in_window_iv(st.sc->unc[i].x, st.sc->unc[i].y, params.R_W);
        if (m == TriBool::CertainTrue) ++n_U_in;
        else if (m == TriBool::Ambiguous) bdy_ambig = true;
    }
    for (int32_t i = 0; i < st.n_fin_acc; ++i) {
        const TriBool m = center_in_window_iv(st.sc->fin_acc[i].x, st.sc->fin_acc[i].y, params.R_W);
        if (m == TriBool::CertainTrue) ++n_fin_in;
        else if (m == TriBool::Ambiguous) bdy_ambig = true;
    }
    rec.n_A_in_W       = n_A_in;
    rec.n_U_in_W       = n_U_in;
    rec.n_fin_acc_in_W = n_fin_in;

    if (bdy_ambig) {
        rec.flags |= FLAG_WINDOW_BDY_AMBIG;
        status = SealStatus::UNSEALED_SAFE_INTERVAL;
    }
    // Explicitly enforce n_U(W) == 0 for DIRECT_STRICT, ISOLATED_ACTIVE, and FINISHED_STRICT!
    if (n_U_in != 0u && status != SealStatus::UNSEALED_SAFE_INTERVAL) {
        rec.flags |= FLAG_ISO_U_IN_TARGET;
        status = SealStatus::UNSEALED_SAFE_INTERVAL;
    }
    if (st.has_fatal_prefix_error()) {
        status = SealStatus::UNSEALED_SAFE_INTERVAL;
    }

    // Safe deterministic packing upper bound:
    //   U_triv = floor( |W + B_{R_max}|_hi / |K|_lo ), guarded against uint32_t overflow!
    const Iv rw_plus_rmax = rsa_iv::add(Iv(params.R_W), Iv(st.meta->r_max_cert));
    const Iv num_area     = rsa_iv::mul(rsa_iv::PI_IV(), rsa_iv::sqr(rw_plus_rmax));
    const double u_ratio  = rsa_iv::detail::div_ru(num_area.hi, st.meta->area_lo);
    uint32_t U_safe = 0xFFFFFFFFu;
    if (rsa_iv::detail::isfinite_d(u_ratio) && u_ratio >= 0.0 && u_ratio < 4294967295.0) {
        U_safe = static_cast<uint32_t>(rain_math::floor_d(u_ratio));
    } else {
        rec.flags |= FLAG_BAD_PARAMS;
        status = SealStatus::UNSEALED_SAFE_INTERVAL;
    }

    rec.status = static_cast<uint8_t>(status);
    if (status == SealStatus::DIRECT_STRICT) {
        rec.L_int = n_A_in;
        rec.U_int = n_A_in;
    } else if (status == SealStatus::FINISHED_STRICT) {
        rec.L_int = n_A_in + n_fin_in;
        rec.U_int = n_A_in + n_fin_in;
    } else if (status == SealStatus::ISOLATED_ACTIVE) {
        // Every A_T1 and every A_fin accepted inside an isolated C is permanently guaranteed!
        rec.L_int = n_A_in + n_fin_in;
        rec.U_int = (U_safe >= rec.L_int) ? U_safe : rec.L_int;
    } else {
        rec.L_int = st.has_fatal_prefix_error() ? 0u : n_A_in;
        rec.U_int = (U_safe >= rec.L_int) ? U_safe : rec.L_int;
    }

    // X_W = (|K| / |W|) * N_infty(W), strictly outward-rounded!
    const Iv W_area = rsa_iv::mul(rsa_iv::PI_IV(), rsa_iv::sqr(Iv(params.R_W)));
    rec.X_lo = rsa_iv::detail::div_rd(rsa_iv::detail::mul_rd(st.meta->area_lo, static_cast<double>(rec.L_int)), W_area.hi);
    rec.X_hi = rsa_iv::detail::div_ru(rsa_iv::detail::mul_ru(st.meta->area_hi, static_cast<double>(rec.U_int)), W_area.lo);

    // Compute deterministic 64-bit FNV-1a witness digest over ALL counts, status,
    // bounds, AND all A_T1 / U_T1 / A_fin poses for 100% bit-exact multi-GPU == CPU parity!
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix_u64(rec.pair_id);
    mix_u64((uint64_t(rec.status) << 32) | (uint64_t(rec.iso_used_fine) << 24) |
            (uint64_t(rec.arm_idx) << 16) | uint64_t(rec.flags));
    mix_u64(rec.n_arrivals);
    mix_u64(rec.n_acc_p1);
    mix_u64(rec.n_rej_p1);
    mix_u64(rec.n_unc_p1);
    mix_u64((uint64_t(rec.n_A_in_W) << 32) | uint64_t(rec.n_U_in_W));
    mix_u64(rec.n_fin_thin_steps);
    mix_u64(rec.n_fin_proposals);
    mix_u64((uint64_t(rec.n_fin_acc) << 32) | uint64_t(rec.n_fin_acc_in_W));
    mix_u64((uint64_t(rec.L_int) << 32) | uint64_t(rec.U_int));
    mix_u64(rsa_iv::detail::d2u(rec.X_lo));
    mix_u64(rsa_iv::detail::d2u(rec.X_hi));
    mix_u64((uint64_t(rec.direct_leaves) << 32) | uint64_t(rec.iso_tiles_exp));
    mix_u64((uint64_t(rec.iso_active_init) << 32) | uint64_t(rec.iso_moat_leaves));
    mix_u64((uint64_t(rec.iso_disjoint_surv) << 32) | uint64_t(rec.fin_ops_count));
    for (int32_t i = 0; i < st.n_acc; ++i) {
        mix_u64(rsa_iv::detail::d2u(st.sc->acc[i].x));
        mix_u64(rsa_iv::detail::d2u(st.sc->acc[i].y));
        mix_u64(rsa_iv::detail::d2u(st.sc->acc[i].t_half));
        mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(st.sc->acc[i].chart_sign)));
    }
    for (int32_t i = 0; i < st.n_unc; ++i) {
        mix_u64(rsa_iv::detail::d2u(st.sc->unc[i].x));
        mix_u64(rsa_iv::detail::d2u(st.sc->unc[i].y));
        mix_u64(rsa_iv::detail::d2u(st.sc->unc[i].t_half));
        mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(st.sc->unc[i].chart_sign)));
    }
    for (int32_t i = 0; i < st.n_fin_acc; ++i) {
        mix_u64(rsa_iv::detail::d2u(st.sc->fin_acc[i].x));
        mix_u64(rsa_iv::detail::d2u(st.sc->fin_acc[i].y));
        mix_u64(rsa_iv::detail::d2u(st.sc->fin_acc[i].t_half));
        mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(st.sc->fin_acc[i].chart_sign)));
    }
    rec.witness_digest = h;
}

// ============================================================================
// 7. Top-Level Entry Points: Single-Arm & Coupled Paired-Arm Realizations
// ============================================================================

MG_HD MG_INLINE bool is_exact_pow2_in_range(double x, double lo, double hi) noexcept {
    if (!rsa_iv::detail::isfinite_d(x) || x < lo || x > hi) return false;
    const uint64_t bits = rsa_iv::detail::d2u(x);
    return (bits & ((uint64_t{1} << 52) - 1ULL)) == 0ULL;
}

MG_HD MG_INLINE bool validate_params(const MoatGenParams& p, double r_max) noexcept {
    if (!rsa_iv::detail::isfinite_d(p.R_W) || !rsa_iv::detail::isfinite_d(p.R_out) ||
        !rsa_iv::detail::isfinite_d(p.T_1) || !rsa_iv::detail::isfinite_d(p.tile_size) ||
        !rsa_iv::detail::isfinite_d(p.slab_dt) || !rsa_iv::detail::isfinite_d(p.B_root) ||
        !rsa_iv::detail::isfinite_d(p.delta_half_a) || !rsa_iv::detail::isfinite_d(p.delta_half_b)) {
        return false;
    }
    if (!(p.R_W > 0.0 && p.R_W <= 1000.0 && p.R_out > p.R_W + 2.0 * r_max && p.T_1 > 0.0)) return false;
    if (!(p.tile_size > 0.0 && p.slab_dt > 0.0)) return false;
    if (!is_exact_pow2_in_range(p.B_root, 1.0, 1024.0)) return false;
    if (!(p.B_root >= p.R_out && p.B_root >= p.R_W)) return false;
    if (rsa_iv::detail::abs_d(p.delta_half_a) > 1.0 || rsa_iv::detail::abs_d(p.delta_half_b) > 1.0) return false;
    if (p.max_cover_depth == 0u || p.max_cover_depth > 60u) return false;
    if (p.iso_lxy_coarse == 0u || p.iso_lxy_coarse > 16u || p.iso_lxy_fine == 0u || p.iso_lxy_fine > 16u) return false;
    if (p.iso_lt_coarse > 14u || p.iso_lt_fine > 14u) return false;
    if (p.iso_tile_shift > 6u || p.iso_lxy_coarse < p.iso_tile_shift || p.iso_lxy_fine < p.iso_tile_shift) return false;
    if (p.fin_max_depth == 0u || p.fin_max_depth > 60u || p.fin_refine_rej == 0u || p.fin_ang_shift > 12u) return false;
    if (p.enable_stage3 > 1u || p.enable_finisher > 1u) return false;
    const double n_slabs_d = rain_math::ceil_d(p.T_1 / p.slab_dt);
    if (!rsa_iv::detail::isfinite_d(n_slabs_d) || n_slabs_d < 1.0 || n_slabs_d > static_cast<double>(FIELD_SLAB_MAX + 1u)) {
        return false;
    }
    const double t_span = rain_math::floor_d(p.R_out / p.tile_size) + 2.0;
    if (t_span > 63.0) return false;
    return true;
}

MG_HD MG_NOINLINE MoatGenArmRecord run_single_realization(
    uint64_t pair_id,
    const MoatGenParams& params,
    const Shape2D& sh,
    const ShapeCertMeta& meta,
    SingleRealizationScratch* sc
#if !defined(__CUDA_ARCH__)
    , AuditReceiptArm* audit = nullptr
#endif
) noexcept {
    MoatGenArmRecord rec{};
#if !defined(__CUDA_ARCH__)
    if (audit) {
        audit->clear();
        audit->pair_id = pair_id;
        audit->arm_idx = 0u;
        audit->delta_half = params.delta_half_a;
        std::memcpy(audit->shape_name, sh.name, sizeof(audit->shape_name));
        audit->shape_name[sizeof(audit->shape_name) - 1] = '\0';
    }
#endif

    ArmState st{};
    st.init(&sc->arm, &sh, &meta, params.R_out, params.delta_half_a);
    if (!validate_params(params, meta.r_max_cert)) {
        st.flags |= FLAG_BAD_PARAMS;
        rsa_iv::FpuRoundUpGuard g;
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::UNSEALED_SAFE_INTERVAL,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    // --- Stage 1: Immutable Tile/Slab Rain (FE_TONEAREST) + 3-State Prefix (FE_UPWARD) ---
    const uint32_t n_slabs = static_cast<uint32_t>(rain_math::ceil_d(params.T_1 / params.slab_dt));
    for (uint32_t s = 0u; s < n_slabs && !st.has_fatal_prefix_error(); ++s) {
        uint32_t rain_flags = FLAG_NONE;
        const int n_arr = generate_slab_rain(pair_id, s, params, sc->slab_buf, MG_MAX_SLAB_ARRIVALS, rain_flags);
        if (rain_flags != FLAG_NONE) {
            st.flags |= rain_flags;
            break;
        }
        rsa_iv::FpuRoundUpGuard g;
        for (int k = 0; k < n_arr && !st.has_fatal_prefix_error(); ++k) {
            const uint8_t cls = st.add_arrival_3state(sc->slab_buf[k]);
            if (cls == 3u) break; // ACC_CAP / UNC_CAP hit: arrival uncommitted, stop prefix cleanly
#if !defined(__CUDA_ARCH__)
            if (audit) audit->arrival_states.push_back(cls);
#endif
        }
    }

    // --- Stage 2 & Stage 3 (all inside FpuRoundUpGuard!) ---
    rsa_iv::FpuRoundUpGuard g;
    if (st.has_fatal_prefix_error()) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::UNSEALED_SAFE_INTERVAL,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    const DirectCoverResult dcr = run_direct_cover(
        st, params
#if !defined(__CUDA_ARCH__)
        , audit
#endif
    );
    if (dcr.closed) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::DIRECT_STRICT,
                            0u, dcr.flags, dcr.n_leaves, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    if (!params.enable_stage3) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::UNSEALED_SAFE_INTERVAL,
                            0u, dcr.flags, dcr.n_leaves, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    uint8_t used_fine = 0u;
    const IsolationResult ir = run_isolation_bfs_2stage(
        st, params, used_fine
#if !defined(__CUDA_ARCH__)
        , audit
#endif
    );
    if (!ir.isolated) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::UNSEALED_SAFE_INTERVAL,
                            used_fine, dcr.flags | ir.flags, dcr.n_leaves,
                            ir.n_tiles_exp, ir.n_active_C, ir.n_moat_leaves, ir.n_disjoint_surv,
                            0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    if (!params.enable_finisher) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::ISOLATED_ACTIVE,
                            used_fine, dcr.flags | ir.flags, dcr.n_leaves,
                            ir.n_tiles_exp, ir.n_active_C, ir.n_moat_leaves, ir.n_disjoint_surv,
                            0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }

    // Copy isolated active voxels C into FinisherScratch (strict bounds check!)
    const int32_t n_C = static_cast<int32_t>(ir.n_active_C);
    if (n_C > MG_MAX_FIN_VOXELS) {
        finalize_arm_record(pair_id, 0u, params, st, SealStatus::ISOLATED_ACTIVE,
                            used_fine, dcr.flags | ir.flags | FLAG_FIN_VOXEL_CAP, dcr.n_leaves,
                            ir.n_tiles_exp, ir.n_active_C, ir.n_moat_leaves, ir.n_disjoint_surv,
                            0ULL, 0ULL, 0u, rec);
#if !defined(__CUDA_ARCH__)
        if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
        return rec;
    }
    for (int32_t i = 0; i < n_C; ++i) {
        sc->fin.C[i] = sc->arm.iso_vox[sc->arm.iso_queue[i]];
        sc->fin.C[i].mask = 1u;
    }

    const FinisherRunResult fr = run_finisher(
        pair_id, 0u, params, sc->fin, n_C, &st, nullptr, true, false
#if !defined(__CUDA_ARCH__)
        , audit ? &audit->fin_ops : nullptr, audit, nullptr
#endif
    );

    const SealStatus final_status = fr.finished[0] ? SealStatus::FINISHED_STRICT : SealStatus::ISOLATED_ACTIVE;
    finalize_arm_record(pair_id, 0u, params, st, final_status,
                        used_fine, dcr.flags | ir.flags | fr.flags[0], dcr.n_leaves,
                        ir.n_tiles_exp, ir.n_active_C, ir.n_moat_leaves, ir.n_disjoint_surv,
                        fr.thin_steps, fr.geom_proposals[0], fr.n_ops, rec);
#if !defined(__CUDA_ARCH__)
    if (audit) { audit->status = rec.status; audit->summary = rec; }
#endif
    return rec;
}

// Paired Geometric-Alignment CRN Realization:
//   - Arm A (sh_a, delta_half_a) and Arm B (sh_b, delta_half_b) read the EXACT SAME
//     immutable Stage-1 tile/slab rain AND coupled Stage-3 future rain!
MG_HD MG_NOINLINE MoatGenPairRecord run_paired_realization(
    uint64_t pair_id,
    const MoatGenParams& params,
    const Shape2D& sh_a, const ShapeCertMeta& meta_a,
    const Shape2D& sh_b, const ShapeCertMeta& meta_b,
    PairRealizationScratch* sc
#if !defined(__CUDA_ARCH__)
    , AuditReceiptPair* audit = nullptr
#endif
) noexcept {
    MoatGenPairRecord prec{};
    prec.pair_id = pair_id;
#if !defined(__CUDA_ARCH__)
    if (audit) {
        audit->pair_id = pair_id;
        audit->is_paired = 1u;
        audit->coupled_finisher = 0u;
        audit->coupled_init_C.clear();
        audit->coupled_fin_ops.clear();
        audit->arm_a.clear();
        audit->arm_b.clear();
        audit->arm_a.pair_id = pair_id; audit->arm_a.arm_idx = 0u;
        audit->arm_a.delta_half = params.delta_half_a;
        std::memcpy(audit->arm_a.shape_name, sh_a.name, sizeof(audit->arm_a.shape_name));
        audit->arm_a.shape_name[sizeof(audit->arm_a.shape_name) - 1] = '\0';
        audit->arm_b.pair_id = pair_id; audit->arm_b.arm_idx = 1u;
        audit->arm_b.delta_half = params.delta_half_b;
        std::memcpy(audit->arm_b.shape_name, sh_b.name, sizeof(audit->arm_b.shape_name));
        audit->arm_b.shape_name[sizeof(audit->arm_b.shape_name) - 1] = '\0';
    }
#endif

    ArmState st[2];
    st[0].init(&sc->arm[0], &sh_a, &meta_a, params.R_out, params.delta_half_a);
    st[1].init(&sc->arm[1], &sh_b, &meta_b, params.R_out, params.delta_half_b);

    const double max_rmax = (meta_a.r_max_cert > meta_b.r_max_cert) ? meta_a.r_max_cert : meta_b.r_max_cert;
    if (!validate_params(params, max_rmax)) {
        st[0].flags |= FLAG_BAD_PARAMS;
        st[1].flags |= FLAG_BAD_PARAMS;
        rsa_iv::FpuRoundUpGuard g;
        finalize_arm_record(pair_id, 0u, params, st[0], SealStatus::UNSEALED_SAFE_INTERVAL,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, prec.arm_a);
        finalize_arm_record(pair_id, 1u, params, st[1], SealStatus::UNSEALED_SAFE_INTERVAL,
                            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0u, prec.arm_b);
        prec.diff_lo = rsa_iv::detail::sub_rd(prec.arm_a.X_lo, prec.arm_b.X_hi);
        prec.diff_hi = rsa_iv::detail::sub_ru(prec.arm_a.X_hi, prec.arm_b.X_lo);
        return prec;
    }

    // --- Stage 1: Generate each immutable slab ONCE, replay on BOTH arms! ---
    const uint32_t n_slabs = static_cast<uint32_t>(rain_math::ceil_d(params.T_1 / params.slab_dt));
    for (uint32_t s = 0u; s < n_slabs; ++s) {
        if (st[0].has_fatal_prefix_error() && st[1].has_fatal_prefix_error()) break;
        uint32_t rain_flags = FLAG_NONE;
        const int n_arr = generate_slab_rain(pair_id, s, params, sc->slab_buf, MG_MAX_SLAB_ARRIVALS, rain_flags);
        if (rain_flags != FLAG_NONE) {
            st[0].flags |= rain_flags;
            st[1].flags |= rain_flags;
            break;
        }
        rsa_iv::FpuRoundUpGuard g;
        for (int a = 0; a < 2; ++a) {
            if (st[a].has_fatal_prefix_error()) continue;
            for (int k = 0; k < n_arr && !st[a].has_fatal_prefix_error(); ++k) {
                const uint8_t cls = st[a].add_arrival_3state(sc->slab_buf[k]);
                if (cls == 3u) break; // ACC_CAP / UNC_CAP hit: arrival uncommitted, stop prefix cleanly
#if !defined(__CUDA_ARCH__)
                if (audit) {
                    (a == 0 ? audit->arm_a : audit->arm_b).arrival_states.push_back(cls);
                }
#endif
            }
        }
    }

    // --- Stage 2 & Stage 3a/3b independently on each arm (inside FpuRoundUpGuard!) ---
    rsa_iv::FpuRoundUpGuard g;
    DirectCoverResult dcr[2];
    IsolationResult ir[2];
    uint8_t used_fine[2] = {0u, 0u};
    bool need_fin[2] = {false, false};
    SealStatus cur_status[2] = {SealStatus::UNSEALED_SAFE_INTERVAL, SealStatus::UNSEALED_SAFE_INTERVAL};

    for (int a = 0; a < 2; ++a) {
        if (st[a].has_fatal_prefix_error()) continue;
        dcr[a] = run_direct_cover(
            st[a], params
#if !defined(__CUDA_ARCH__)
            , audit ? (a == 0 ? &audit->arm_a : &audit->arm_b) : nullptr
#endif
        );
        if (dcr[a].closed) {
            cur_status[a] = SealStatus::DIRECT_STRICT;
            continue;
        }
        if (!params.enable_stage3) continue;
        ir[a] = run_isolation_bfs_2stage(
            st[a], params, used_fine[a]
#if !defined(__CUDA_ARCH__)
            , audit ? (a == 0 ? &audit->arm_a : &audit->arm_b) : nullptr
#endif
        );
        if (ir[a].isolated) {
            cur_status[a] = SealStatus::ISOLATED_ACTIVE;
            if (params.enable_finisher) need_fin[a] = true;
        }
    }

    // --- Stage 3c: Coupled Shared-Rain Finisher on C^A union C^B (in rain coordinates!) ---
    FinisherRunResult fr{};
    if (need_fin[0] || need_fin[1]) {
        const bool is_disk_both = (sh_a.is_centered_disk != 0) && (sh_b.is_centered_disk != 0);
        int32_t n_C = 0;
        bool merge_ok = true;

        bool ran_coupled = false;
        if (need_fin[0] && need_fin[1] && (sh_a.is_centered_disk == sh_b.is_centered_disk)) {
            const uint8_t dst_lxy = (ir[0].l_xy >= ir[1].l_xy) ? ir[0].l_xy : ir[1].l_xy;
            const uint8_t dst_lt  = (ir[0].l_t  >= ir[1].l_t)  ? ir[0].l_t  : ir[1].l_t;
            for (uint32_t i = 0; i < ir[0].n_active_C && merge_ok; ++i) {
                merge_ok = append_refined_voxels(sc->fin, n_C, sc->arm[0].iso_vox[sc->arm[0].iso_queue[i]],
                                                 dst_lxy, dst_lt, 1u, is_disk_both);
            }
            for (uint32_t i = 0; i < ir[1].n_active_C && merge_ok; ++i) {
                merge_ok = append_refined_voxels(sc->fin, n_C, sc->arm[1].iso_vox[sc->arm[1].iso_queue[i]],
                                                 dst_lxy, dst_lt, 2u, is_disk_both);
            }
            if (merge_ok) {
                ran_coupled = true;
                sort_voxels_canonical(sc->fin.C, n_C);
#if !defined(__CUDA_ARCH__)
                if (audit) {
                    audit->coupled_finisher = 1u;
                    audit->coupled_init_C.assign(sc->fin.C, sc->fin.C + n_C);
                }
#endif
                fr = run_finisher(
                    pair_id, 0u, params, sc->fin, n_C, &st[0], &st[1], true, true
#if !defined(__CUDA_ARCH__)
                    , audit ? &audit->coupled_fin_ops : nullptr
                    , audit ? &audit->arm_a : nullptr
                    , audit ? &audit->arm_b : nullptr
#endif
                );
            }
        }
        if (!ran_coupled) {
            // Single-arm finisher OR exact per-arm fallback when mixed-res coupled merge exceeds cap
            // (deterministic function of F_{T_1} => 100% unbiased exact marginal future rain!).
            for (int a = 0; a < 2; ++a) {
                if (!need_fin[a]) continue;
                const int32_t na = static_cast<int32_t>(ir[a].n_active_C);
                if (na > MG_MAX_FIN_VOXELS) {
                    fr.flags[a] |= FLAG_FIN_VOXEL_CAP;
                    continue;
                }
                for (int32_t i = 0; i < na; ++i) {
                    sc->fin.C[i] = sc->arm[a].iso_vox[sc->arm[a].iso_queue[i]];
                    sc->fin.C[i].mask = 1u;
                }
                const uint32_t ftag = static_cast<uint32_t>(a + 1);
#if !defined(__CUDA_ARCH__)
                if (audit) (a == 0 ? audit->arm_a : audit->arm_b).fin_stream_tag = ftag;
#endif
                const FinisherRunResult fra = run_finisher(
                    pair_id, ftag, params, sc->fin, na, &st[a], nullptr, true, false
#if !defined(__CUDA_ARCH__)
                    , audit ? &(a == 0 ? audit->arm_a.fin_ops : audit->arm_b.fin_ops) : nullptr
                    , audit ? (a == 0 ? &audit->arm_a : &audit->arm_b) : nullptr
                    , nullptr
#endif
                );
                fr.finished[a]       = fra.finished[0];
                fr.geom_proposals[a] = fra.geom_proposals[0];
                fr.flags[a]          = fra.flags[0];
                fr.thin_steps       += fra.thin_steps;
                fr.n_ops            += fra.n_ops;
            }
        }
        for (int a = 0; a < 2; ++a) {
            if (need_fin[a] && fr.finished[a]) {
                cur_status[a] = SealStatus::FINISHED_STRICT;
            }
        }
    }

    finalize_arm_record(pair_id, 0u, params, st[0], cur_status[0], used_fine[0],
                        dcr[0].flags | ir[0].flags | fr.flags[0], dcr[0].n_leaves,
                        ir[0].n_tiles_exp, ir[0].n_active_C, ir[0].n_moat_leaves, ir[0].n_disjoint_surv,
                        fr.thin_steps, fr.geom_proposals[0], fr.n_ops, prec.arm_a);
    finalize_arm_record(pair_id, 1u, params, st[1], cur_status[1], used_fine[1],
                        dcr[1].flags | ir[1].flags | fr.flags[1], dcr[1].n_leaves,
                        ir[1].n_tiles_exp, ir[1].n_active_C, ir[1].n_moat_leaves, ir[1].n_disjoint_surv,
                        fr.thin_steps, fr.geom_proposals[1], fr.n_ops, prec.arm_b);

    prec.diff_lo = rsa_iv::detail::sub_rd(prec.arm_a.X_lo, prec.arm_b.X_hi);
    prec.diff_hi = rsa_iv::detail::sub_ru(prec.arm_a.X_hi, prec.arm_b.X_lo);

#if !defined(__CUDA_ARCH__)
    if (audit) {
        audit->arm_a.status  = prec.arm_a.status;
        audit->arm_a.summary = prec.arm_a;
        audit->arm_b.status  = prec.arm_b.status;
        audit->arm_b.summary = prec.arm_b;
    }
#endif
    return prec;
}

} // namespace moat_gen
