#pragma once

#include "contact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sphero_rsa {

// ============================================================================
// Reusable 3-Valued Geometry Predicate Interface for Generic RSA Engine
// ============================================================================

enum class PairVerdict : uint8_t {
    Disjoint = 0,
    Overlap = 1,
    Undecided = 2,
};

struct PairAuditResult {
    PairVerdict verdict = PairVerdict::Disjoint;
    double metric = 0.0;
};

struct TrialEval {
    PairVerdict verdict = PairVerdict::Disjoint;
    int killer_pid = -1;
};

struct VoxelKillInfo {
    uint8_t cert_kind = 0; // 0=unspecified, 1=InnerDisk, 2=CenterInPlaced, 3=PlacedInCandidate, 4=PlacedWitnessInCandidate, 5=CandidateWitnessInPlaced
    double dx_p = 0.0;     // exact unwrapped periodic offset p.x - vc.x
    double dy_p = 0.0;     // exact unwrapped periodic offset p.y - vc.y
    double w_x = 0.0;      // fixed witness relative to vc (cert_kind == 4)
    double w_y = 0.0;
    double w_phi2 = 0.0;   // candidate local witness angle (cert_kind == 5)
    double w_r2 = 0.0;     // candidate local witness radius (cert_kind == 5)
};

struct NoopObserver {
    void on_stage1_trial(uint64_t, double, double, double, PairVerdict, int, int) const noexcept {}
    void on_stage2_trial(uint64_t, int, uint64_t, uint64_t,
                         double, double, double, double, double, double,
                         double, double, double, PairVerdict, int, int) const noexcept {}
    void on_stage2_voxel_deleted(int, uint8_t, double, double, double,
                                 double, double, double, int, int,
                                 const VoxelKillInfo&) const noexcept {}
};

template <class Geom>
inline bool invoke_voxel_killed(
    const Geom& geom,
    double dx, double dy,
    double vc_t, double vc_ct, double vc_st,
    double p_t, double p_ct, double p_st,
    double hx, double hy, double ht,
    double delta_safe,
    VoxelKillInfo* out_kill
) {
    if constexpr (requires {
        geom.voxel_killed_by_particle_cert(dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe, out_kill);
    }) {
        if (out_kill != nullptr) {
            return geom.voxel_killed_by_particle_cert(
                dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe, out_kill);
        }
    }
    const bool killed = geom.voxel_killed_by_particle(
        dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, hx, hy, ht, delta_safe);
    if (killed && out_kill != nullptr) {
        out_kill->cert_kind = 0;
        out_kill->dx_p = dx;
        out_kill->dy_p = dy;
    }
    return killed;
}

// The cell list also accepts a distance-only predicate for exact disks.
struct DiskContact {
    double diameter2;

    PairVerdict collide_pair(double dx, double dy, double, double, double,
                             double, double, double) const noexcept {
        return dx * dx + dy * dy < diameter2 ? PairVerdict::Overlap : PairVerdict::Disjoint;
    }
};

// Zero-overhead geometry adapter for native ShapeDef (ArcBody & Ellipse).
struct ShapeDefGeom {
    const ShapeDef& sh;

    double r_max() const noexcept { return sh.r_max; }
    double r_in() const noexcept { return sh.r_in; }
    double theta_period() const noexcept { return sh.theta_period; }
    bool is_centered_disk() const noexcept { return sh.is_centered_disk; }

    PairVerdict collide_pair(
        double dx, double dy,
        double t1, double c1, double s1,
        double t2, double c2, double s2
    ) const noexcept {
        return shapes_overlap(sh, dx, dy, t1, c1, s1, t2, c2, s2)
            ? PairVerdict::Overlap
            : PairVerdict::Disjoint;
    }

    bool voxel_killed_by_particle(
        double dx, double dy,
        double vc_t, double vc_ct, double vc_st,
        double p_t, double p_ct, double p_st,
        double /*hx*/, double /*hy*/, double /*ht*/,
        double delta_safe
    ) const noexcept {
        return particle_eliminates_voxel(sh, dx, dy, vc_t, vc_ct, vc_st, p_t, p_ct, p_st, delta_safe);
    }

    double init_voxel_search_r(double h_xy, double /*delta_safe*/) const noexcept {
        return std::max(0.0, 2.0 * sh.r_max - h_xy) + 1e-6;
    }

    double parent_voxel_search_r(double /*h_xy*/, double nht) const noexcept {
        return std::max(0.0, 2.0 * sh.r_max - (sh.is_centered_disk ? 0.0 : 2.0 * sh.r_max * std::sin(0.5 * nht))) + 1e-6;
    }

    PairAuditResult audit_pair(
        double dx, double dy,
        double t1, double c1, double s1,
        double t2, double c2, double s2
    ) const noexcept {
        if (sh.kind == BodyKind::Ellipse) {
            double f = ellipse_pw_contact(dx, dy, c1, s1, c2, s2, sh.ell_a2, sh.ell_b2);
            return { (f < 1.0 - 1e-12) ? PairVerdict::Overlap : PairVerdict::Disjoint, 1.0 - f };
        }
        double pd = arc_body_min_support_sum(sh, dx, dy, t1, c1, s1, t2, c2, s2, -1e9);
        return { (pd > 1e-11) ? PairVerdict::Overlap : PairVerdict::Disjoint, pd };
    }
};

} // namespace sphero_rsa
