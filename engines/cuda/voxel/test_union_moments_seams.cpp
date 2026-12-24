// ============================================================================
// Standalone Regression & Adversarial Test Suite for detail_host::compute_union_moments
//
// Verifies exact analytical Green's-theorem moments (area, perimeter, centroid)
// under zero-overlap interior seams, collinear T-junctions, irrational-angle
// rotations, multiply-connected holes (beta_1 = 1), duplicate/half-coincident
// outer edges, external tangencies (disk/capsule/spheropolygon), C-ring
// invariants, and optional cross-checks against atlas JSON outputs.
//
// Build (into scratch directory):
//   g++ -O2 -std=c++20 -frounding-math -fno-fast-math -ffp-contract=off
//       -Wall -Wextra -Werror test_union_moments_seams.cpp -o test_union_moments_seams
// ============================================================================

#include "voxel_geometry.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rsa_voxel::PrimKind;
using rsa_voxel::Shape2D;
using rsa_voxel::VX_PI;
using rsa_voxel::VX_TWO_PI;
using rsa_voxel::Vec2;
using rsa_voxel::detail_host::HostPrim;
using rsa_voxel::detail_host::compile_primitive_union;
using rsa_voxel::detail_host::compute_union_moments;

int g_pass = 0;
int g_fail = 0;

void check_near(const std::string& label, double got, double expected, double tol) {
    const double diff = std::abs(got - expected);
    if (!std::isfinite(got) || diff > tol) {
        std::fprintf(stderr, "FAIL [%s]: got=%.17g expected=%.17g diff=%.3e tol=%.3e\n",
                     label.c_str(), got, expected, diff, tol);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

HostPrim make_poly(const std::vector<Vec2>& pts, double r = 0.0) {
    HostPrim p;
    p.kind = PrimKind::Poly;
    p.r = r;
    p.nv = static_cast<int>(pts.size());
    for (int i = 0; i < p.nv; ++i) p.v[i] = pts[i];
    p.finalize();
    return p;
}

HostPrim make_rect(double x0, double y0, double x1, double y1, double r = 0.0) {
    return make_poly({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, r);
}

HostPrim make_disk_prim(double x, double y, double r) {
    HostPrim p;
    p.kind = PrimKind::Disk;
    p.r = r;
    p.nv = 1;
    p.v[0] = {x, y};
    p.finalize();
    return p;
}

HostPrim make_capsule_prim(Vec2 a, Vec2 b, double r) {
    HostPrim p;
    p.kind = PrimKind::Capsule;
    p.r = r;
    p.nv = 2;
    p.v[0] = a;
    p.v[1] = b;
    p.finalize();
    return p;
}

std::vector<HostPrim> transform_prims(
    const std::vector<HostPrim>& in,
    double angle_deg,
    Vec2 shift
) {
    const double rad = angle_deg * (VX_PI / 180.0);
    const double ct = std::cos(rad);
    const double st = std::sin(rad);
    std::vector<HostPrim> out = in;
    for (auto& p : out) {
        for (int i = 0; i < p.nv; ++i) {
            const double x = p.v[i].x, y = p.v[i].y;
            p.v[i] = {x * ct - y * st + shift.x, x * st + y * ct + shift.y};
        }
        p.finalize();
    }
    return out;
}

Vec2 transform_pt(Vec2 pt, double angle_deg, Vec2 shift) {
    const double rad = angle_deg * (VX_PI / 180.0);
    const double ct = std::cos(rad);
    const double st = std::sin(rad);
    return {pt.x * ct - pt.y * st + shift.x, pt.x * st + pt.y * ct + shift.y};
}

void verify_case(
    const std::string& name,
    const std::vector<HostPrim>& prims,
    double exp_area,
    double exp_perim,
    Vec2 exp_centroid,
    double area_tol = 1e-12,
    double perim_tol = 1e-11,
    double cent_tol = 1e-12,
    bool also_compile = true
) {
    double A = 0.0, P = 0.0;
    Vec2 C{0.0, 0.0};
    compute_union_moments(prims, A, P, C);
    check_near(name + ".area", A, exp_area, area_tol);
    check_near(name + ".perim", P, exp_perim, perim_tol);
    check_near(name + ".cx", C.x, exp_centroid.x, cent_tol);
    check_near(name + ".cy", C.y, exp_centroid.y, cent_tol);

    if (also_compile) {
        const Shape2D sh = compile_primitive_union(name, prims, true);
        const double sc = 1.0 / std::sqrt(exp_area);
        check_near(name + ".compiled.area", sh.area, 1.0, 1e-11);
        check_near(name + ".compiled.perim", sh.perimeter, exp_perim * sc, perim_tol * std::max(1.0, sc));
    }
}

void test_open_slot() {
    // The two uprights share a seam only for gap == 0. Even below the
    // broad-phase distance tolerance an open slot contributes two full walls.
    for (double gap : {0.0, 0x1p-30, 0x1p-40}) {
        const double width = 2.0 + gap;
        const std::vector<HostPrim> p{
            make_rect(0, 0, width, 0.25), make_rect(0, 0.25, 1, 1.25),
            make_rect(1 + gap, 0.25, width, 1.25)
        };
        const double area = 2.0 + 0.25 * width;
        const double perimeter = 2.0 * (width + 1.25) + (gap > 0 ? 2.0 : 0.0);
        const Vec2 centre{width / 2, (1.5 + width / 32) / area};
        const auto name = "slot_" + std::to_string(std::ilogb(gap == 0 ? 1.0 : gap));
        verify_case(name, p, area, perimeter, centre);
        verify_case(name + "_rotated", transform_prims(p, 37.12345, {0, 0}),
                    area, perimeter, transform_pt(centre, 37.12345, {0, 0}));
    }
}

void test_bisected_unit_square() {
    // Vertical, horizontal, and diagonal bisections; both orders & off-origin shifts.
    const std::vector<HostPrim> vert = {
        make_rect(-0.5, -0.5, 0.0, 0.5),
        make_rect(0.0, -0.5, 0.5, 0.5),
    };
    const std::vector<HostPrim> vert_rev = {vert[1], vert[0]};
    const std::vector<HostPrim> horiz = {
        make_rect(-0.5, -0.5, 0.5, 0.0),
        make_rect(-0.5, 0.0, 0.5, 0.5),
    };
    const std::vector<HostPrim> diag = {
        make_poly({{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}}),
        make_poly({{-0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}}),
    };
    verify_case("bisect_vert", vert, 1.0, 4.0, {0.0, 0.0});
    verify_case("bisect_vert_rev", vert_rev, 1.0, 4.0, {0.0, 0.0});
    verify_case("bisect_horiz", horiz, 1.0, 4.0, {0.0, 0.0});
    verify_case("bisect_diag", diag, 1.0, 4.0, {0.0, 0.0});

    // Off-origin shift ensures interior seam does NOT pass through origin (0, 0).
    const Vec2 sh{3.7, -5.2};
    verify_case("bisect_vert_shifted", transform_prims(vert, 0.0, sh), 1.0, 4.0, sh);
    verify_case("bisect_diag_rot_shifted", transform_prims(diag, 37.12345, sh), 1.0, 4.0, sh);
}

void test_five_piece_t_junction_square() {
    // 5-piece partition of [-0.5, 0.5]^2 with staggered T-junctions along x = 0.05
    // (off-center seam so seam never passes through origin) and y-splits on both sides.
    const std::vector<HostPrim> pieces = {
        make_rect(-0.5, -0.5, 0.05, 0.12),
        make_rect(-0.5, 0.12, 0.05, 0.5),
        make_rect(0.05, -0.5, 0.5, -0.18),
        make_rect(0.05, -0.18, 0.5, 0.27),
        make_rect(0.05, 0.27, 0.5, 0.5),
    };
    verify_case("t_junction_5piece", pieces, 1.0, 4.0, {0.0, 0.0});

    // Reverse order & rotated by irrational-like angle 37.12345 deg + off-origin shift.
    std::vector<HostPrim> rev(pieces.rbegin(), pieces.rend());
    verify_case("t_junction_5piece_rev", rev, 1.0, 4.0, {0.0, 0.0});
    verify_case("t_junction_5piece_rot37", transform_prims(pieces, 37.12345, {0.0, 0.0}),
                1.0, 4.0, {0.0, 0.0});
    const Vec2 sh{-2.13, 1.79};
    verify_case("t_junction_5piece_rot37_shift", transform_prims(pieces, 37.12345, sh),
                1.0, 4.0, sh);
}

void test_eight_triangle_eccentric_rotated_square() {
    // 8 triangles covering [-0.5, 0.5]^2 around eccentric interior vertex O = (0.17, -0.23)
    // and 4 eccentric edge-split points, rotated by 37.12345 deg.
    const Vec2 O{0.17, -0.23};
    const std::vector<Vec2> ring = {
        {-0.5, -0.5},
        {0.11, -0.5},
        {0.5, -0.5},
        {0.5, -0.07},
        {0.5, 0.5},
        {-0.19, 0.5},
        {-0.5, 0.5},
        {-0.5, 0.13},
    };
    std::vector<HostPrim> tris;
    tris.reserve(8);
    for (size_t i = 0; i < ring.size(); ++i) {
        tris.push_back(make_poly({O, ring[i], ring[(i + 1) % ring.size()]}));
    }
    verify_case("tri8_eccentric_axis", tris, 1.0, 4.0, {0.0, 0.0});
    verify_case("tri8_eccentric_rot37", transform_prims(tris, 37.12345, {0.0, 0.0}),
                1.0, 4.0, {0.0, 0.0});

    std::vector<HostPrim> tris_rev(tris.rbegin(), tris.rend());
    const Vec2 sh{2.5, -1.7};
    verify_case("tri8_eccentric_rot37_shift_rev", transform_prims(tris_rev, 37.12345, sh),
                1.0, 4.0, sh);
}

void test_hollow_square_frame_beta1() {
    // Outer [-1, 1]^2 minus inner [-0.5, 0.5]^2 -> exact A = 3, P = 12, C = (0, 0), beta_1 = 1.
    // Variant A: 4 mitered trapezoids (diagonal seams).
    const std::vector<HostPrim> miter = {
        make_poly({{-1.0, -1.0}, {1.0, -1.0}, {0.5, -0.5}, {-0.5, -0.5}}),
        make_poly({{1.0, -1.0}, {1.0, 1.0}, {0.5, 0.5}, {0.5, -0.5}}),
        make_poly({{1.0, 1.0}, {-1.0, 1.0}, {-0.5, 0.5}, {0.5, 0.5}}),
        make_poly({{-1.0, 1.0}, {-1.0, -1.0}, {-0.5, -0.5}, {-0.5, 0.5}}),
    };
    verify_case("hollow_frame_miter", miter, 3.0, 12.0, {0.0, 0.0});
    verify_case("hollow_frame_miter_rot37", transform_prims(miter, 37.12345, {0.0, 0.0}),
                3.0, 12.0, {0.0, 0.0});
    const Vec2 sh{4.1, -3.3};
    verify_case("hollow_frame_miter_rot37_shift", transform_prims(miter, 37.12345, sh),
                3.0, 12.0, sh);

    // Variant B: 4 T-junction rectangles.
    const std::vector<HostPrim> trects = {
        make_rect(-1.0, -1.0, 1.0, -0.5),
        make_rect(-1.0, 0.5, 1.0, 1.0),
        make_rect(-1.0, -0.5, -0.5, 0.5),
        make_rect(0.5, -0.5, 1.0, 0.5),
    };
    verify_case("hollow_frame_trects", trects, 3.0, 12.0, {0.0, 0.0});
    verify_case("hollow_frame_trects_rot37", transform_prims(trects, 37.12345, {0.0, 0.0}),
                3.0, 12.0, {0.0, 0.0});
    verify_case("hollow_frame_trects_rot37_shift", transform_prims(trects, 37.12345, sh),
                3.0, 12.0, sh);
}

void test_duplicate_and_partial_overlap_polygons() {
    // 1. Two identical unit squares (exact same-orientation boundary).
    const HostPrim sq = make_rect(-0.5, -0.5, 0.5, 0.5);
    verify_case("dup_unit_square", {sq, sq}, 1.0, 4.0, {0.0, 0.0});
    verify_case("dup_unit_square_rot37", transform_prims({sq, sq}, 37.12345, {1.2, -0.8}),
                1.0, 4.0, {1.2, -0.8});

    // 2. Two identical + one adjacent (simultaneous same-normal duplicate AND opposite-normal seam).
    const std::vector<HostPrim> dup_plus_adj = {
        make_rect(0.0, 0.0, 1.0, 1.0),
        make_rect(0.0, 0.0, 1.0, 1.0),
        make_rect(1.0, 0.0, 2.0, 1.0),
    };
    verify_case("dup_plus_adjacent", dup_plus_adj, 2.0, 6.0, {1.0, 0.5});

    // 3. Two squares with half-coincident outer edges AND overlapping interiors:
    //    [0, 1]x[0, 1] U [0.5, 1.5]x[0, 1] = [0, 1.5]x[0, 1] -> A = 1.5, P = 5, C = (0.75, 0.5).
    const std::vector<HostPrim> half_ov = {
        make_rect(0.0, 0.0, 1.0, 1.0),
        make_rect(0.5, 0.0, 1.5, 1.0),
    };
    const std::vector<HostPrim> half_ov_rev = {half_ov[1], half_ov[0]};
    verify_case("half_coincident_overlap", half_ov, 1.5, 5.0, {0.75, 0.5});
    verify_case("half_coincident_overlap_rev", half_ov_rev, 1.5, 5.0, {0.75, 0.5});
    verify_case("half_coincident_overlap_rot37",
                transform_prims(half_ov, 37.12345, {-0.4, 0.9}),
                1.5, 5.0, transform_pt({0.75, 0.5}, 37.12345, {-0.4, 0.9}));

    // 4. Contained sub-square sharing two corner edges (both orders).
    const HostPrim small_sq = make_rect(0.0, 0.0, 1.0, 1.0);
    const HostPrim big_sq = make_rect(0.0, 0.0, 2.0, 2.0);
    verify_case("contained_corner_sb", {small_sq, big_sq}, 4.0, 8.0, {1.0, 1.0});
    verify_case("contained_corner_bs", {big_sq, small_sq}, 4.0, 8.0, {1.0, 1.0});

    // 5. Checkerboard corner-kissing squares: touch only at (1, 0), collinear opposite-normal
    //    continuations along y = 0 must NOT cancel.
    const std::vector<HostPrim> checker = {
        make_rect(0.0, 0.0, 1.0, 1.0),
        make_rect(1.0, -1.0, 2.0, 0.0),
    };
    verify_case("checkerboard_kiss", checker, 2.0, 8.0, {1.0, 0.0});
    verify_case("checkerboard_kiss_rot37", transform_prims(checker, 37.12345, {0.0, 0.0}),
                2.0, 8.0, transform_pt({1.0, 0.0}, 37.12345, {0.0, 0.0}));
}

void test_tangent_curved_and_c_ring() {
    // 1. Externally tangent disks: (-1, 0) r=1 and (+1, 0) r=1.
    //    Note: after irrational rotation or 1/sqrt(A) scaling, binary64 rounding can
    //    produce a physical ~1 ULP (~1e-16) circular-cap overlap whose exact perimeter
    //    reduction is 4*r*sqrt(delta/r) = O(sqrt(eps_mach)) ~ 2e-8 (area change ~1e-24).
    const std::vector<HostPrim> tdisks = {
        make_disk_prim(-1.0, 0.0, 1.0),
        make_disk_prim(1.0, 0.0, 1.0),
    };
    verify_case("tangent_disks", tdisks, 2.0 * VX_PI, 4.0 * VX_PI, {0.0, 0.0});
    verify_case("tangent_disks_rot37", transform_prims(tdisks, 37.12345, {0.3, -0.7}),
                2.0 * VX_PI, 4.0 * VX_PI, {0.3, -0.7}, 1e-12, 5e-8, 1e-12);

    // 2. Duplicate disks.
    const HostPrim d0 = make_disk_prim(0.3, -0.2, 1.0);
    verify_case("dup_disks", {d0, d0}, VX_PI, VX_TWO_PI, {0.3, -0.2});

    // 3. Disk externally tangent to exact midpoint of a square edge (both orders + rotated).
    //    Stress-tests boundary_midpoint_inside and knife-edge line_circ tangency!
    const HostPrim d_mid = make_disk_prim(0.5, -1.0, 1.0);
    const HostPrim sq_mid = make_rect(0.0, 0.0, 1.0, 1.0);
    const double exp_a_ds = 1.0 + VX_PI;
    const double exp_p_ds = 4.0 + VX_TWO_PI;
    const Vec2 exp_c_ds{0.5, (1.0 * 0.5 + VX_PI * (-1.0)) / exp_a_ds};
    verify_case("disk_tangent_sq_mid_ds", {d_mid, sq_mid}, exp_a_ds, exp_p_ds, exp_c_ds);
    verify_case("disk_tangent_sq_mid_sd", {sq_mid, d_mid}, exp_a_ds, exp_p_ds, exp_c_ds);
    verify_case("disk_tangent_sq_mid_rot37",
                transform_prims({d_mid, sq_mid}, 37.12345, {0.1, -0.2}),
                exp_a_ds, exp_p_ds, transform_pt(exp_c_ds, 37.12345, {0.1, -0.2}),
                1e-12, 5e-8, 1e-12);

    // 4. Externally tangent capsules:
    //    (a) End-to-end point tangency at origin.
    const std::vector<HostPrim> cap_end = {
        make_capsule_prim({-2.0, 0.0}, {-1.0, 0.0}, 1.0),
        make_capsule_prim({1.0, 0.0}, {2.0, 0.0}, 1.0),
    };
    verify_case("tangent_capsules_end", cap_end, 2.0 * (VX_PI + 2.0), 2.0 * (VX_TWO_PI + 2.0), {0.0, 0.0});
    verify_case("tangent_capsules_end_rot37", transform_prims(cap_end, 37.12345, {0.0, 0.0}),
                2.0 * (VX_PI + 2.0), 2.0 * (VX_TWO_PI + 2.0), {0.0, 0.0}, 1e-12, 5e-8, 1e-12);

    //    (b) Side-to-side tangent capsules sharing straight seam y = 0, x in [-1, 1]
    //        (opposite outward normals -> interior seam cancels on BOTH sides!).
    const std::vector<HostPrim> cap_side = {
        make_capsule_prim({-1.0, -1.0}, {1.0, -1.0}, 1.0),
        make_capsule_prim({-1.0, 1.0}, {1.0, 1.0}, 1.0),
    };
    verify_case("tangent_capsules_side", cap_side,
                2.0 * (VX_PI + 4.0), 4.0 * VX_PI + 4.0, {0.0, 0.0});
    verify_case("tangent_capsules_side_rot37", transform_prims(cap_side, 37.12345, {0.5, -0.4}),
                2.0 * (VX_PI + 4.0), 4.0 * VX_PI + 4.0, {0.5, -0.4}, 1e-12, 5e-8, 1e-12);

    // 5. Externally tangent rounded polygons (spheropolygons, r = 0.25):
    //    (a) Full straight-edge tangent seam at x = 0.25, y in [0, 1].
    const double rr = 0.25;
    const double a_single = 1.0 + 4.0 * rr + VX_PI * rr * rr;
    const double p_single = 4.0 + VX_TWO_PI * rr;
    const std::vector<HostPrim> rp_edge = {
        make_rect(-1.0, 0.0, 0.0, 1.0, rr),
        make_rect(0.5, 0.0, 1.5, 1.0, rr),
    };
    verify_case("tangent_roundpoly_edge", rp_edge,
                2.0 * a_single, 2.0 * p_single - 2.0, {0.25, 0.5});
    verify_case("tangent_roundpoly_edge_rot37",
                transform_prims(rp_edge, 37.12345, {-0.3, 0.6}),
                2.0 * a_single, 2.0 * p_single - 2.0,
                transform_pt({0.25, 0.5}, 37.12345, {-0.3, 0.6}),
                1e-12, 5e-8, 1e-12);

    //    (b) Exact dyadic Pythagorean corner-arc tangency:
    //        dx = 0.75, dy = 1.0 -> dist = 1.25 = 2*r (r = 0.625 exact in binary64!).
    const double rr_pyth = 0.625;
    const double a_pyth = 1.0 + 4.0 * rr_pyth + VX_PI * rr_pyth * rr_pyth;
    const double p_pyth = 4.0 + VX_TWO_PI * rr_pyth;
    const std::vector<HostPrim> rp_corner_exact = {
        make_rect(-1.0, -1.0, 0.0, 0.0, rr_pyth),
        make_rect(0.75, 1.0, 1.75, 2.0, rr_pyth),
    };
    verify_case("tangent_roundpoly_corner_exact", rp_corner_exact,
                2.0 * a_pyth, 2.0 * p_pyth, {0.375, 0.5}, 1e-12, 1e-12, 1e-12, false);

    //    (c) Irrational 45-deg corner-arc tangency (cores separated by 2*r/sqrt(2);
    //        1-ULP binary64 rounding causes exact ~1.49e-8 cap-arc overlap).
    const double d_diag = (2.0 * rr) / std::sqrt(2.0);
    const std::vector<HostPrim> rp_corner = {
        make_rect(-1.0, -1.0, 0.0, 0.0, rr),
        make_rect(d_diag, d_diag, d_diag + 1.0, d_diag + 1.0, rr),
    };
    const Vec2 exp_c_rc{0.5 * d_diag, 0.5 * d_diag};
    verify_case("tangent_roundpoly_corner_diag", rp_corner,
                2.0 * a_single, 2.0 * p_single, exp_c_rc, 1e-12, 5e-8, 1e-12);

    // 6. Overlapping C-ring built-in baseline check (c_ring:2.8:1.005:36 & closed c_ring:2.8:0.0:36).
    const Shape2D cr_open = rsa_voxel::make_builtin_shape("c_ring:2.8:1.005:36");
    check_near("c_ring_open.sizeof", static_cast<double>(sizeof(cr_open)), 26400.0, 0.0);
    check_near("c_ring_open.area", cr_open.area, 1.0, 1e-13);
    check_near("c_ring_open.perim", cr_open.perimeter, 5.9982031982134387, 1e-13);
    check_near("c_ring_open.n_prims", static_cast<double>(cr_open.n_prims), 36.0, 0.0);

    const Shape2D cr_closed = rsa_voxel::make_builtin_shape("c_ring:2.8:0.0:36");
    check_near("c_ring_closed.area", cr_closed.area, 1.0, 1e-13);
    check_near("c_ring_closed.perim", cr_closed.perimeter, 5.9259766787522219, 1e-13);
}

int run_check_json_mode(int argc, char** argv) {
    // Usage: --check-json <shape.voxel.json> <ref_area> <ref_perim> [<area_tol> <perim_tol>]
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s --check-json <voxel.json> <ref_area> <ref_perim> [area_tol] [perim_tol]\n",
                     argv[0]);
        return 2;
    }
    const std::string path = argv[2];
    const double ref_area = std::strtod(argv[3], nullptr);
    const double ref_perim = std::strtod(argv[4], nullptr);
    const double area_tol = (argc >= 6) ? std::strtod(argv[5], nullptr) : 1e-12;
    const double perim_tol = (argc >= 7) ? std::strtod(argv[6], nullptr) : 1e-10;

    const Shape2D sh = rsa_voxel::load_shape_json_file(path);
    const double da = std::abs(sh.area - ref_area);
    const double dp = std::abs(sh.perimeter - ref_perim);
    std::printf("JSON_CHECK id=%s n_prims=%d area=%.17g ref_area=%.17g dA=%.3e perim=%.17g ref_perim=%.17g dP=%.3e r_max=%.12f r_in=%.12f\n",
                sh.name, sh.n_prims, sh.area, ref_area, da, sh.perimeter, ref_perim, dp, sh.r_max, sh.r_in);
    if (!std::isfinite(sh.area) || !std::isfinite(sh.perimeter) || da > area_tol || dp > perim_tol) {
        std::fprintf(stderr, "FAIL [JSON_CHECK %s]: dA=%.3e (tol=%.3e) dP=%.3e (tol=%.3e)\n",
                     sh.name, da, area_tol, dp, perim_tol);
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--check-json") == 0) {
            return run_check_json_mode(argc, argv);
        }
        test_bisected_unit_square();
        test_open_slot();
        test_five_piece_t_junction_square();
        test_eight_triangle_eccentric_rotated_square();
        test_hollow_square_frame_beta1();
        test_duplicate_and_partial_overlap_polygons();
        test_tangent_curved_and_c_ring();

        std::printf("test_union_moments_seams: passed=%d failed=%d\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
}
