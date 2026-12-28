#!/usr/bin/env python3
"""Independent FLINT/Arb (256-bit ball arithmetic) & Exact-Rational Rigor Auditor.

Explicitly separates STRICT MATHEMATICAL PROOFS (FLINT/Arb 256-bit ball enclosures
and exact rational Fraction topology/SAT) from binary64 floating-point checks:

  1. Audits every primitive in include/rsa_fourier_collision.hpp (rsa_fourier::iv)
     against FLINT/Arb 256-bit ball arithmetic across adversarial corner cases.
  2. Proves exact point-set equality of include/rsa_input.hpp convex decompositions
     in exact rational (Fraction) arithmetic: strict convexity, exact area identity,
     oriented half-edge boundary cancellation, and pairwise interior disjointness.
  3. Proves and generates/verifies tests/geometry_collision_fixture.json covering
     near-tangency, containment, narrow concave pockets, high-frequency traps,
     continuous-vs-polygon verdict separation, 3D voxel exclusion, and symmetry gates.
  4. Cross-checks the C++ implementations (rsa_fourier_collision.hpp, rsa_input.hpp,
     atlas.hpp) against every proven case in the fixture.

Run in a Python environment with python-flint installed:
  python3 tests/verify_arb_rigor.py
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import heapq
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import flint
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "geometry_collision_fixture.json"
CXX = "g++"
CXXFLAGS = [
    "-std=c++20",
    "-fopenmp",
    "-O3",
    "-march=native",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-fast-math",
    "-ffp-contract=off",
    f"-I{ROOT}",
]

# 256-bit (~77 decimal digits) rigorous FLINT/Arb ball precision
ctx.prec = 256


# =============================================================================
# 1. FLINT/Arb 256-bit Strict Ball Arithmetic Helpers
# =============================================================================

def arb_from_exact_f64(x: float) -> arb:
    """Convert a binary64 float to its EXACT dyadic rational Arb ball (zero width)."""
    fr = Fraction(x)
    return arb(fr.numerator) / arb(fr.denominator)


def arb_interval(lo: float, hi: float) -> arb:
    """Build an Arb ball strictly enclosing [lo, hi] for exact binary64 endpoints."""
    a = arb_from_exact_f64(lo)
    b = arb_from_exact_f64(hi)
    mid = (a + b) / 2
    rad = (b - a) / 2
    # Add tiny margin if midpoint/radius rounded at 256 bits (arb tracks error automatically)
    return arb(mid.mid(), abs(rad).upper() + mid.rad())


def arb_contains_ball(iv_lo: float, iv_hi: float, exact_ball: arb) -> bool:
    """Return True iff the exact Arb ball lies strictly inside [iv_lo, iv_hi]."""
    lo_a = arb_from_exact_f64(iv_lo)
    hi_a = arb_from_exact_f64(iv_hi)
    # exact_ball.lower() and exact_ball.upper() are guaranteed lower/upper bounds of the ball
    return bool(lo_a <= exact_ball.lower() and exact_ball.upper() <= hi_a)


def arb_polar_shape(a0: float, modes: list[tuple[int, float, float]], normalize_area: bool = True):
    """Exact 256-bit Arb representation of r(phi) = a0 + sum(a_k cos k*phi + b_k sin k*phi).

    NOTE: To compare the EXACT same mathematical curve that C++ PolarFourierShape holds
    (whose stored binary64 coefficients were scaled once at construction), we also provide
    arb_polar_from_f64_coeffs taking the exact stored binary64 (a0, modes).
    """
    a0_a = arb_from_exact_f64(a0)
    ms_a = [(k, arb_from_exact_f64(a), arb_from_exact_f64(b)) for k, a, b in modes]
    if normalize_area:
        s = arb(0)
        for _, a, b in ms_a:
            s += a * a + b * b
        area = arb.pi() * (a0_a * a0_a + s / 2)
        sc = arb(1) / area.sqrt()
        a0_a = a0_a * sc
        ms_a = [(k, a * sc, b * sc) for k, a, b in ms_a]
    return a0_a, ms_a


def arb_eval_r_dr(a0: arb, modes: list[tuple[int, arb, arb]], phi: arb) -> tuple[arb, arb]:
    r = a0
    dr = arb(0)
    for k, a, b in modes:
        ang = phi * k
        c = ang.cos()
        s = ang.sin()
        r = r + a * c + b * s
        dr = dr + k * (-a * s + b * c)
    return r, dr


def arb_atan2_ball(y: arb, x: arb) -> arb:
    """Rigorous Arb atan2 over an Arb ball box (x, y) not containing (0, 0).

    When x < 0 and 0 in y, shifts continuously to (pi/2, 3*pi/2) via pi + atan2(-y, -x).
    """
    if x.lower() > 0 or y.lower() > 0 or y.upper() < 0:
        return arb.atan2(y, x)
    if x.upper() < 0:
        # (-x) > 0 strictly, so atan2(-y, -x) is analytic in (-pi/2, pi/2)
        return arb.pi() + arb.atan2(-y, -x)
    raise ValueError("origin inside (x, y) ball")


def arb_r_bounds(a0: arb, modes: list[tuple[int, arb, arb]]) -> tuple[arb, arb]:
    """Certified [r_min, r_max] enclosures via Arb ball subdivision on [0, 2*pi]."""
    max_k = max((k for k, _, _ in modes), default=1)
    n_bins = max(32, 8 * max_k)
    two_pi = 2 * arb.pi()
    h = two_pi / n_bins
    rmin_lo = arb(1e300)
    rmin_hi = arb(1e300)
    rmax_lo = arb(-1e300)
    rmax_hi = arb(-1e300)
    # 2-pass adaptive refinement on [0, 2*pi]
    segs = [(i * h, (i + 1) * h) for i in range(n_bins)]
    for _ in range(4):
        new_segs = []
        rmin_hi = arb(1e300)
        rmax_lo = arb(-1e300)
        vals = []
        for a, b in segs:
            mid = (a + b) / 2
            rad = (b - a) / 2
            dom = arb(mid.mid(), abs(rad).upper() + mid.rad())
            rv, _ = arb_eval_r_dr(a0, modes, dom)
            rm, _ = arb_eval_r_dr(a0, modes, mid)
            vals.append((a, b, rv))
            if rm.upper() < rmin_hi:
                rmin_hi = rm.upper()
            if rm.lower() > rmax_lo:
                rmax_lo = rm.lower()
        rmin_lo = min(v[2].lower() for v in vals)
        rmax_hi = max(v[2].upper() for v in vals)
        for a, b, rv in vals:
            if rv.lower() <= rmin_hi or rv.upper() >= rmax_lo:
                m = (a + b) / 2
                new_segs.append((a, m))
                new_segs.append((m, b))
        segs = new_segs or segs
    return arb_interval(float(rmin_lo.lower()), float(rmin_hi.upper())), arb_interval(float(rmax_lo.lower()), float(rmax_hi.upper()))


def arb_prove_pair_collision(
    s1_a0: arb,
    s1_modes: list[tuple[int, arb, arb]],
    q1: tuple[float, float, float],
    s2_a0: arb,
    s2_modes: list[tuple[int, arb, arb]],
    q2: tuple[float, float, float],
    max_iters: int = 8000,
    width_stop: float = 1e-35,
) -> dict:
    """RIGOROUS FLINT/Arb 256-bit proof of Overlap / Disjoint / Undecided for continuous polar Fourier pair.

    Zero point-sampling assumptions: Disjoint is ONLY returned when the union of Arb balls
    covering [0, 2*pi] is certified strictly < 0 AND both centers are certified outside.
    """
    x1, y1, t1 = (arb_from_exact_f64(v) for v in q1)
    x2, y2, t2 = (arb_from_exact_f64(v) for v in q2)
    c1, s1 = t1.cos(), t1.sin()
    ddx, ddy = x2 - x1, y2 - y1
    c2x = c1 * ddx + s1 * ddy
    c2y = c1 * ddy - s1 * ddx
    dtheta = t2 - t1
    D = (c2x * c2x + c2y * c2y).sqrt()

    rmin1, rmax1 = arb_r_bounds(s1_a0, s1_modes)
    rmin2, rmax2 = arb_r_bounds(s2_a0, s2_modes)

    if D.lower() >= (rmax1 + rmax2).upper():
        return {"verdict": "Disjoint", "stage": "arb_outer_disk", "max_f_hi": float((rmax1 + rmax2 - D).upper())}
    if D.upper() < (rmin1 + rmin2).lower():
        return {"verdict": "Overlap", "stage": "arb_inner_disk", "margin_lo": float((rmin1 + rmin2 - D).lower())}

    # Check center containment
    if D.upper() == 0:
        return {"verdict": "Overlap", "stage": "arb_concentric", "margin_lo": float(rmin2.lower())}
    if not (c2x.contains(0) and c2y.contains(0)):
        alpha = arb_atan2_ball(c2y, c2x)
        r1a, _ = arb_eval_r_dr(s1_a0, s1_modes, alpha)
        if (r1a - D).lower() > 0:
            return {"verdict": "Overlap", "stage": "arb_c2_in_P1", "margin_lo": float((r1a - D).lower())}
        r2b, _ = arb_eval_r_dr(s2_a0, s2_modes, alpha + arb.pi() - dtheta)
        if (r2b - D).lower() > 0:
            return {"verdict": "Overlap", "stage": "arb_c1_in_P2", "margin_lo": float((r2b - D).lower())}
        if (r1a + r2b - D).lower() > 0:
            return {
                "verdict": "Overlap",
                "stage": "arb_center_ray",
                "witness_phi": float(alpha.mid()),
                "margin_lo": float((r1a + r2b - D).lower()),
            }

    def eval_f_ball(dom: arb) -> tuple[str, arb, arb]:
        r1, dr1 = arb_eval_r_dr(s1_a0, s1_modes, dom)
        c, s = dom.cos(), dom.sin()
        gx, gy = r1 * c, r1 * s
        dx, dy = gx - c2x, gy - c2y
        d2 = dx * dx + dy * dy
        d = d2.sqrt()
        if d.lower() >= rmax2.upper():
            return "PRUNED", rmax2 - d, arb(0)
        if d.upper() < rmin2.lower():
            return "OVERLAP", rmin2 - d, arb(0)
        if dx.contains(0) and dy.contains(0):
            return "ORIGIN", arb(0, float(rmax2.upper())), arb(0)
        psi2 = arb_atan2_ball(dy, dx) - dtheta
        r2, dr2 = arb_eval_r_dr(s2_a0, s2_modes, psi2)
        f_dir = r2 - d
        gpx = dr1 * c - r1 * s
        gpy = dr1 * s + r1 * c
        df = dr2 * ((dx * gpy - dy * gpx) / d2) - (dx * gpx + dy * gpy) / d
        # Mean-value refinement around exact midpoint of dom
        pm = arb(dom.mid())
        r1m, _ = arb_eval_r_dr(s1_a0, s1_modes, pm)
        cm, sm = pm.cos(), pm.sin()
        dxm, dym = r1m * cm - c2x, r1m * sm - c2y
        dm = (dxm * dxm + dym * dym).sqrt()
        if dm.upper() < rmin2.lower():
            return "OVERLAP", rmin2 - dm, df
        if not (dxm.contains(0) and dym.contains(0)):
            r2m, _ = arb_eval_r_dr(s2_a0, s2_modes, arb_atan2_ball(dym, dxm) - dtheta)
            fm = r2m - dm
            if fm.lower() > 0:
                return "OVERLAP", fm, df
            dphi = dom - pm
            f_mv = fm + dphi * df
            # Intersect f_dir and f_mv tightly
            lo = max(f_dir.lower(), f_mv.lower())
            hi = min(f_dir.upper(), f_mv.upper())
            if lo <= hi:
                f_val = arb((lo + hi) / 2, (hi - lo) / 2 + arb(1e-70))
                return "EVAL", f_val, df
        return "EVAL", f_dir, df

    # Partition [0, 2*pi] completely with zero gaps
    max_k = max([1] + [k for k, _, _ in s1_modes] + [k for k, _, _ in s2_modes])
    init_bins = max(16, 4 * max_k + 8)
    two_pi = 2 * arb.pi()
    h = two_pi / init_bins
    heap: list[tuple[float, int, arb, arb, arb]] = []
    uid = 0
    best_lo = -1e300
    best_phi = 0.0
    max_pruned_hi = -1e300

    def push_seg(a: arb, b: arb):
        nonlocal uid, best_lo, best_phi, max_pruned_hi
        mid = (a + b) / 2
        rad = (b - a) / 2
        dom = arb(mid.mid(), abs(rad).upper() + mid.rad())
        st, fv, df = eval_f_ball(dom)
        if st == "PRUNED":
            max_pruned_hi = max(max_pruned_hi, float(fv.upper()))
            return None
        if st == "OVERLAP" or fv.lower() > 0:
            return {
                "verdict": "Overlap",
                "stage": "arb_bnb_overlap",
                "witness_phi": float(mid.mid()),
                "margin_lo": float(fv.lower()),
            }
        if fv.upper() < 0:
            max_pruned_hi = max(max_pruned_hi, float(fv.upper()))
            return None
        # Evaluate midpoint for best_lo
        st_m, fm, _ = eval_f_ball(arb(mid.mid()))
        if st_m == "OVERLAP" or fm.lower() > 0:
            return {
                "verdict": "Overlap",
                "stage": "arb_bnb_midpoint",
                "witness_phi": float(mid.mid()),
                "margin_lo": float(fm.lower()),
            }
        if float(fm.lower()) > best_lo:
            best_lo = float(fm.lower())
            best_phi = float(mid.mid())
        # Monotonicity pruning if df strictly excludes 0
        if st == "EVAL" and (df.lower() > 0 or df.upper() < 0):
            s_a, fa, _ = eval_f_ball(arb(a.mid()))
            s_b, fb, _ = eval_f_ball(arb(b.mid()))
            if s_a == "OVERLAP" or fa.lower() > 0:
                return {"verdict": "Overlap", "stage": "arb_bnb_ep", "witness_phi": float(a.mid()), "margin_lo": float(fa.lower())}
            if s_b == "OVERLAP" or fb.lower() > 0:
                return {"verdict": "Overlap", "stage": "arb_bnb_ep", "witness_phi": float(b.mid()), "margin_lo": float(fb.lower())}
            if fa.upper() < 0 and fb.upper() < 0:
                max_pruned_hi = max(max_pruned_hi, float(max(fa.upper(), fb.upper())))
                return None
        uid += 1
        heapq.heappush(heap, (-float(fv.upper()), uid, a, b, fv))
        return None

    for i in range(init_bins):
        res = push_seg(i * h, (i + 1) * h)
        if res is not None:
            return res

    for _ in range(max_iters):
        if not heap:
            return {
                "verdict": "Disjoint",
                "stage": "arb_bnb_disjoint",
                "max_f_lo": best_lo,
                "max_f_hi": max_pruned_hi,
                "best_phi": best_phi,
            }
        neg_hi, _, a, b, fv = heapq.heappop(heap)
        if -neg_hi < 0:
            max_pruned_hi = max(max_pruned_hi, -neg_hi)
            continue
        if float((b - a).upper()) <= width_stop:
            return {
                "verdict": "Undecided",
                "stage": "arb_bnb_tangent",
                "max_f_lo": best_lo,
                "max_f_hi": -neg_hi,
                "best_phi": best_phi,
            }
        m = (a + b) / 2
        for ca, cb in ((a, m), (m, b)):
            res = push_seg(ca, cb)
            if res is not None:
                return res

    top_hi = -heap[0][0] if heap else max_pruned_hi
    return {"verdict": "Undecided", "stage": "arb_bnb_budget", "max_f_lo": best_lo, "max_f_hi": top_hi, "best_phi": best_phi}


def arb_find_exact_kiss_f64(
    s1_a0: arb,
    s1_modes: list[tuple[int, arb, arb]],
    t1: float,
    s2_a0: arb,
    s2_modes: list[tuple[int, arb, arb]],
    t2: float,
    alpha: float,
) -> float:
    """Find kissing distance D* along bearing alpha to full binary64 precision using Arb proofs."""
    rmin1, rmax1 = arb_r_bounds(s1_a0, s1_modes)
    rmin2, rmax2 = arb_r_bounds(s2_a0, s2_modes)
    lo = max(0.0, float((rmin1 + rmin2).lower()) - 0.05)
    hi = float((rmax1 + rmax2).upper()) + 0.05
    ca, sa = math.cos(alpha), math.sin(alpha)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        res = arb_prove_pair_collision(s1_a0, s1_modes, (0.0, 0.0, t1), s2_a0, s2_modes, (mid * ca, mid * sa, t2), max_iters=1500, width_stop=1e-18)
        if res["verdict"] == "Overlap":
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# 2. Exact Rational (Fraction) Polygon & Convex Decomposition Proof Engine
# =============================================================================

def frac_cross(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction], c: tuple[Fraction, Fraction]) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def frac_poly_area2(vs: list[tuple[Fraction, Fraction]]) -> Fraction:
    s = Fraction(0)
    n = len(vs)
    for i in range(n):
        x0, y0 = vs[i]
        x1, y1 = vs[(i + 1) % n]
        s += x0 * y1 - y0 * x1
    return s


def frac_strictly_convex_ccw(vs: list[tuple[Fraction, Fraction]]) -> bool:
    n = len(vs)
    if n < 3:
        return False
    for i in range(n):
        a, b = vs[i], vs[(i + 1) % n]
        for k in range(n):
            if k != i and k != (i + 1) % n:
                if frac_cross(a, b, vs[k]) <= 0:
                    return False
    return True


def frac_convex_interiors_overlap(p1: list[tuple[Fraction, Fraction]], p2: list[tuple[Fraction, Fraction]]) -> bool:
    """EXACT rational SAT theorem for strictly convex CCW polygons (open interior intersection)."""
    for poly in (p1, p2):
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            # Outward normal is (dy, -dx). Separating line exists iff every vertex of other poly
            # has cross(a, b, v) <= 0 (lies on or to the right of CCW edge a->b).
            other = p2 if poly is p1 else p1
            if all(frac_cross(a, b, v) <= 0 for v in other):
                return False
    return True


def prove_decomposition_exact_rational(
    raw_verts_f64: list[list[float]],
    pieces_f64: list[list[list[float]]],
) -> dict:
    """100% computer-checked EXACT rational proof that union(pieces) == input simple polygon."""
    raw = [(Fraction(x), Fraction(y)) for x, y in raw_verts_f64]
    pieces = [[(Fraction(x), Fraction(y)) for x, y in pc] for pc in pieces_f64]

    # 1. Every piece strictly convex CCW in exact Fraction arithmetic
    for idx, pc in enumerate(pieces):
        assert frac_strictly_convex_ccw(pc), f"piece {idx} failed exact rational strict convexity"

    # 2. Exact rational area identity (0 discrepancy!)
    raw_a2 = frac_poly_area2(raw)
    assert raw_a2 > 0
    sum_a2 = sum(frac_poly_area2(pc) for pc in pieces)
    assert sum_a2 == raw_a2, f"exact rational area mismatch: {sum_a2 - raw_a2}"

    # 3. Pairwise piece interiors strictly disjoint in exact Fraction SAT
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            assert not frac_convex_interiors_overlap(pieces[i], pieces[j]), f"pieces {i} and {j} overlap!"

    # 4. Exact oriented half-edge topological boundary cancellation
    edges: Counter[tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]] = Counter()
    for pc in pieces:
        m = len(pc)
        for i in range(m):
            u, v = pc[i], pc[(i + 1) % m]
            if edges[(v, u)] > 0:
                edges[(v, u)] -= 1
                if edges[(v, u)] == 0:
                    del edges[(v, u)]
            else:
                edges[(u, v)] += 1

    expected_edges: Counter = Counter()
    n = len(raw)
    for i in range(n):
        expected_edges[(raw[i], raw[(i + 1) % n])] += 1

    assert edges == expected_edges, (
        f"boundary half-edge mismatch! extra={edges - expected_edges}, missing={expected_edges - edges}"
    )
    return {
        "n_pieces": len(pieces),
        "exact_area_diff": "0",
        "exact_boundary_edges_matched": n,
        "pairwise_interior_overlaps": 0,
    }


def arb_convex_union_overlap(
    pieces: list[list[list[float]]],
    q1: tuple[float, float, float],
    q2: tuple[float, float, float],
) -> str:
    """RIGOROUS FLINT/Arb 256-bit SAT test for a union of strictly convex CCW polygons."""
    # First normalize union area using exact Fraction moments on raw pieces (matching Atlas!),
    # assuming caller passes already-normalized pieces OR exact binary64 pieces as solved.
    def transform_piece(pc, q):
        qx, qy, qt = (arb_from_exact_f64(v) for v in q)
        ct, st = qt.cos(), qt.sin()
        out = []
        for vx, vy in pc:
            ax, ay = arb_from_exact_f64(vx), arb_from_exact_f64(vy)
            out.append((qx + ct * ax - st * ay, qy + st * ax + ct * ay))
        return out

    t1 = [transform_piece(pc, q1) for pc in pieces]
    t2 = [transform_piece(pc, q2) for pc in pieces]

    def sat_pair(a, b) -> str:
        # Returns "Disjoint" if a strict separating axis exists; "Overlap" if every axis fails strictly; else "Undecided"
        undecided = False
        for poly, other in ((a, b), (b, a)):
            m = len(poly)
            for i in range(m):
                p0, p1 = poly[i], poly[(i + 1) % m]
                ex, ey = p1[0] - p0[0], p1[1] - p0[1]
                # Cross product (p1-p0) x (v-p0) <= 0 for all v in other => separated
                all_le = True
                any_gt = False
                for vx, vy in other:
                    cr = ex * (vy - p0[1]) - ey * (vx - p0[0])
                    if cr.lower() > 0:
                        any_gt = True
                        all_le = False
                        break
                    if not (cr.upper() <= 0):
                        all_le = False
                if all_le:
                    return "Disjoint"
                if not any_gt:
                    undecided = True
        return "Undecided" if undecided else "Overlap"

    any_undecided = False
    for a in t1:
        for b in t2:
            st = sat_pair(a, b)
            if st == "Overlap":
                return "Overlap"
            if st == "Undecided":
                any_undecided = True
    return "Undecided" if any_undecided else "Disjoint"


# =============================================================================
# Interval tests for rsa_fourier::iv primitives
# =============================================================================

def audit_cpp_interval_primitives(td: Path):
    code = r'''
#include "include/rsa_fourier_collision.hpp"
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <vector>
using namespace rsa_fourier;

void emit(const char* op, double a0, double a1, double b0, double b1, Iv r) {
    std::printf("%s %.17g %.17g %.17g %.17g %.17g %.17g\n", op, a0, a1, b0, b1, r.lo, r.hi);
}

int main() {
    emit("pi", 0, 0, 0, 0, kPiIv);
    emit("halfpi", 0, 0, 0, 0, kHalfPiIv);
    emit("twopi", 0, 0, 0, 0, kTwoPiIv);

    // Adversarial angles for cos_iv & sin_iv
    std::vector<Iv> angs = {
        {0.0, 0.0}, {-0.0, 0.0}, {-1e-16, 1e-16}, {kHalfPiLo, kHalfPiLo}, {kHalfPiHi, kHalfPiHi},
        {kPiLo, kPiLo}, {kPiHi, kPiHi}, {kTwoPiLo, kTwoPiLo}, {kTwoPiHi, kTwoPiHi},
        {kPiLo - 1e-15, kPiHi + 1e-15}, {3.0 * kPiLo - 1e-14, 3.0 * kPiHi + 1e-14},
        {-100.0, -99.5}, {12345.6, 12345.6001}, {-1e6, -1e6 + 0.01}, {1e8, 1e8 + 1e-5},
        {0.3, 4.9}, {-2.1, 3.8}, {1.57, 1.58}, {4.71, 4.72}
    };
    for (int k = -40; k <= 40; ++k) {
        double c = k * 0.37192837465;
        angs.push_back({c, c});
        angs.push_back({c - 1e-12, c + 1e-12});
        angs.push_back({c - 0.13, c + 0.27});
    }
    for (Iv a : angs) {
        emit("cos", a.lo, a.hi, 0, 0, iv::cos_iv(a));
        emit("sin", a.lo, a.hi, 0, 0, iv::sin_iv(a));
    }

    // Adversarial rectangles for atan2_iv (excluding origin)
    std::vector<std::pair<Iv, Iv>> rects = {
        {{-1.0, -0.5}, {-1e-17, 1e-17}},
        {{-1.0, -0.5}, {-0.0, 1e-15}},
        {{-1.0, -0.5}, {-1e-15, -0.0}},
        {{-1.0, -0.5}, {-0.2, 0.3}},
        {{0.5, 1.0}, {-0.2, 0.3}},
        {{-0.4, 0.7}, {0.1, 0.9}},
        {{-0.4, 0.7}, {-0.9, -0.1}},
        {{-1e-12, -1e-13}, {-1e-15, 1e-15}},
        {{-2.0, -1.0}, {0.0, 0.0}},
        {{1e-300, 2e-300}, {-1e-300, 1e-300}},
    };
    for (auto [x, y] : rects) {
        emit("atan2", x.lo, x.hi, y.lo, y.hi, iv::atan2_iv(y, x));
    }

    // Arithmetic ops
    std::vector<Iv> xs = {{-3.7, -1.2}, {-0.5, 0.8}, {1e-15, 1e-14}, {1e12, 1e12 + 1.0}, {0.0, 0.0}};
    std::vector<Iv> ys = {{0.1, 2.3}, {-4.1, -0.2}, {1e-12, 2e-12}};
    for (Iv x : xs) {
        emit("sqr", x.lo, x.hi, 0, 0, iv::sqr(x));
        if (x.lo >= 0.0) emit("sqrt", x.lo, x.hi, 0, 0, iv::sqrt_iv(x));
        for (Iv y : ys) {
            emit("add", x.lo, x.hi, y.lo, y.hi, iv::add(x, y));
            emit("sub", x.lo, x.hi, y.lo, y.hi, iv::sub(x, y));
            emit("mul", x.lo, x.hi, y.lo, y.hi, iv::mul(x, y));
            emit("div", x.lo, x.hi, y.lo, y.hi, iv::div(x, y));
        }
    }
    return 0;
}
'''
    src = td / "audit_iv.cpp"
    exe = td / "audit_iv"
    src.write_text(code)
    subprocess.check_call([CXX, *CXXFLAGS, str(src), "-o", str(exe)])
    lines = subprocess.check_output([str(exe)], text=True).splitlines()

    checked = 0
    for ln in lines:
        toks = ln.split()
        op = toks[0]
        a0, a1, b0, b1, rlo, rhi = (float(x) for x in toks[1:])
        assert rlo <= rhi, f"{op}: inverted interval [{rlo}, {rhi}]"
        if op == "pi":
            exact_lo, exact_hi = arb.pi().lower(), arb.pi().upper()
        elif op == "halfpi":
            v = arb.pi() / 2
            exact_lo, exact_hi = v.lower(), v.upper()
        elif op == "twopi":
            v = 2 * arb.pi()
            exact_lo, exact_hi = v.lower(), v.upper()
        elif op == "cos":
            ea, eb = arb_from_exact_f64(a0), arb_from_exact_f64(a1)
            ca, cb = ea.cos(), eb.cos()
            exact_lo = min(ca.lower(), cb.lower())
            exact_hi = max(ca.upper(), cb.upper())
            # Exact image extrema at m * pi inside [ea, eb]
            m0 = int(math.floor(a0 / math.pi)) - 1
            m1 = int(math.ceil(a1 / math.pi)) + 1
            if m1 - m0 > 10:
                exact_lo, exact_hi = arb(-1), arb(1)
            else:
                for m in range(m0, m1 + 1):
                    pt = arb.pi() * m
                    if ea <= pt and pt <= eb:
                        if m % 2 == 0:
                            exact_hi = arb(1)
                        else:
                            exact_lo = arb(-1)
        elif op == "sin":
            ea, eb = arb_from_exact_f64(a0), arb_from_exact_f64(a1)
            sa, sb = ea.sin(), eb.sin()
            exact_lo = min(sa.lower(), sb.lower())
            exact_hi = max(sa.upper(), sb.upper())
            m0 = int(math.floor(a0 / (math.pi / 2))) - 1
            m1 = int(math.ceil(a1 / (math.pi / 2))) + 1
            if m1 - m0 > 20:
                exact_lo, exact_hi = arb(-1), arb(1)
            else:
                for m in range(m0, m1 + 1):
                    if m % 2 == 0:
                        continue
                    pt = (arb.pi() / 2) * m
                    if ea <= pt and pt <= eb:
                        if m % 4 == 1:
                            exact_hi = arb(1)
                        else:
                            exact_lo = arb(-1)
        elif op == "atan2":
            # Exact image over non-origin rectangle equals hull of exact 4 corners
            shift_neg = (a1 < 0.0 and b0 <= 0.0 and b1 >= 0.0)
            vals = []
            for cx in (a0, a1):
                for cy in (b0, b1):
                    ex, ey = arb_from_exact_f64(cx), arb_from_exact_f64(cy)
                    if shift_neg:
                        av = arb.pi() + arb.atan2(-ey, -ex)
                    else:
                        av = arb.atan2(ey, ex)
                    vals.append(av)
            exact_lo = min(v.lower() for v in vals)
            exact_hi = max(v.upper() for v in vals)
        elif op == "sqr":
            ea, eb = arb_from_exact_f64(a0), arb_from_exact_f64(a1)
            s0, s1 = ea * ea, eb * eb
            exact_lo = arb(0) if (a0 <= 0.0 <= a1) else min(s0.lower(), s1.lower())
            exact_hi = max(s0.upper(), s1.upper())
        elif op == "sqrt":
            ea, eb = arb_from_exact_f64(a0), arb_from_exact_f64(a1)
            exact_lo = ea.sqrt().lower()
            exact_hi = eb.sqrt().upper()
        elif op == "add":
            exact_lo = (arb_from_exact_f64(a0) + arb_from_exact_f64(b0)).lower()
            exact_hi = (arb_from_exact_f64(a1) + arb_from_exact_f64(b1)).upper()
        elif op == "sub":
            exact_lo = (arb_from_exact_f64(a0) - arb_from_exact_f64(b1)).lower()
            exact_hi = (arb_from_exact_f64(a1) - arb_from_exact_f64(b0)).upper()
        elif op == "mul":
            prods = [arb_from_exact_f64(x) * arb_from_exact_f64(y) for x in (a0, a1) for y in (b0, b1)]
            exact_lo = min(p.lower() for p in prods)
            exact_hi = max(p.upper() for p in prods)
        elif op == "div":
            quots = [arb_from_exact_f64(x) / arb_from_exact_f64(y) for x in (a0, a1) for y in (b0, b1)]
            exact_lo = min(q.lower() for q in quots)
            exact_hi = max(q.upper() for q in quots)
        else:
            raise AssertionError(op)

        assert arb_from_exact_f64(rlo) <= exact_lo and exact_hi <= arb_from_exact_f64(rhi), (
            f"{op}([{a0},{a1}],[{b0},{b1}]) C++ [{rlo},{rhi}] missed exact Arb [{exact_lo},{exact_hi}]"
        )
        checked += 1
    print(f"[FLINT/Arb 256-bit] {checked} interval enclosure checks passed")
    return checked


# =============================================================================
# Rational checks for convex decomposition and symmetry
# =============================================================================

def audit_cpp_decompositions_and_symmetry(td: Path) -> dict:
    code = r'''
#include "include/rsa_atlas.hpp"
#include "include/rsa_input.hpp"
#include "include/rsa_particles.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace rsa_input;

void dump_verts(const std::vector<Vec2>& vs) {
    std::cout << "[";
    for (size_t i = 0; i < vs.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "[" << vs[i].x << "," << vs[i].y << "]";
    }
    std::cout << "]";
}

void dump_case(const std::string& name, const std::vector<Vec2>& raw, const ParticleGeometry& g) {
    std::cout << "{\"name\":\"" << name << "\",\"dyadic_sym\":" << g.verified_dyadic_symmetry
              << ",\"cont_sym\":" << g.verified_continuous_symmetry
              << ",\"is_convex\":" << (g.is_convex ? "true" : "false")
              << ",\"raw\":";
    dump_verts(raw);
    std::cout << ",\"pieces\":[";
    if (g.kind == GeometryKind::Polygon) {
        dump_verts(g.vertices);
    } else {
        for (size_t i = 0; i < g.primitives.size(); ++i) {
            if (i) std::cout << ",";
            dump_verts(g.primitives[i].vertices);
        }
    }
    std::cout << "]}\n";
}

int main() {
    std::cout << std::setprecision(17);

    // 1. f4 concave N=32, 64, 128
    for (int n : {32, 64, 128}) {
        auto g = from_polar_fourier("f4_" + std::to_string(n), 1.0, {{4, 0.09, 0.0}}, n, CurveTarget::Polygon);
        std::vector<Vec2> raw;
        const double h = kTwoPi / n;
        const int q = n / 4;
        for (int j = 0; j < n; ++j) {
            const double phi = (j % q) * h;
            const double r = 1.0 + 0.09 * std::cos(4.0 * phi);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            for (int r0 = 0; r0 < j / q; ++r0) v = {-v.y, v.x};
            raw.push_back(v);
        }
        dump_case("f4_" + std::to_string(n), raw, g);
    }

    // 2. Nonconvex peanut (from_polar_fourier C2)
    {
        auto g = from_polar_fourier("peanut48", 1.0, {{2, 0.35, 0.0}}, 48, CurveTarget::Polygon);
        std::vector<Vec2> raw;
        const double h = kTwoPi / 48;
        for (int j = 0; j < 48; ++j) {
            const double phi = (j % 24) * h;
            const double r = 1.0 + 0.35 * std::cos(2.0 * phi);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            if (j >= 24) v = {-v.x, -v.y};
            raw.push_back(v);
        }
        dump_case("peanut48", raw, g);
    }

    // 3. Nonconvex dart (1 reflex vertex -> Hertel-Mehlhorn 2 triangles)
    {
        std::vector<Vec2> raw = {{0, 0}, {3, 0}, {1, 0.8}, {0, 2}};
        auto g = from_polygon("dart", raw);
        dump_case("dart", raw, g);
    }

    // 4. Non-star-shaped C-channel polygon (centroid outside -> ear-clip + Hertel-Mehlhorn)
    {
        std::vector<Vec2> raw = {{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 3}, {4, 3}, {4, 4}, {0, 4}};
        auto g = from_polygon("c_channel", raw);
        dump_case("c_channel", raw, g);
    }

    // 5. Duplicate-mode cancellation + disk zero-mode regression checks
    {
        auto g_dup = from_polar_fourier("dup_cancel", 1.0, {{4, 0.09, 0.0}, {1, 0.25, 0.0}, {1, -0.25, 0.0}}, 32);
        auto g_disk = from_polar_fourier("disk64", 1.0, {}, 64);
        auto g_pert = from_polar_fourier("f4_pert_1e11", 1.0, {{4, 0.09, 0.0}, {1, 1e-11, 0.0}}, 32);
        auto g_c3 = from_polar_fourier("c3_36", 1.0, {{3, 0.14, 0.0}}, 36);
        auto sh_pert_atlas = to_atlas_shape_folded(g_pert);
        auto sh_c3_atlas = to_atlas_shape_folded(g_c3);
        // Check exact zero-tolerance symmetry in particles core on 5e-10 pert & exact C4
        auto g_cvx_pert = from_polar_fourier("f4_cvx_pert_5e10", 1.0, {{4, 0.04, 0.0}, {1, 5e-10, 0.0}}, 32);
        auto sh_particles_pert = to_particles_shape(g_cvx_pert);
        auto g_f8_exact = from_polar_fourier("f8_exact_32", 1.0, {{8, 0.01, 0.0}}, 32);
        auto sh_particles_f8_def = to_particles_shape(g_f8_exact);
        auto sh_particles_f8_fold = to_particles_shape_folded(g_f8_exact);
        int pert_explicit_throws = 0;
        try { (void)to_particles_shape(g_cvx_pert, sphero_rsa::HALF_PI); }
        catch (const std::exception&) { pert_explicit_throws = 1; }
        std::cout << "{\"meta\":true"
                  << ",\"dup_pieces\":" << g_dup.primitives.size()
                  << ",\"dup_dyadic\":" << g_dup.verified_dyadic_symmetry
                  << ",\"dup_cont\":" << g_dup.verified_continuous_symmetry
                  << ",\"disk64_dyadic\":" << g_disk.verified_dyadic_symmetry
                  << ",\"pert_dyadic\":" << g_pert.verified_dyadic_symmetry
                  << ",\"pert_atlas_period\":" << sh_pert_atlas.theta_period
                  << ",\"c3_cont\":" << g_c3.verified_continuous_symmetry
                  << ",\"c3_dyadic\":" << g_c3.verified_dyadic_symmetry
                  << ",\"c3_atlas_period\":" << sh_c3_atlas.theta_period
                  << ",\"particles_5e10_dyadic\":" << g_cvx_pert.verified_dyadic_symmetry
                  << ",\"particles_5e10_core_period\":" << sh_particles_pert.theta_period
                  << ",\"particles_5e10_explicit_throws\":" << pert_explicit_throws
                  << ",\"particles_f8_def_period\":" << sh_particles_f8_def.theta_period
                  << ",\"particles_f8_fold_period\":" << sh_particles_f8_fold.theta_period
                  << "}\n";
    }
    return 0;
}
'''
    src = td / "audit_decomp.cpp"
    exe = td / "audit_decomp"
    src.write_text(code)
    subprocess.check_call([CXX, *CXXFLAGS, str(src), "-o", str(exe)])
    lines = subprocess.check_output([str(exe)], text=True).splitlines()

    results = {}
    meta = {}
    for ln in lines:
        obj = json.loads(ln)
        if obj.get("meta"):
            meta = obj
            continue
        proof = prove_decomposition_exact_rational(obj["raw"], obj["pieces"])
        results[obj["name"]] = {**proof, "dyadic_sym": obj["dyadic_sym"], "cont_sym": obj["cont_sym"]}
        print(
            f"[PROVEN Exact Rational] {obj['name']:10s}: pieces={proof['n_pieces']:2d} "
            f"area_diff=0 boundary_edges={proof['exact_boundary_edges_matched']:3d} "
            f"overlaps=0 dyadic_sym=C{obj['dyadic_sym']}"
        )

    assert meta["dup_pieces"] == 4 and meta["dup_dyadic"] == 4 and meta["dup_cont"] == 4
    assert meta["disk64_dyadic"] == 4
    assert meta["pert_dyadic"] == 1 and abs(meta["pert_atlas_period"] - math.tau) < 1e-12
    assert meta["c3_cont"] == 3 and meta["c3_dyadic"] == 1 and abs(meta["c3_atlas_period"] - math.tau) < 1e-12
    assert meta["particles_5e10_dyadic"] == 1
    assert abs(meta["particles_5e10_core_period"] - math.tau) < 1e-12
    assert meta["particles_5e10_explicit_throws"] == 1
    assert abs(meta["particles_f8_def_period"] - math.tau) < 1e-12
    assert abs(meta["particles_f8_fold_period"] - math.pi / 2.0) < 1e-12
    print(
        f"[AUDIT Symmetry] dup_cancel=4/C4, disk64=C4, pert_1e-11->Atlas={meta['pert_atlas_period']:.6f} (2pi), "
        f"C3->Atlas={meta['c3_atlas_period']:.6f} (2pi), "
        f"particles 5e-10->2pi (explicit fold throws), f8 exact opt-in->pi/2"
    )
    return {"decompositions": results, "meta": meta}


# =============================================================================
# 5. Build & Prove Reusable Golden Fixture + Verify C++ Engines Against It
# =============================================================================

def export_cpp_shapes_and_verify_fixture(td: Path, fixture: dict) -> None:
    """Verify every case in fixture against C++ rsa_fourier_collision.hpp and Atlas."""
    fix_path = td / "fixture.json"
    fix_path.write_text(json.dumps(fixture, indent=2))

    # Build a small C++ verifier binary that checks all continuous & polygon pair cases and voxel cases
    code = r'''
#include "include/rsa_atlas.hpp"
#include "include/rsa_fourier_collision.hpp"
#include "include/rsa_input.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

static const char* vstr(rsa_fourier::Verdict v) {
    if (v == rsa_fourier::Verdict::Overlap) return "Overlap";
    if (v == rsa_fourier::Verdict::Disjoint) return "Disjoint";
    return "Undecided";
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const auto root = nonconvex_rsa::parse_json_file(argv[1]);

    // Build shape registries
    std::map<std::string, rsa_fourier::PolarFourierShape> cont_shapes;
    std::map<std::string, nonconvex_rsa::UnionShape> atlas_shapes;

    for (const auto& [sid, sj] : root.at("shapes").obj_val) {
        const std::string kind = sj.at("kind").as_string();
        if (kind == "polar_fourier") {
            const double a0 = sj.at("a0").as_double();
            const bool norm = sj.at("normalize_area").as_bool();
            std::vector<rsa_fourier::PolarMode> ms;
            for (const auto& mj : sj.at("modes").as_array()) {
                const auto& a = mj.as_array();
                ms.push_back(rsa_fourier::PolarMode{
                    static_cast<int>(a[0].as_int64()), a[1].as_double(), a[2].as_double()});
            }
            cont_shapes.emplace(sid, rsa_fourier::make_polar_fourier_shape(sid, a0, ms, norm));
        } else if (kind == "union") {
            atlas_shapes.emplace(sid, nonconvex_rsa::parse_union_shape(sj));
        }
    }

    int checked_pairs = 0, checked_voxels = 0;
    for (const auto& cj : root.at("pair_cases").as_array()) {
        const std::string cid = cj.at("id").as_string();
        const std::string s1_id = cj.at("shape1").as_string();
        const std::string s2_id = cj.at("shape2").as_string();
        const auto& q1a = cj.at("q1").as_array();
        const auto& q2a = cj.at("q2").as_array();
        const rsa_fourier::Pose2D q1{q1a[0].as_double(), q1a[1].as_double(), q1a[2].as_double()};
        const rsa_fourier::Pose2D q2{q2a[0].as_double(), q2a[1].as_double(), q2a[2].as_double()};
        const std::string expected = cj.at("expected_verdict").as_string();
        const std::string domain = cj.at("domain").as_string();

        if (domain == "continuous_polar_fourier") {
            const auto& sh1 = cont_shapes.at(s1_id);
            const auto& sh2 = cont_shapes.at(s2_id);
            const auto r_fast = rsa_fourier::collide_polar_fourier(sh1, q1, sh2, q2);
            const auto r_bnb  = rsa_fourier::collide_polar_fourier(sh1, q1, sh2, q2, {.enable_fast_witness = false});
            const std::string got_f = vstr(r_fast.verdict);
            const std::string got_b = vstr(r_bnb.verdict);
            // Soundness invariant: C++ MUST NEVER contradict a proven Overlap/Disjoint!
            // If expected is Overlap/Disjoint, require exact match (unless explicitly marked fp64_may_be_undecided).
            const bool may_und = cj.find("fp64_may_be_undecided") && cj.at("fp64_may_be_undecided").as_bool();
            auto ok_verdict = [&](const std::string& got) {
                if (got == expected) return true;
                if (may_und && got == "Undecided") return true;
                return false;
            };
            if (!ok_verdict(got_f) || !ok_verdict(got_b)) {
                std::cerr << "FIXTURE FAIL [" << cid << "]: expected=" << expected
                          << " got_fast=" << got_f << " got_bnb=" << got_b
                          << " encl=[" << r_fast.max_f_enclosure.lo << "," << r_fast.max_f_enclosure.hi << "]\n";
                return 1;
            }
            ++checked_pairs;
        } else if (domain == "polygon_union") {
            const auto& sh = atlas_shapes.at(s1_id);
            nonconvex_rsa::RotatedTemplate tpl1;
            nonconvex_rsa::build_rotated_template(sh, std::cos(q1.theta), std::sin(q1.theta), tpl1);
            nonconvex_rsa::PlacedParticle p2;
            p2.x = q2.x; p2.y = q2.y; p2.theta = q2.theta;
            p2.ct = std::cos(q2.theta); p2.st = std::sin(q2.theta);
            nonconvex_rsa::build_rotated_template(sh, p2.ct, p2.st, p2.rot_tpl);
            const nonconvex_rsa::PoseShift sf{{q2.x - q1.x, q2.y - q1.y}, {q1.x, q1.y}, &p2};
            const bool ov = nonconvex_rsa::shapes_overlap(sh, tpl1, p2, sf);
            const std::string got = ov ? "Overlap" : "Disjoint";
            if (got != expected) {
                std::cerr << "FIXTURE POLY FAIL [" << cid << "]: expected=" << expected << " got=" << got << "\n";
                return 1;
            }
            ++checked_pairs;
        }
    }

    for (const auto& vj : root.at("voxel_cases").as_array()) {
        const std::string vid = vj.at("id").as_string();
        const auto& sh1 = cont_shapes.at(vj.at("shape1").as_string());
        const auto& sh2 = cont_shapes.at(vj.at("shape2").as_string());
        const auto& q1a = vj.at("q1").as_array();
        const auto& ixa = vj.at("x2_iv").as_array();
        const auto& iya = vj.at("y2_iv").as_array();
        const auto& ita = vj.at("t2_iv").as_array();
        const rsa_fourier::Pose2D q1{q1a[0].as_double(), q1a[1].as_double(), q1a[2].as_double()};
        const auto res = rsa_fourier::voxel_blocked_polar_fourier(
            sh1, q1, sh2,
            {ixa[0].as_double(), ixa[1].as_double()},
            {iya[0].as_double(), iya[1].as_double()},
            {ita[0].as_double(), ita[1].as_double()});
        const bool expected_blocked = vj.at("expected_blocked").as_bool();
        if (res.blocked != expected_blocked) {
            std::cerr << "FIXTURE VOXEL FAIL [" << vid << "]: expected_blocked=" << expected_blocked
                      << " got=" << res.blocked << "\n";
            return 1;
        }
        ++checked_voxels;
    }

    std::cout << "[OK C++ Fixture Verification] pairs=" << checked_pairs
              << " voxels=" << checked_voxels << " (0 mismatches)\n";
    return 0;
}
'''
    src = td / "verify_fixture.cpp"
    exe = td / "verify_fixture"
    src.write_text(code)
    subprocess.check_call([CXX, *CXXFLAGS, str(src), "-o", str(exe)])
    print(subprocess.check_output([str(exe), str(fix_path)], text=True).strip())


def build_and_prove_fixture(td: Path) -> dict:
    # First obtain the exact Atlas-ready JSON shapes for f4 N=32 (4-piece and 32-fan) and N=64 (12-piece)
    gen_code = r'''
#include "include/rsa_input.hpp"
#include <iostream>
int main() {
    using namespace rsa_input;
    auto g32 = from_polar_fourier("f4_poly32_auto4", 1.0, {{4, 0.09, 0.0}}, 32, CurveTarget::Polygon);
    auto g64 = from_polar_fourier("f4_poly64_auto12", 1.0, {{4, 0.09, 0.0}}, 64, CurveTarget::Polygon);
    std::vector<Primitive> fan32;
    for (const auto& pr : g32.primitives) {
        for (size_t i = 1; i + 1 < pr.vertices.size(); ++i) {
            fan32.push_back(Primitive::poly({pr.vertices[0], pr.vertices[i], pr.vertices[i + 1]}, 0.0));
        }
    }
    auto gfan = from_primitives("f4_poly32_fan32", fan32);
    std::cout << to_shape_json(g32, JsonTarget::Atlas, false, false) << "\n";
    std::cout << to_shape_json(gfan, JsonTarget::Atlas, false, false) << "\n";
    std::cout << to_shape_json(g64, JsonTarget::Atlas, false, false) << "\n";
    return 0;
}
'''
    gsrc = td / "gen_shapes.cpp"
    gexe = td / "gen_shapes"
    gsrc.write_text(gen_code)
    subprocess.check_call([CXX, *CXXFLAGS, str(gsrc), "-o", str(gexe)])
    j_auto4, j_fan32, j_auto12 = (json.loads(ln) for ln in subprocess.check_output([str(gexe)], text=True).splitlines())

    # Helper to area-normalize polygon pieces identically to Atlas for Arb polygon proofs
    def normalize_union_pieces_exact(shape_json: dict) -> list[list[list[float]]]:
        pcs = [p["vertices"] for p in shape_json["primitives"]]
        a2 = sum(frac_poly_area2([(Fraction(x), Fraction(y)) for x, y in pc]) for pc in pcs)
        sc = 1.0 / math.sqrt(float(a2) * 0.5)
        # All f4 pieces are exact C4 around (0,0), so centroid == (0,0) identically
        return [[[x * sc, y * sc] for x, y in pc] for pc in pcs]

    norm_auto4 = normalize_union_pieces_exact(j_auto4)
    norm_fan32 = normalize_union_pieces_exact(j_fan32)
    norm_auto12 = normalize_union_pieces_exact(j_auto12)

    # Define continuous shapes in both JSON spec and exact 256-bit Arb
    cont_specs = {
        "f4_cvx_cont": {"kind": "polar_fourier", "a0": 1.0, "modes": [[4, 0.04, 0.0]], "normalize_area": True, "origin": "polar_center_equals_centroid"},
        "f4_conc_cont": {"kind": "polar_fourier", "a0": 1.0, "modes": [[4, 0.09, 0.0]], "normalize_area": True, "origin": "polar_center_equals_centroid"},
        "mixed_asym_cont": {
            "kind": "polar_fourier",
            "a0": 1.0,
            "modes": [[2, 0.10, -0.03], [3, 0.05, 0.04], [5, -0.03, 0.02]],
            "normalize_area": True,
            "origin": "polar_center_nonzero_centroid",
        },
        "hf16_cont": {"kind": "polar_fourier", "a0": 1.0, "modes": [[12, 0.06, 0.0], [16, 0.04, -0.02]], "normalize_area": True, "origin": "polar_center_equals_centroid"},
        "big_cont": {"kind": "polar_fourier", "a0": 2.0, "modes": [[4, 0.18, 0.0]], "normalize_area": False, "origin": "polar_center_equals_centroid"},
        "small_cont": {"kind": "polar_fourier", "a0": 0.35, "modes": [[3, 0.05, 0.02]], "normalize_area": False, "origin": "polar_center_equals_centroid"},
        "tiny_disk_cont": {"kind": "polar_fourier", "a0": 1e-6, "modes": [], "normalize_area": False, "origin": "polar_center_equals_centroid"},
        "f4_dyadic_exact": {"kind": "polar_fourier", "a0": 1.0, "modes": [[4, 0.125, 0.0]], "normalize_area": False, "origin": "polar_center_equals_centroid"},
    }

    # IMPORTANT: match the exact binary64 coefficients stored by C++ make_polar_fourier_shape
    # (note: C++ computes scale_factor = 1/sqrt(raw_area) in f64, so we prove on the EXACT binary64 coeffs
    #  AND verify the continuous mathematical curve differs by <= 1e-15!)
    def stored_f64_arb(spec: dict):
        a0 = spec["a0"]
        modes = [(m[0], m[1], m[2]) for m in spec["modes"]]
        if spec["normalize_area"]:
            raw_area = math.pi * (a0 * a0 + 0.5 * sum(a * a + b * b for _, a, b in modes))
            sc = 1.0 / math.sqrt(raw_area)
            a0 = a0 * sc
            modes = [(k, a * sc, b * sc) for k, a, b in modes]
        return arb_from_exact_f64(a0), [(k, arb_from_exact_f64(a), arb_from_exact_f64(b)) for k, a, b in modes]

    arb_shapes = {sid: stored_f64_arb(sp) for sid, sp in cont_specs.items()}

    pair_cases: list[dict] = []

    def add_cont_case(cid: str, s1: str, q1: list[float], s2: str, q2: list[float], note: str,
                      force_expected: str | None = None, fp64_may_be_undecided: bool = False):
        a1, m1 = arb_shapes[s1]
        a2, m2 = arb_shapes[s2]
        proof = arb_prove_pair_collision(a1, m1, tuple(q1), a2, m2, tuple(q2))
        verdict = force_expected if force_expected is not None else proof["verdict"]
        if force_expected is not None:
            # Never allow force_expected to contradict an Arb Overlap/Disjoint proof
            assert proof["verdict"] in (force_expected, "Undecided") or fp64_may_be_undecided
        rec = {
            "id": cid,
            "domain": "continuous_polar_fourier",
            "shape1": s1,
            "shape2": s2,
            "q1": q1,
            "q2": q2,
            "expected_verdict": verdict,
            "proof_method": "FLINT/Arb_256bit_ball_interval_BnB",
            "evidence": proof,
            "note": note,
        }
        if fp64_may_be_undecided:
            rec["fp64_may_be_undecided"] = True
        pair_cases.append(rec)

    # A. 4th-harmonic convex near-tangency (rotated)
    d_cvx = arb_find_exact_kiss_f64(*arb_shapes["f4_cvx_cont"], 0.0, *arb_shapes["f4_cvx_cont"], 0.37, 0.21)
    ca, sa = math.cos(0.21), math.sin(0.21)
    add_cont_case("f4_cvx_near_ov_1e9", "f4_cvx_cont", [0.0, 0.0, 0.0], "f4_cvx_cont", [(d_cvx - 1e-9) * ca, (d_cvx - 1e-9) * sa, 0.37], "Convex 4th-harmonic rotated near-tangency overlap (1e-9)")
    add_cont_case("f4_cvx_near_dj_1e9", "f4_cvx_cont", [0.0, 0.0, 0.0], "f4_cvx_cont", [(d_cvx + 1e-9) * ca, (d_cvx + 1e-9) * sa, 0.37], "Convex 4th-harmonic rotated near-tangency disjoint (1e-9)")
    add_cont_case("f4_cvx_near_ov_1e11", "f4_cvx_cont", [0.0, 0.0, 0.0], "f4_cvx_cont", [(d_cvx - 1e-11) * ca, (d_cvx - 1e-11) * sa, 0.37], "Convex 4th-harmonic extreme near-tangency overlap (1e-11)")
    add_cont_case("f4_cvx_near_dj_1e11", "f4_cvx_cont", [0.0, 0.0, 0.0], "f4_cvx_cont", [(d_cvx + 1e-11) * ca, (d_cvx + 1e-11) * sa, 0.37], "Convex 4th-harmonic extreme near-tangency disjoint (1e-11)")

    # B. 4th-harmonic concave: tip-to-tip, exact tangency, narrow tip-in-notch, oblique grazing
    a0_c, m_c = arb_shapes["f4_conc_cont"]
    r_tip_f64 = float(arb_eval_r_dr(a0_c, m_c, arb(0))[0].mid())
    d_tip = 2.0 * r_tip_f64
    add_cont_case("f4_conc_tip_ov_1e9", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_tip - 1e-9, 0.0, 0.0], "Concave f4 tip-to-tip overlap (1e-9)")
    add_cont_case("f4_conc_tip_dj_1e9", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_tip + 1e-9, 0.0, 0.0], "Concave f4 tip-to-tip disjoint (1e-9)")
    add_cont_case("f4_conc_tip_subfp64_ov_1e16", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_tip, 0.0, 0.0],
                  "Sub-fp64 tip overlap (1.11e-16 from binary64 rounding of d_tip): FLINT/Arb 256-bit proves Overlap; binary64 C++ honestly returns Undecided (never Disjoint)",
                  fp64_may_be_undecided=True)
    add_cont_case("f4_dyadic_true_exact_tangent", "f4_dyadic_exact", [0.0, 0.0, 0.0], "f4_dyadic_exact", [2.25, 0.0, 0.0],
                  "Exact mathematical tangency to infinite precision (r(0)=9/8, D=9/4, f_max==0): BOTH FLINT/Arb 256-bit and binary64 C++ return Undecided")

    # Tip deeply entering narrow concave notch (t2 = pi/4, alpha = 0)
    d_notch = arb_find_exact_kiss_f64(*arb_shapes["f4_conc_cont"], 0.0, *arb_shapes["f4_conc_cont"], math.pi / 4.0, 0.0)
    add_cont_case("f4_conc_notch_ov_1e8", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_notch - 1e-8, 0.0, math.pi / 4.0], "Concave f4 lobe tip inside narrow notch: overlap (1e-8)")
    add_cont_case("f4_conc_notch_dj_1e8", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_notch + 1e-8, 0.0, math.pi / 4.0], "Concave f4 lobe tip inside narrow notch: disjoint (1e-8)")
    add_cont_case("f4_conc_notch_ov_1e11", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_notch - 1e-11, 0.0, math.pi / 4.0], "Concave f4 lobe tip inside narrow notch: overlap (1e-11)")
    add_cont_case("f4_conc_notch_dj_1e11", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_notch + 1e-11, 0.0, math.pi / 4.0], "Concave f4 lobe tip inside narrow notch: disjoint (1e-11)")

    # Oblique grazing
    d_obl = arb_find_exact_kiss_f64(*arb_shapes["f4_conc_cont"], 0.13, *arb_shapes["f4_conc_cont"], 0.61, 0.44)
    co, so = math.cos(0.44), math.sin(0.44)
    add_cont_case("f4_conc_oblique_ov_1e9", "f4_conc_cont", [0.0, 0.0, 0.13], "f4_conc_cont", [(d_obl - 1e-9) * co, (d_obl - 1e-9) * so, 0.61], "Concave f4 oblique rotated grazing overlap (1e-9)")
    add_cont_case("f4_conc_oblique_dj_1e9", "f4_conc_cont", [0.0, 0.0, 0.13], "f4_conc_cont", [(d_obl + 1e-9) * co, (d_obl + 1e-9) * so, 0.61], "Concave f4 oblique rotated grazing disjoint (1e-9)")

    # C. Containment, center-on-boundary singularity, and large-coordinate ulp uncertainty
    add_cont_case("contain_concentric", "big_cont", [0.0, 0.0, 0.0], "small_cont", [0.0, 0.0, 0.5], "Concentric containment (boundaries never intersect)")
    add_cont_case("contain_offcenter_big_small", "big_cont", [0.0, 0.0, 0.0], "small_cont", [0.9, 0.2, 0.3], "Off-center containment: c2 inside big, c1 outside small")
    add_cont_case("contain_offcenter_swapped", "small_cont", [0.9, 0.2, 0.3], "big_cont", [0.0, 0.0, 0.0], "Swapped off-center containment: c1 inside big, c2 outside small")
    # Center c2 exactly on boundary of P1 (atan2(0,0) singularity)
    phi_sing = 0.31
    r_sing = float(arb_eval_r_dr(a0_c, m_c, arb_from_exact_f64(phi_sing))[0].mid())
    add_cont_case("singularity_c2_on_boundary", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [r_sing * math.cos(phi_sing), r_sing * math.sin(phi_sing), 0.42],
                  "Center c2 lies on boundary of P1 (atan2(0,0) singularity): strictly overlaps")
    # Sub-fp64-tolerance near-tangency: Arb 256-bit proves Disjoint (gap ~ 5e-15),
    # while binary64 C++ (eps_func = 1e-13) MUST honestly report Undecided (or Disjoint, NEVER Overlap!)
    add_cont_case("f4_conc_tip_subfp64_gap_5e15", "f4_conc_cont", [0.0, 0.0, 0.0], "f4_conc_cont", [d_tip + 5e-15, 0.0, 0.0],
                  "Sub-fp64 gap (5e-15): FLINT/Arb 256-bit proves Disjoint; binary64 C++ honestly returns Undecided (never Overlap)",
                  fp64_may_be_undecided=True)
    # Large-coordinate exact binary64 separation (Sterbenz subtraction preserves exactness): BOTH prove Disjoint
    add_cont_case("large_coord_sterbenz_disjoint", "tiny_disk_cont", [1e10, 0.0, 0.3], "tiny_disk_cont", [1e10 + 5.7220458984375e-6, 0.0, 0.3],
                  "Large coordinates (1e10) with exact 3-ulp separation > 2*r_min: Sterbenz preserves exact Disjoint")

    # D. High-frequency K=16 interlocking aliasing traps
    d_hf = arb_find_exact_kiss_f64(*arb_shapes["hf16_cont"], 0.0, *arb_shapes["hf16_cont"], 0.23, 0.17)
    ch, sh = math.cos(0.17), math.sin(0.17)
    add_cont_case("hf16_interlock_ov_1e7", "hf16_cont", [0.0, 0.0, 0.0], "hf16_cont", [(d_hf - 1e-7) * ch, (d_hf - 1e-7) * sh, 0.23], "High-frequency K=16 interlocking lobes overlap (1e-7)")
    add_cont_case("hf16_interlock_dj_1e7", "hf16_cont", [0.0, 0.0, 0.0], "hf16_cont", [(d_hf + 1e-7) * ch, (d_hf + 1e-7) * sh, 0.23], "High-frequency K=16 interlocking lobes disjoint (1e-7)")
    add_cont_case("hf16_interlock_ov_1e9", "hf16_cont", [0.0, 0.0, 0.0], "hf16_cont", [(d_hf - 1e-9) * ch, (d_hf - 1e-9) * sh, 0.23], "High-frequency K=16 extreme overlap (1e-9)")
    add_cont_case("hf16_interlock_dj_1e9", "hf16_cont", [0.0, 0.0, 0.0], "hf16_cont", [(d_hf + 1e-9) * ch, (d_hf + 1e-9) * sh, 0.23], "High-frequency K=16 extreme disjoint (1e-9)")

    # E. Mixed asymmetric harmonics (k=2,3,5, nonzero centroid)
    d_mix = arb_find_exact_kiss_f64(*arb_shapes["mixed_asym_cont"], 0.25, *arb_shapes["mixed_asym_cont"], 1.17, 0.83)
    cm, sm = math.cos(0.83), math.sin(0.83)
    add_cont_case("mixed_asym_ov_1e9", "mixed_asym_cont", [0.0, 0.0, 0.25], "mixed_asym_cont", [(d_mix - 1e-9) * cm, (d_mix - 1e-9) * sm, 1.17], "Mixed asymmetric k=2,3,5 oblique overlap (1e-9; polar origin frame)")
    add_cont_case("mixed_asym_dj_1e9", "mixed_asym_cont", [0.0, 0.0, 0.25], "mixed_asym_cont", [(d_mix + 1e-9) * cm, (d_mix + 1e-9) * sm, 1.17], "Mixed asymmetric k=2,3,5 oblique disjoint (1e-9; polar origin frame)")

    # F. Continuous curve vs sampled 32-gon / 64-gon GENUINE separation witnesses + 4-piece vs 32-fan equivalence!
    # Scan reference/fourier-179 grid for two concrete poses where continuous f4 and 32-gon disagree strictly in Arb!
    flip_cont_ov_poly_dj = None
    flip_cont_dj_poly_ov = None
    for j in range(16):
        d_ang = (math.pi / 2.0) * (j + 0.227) / 16.0
        cd, sd = math.cos(d_ang), math.sin(d_ang)
        for k in range(16):
            t2 = (math.pi / 2.0) * (k + 0.382) / 16.0
            for l in range(32):
                r = 0.83 + 0.014 * l
                if r < 1.00 or r > 1.24:
                    continue
                q2 = [r * cd, r * sd, t2]
                v_p32 = arb_convex_union_overlap(norm_auto4, (0.0, 0.0, 0.0), tuple(q2))
                if v_p32 == "Undecided":
                    continue
                p_cont = arb_prove_pair_collision(*arb_shapes["f4_conc_cont"], (0.0, 0.0, 0.0), *arb_shapes["f4_conc_cont"], tuple(q2), max_iters=600)
                if p_cont["verdict"] == "Overlap" and v_p32 == "Disjoint" and flip_cont_ov_poly_dj is None:
                    v_fan = arb_convex_union_overlap(norm_fan32, (0.0, 0.0, 0.0), tuple(q2))
                    v_p64 = arb_convex_union_overlap(norm_auto12, (0.0, 0.0, 0.0), tuple(q2))
                    assert v_fan == v_p32
                    flip_cont_ov_poly_dj = (q2, p_cont, v_p32, v_p64)
                elif p_cont["verdict"] == "Disjoint" and v_p32 == "Overlap" and flip_cont_dj_poly_ov is None:
                    v_fan = arb_convex_union_overlap(norm_fan32, (0.0, 0.0, 0.0), tuple(q2))
                    v_p64 = arb_convex_union_overlap(norm_auto12, (0.0, 0.0, 0.0), tuple(q2))
                    assert v_fan == v_p32
                    flip_cont_dj_poly_ov = (q2, p_cont, v_p32, v_p64)
                if flip_cont_ov_poly_dj and flip_cont_dj_poly_ov:
                    break
            if flip_cont_ov_poly_dj and flip_cont_dj_poly_ov:
                break
        if flip_cont_ov_poly_dj and flip_cont_dj_poly_ov:
            break

    assert flip_cont_ov_poly_dj is not None and flip_cont_dj_poly_ov is not None
    for tag, tup in [("sep_cont_ov_poly32_dj", flip_cont_ov_poly_dj), ("sep_cont_dj_poly32_ov", flip_cont_dj_poly_ov)]:
        q2, p_cont, v_p32, v_p64 = tup
        pair_cases.append({
            "id": f"{tag}__continuous",
            "domain": "continuous_polar_fourier",
            "shape1": "f4_conc_cont",
            "shape2": "f4_conc_cont",
            "q1": [0.0, 0.0, 0.0],
            "q2": q2,
            "expected_verdict": p_cont["verdict"],
            "proof_method": "FLINT/Arb_256bit_ball_interval_BnB",
            "evidence": p_cont,
            "note": f"Proves continuous f4 ({p_cont['verdict']}) != 32-gon ({v_p32}); 64-gon gives {v_p64}",
        })
        for poly_name in ("f4_poly32_auto4", "f4_poly32_fan32"):
            pair_cases.append({
                "id": f"{tag}__{poly_name}",
                "domain": "polygon_union",
                "shape1": poly_name,
                "shape2": poly_name,
                "q1": [0.0, 0.0, 0.0],
                "q2": q2,
                "expected_verdict": v_p32,
                "proof_method": "FLINT/Arb_256bit_exact_SAT",
                "evidence": {"arb_sat_verdict": v_p32, "continuous_f4_verdict": p_cont["verdict"]},
                "note": "Exact polygon verdict (4-piece and 32-fan identical; opposite to continuous f4!)",
            })

    # G. Conservative 3D voxel exclusion cases (Arb-proven blocked + Arb-proven counterexample unblocked)
    voxel_cases = []
    # Case 1: Deeply blocked cell
    vc1_x, vc1_y, vc1_t = [0.89, 0.95], [0.12, 0.18], [0.36, 0.44]
    # Prove in Arb that fixed interior point p of P1 lies inside int(P2(q2)) for ALL q2 in box!
    p_ang = arb_from_exact_f64(math.atan2(0.15, 0.92))
    r_p, _ = arb_eval_r_dr(a0_c, m_c, p_ang)
    r_pin = r_p * arb_from_exact_f64(0.999999)
    px, py = r_pin * p_ang.cos(), r_pin * p_ang.sin()
    bx, by, bt = arb_interval(*vc1_x), arb_interval(*vc1_y), arb_interval(*vc1_t)
    vx_b, vy_b = px - bx, py - by
    dp_b = (vx_b * vx_b + vy_b * vy_b).sqrt()
    r2_b, _ = arb_eval_r_dr(a0_c, m_c, arb_atan2_ball(vy_b, vx_b) - bt)
    assert (r2_b - dp_b).lower() > 0, "Arb failed to certify vc1"
    voxel_cases.append({
        "id": "f4_conc_voxel_blocked_witness",
        "shape1": "f4_conc_cont",
        "shape2": "f4_conc_cont",
        "q1": [0.0, 0.0, 0.0],
        "x2_iv": vc1_x,
        "y2_iv": vc1_y,
        "t2_iv": vc1_t,
        "expected_blocked": True,
        "proof_method": "FLINT/Arb_256bit_3D_witness_ball",
        "evidence": {"witness_p1_local": [float(px.mid()), float(py.mid())], "arb_min_margin_lo": float((r2_b - dp_b).lower())},
        "note": "Certified blocked across entire 3D pose box by fixed witness in int(P1)",
    })

    # Case 2: Borderline cell straddling boundary (midpoint overlaps, corner is Arb-proven Disjoint!)
    vc2_x, vc2_y, vc2_t = [d_tip - 0.02, d_tip + 0.02], [-0.02, 0.02], [-0.02, 0.02]
    ce_proof = arb_prove_pair_collision(a0_c, m_c, (0.0, 0.0, 0.0), a0_c, m_c, (d_tip + 0.02, 0.0, 0.0))
    assert ce_proof["verdict"] == "Disjoint"
    voxel_cases.append({
        "id": "f4_conc_voxel_straddling_unblocked",
        "shape1": "f4_conc_cont",
        "shape2": "f4_conc_cont",
        "q1": [0.0, 0.0, 0.0],
        "x2_iv": vc2_x,
        "y2_iv": vc2_y,
        "t2_iv": vc2_t,
        "expected_blocked": False,
        "proof_method": "FLINT/Arb_256bit_disjoint_counterexample",
        "evidence": {"counterexample_q2": [d_tip + 0.02, 0.0, 0.0], "arb_proof": ce_proof},
        "note": "Straddles contact boundary -> MUST NOT be excluded",
    })

    # Case 3: Inner-disk angle-independent exclusion (full [0, 2*pi] angle box!)
    vc3_x, vc3_y, vc3_t = [0.60, 0.70], [-0.10, 0.10], [0.0, math.tau]
    rmin_c, _ = arb_r_bounds(a0_c, m_c)
    dmax_c = (arb_from_exact_f64(0.70) ** 2 + arb_from_exact_f64(0.10) ** 2).sqrt()
    assert (2 * rmin_c - dmax_c).lower() > 0
    voxel_cases.append({
        "id": "f4_conc_voxel_inner_disk_full_2pi",
        "shape1": "f4_conc_cont",
        "shape2": "f4_conc_cont",
        "q1": [0.0, 0.0, 0.0],
        "x2_iv": vc3_x,
        "y2_iv": vc3_y,
        "t2_iv": vc3_t,
        "expected_blocked": True,
        "proof_method": "FLINT/Arb_256bit_inner_disk",
        "evidence": {"arb_2rmin_minus_dmax_lo": float((2 * rmin_c - dmax_c).lower())},
        "note": "Inner disk blocks ALL orientations [0, 2*pi] simultaneously",
    })

    symmetry_cases = [
        {
            "id": "f4_conc_poly32_exact_c4",
            "shape_spec": {"kind": "polar_fourier_polygon", "r0": 1.0, "modes": [[4, 0.09, 0.0]], "n_samples": 32},
            "expected_continuous_symmetry": 4,
            "expected_dyadic_symmetry": 4,
            "atlas_may_fold_to_rad": math.pi / 2.0,
            "proof_method": "exact_bitwise_C4_rotation_and_exact_rational_decomposition",
            "note": "Exact C4 symmetry preserved through 4-piece star-center decomposition (tol=0).",
        },
        {
            "id": "f4_conc_pert_1e11_no_fold",
            "shape_spec": {"kind": "polar_fourier_polygon", "r0": 1.0, "modes": [[4, 0.09, 0.0], [1, 1e-11, 0.0]], "n_samples": 32},
            "expected_continuous_symmetry": 1,
            "expected_dyadic_symmetry": 1,
            "atlas_may_fold_to_rad": math.tau,
            "proof_method": "exact_nonzero_k1_breaks_symmetry",
            "note": "Approximate C4 (1e-11 k=1 perturbation) MUST NOT be folded as exact symmetry.",
        },
        {
            "id": "c3_poly36_irrational_no_dyadic_fold",
            "shape_spec": {"kind": "polar_fourier_polygon", "r0": 1.0, "modes": [[3, 0.14, 0.0]], "n_samples": 36},
            "expected_continuous_symmetry": 3,
            "expected_dyadic_symmetry": 1,
            "atlas_may_fold_to_rad": math.tau,
            "proof_method": "niven_irrational_cos_120deg_not_bitwise_invariant_in_f64",
            "note": "Continuous curve is C3, but binary64 polygon cannot be bit-exact C3; Atlas keeps full 2*pi.",
        },
        {
            "id": "particles_core_5e10_zero_tol_exact",
            "shape_spec": {"kind": "polar_fourier_polygon", "r0": 1.0, "modes": [[4, 0.04, 0.0], [1, 5e-10, 0.0]], "n_samples": 32},
            "expected_continuous_symmetry": 1,
            "expected_dyadic_symmetry": 1,
            "atlas_may_fold_to_rad": math.tau,
            "particles_core_period_rad": math.tau,
            "note": "particles core now enforces tol=0 exact symmetry on compiled ShapeDef; 5e-10 perturbation keeps full 2*pi and rejects explicit folding.",
        },
    ]

    fixture = {
        "schema": "planar_rsa_geometry_collision_fixture/v1",
        "conventions": {
            "overlap_definition": "Strict open interior intersection: int(P1(q1)) intersect int(P2(q2)) != empty.",
            "continuous_vs_polygon": "Continuous polar Fourier curves and sampled polygons are distinct geometries and MUST NOT be conflated; see sep_cont_* cases.",
            "origin_convention": "Polar Fourier shapes keep local origin at polar center (0,0) so unit-area scaling preserves exact degree-K trigonometric polynomials. Shapes with symmetry_order >= 2 have centroid == (0,0); mixed_asym_cont has nonzero centroid offset.",
            "proof_vs_fp64": "Every expected_verdict is proven independently by FLINT/Arb 256-bit ball branch-and-bound (continuous) or FLINT/Arb 256-bit SAT + exact rational Fraction topology (polygons), separate from binary64 solver execution.",
        },
        "shapes": {
            **cont_specs,
            "f4_poly32_auto4": j_auto4,
            "f4_poly32_fan32": j_fan32,
            "f4_poly64_auto12": j_auto12,
        },
        "pair_cases": pair_cases,
        "voxel_cases": voxel_cases,
        "symmetry_cases": symmetry_cases,
    }
    return fixture


def dump_compact_json(obj: dict) -> str:
    """Pretty-print top-level keys while keeping coordinate arrays and small lists on one line."""
    raw = json.dumps(obj, indent=2)
    import re
    # Collapse numeric coordinate lists like [0.0, 1.0] or [4, 0.09, 0.0] onto single lines
    raw = re.sub(
        r"\[\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)*)\s*\]",
        lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
        raw,
    )
    return raw + "\n"


def audit_full_box_continuous_packings_arb(td: Path) -> None:
    """Audit manual theta_period canonical rejection and emitted full-box continuous
    Polar Fourier RSA packings from build/particles against independent FLINT/Arb 256-bit proofs."""
    exe = ROOT / "build" / "particles"
    if not exe.is_file():
        subprocess.check_call(["make", "-s", "build/particles"], cwd=ROOT)

    # Verify exact reproducer JSON (approximate pi/4) is REJECTED and exact pi/4 is ACCEPTED
    bad_tp = td / "bad_tp.json"
    bad_tp_out = td / "bad_tp_out.json"
    bad_tp.write_text(json.dumps({
        "shapes": [{
            "id": "f8", "kind": "polar_fourier", "a0": 1.0,
            "modes": [[8, 0.06, 0.0]], "normalize_area": True,
            "theta_period": 0.78539816339749,
        }]
    }), encoding="utf-8")
    rc_bad = subprocess.run([str(exe), "inspect-shapes", str(bad_tp), str(bad_tp_out)],
                            capture_output=True).returncode
    assert rc_bad != 0, "approximate theta_period 0.78539816339749 must be rejected"

    ok_tp = td / "ok_tp.json"
    ok_tp_out = td / "ok_tp_out.json"
    ok_tp.write_text(json.dumps({
        "shapes": [{
            "id": "f8", "kind": "polar_fourier", "a0": 1.0,
            "modes": [[8, 0.06, 0.0]], "normalize_area": True,
            "theta_period": math.tau / 8.0,
        }]
    }), encoding="utf-8")
    subprocess.check_call([str(exe), "inspect-shapes", str(ok_tp), str(ok_tp_out)],
                          stdout=subprocess.DEVNULL)
    got_tp = json.loads(ok_tp_out.read_text(encoding="utf-8"))["shapes"][0]["theta_period"]
    assert got_tp == math.tau / 8.0, f"canonical pi/4 mismatch: {got_tp}"

    specs = [
        ("f8_cont", 1.0, [[8, 0.06, 0.0]], 8, math.tau / 8.0, 8.0, 42),
        ("f4_concave", 1.0, [[4, 0.09, 0.0]], 4, math.tau / 4.0, 8.0, 43),
        ("f4_pocket", 1.0, [[4, 0.22, 0.0]], 4, math.tau / 4.0, 8.0, 44),
        ("f3_odd", 1.0, [[3, 0.14, 0.0]], 3, math.tau / 3.0, 8.0, 45),
        ("mixed_asym", 1.0, [[2, 0.10, -0.03], [3, 0.05, 0.04], [5, -0.03, 0.02]], 1, math.tau, 8.0, 46),
        ("near_sym_5e10", 1.0, [[8, 0.01, 0.0], [3, 5e-10, 0.0]], 1, math.tau, 8.0, 47),
    ]
    cfg = {
        "shapes": [
            {"id": sid, "kind": "polar_fourier", "a0": a0, "modes": modes, "normalize_area": True}
            for sid, a0, modes, _, _, _, _ in specs
        ],
        "tasks": [
            {
                "label": sid,
                "shape_id": sid,
                "L": L,
                "seed": seed,
                "tau_prefill": 32.0,
                "voxel_finish": True,
                "verify_overlap": True,
                "dump_poses": True,
            }
            for sid, _, _, _, _, L, seed in specs
        ],
    }
    cfg_path = td / "cont_fullbox_in.json"
    out_path = td / "cont_fullbox_out.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.check_call([str(exe), "run-batch", str(cfg_path), str(out_path), "--workers", "4"],
                          stdout=subprocess.DEVNULL)
    data = json.loads(out_path.read_text(encoding="utf-8"))
    meta_by_id = {m["id"]: m for m in data["shapes_meta"]}
    runs_by_id = {r["shape_id"]: r for r in data["runs"]}

    total_particles = 0
    total_near_pairs = 0
    for sid, a0, modes, exp_sym, exp_per, L, _ in specs:
        m = meta_by_id[sid]
        r = runs_by_id[sid]
        assert m["symmetry_order"] == exp_sym, f"{sid}: symmetry_order={m['symmetry_order']} != {exp_sym}"
        assert abs(m["theta_period"] - exp_per) < 1e-13, f"{sid}: period={m['theta_period']} != {exp_per}"
        assert r["endpoint_status"] == "voxel_eliminated_fp64", f"{sid}: status={r['endpoint_status']}"
        assert r["surviving_voxels"] == 0 and r["overlap_pairs"] == 0
        assert r["undecided_trials"] == 0 and r["undecided_pairs"] == 0

        a0_a, ms_a = arb_polar_shape(a0, [(k, ca, sb) for k, ca, sb in modes], True)
        _, rmax_a = arb_r_bounds(a0_a, ms_a)
        rmax2 = float((2 * rmax_a).upper()) + 1e-9
        poses = r["poses"]
        n = len(poses)
        total_particles += n
        half_L = 0.5 * L
        checked = 0
        for i in range(n):
            xi, yi, ti = poses[i]
            for j in range(i + 1, n):
                xj, yj, tj = poses[j]
                dx = xj - xi
                dy = yj - yi
                if dx > half_L:
                    dx -= L
                elif dx < -half_L:
                    dx += L
                if dy > half_L:
                    dy -= L
                elif dy < -half_L:
                    dy += L
                if dx * dx + dy * dy >= rmax2 * rmax2:
                    continue
                checked += 1
                ev = arb_prove_pair_collision(a0_a, ms_a, (0.0, 0.0, ti), a0_a, ms_a, (dx, dy, tj))
                assert ev["verdict"] == "Disjoint", (
                    f"FLINT/Arb 256-bit audit failed on {sid} pair ({i},{j}): {ev}"
                )
        total_near_pairs += checked
        print(
            f"[PROVEN FLINT/Arb 256-bit Full-Box] {sid:14s}: N={n:3d} cov={r['final_coverage']:.5f} "
            f"sym=C{exp_sym} near_pairs_proven_disjoint={checked:3d} ov=0 und=0"
        )
    assert total_particles >= 180 and total_near_pairs >= 100


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="arb-rigor-") as td_str:
        td = Path(td_str)
        audit_cpp_interval_primitives(td)
        audit_cpp_decompositions_and_symmetry(td)
        fixture = build_and_prove_fixture(td)
        if json.loads(FIXTURE_PATH.read_text(encoding="utf-8")) != json.loads(dump_compact_json(fixture)):
            raise AssertionError("generated geometry differs from the committed fixture")
        print(
            f"[PROVEN FLINT/Arb 256-bit] Matched {FIXTURE_PATH.relative_to(ROOT)}: "
            f"{len(fixture['pair_cases'])} pair cases, {len(fixture['voxel_cases'])} voxel cases, "
            f"{len(fixture['symmetry_cases'])} symmetry cases"
        )
        export_cpp_shapes_and_verify_fixture(td, fixture)
        audit_full_box_continuous_packings_arb(td)
    print("ALL FLINT/Arb 256-bit & EXACT RATIONAL RIGOR AUDITS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
