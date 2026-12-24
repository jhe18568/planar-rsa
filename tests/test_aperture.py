#!/usr/bin/env python3
"""Adversarial Verification Suite for Zero-Discretization Exact Keyhole RSA Engine.

Tests:
  1. Exact `arc_arc_dist` cross-check: 5,000 random + 500 adversarial near-tangent poses
     vs independent Python trig reference (max abs error < 1e-12).
  2. Exact `square_c_frame` collision cross-check: 2,000 random + adversarial throat-grazing
     poses vs independent Shapely polygon union reference (0 FP / 0 FN), plus exact |S|=1 area.
  3. Conservativeness of 3D voxel elimination: 10,000 known valid poses (including tightly
     pinched interlocked poses at eps = 1e-4 for BOTH geometries and multi-body neighborhoods)
     MUST NEVER be eliminated by any pruning path (single, analytical, multi-owner, corner, DFS).
     Also verifies exact critical tangent points at q=1.000 and w=1.000 ARE cleanly eliminated.
  4. Isolated 2-body pocket Haar measure & Poisson clock verification at eps in {1e-2, 1e-3, 1e-4}:
     - continuous_c_arc -> (64/(15*pi)) * r_phys^2 * eps^(5/2) (< 1% at eps <= 1e-3)
     - square_c_frame   -> (ln(5/2)/pi) * s^2 * eps^2 (< 1% at eps <= 1e-3)
     - Poisson clock 1/E[tau_fill] matches exact surviving 3D voxel measure!
  5. End-to-end RSA smoke test (L = 24): 0 overlaps, surviving_voxels == 0,
     endpoint_status == "voxel_eliminated_fp64" (including exact q=1.000, w=1.000, closed),
     and bitwise CRN reproducibility (1T == 4T).
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pytest
from shapely.affinity import rotate as shp_rotate, translate as shp_translate
from shapely.geometry import box as shp_box
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "aperture"


def run_cli(subcmd: str, cfg: dict, extra_args: list[str] | None = None) -> dict:
    assert BIN.exists(), f"Binary not found: {BIN}"
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "cfg.json"
        out_p = Path(td) / "out.json"
        cfg_p.write_text(json.dumps(cfg))
        cmd = [str(BIN), subcmd, str(cfg_p), str(out_p)]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{subcmd} failed: {proc.stderr}\n{proc.stdout}"
        return json.loads(out_p.read_text())


# ============================================================================
# Independent Python References
# ============================================================================

def py_angle_in_arc(phi: float, start: float, span: float) -> bool:
    d = (phi - start) % (2.0 * math.pi)
    return d <= span + 1e-15


def py_point_to_arc_dist2(px: float, py: float, ox: float, oy: float, R: float, start: float, span: float) -> float:
    dx, dy = px - ox, py - oy
    r = math.hypot(dx, dy)
    e0x, e0y = ox + R * math.cos(start), oy + R * math.sin(start)
    e1x, e1y = ox + R * math.cos(start + span), oy + R * math.sin(start + span)
    best = min((px - e0x) ** 2 + (py - e0y) ** 2, (px - e1x) ** 2 + (py - e1y) ** 2)
    if r > 1e-15:
        ang = math.atan2(dy, dx)
        if py_angle_in_arc(ang, start, span):
            best = min(best, (r - R) ** 2)
    else:
        best = min(best, R * R)
    return best


def py_exact_arc_arc_dist(R: float, alpha: float, x1: float, y1: float, t1: float,
                          x2: float, y2: float, t2: float, closed: bool = False) -> float:
    dx, dy = x2 - x1, y2 - y1
    d = math.hypot(dx, dy)
    if closed:
        return max(0.0, d - 2.0 * R)

    span = 2.0 * (math.pi - alpha)
    s1 = t1 + alpha
    s2 = t2 + alpha

    if d < 1e-14 * R:
        if py_angle_in_arc(s2, s1, span) or py_angle_in_arc(s1, s2, span):
            return 0.0
    elif d <= 2.0 * R + 1e-14 * R:
        cos_g = max(-1.0, min(1.0, d / (2.0 * R)))
        g = math.acos(cos_g)
        ang12 = math.atan2(dy, dx)
        for sign in (-1.0, 1.0):
            phi1 = ang12 + sign * g
            px, py = R * math.cos(phi1), R * math.sin(phi1)
            phi2 = math.atan2(py - dy, px - dx)
            if py_angle_in_arc(phi1, s1, span) and py_angle_in_arc(phi2, s2, span):
                return 0.0

    e1a = (R * math.cos(s1), R * math.sin(s1))
    e1b = (R * math.cos(s1 + span), R * math.sin(s1 + span))
    e2a = (dx + R * math.cos(s2), dy + R * math.sin(s2))
    e2b = (dx + R * math.cos(s2 + span), dy + R * math.sin(s2 + span))

    best = min(
        py_point_to_arc_dist2(e1a[0], e1a[1], dx, dy, R, s2, span),
        py_point_to_arc_dist2(e1b[0], e1b[1], dx, dy, R, s2, span),
        py_point_to_arc_dist2(e2a[0], e2a[1], 0.0, 0.0, R, s1, span),
        py_point_to_arc_dist2(e2b[0], e2b[1], 0.0, 0.0, R, s1, span),
    )

    if d > 1e-14 * R:
        ang12 = math.atan2(dy, dx)
        for a1 in (ang12, ang12 + math.pi):
            if not py_angle_in_arc(a1, s1, span):
                continue
            p1x, p1y = R * math.cos(a1), R * math.sin(a1)
            for a2 in (ang12, ang12 + math.pi):
                if not py_angle_in_arc(a2, s2, span):
                    continue
                p2x, p2y = dx + R * math.cos(a2), dy + R * math.sin(a2)
                best = min(best, (p1x - p2x) ** 2 + (p1y - p2y) ** 2)

    return math.sqrt(max(0.0, best))


def py_make_square_c_frame(w: float):
    s = 1.0 / math.sqrt(20.0 - w)
    rects = [
        shp_box(-3.0 * s, -3.0 * s, -2.0 * s, 3.0 * s),
        shp_box(-3.0 * s, 2.0 * s, 3.0 * s, 3.0 * s),
        shp_box(-3.0 * s, -3.0 * s, 3.0 * s, -2.0 * s),
        shp_box(2.0 * s, 0.5 * w * s, 3.0 * s, 3.0 * s),
        shp_box(2.0 * s, -3.0 * s, 3.0 * s, -0.5 * w * s),
    ]
    return unary_union(rects), s


def py_pose_poly(poly, x: float, y: float, theta: float):
    return shp_translate(shp_rotate(poly, theta, origin=(0.0, 0.0), use_radians=True), xoff=x, yoff=y)


# ============================================================================
# TEST 1: Exact arc_arc_dist Cross-Check (5,000 random + 500 adversarial)
# ============================================================================

def test_1_exact_arc_arc_dist():
    rng = np.random.default_rng(20261130)
    shapes = [
        {"id": "arc_28_q1000", "kind": "continuous_c_arc", "rho": 2.8, "q": 1.000},
        {"id": "arc_35_q1000", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.000},
        {"id": "arc_35_q10001", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.0001},
        {"id": "arc_45_q1020", "kind": "continuous_c_arc", "rho": 4.5, "q": 1.020},
        {"id": "arc_35_q0000", "kind": "continuous_c_arc", "rho": 3.5, "q": 0.0},
        {"id": "arc_35_closed", "kind": "continuous_c_arc", "rho": 3.5, "closed": True},
    ]
    meta = {s["id"]: s for s in run_cli("inspect-shapes", {"shapes": shapes})["shapes"]}

    # Verify exact analytical areas & scaling
    for s in shapes:
        m = meta[s["id"]]
        assert abs(m["area"] - 1.0) < 1e-15
        if s.get("closed"):
            expected_a1 = 4.0 * math.pi * s["rho"]
        else:
            alpha = math.asin((1.0 + s["q"]) / s["rho"])
            expected_a1 = 4.0 * s["rho"] * (math.pi - alpha) + math.pi
        assert abs(m["area_unscaled"] - expected_a1) < 1e-12
        assert abs(m["scale"] - 1.0 / math.sqrt(expected_a1)) < 1e-14

    pairs = []
    # 5,000 random pairs across all 6 shapes
    shape_ids = [s["id"] for s in shapes]
    for k in range(5000):
        sid = shape_ids[k % len(shape_ids)]
        rm = meta[sid]["r_max"]
        x1, y1 = rng.uniform(-1.0, 1.0, size=2)
        t1 = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = rng.uniform(-2.3 * rm, 2.3 * rm, size=2)
        t2 = float(rng.uniform(0.0, 2.0 * math.pi))
        pairs.append({"shape_id": sid, "x1": float(x1), "y1": float(y1), "t1": t1,
                      "x2": float(x1 + dx), "y2": float(y1 + dy), "t2": t2})

    # 500 adversarial near-tangent, concentric, circle-intersection & antiparallel keyhole poses
    for k in range(500):
        sid = shape_ids[k % 4]  # open arcs
        m = meta[sid]
        R, xm = m["R_phys"], m["xm"]
        t1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ct1, st1 = math.cos(t1), math.sin(t1)
        mode = k % 5
        if mode == 0:
            # Antiparallel keyhole O2 = (xm, +-R), theta = pi + tiny perturbation
            sgn = -1.0 if (k % 2 == 0) else 1.0
            eps_j = float(rng.choice([0.0, 1e-12, 1e-8, 1e-4, 1e-3]))
            lx = xm + float(rng.uniform(-1.0, 1.0)) * eps_j * R
            ly = sgn * R + float(rng.uniform(-1.0, 1.0)) * eps_j * R
            dt = math.pi + float(rng.uniform(-1.0, 1.0)) * eps_j
        elif mode == 1:
            # Concentric (exact and 1e-15 jitter)
            lx = float(rng.uniform(-1e-15, 1e-15)) * R
            ly = float(rng.uniform(-1e-15, 1e-15)) * R
            dt = float(rng.uniform(0.0, 2.0 * math.pi))
        elif mode == 2:
            # Tangent circles d = 2*R +- 1e-12
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = 2.0 * R + float(rng.uniform(-1e-11, 1e-11))
            lx, ly = dist * math.cos(ang), dist * math.sin(ang)
            dt = float(rng.uniform(0.0, 2.0 * math.pi))
        elif mode == 3:
            # Circle intersections near endpoints
            phi = m["alpha"] + float(rng.uniform(-1e-5, 1e-5))
            ex, ey = R * math.cos(phi), R * math.sin(phi)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            lx, ly = ex - R * math.cos(ang), ey - R * math.sin(ang)
            dt = (ang - m["alpha"] + float(rng.uniform(-1e-5, 1e-5))) % (2.0 * math.pi)
        else:
            # Collinear radial near mouth boundary
            ang = m["alpha"] + float(rng.uniform(-1e-4, 1e-4))
            dist = float(rng.uniform(0.5 * R, 2.5 * R))
            lx, ly = dist * math.cos(ang), dist * math.sin(ang)
            dt = float(rng.uniform(0.0, 2.0 * math.pi))
        dx = lx * ct1 - ly * st1
        dy = lx * st1 + ly * ct1
        pairs.append({"shape_id": sid, "x1": 0.0, "y1": 0.0, "t1": t1,
                      "x2": float(dx), "y2": float(dy), "t2": float((t1 + dt) % (2.0 * math.pi))})

    res = run_cli("test-pairs", {"shapes": shapes, "pairs": pairs})["results"]
    assert len(res) == len(pairs)

    max_err = 0.0
    ov_mismatch = 0
    for p, r in zip(pairs, res):
        m = meta[p["shape_id"]]
        d_ref = py_exact_arc_arc_dist(
            m["R_phys"], m["alpha"], p["x1"], p["y1"], p["t1"],
            p["x2"], p["y2"], p["t2"], closed=m["closed"]
        )
        err = abs(r["dist"] - d_ref)
        if err > max_err:
            max_err = err
        two_r = 2.0 * m["r_phys"]
        if abs(d_ref - two_r) > 1e-11:
            if r["overlap"] != (d_ref < two_r):
                ov_mismatch += 1

    assert max_err < 1e-12, f"arc_arc_dist max abs error = {max_err:.3e}"
    assert ov_mismatch == 0, f"arc_arc_dist overlap mismatches = {ov_mismatch}"


# ============================================================================
# TEST 2: Exact square_c_frame Collision Cross-Check (2,000 random + adversarial)
# ============================================================================

def test_2_exact_square_c_frame_collision():
    rng = np.random.default_rng(20261131)
    ws = [0.99, 1.00, 1.0001, 1.01]
    shapes = [{"id": f"sq_{i}", "kind": "square_c_frame", "w": w} for i, w in enumerate(ws)]
    meta = {s["id"]: s for s in run_cli("inspect-shapes", {"shapes": shapes})["shapes"]}

    polys = {}
    scales = {}
    for s in shapes:
        poly, sc = py_make_square_c_frame(s["w"])
        polys[s["id"]] = poly
        scales[s["id"]] = sc
        assert abs(poly.area - 1.0) < 1e-12
        assert abs(meta[s["id"]]["scale"] - sc) < 1e-14
        assert abs(meta[s["id"]]["area"] - 1.0) < 1e-15

    pairs = []
    # 1,600 random poses
    for k in range(1600):
        sid = f"sq_{k % len(ws)}"
        rm = meta[sid]["r_max"]
        t1 = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = rng.uniform(-2.1 * rm, 2.1 * rm, size=2)
        t2 = float(rng.uniform(0.0, 2.0 * math.pi))
        pairs.append({"shape_id": sid, "x1": 0.0, "y1": 0.0, "t1": t1,
                      "x2": float(dx), "y2": float(dy), "t2": t2})

    # 400 adversarial throat-grazing & interlocked poses
    for k in range(400):
        sid = f"sq_{k % len(ws)}"
        sc = scales[sid]
        t1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ct1, st1 = math.cos(t1), math.sin(t1)
        mode = k % 4
        if mode == 0:
            # Antiparallel near (x, +-2.5, pi) with tiny jitter
            lx = float(rng.uniform(0.95, 4.05)) * sc
            ly = (2.5 if (k % 2 == 0) else -2.5) * sc + float(rng.uniform(-0.02, 0.02)) * sc
            dt = math.pi + float(rng.uniform(-0.01, 0.01))
        elif mode == 1:
            # Ultra-tight eps = 1e-4 pocket probes on sq_2 (w = 1.0001)
            sid = "sq_2"
            sc = scales[sid]
            lx = float(rng.uniform(1.1, 3.9)) * sc
            ly = 2.5 * sc + float(rng.uniform(-2e-4, 2e-4)) * sc
            dt = math.pi + float(rng.uniform(-1e-4, 1e-4))
        elif mode == 2:
            # Orthogonal +-pi/2 throat corner pokes
            lx = float(rng.uniform(2.0, 6.2)) * sc
            ly = float(rng.uniform(-3.0, 3.0)) * sc
            dt = (0.5 * math.pi if (k % 2 == 0) else -0.5 * math.pi) + float(rng.uniform(-0.02, 0.02))
        else:
            # Exterior grazing near x = 6*sc
            lx = 6.0 * sc + float(rng.uniform(-0.01, 0.01)) * sc
            ly = float(rng.uniform(-6.0, 6.0)) * sc
            dt = float(rng.choice([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])) + float(rng.uniform(-0.005, 0.005))
        dx = lx * ct1 - ly * st1
        dy = lx * st1 + ly * ct1
        pairs.append({"shape_id": sid, "x1": 0.0, "y1": 0.0, "t1": t1,
                      "x2": float(dx), "y2": float(dy), "t2": float((t1 + dt) % (2.0 * math.pi))})

    res = run_cli("test-pairs", {"shapes": shapes, "pairs": pairs})["results"]
    fp = 0
    fn = 0
    for p, r in zip(pairs, res):
        poly = polys[p["shape_id"]]
        g1 = py_pose_poly(poly, p["x1"], p["y1"], p["t1"])
        g2 = py_pose_poly(poly, p["x2"], p["y2"], p["t2"])
        if abs(r["pd"]) < 1e-11:
            continue
        inter_area = g1.intersection(g2).area
        shp_ov = inter_area > 1e-14
        if r["overlap"] and not shp_ov:
            fp += 1
        elif (not r["overlap"]) and shp_ov:
            fn += 1

    assert fp == 0 and fn == 0, f"square_c_frame collision mismatch: FP={fp}, FN={fn}"


# ============================================================================
# TEST 3: Conservativeness of Voxel Elimination (10,000 known valid poses!)
# ============================================================================

def test_3_voxel_elimination_conservativeness():
    rng = np.random.default_rng(20261132)
    shapes = [
        {"id": "arc_35_e4", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.0001},
        {"id": "arc_28_e3", "kind": "continuous_c_arc", "rho": 2.8, "q": 1.001},
        {"id": "arc_35_q1", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.000},
        {"id": "sq_e4", "kind": "square_c_frame", "w": 1.0001},
        {"id": "sq_w1", "kind": "square_c_frame", "w": 1.000},
    ]
    meta = {s["id"]: s for s in run_cli("inspect-shapes", {"shapes": shapes})["shapes"]}

    L = 24.0
    voxels = []

    def make_voxel_around_witness(sid: str, placed: list[list[float]], wx: float, wy: float, wt: float,
                                  hx: float, hy: float, ht: float):
        # Pick voxel center randomly so witness lies strictly inside [xc +- hx] x [yc +- hy] x [tc +- ht]
        xc = (wx + float(rng.uniform(-0.98, 0.98)) * hx) % L
        yc = (wy + float(rng.uniform(-0.98, 0.98)) * hy) % L
        # Avoid wrap-around ambiguity in test-voxels witness coordinate: keep witness inside [xc-hx, xc+hx]
        xc = min(L - hx - 1e-6, max(hx + 1e-6, wx + float(rng.uniform(-0.95, 0.95)) * hx))
        yc = min(L - hy - 1e-6, max(hy + 1e-6, wy + float(rng.uniform(-0.95, 0.95)) * hy))
        tc = wt + float(rng.uniform(-0.95, 0.95)) * ht
        voxels.append({
            "shape_id": sid, "L": L, "placed": placed,
            "xc": xc, "yc": yc, "tc": tc,
            "hx": hx, "hy": hy, "ht": ht,
            "witness": [wx, wy, wt],
            "node_budget": 15,
        })

    # 1. 3,000 tightly pinched interlocked arc poses at eps = 1e-4 (both pockets, random host angle!)
    m_arc4 = meta["arc_35_e4"]
    R4, xm4, r4 = m_arc4["R_phys"], m_arc4["xm"], m_arc4["r_phys"]
    eps4 = 1e-4
    for k in range(3000):
        hx0, hy0 = 12.0, 12.0
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        ct0, st0 = math.cos(th0), math.sin(th0)
        sgn = -1.0 if (k % 2 == 0) else 1.0
        # Exact interlocked point at center of pocket (u=0, y2=sgn*R4, dth=0) plus tiny valid interior jitter
        u = float(rng.uniform(-0.3, 0.3)) * math.sqrt(3.5**2 - 4.0) * math.sqrt(eps4) * r4
        v_mid = sgn * (-3.5 / (2.0 * (3.5**2 - 4.0))) * (u * u / r4)
        dv = float(rng.uniform(-0.25, 0.25)) * eps4 * r4
        lx = xm4 + u
        ly = sgn * R4 + v_mid + dv
        dth = (dv / xm4) * (-sgn) + float(rng.uniform(-0.15, 0.15)) * eps4 * r4 / xm4
        wx = hx0 + lx * ct0 - ly * st0
        wy = hy0 + lx * st0 + ly * ct0
        wt = (th0 + math.pi + dth) % (2.0 * math.pi)
        # Test wide range of voxel sizes from ultra-fine (1e-6) to huge (0.15) containing this valid witness!
        scale_h = float(10.0 ** rng.uniform(-5.5, -0.8))
        make_voxel_around_witness("arc_35_e4", [[hx0, hy0, th0]], wx, wy, wt,
                                  scale_h, scale_h * float(rng.uniform(0.5, 2.0)), scale_h)

    # 2. 3,000 tightly pinched interlocked square_c_frame poses at eps = 1e-4 (random host angle!)
    m_sq4 = meta["sq_e4"]
    sc4 = m_sq4["scale"]
    for k in range(3000):
        hx0, hy0 = 12.0, 12.0
        th0 = float(rng.uniform(0.0, 2.0 * math.pi))
        ct0, st0 = math.cos(th0), math.sin(th0)
        sgn = 1.0 if (k % 2 == 0) else -1.0
        lx = float(rng.uniform(1.1, 3.9)) * sc4
        ly = sgn * 2.5 * sc4 + float(rng.uniform(-0.10, 0.10)) * eps4 * sc4
        dth = float(rng.uniform(-0.02, 0.02)) * eps4
        wx = hx0 + lx * ct0 - ly * st0
        wy = hy0 + lx * st0 + ly * ct0
        wt = (th0 + math.pi + dth) % (2.0 * math.pi)
        scale_h = float(10.0 ** rng.uniform(-5.5, -0.8))
        make_voxel_around_witness("sq_e4", [[hx0, hy0, th0]], wx, wy, wt,
                                  scale_h, scale_h * float(rng.uniform(0.5, 2.0)), scale_h)

    # 3. 2,000 multi-body near-contact valid poses for continuous_c_arc (including q=1.000!)
    for k in range(2000):
        sid = "arc_35_q1" if (k % 2 == 0) else "arc_28_e3"
        m = meta[sid]
        rm = m["r_max"]
        # Place 2-4 non-overlapping particles near center and a valid witness near them
        wx, wy, wt = 12.0, 12.0, float(rng.uniform(0.0, 2.0 * math.pi))
        placed = []
        for j in range(3):
            ang = 2.0 * math.pi * j / 3.0 + float(rng.uniform(-0.3, 0.3))
            dist = 2.0 * rm + float(rng.uniform(1e-4, 0.25))
            placed.append([wx + dist * math.cos(ang), wy + dist * math.sin(ang), float(rng.uniform(0.0, 2.0 * math.pi))])
        scale_h = float(10.0 ** rng.uniform(-4.0, -0.7))
        make_voxel_around_witness(sid, placed, wx, wy, wt, scale_h, scale_h, scale_h)

    # 4. 2,000 multi-body near-contact valid poses for square_c_frame (including w=1.000!)
    for k in range(2000):
        sid = "sq_w1" if (k % 2 == 0) else "sq_e4"
        sc = meta[sid]["scale"]
        wx, wy, wt = 12.0, 12.0, float(rng.uniform(0.0, 2.0 * math.pi))
        placed = []
        for j in range(3):
            ang = 2.0 * math.pi * j / 3.0 + float(rng.uniform(-0.3, 0.3))
            dist = 6.0 * math.sqrt(2.0) * sc + float(rng.uniform(1e-4, 0.25))
            placed.append([wx + dist * math.cos(ang), wy + dist * math.sin(ang), float(rng.uniform(0.0, 2.0 * math.pi))])
        scale_h = float(10.0 ** rng.uniform(-4.0, -0.7))
        make_voxel_around_witness(sid, placed, wx, wy, wt, scale_h, scale_h, scale_h)

    assert len(voxels) == 10000
    res = run_cli("test-voxels", {"shapes": shapes, "voxels": voxels})["results"]
    assert len(res) == 10000

    n_infeasible_witness = sum(1 for r in res if not r["witness_feasible"])
    n_false_elim = sum(1 for r in res if r["witness_feasible"] and r["eliminated"])
    assert n_infeasible_witness == 0, f"{n_infeasible_witness} test witnesses were not feasible!"
    assert n_false_elim == 0, f"CONSERVATIVENESS VIOLATION: {n_false_elim}/10000 valid poses falsely eliminated!"

    # Also test that exact critical tangent points at q=1.000 and w=1.000 ARE cleanly eliminated!
    m_q1 = meta["arc_35_q1"]
    m_w1 = meta["sq_w1"]
    dead_voxels = [
        # Exact tangent point of continuous_c_arc at q = 1.000
        {
            "shape_id": "arc_35_q1", "L": 24.0, "placed": [[12.0, 12.0, 0.0]],
            "xc": 12.0 + m_q1["xm"], "yc": 12.0 - m_q1["R_phys"], "tc": math.pi,
            "hx": 0.02, "hy": 0.02, "ht": 0.02,
        },
        # Exact tangent segment of square_c_frame at w = 1.000
        {
            "shape_id": "sq_w1", "L": 24.0, "placed": [[12.0, 12.0, 0.0]],
            "xc": 12.0 + 2.5 * m_w1["scale"], "yc": 12.0 + 2.5 * m_w1["scale"], "tc": math.pi,
            "hx": 0.02, "hy": 0.02, "ht": 0.02,
        },
    ]
    dead_res = run_cli("test-voxels", {"shapes": shapes, "voxels": dead_voxels})["results"]
    assert dead_res[0]["analytical_killed"] and dead_res[0]["eliminated"], "q=1.000 tangent point not eliminated!"
    assert dead_res[1]["analytical_killed"] and dead_res[1]["eliminated"], "w=1.000 tangent segment not eliminated!"


# ============================================================================
# TEST 4: Isolated 2-Body Pocket Measure & Poisson Clock Verification
# ============================================================================

def test_4_isolated_2body_pocket_measure_and_clock():
    eps_list = [1e-2, 1e-3, 1e-4]
    shapes = []
    for eps in eps_list:
        shapes.append({"id": f"arc35_{eps:.0e}", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.0 + eps})
        shapes.append({"id": f"sq_{eps:.0e}", "kind": "square_c_frame", "w": 1.0 + eps})
    meta = {s["id"]: s for s in run_cli("inspect-shapes", {"shapes": shapes})["shapes"]}

    queries = []
    for eps in eps_list:
        # Single pocket of continuous_c_arc around (xm, -R, pi); total 2-pocket measure = 2 * single!
        ma = meta[f"arc35_{eps:.0e}"]
        R, xm, r = ma["R_phys"], ma["xm"], ma["r_phys"]
        u_box = 1.3 * math.sqrt((3.5**2 - 4.0) * eps) * r
        y_pad = (3.0 * eps + 1.2 * (3.5 / (2.0 * (3.5**2 - 4.0))) * (u_box / r) ** 2) * r
        t_pad = 4.0 * (y_pad / xm)
        queries.append({
            "shape_id": f"arc35_{eps:.0e}",
            "x_lo": xm - u_box, "x_hi": xm + u_box,
            "y_lo": -R - y_pad, "y_hi": -R + y_pad,
            "t_lo": math.pi - t_pad, "t_hi": math.pi + t_pad,
            "max_levels": 36,
            "clock_trials": 5000,
            "seed": 77701 + int(-math.log10(eps)),
        })

        # Single pocket of square_c_frame around x in [0.95, 4.05]*s, y ~ 2.5*s, th ~ pi; total = 2 * single!
        ms = meta[f"sq_{eps:.0e}"]
        sc = ms["scale"]
        y_box = 2.0 * eps * sc
        t_box = 1.0 * eps
        queries.append({
            "shape_id": f"sq_{eps:.0e}",
            "x_lo": 0.95 * sc, "x_hi": 4.05 * sc,
            "y_lo": 2.5 * sc - y_box, "y_hi": 2.5 * sc + y_box,
            "t_lo": math.pi - t_box, "t_hi": math.pi + t_box,
            "max_levels": 30,
            "clock_trials": 5000,
            "seed": 77801 + int(-math.log10(eps)),
        })

    res = run_cli("measure-pocket", {"shapes": shapes, "queries": queries})["results"]

    arc_vols = []
    sq_vols = []
    for i, eps in enumerate(eps_list):
        ra = res[2 * i]
        rs = res[2 * i + 1]
        ma = meta[f"arc35_{eps:.0e}"]
        ms = meta[f"sq_{eps:.0e}"]

        # Total 2-pocket measure = 2 * single pocket
        arc_lo, arc_mid, arc_hi = 2.0 * ra["vol_lower"], 2.0 * ra["vol_mid"], 2.0 * ra["vol_upper"]
        arc_theory = (64.0 / (15.0 * math.pi)) * (ma["r_phys"] ** 2) * (eps ** 2.5)
        arc_rel_err = abs(arc_mid - arc_theory) / arc_theory
        arc_vols.append(arc_mid)
        assert ra["rel_gap"] < 0.04, f"arc bracket gap too wide at eps={eps}: {ra['rel_gap']}"
        assert arc_lo <= arc_theory <= arc_hi, f"arc theory outside [lo, hi] at eps={eps}"
        assert arc_rel_err < 0.01, f"arc measure err={arc_rel_err:.4f} at eps={eps}: got {arc_mid:.6e}, theory {arc_theory:.6e}"

        sq_lo, sq_mid, sq_hi = 2.0 * rs["vol_lower"], 2.0 * rs["vol_mid"], 2.0 * rs["vol_upper"]
        sq_theory = (math.log(2.5) / math.pi) * (ms["scale"] ** 2) * (eps ** 2.0)
        sq_rel_err = abs(sq_mid - sq_theory) / sq_theory
        sq_vols.append(sq_mid)
        assert rs["rel_gap"] < 0.06, f"sq bracket gap too wide at eps={eps}: {rs['rel_gap']}"
        assert sq_lo <= sq_theory <= sq_hi, f"sq theory outside [lo, hi] at eps={eps}"
        assert sq_rel_err < 0.01, f"sq measure err={sq_rel_err:.4f} at eps={eps}: got {sq_mid:.6e}, theory {sq_theory:.6e}"

        # Verify exact Poisson clock rate 1/E[tau_fill] matches surviving 3D voxel measure (5,000 trials => SE ~1.4%)
        assert abs(ra["clock_rate_est"] - ra["vol_mid"]) / ra["vol_mid"] < 0.05
        assert abs(rs["clock_rate_est"] - rs["vol_mid"]) / rs["vol_mid"] < 0.05

    # Check empirical log-log slopes across [1e-2, 1e-3, 1e-4]
    slope_arc = float(np.polyfit(np.log(eps_list), np.log(arc_vols), 1)[0])
    slope_sq = float(np.polyfit(np.log(eps_list), np.log(sq_vols), 1)[0])
    assert abs(slope_arc - 2.5) < 0.01, f"arc slope {slope_arc} != 2.5"
    assert abs(slope_sq - 2.0) < 0.01, f"sq slope {slope_sq} != 2.0"


# ============================================================================
# TEST 5: End-to-End RSA Smoke Test (L = 24, 0 Overlaps, Surviving == 0, CRN)
# ============================================================================

def test_5_end_to_end_rsa_smoke_and_crn():
    shapes = [
        {"id": "arc35_q1000", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.000},
        {"id": "arc35_q1005", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.005},
        {"id": "arc35_closed", "kind": "continuous_c_arc", "rho": 3.5, "closed": True},
        {"id": "sq_w1000", "kind": "square_c_frame", "w": 1.000},
        {"id": "sq_w1005", "kind": "square_c_frame", "w": 1.005},
    ]
    miles = [10.0 ** (0.5 * k) for k in range(-2, 31)]
    tasks = []
    for sh in shapes:
        tasks.append({
            "label": sh["id"],
            "shape_id": sh["id"],
            "L": 24.0,
            "seed": 42001,
            "tau_prefill": 64.0,
            "tau_milestones": miles,
            "voxel_finish": True,
            "init_voxel_dx": 0.20,
            "init_voxel_nt": 32,
            "dump_poses": True,
            "dump_late_taus": True,
            "verify_overlap": True,
        })

    out1 = run_cli("run-batch", {"shapes": shapes, "tasks": tasks}, extra_args=["--workers", "4"])
    out2 = run_cli("run-batch", {"shapes": shapes, "tasks": tasks}, extra_args=["--workers", "1"])

    assert out1["summary"]["n_voxel_eliminated_fp64"] == len(tasks)
    assert out1["summary"]["n_voxel_incomplete"] == 0
    assert out1["summary"]["n_overlap_fail"] == 0

    for r1, r2 in zip(out1["results"], out2["results"]):
        assert r1["endpoint_status"] == "voxel_eliminated_fp64"
        assert r1["surviving_voxels"] == 0
        assert r1["overlap_pairs"] == 0
        assert r1["max_pair_pd"] <= 0.0
        assert 0.25 < r1["final_coverage"] < 0.70
        # Exact bitwise CRN reproducibility (4T == 1T)
        assert r1["final_accepted"] == r2["final_accepted"]
        assert r1["final_coverage"] == r2["final_coverage"]
        assert r1["tau_95"] == r2["tau_95"]
        assert r1["tau_last"] == r2["tau_last"]
        assert r1["poses"] == r2["poses"]

    # Sanity check: closed annulus coverage matches disk RSA * 4*rho/(rho+1)^2 ~ 0.547 * 14/20.25 ~ 0.378
    r_closed = [r for r in out1["results"] if r["shape_id"] == "arc35_closed"][0]
    assert 0.33 < r_closed["final_coverage"] < 0.43


# ============================================================================
# TEST 6: ULP-Boundary (q = 1 + 2^-52, w = 1 + 2^-52) Regression Test
# ============================================================================

def test_6_ulp_boundary_supercritical_conservativeness():
    """Regression test for an earlier boundary case: at q = 1 + 2^-52 (1 ULP above critical),
    (1 + q)^2 - 4 must NOT cancel to 0 and falsely prune a voxel containing the strictly valid
    antiparallel keyhole pose; same conservativeness check for square_c_frame at w = 1 + 2^-52."""
    eps_ulp = math.ldexp(1.0, -52)  # exact 2^-52
    q_ulp = 1.0 + eps_ulp
    w_ulp = 1.0 + eps_ulp
    assert q_ulp > 1.0 and w_ulp > 1.0

    shapes = [
        {"id": "arc28_ulp", "kind": "continuous_c_arc", "rho": 2.8, "q": q_ulp},
        {"id": "arc35_ulp", "kind": "continuous_c_arc", "rho": 3.5, "q": q_ulp},
        {"id": "arc45_ulp", "kind": "continuous_c_arc", "rho": 4.5, "q": q_ulp},
        {"id": "arc35_crit", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.0},
        {"id": "sq_ulp", "kind": "square_c_frame", "w": w_ulp},
        {"id": "sq_crit", "kind": "square_c_frame", "w": 1.0},
    ]
    meta = {s["id"]: s for s in run_cli("inspect-shapes", {"shapes": shapes})["shapes"]}

    # Verify cancellation-free lens_rad is strictly positive at q = 1 + 2^-52!
    for sid, rho in (("arc28_ulp", 2.8), ("arc35_ulp", 3.5), ("arc45_ulp", 4.5)):
        m = meta[sid]
        expected_r_lens = 0.5 * m["r_phys"] * math.sqrt((rho - 2.0) * (rho + 2.0) * eps_ulp * (4.0 + eps_ulp))
        assert m["lens_rad"] >= expected_r_lens, (
            f"{sid}: lens_rad={m['lens_rad']:.3e} < exact {expected_r_lens:.3e}"
        )
        assert m["lens_rad"] > 4e-9

    L = 24.0
    voxels = []
    # Check antiparallel keyhole poses across scales and host rotations for all 3 arc rhos at q = 1 + 2^-52
    for sid in ("arc28_ulp", "arc35_ulp", "arc45_ulp"):
        m = meta[sid]
        R, xm = m["R_phys"], m["xm"]
        for th0 in (0.0, 0.73, 2.31):
            ct0, st0 = math.cos(th0), math.sin(th0)
            for sgn in (-1.0, 1.0):
                wx = 12.0 + xm * ct0 - (sgn * R) * st0
                wy = 12.0 + xm * st0 + (sgn * R) * ct0
                wt = (th0 + math.pi) % (2.0 * math.pi)
                for h in (1e-10, 1e-8, 1e-5, 1e-2):
                    # Both centered on the valid pose AND off-center containing it near the voxel edge!
                    voxels.append({
                        "shape_id": sid, "L": L, "placed": [[12.0, 12.0, th0]],
                        "xc": wx, "yc": wy, "tc": wt, "hx": h, "hy": h, "ht": h, "node_budget": 31,
                    })
                    voxels.append({
                        "shape_id": sid, "L": L, "placed": [[12.0, 12.0, th0]],
                        "xc": wx + 0.8 * h, "yc": wy - 0.8 * h, "tc": wt + 0.5 * h,
                        "hx": h, "hy": h, "ht": h, "node_budget": 31,
                    })

    # Check antiparallel keyhole poses for square_c_frame at w = 1 + 2^-52
    sc = meta["sq_ulp"]["scale"]
    for th0 in (0.0, 0.73, 2.31):
        ct0, st0 = math.cos(th0), math.sin(th0)
        for sgn in (-1.0, 1.0):
            wx = 12.0 + (2.5 * sc) * ct0 - (sgn * 2.5 * sc) * st0
            wy = 12.0 + (2.5 * sc) * st0 + (sgn * 2.5 * sc) * ct0
            wt = (th0 + math.pi) % (2.0 * math.pi)
            for h in (1e-10, 1e-8, 1e-5, 1e-2):
                voxels.append({
                    "shape_id": "sq_ulp", "L": L, "placed": [[12.0, 12.0, th0]],
                    "xc": wx, "yc": wy, "tc": wt, "hx": h, "hy": h, "ht": h, "node_budget": 31,
                })
                voxels.append({
                    "shape_id": "sq_ulp", "L": L, "placed": [[12.0, 12.0, th0]],
                    "xc": wx + 0.8 * h, "yc": wy - 0.8 * h, "tc": wt + 0.5 * h,
                    "hx": h, "hy": h, "ht": h, "node_budget": 31,
                })

    res = run_cli("test-voxels", {"shapes": shapes, "voxels": voxels})["results"]
    n_false_elim = sum(1 for r in res if r["eliminated"])
    assert n_false_elim == 0, f"ULP-boundary conservativeness violation: {n_false_elim}/{len(res)} falsely eliminated!"

    # Verify exact critical q=1.0 and w=1.0 tangents STILL get eliminated cleanly
    m_ac = meta["arc35_crit"]
    m_sc = meta["sq_crit"]
    crit_voxels = [
        {"shape_id": "arc35_crit", "L": L, "placed": [[12.0, 12.0, 0.0]],
         "xc": 12.0 + m_ac["xm"], "yc": 12.0 - m_ac["R_phys"], "tc": math.pi, "hx": 0.02, "hy": 0.02, "ht": 0.02},
        {"shape_id": "sq_crit", "L": L, "placed": [[12.0, 12.0, 0.0]],
         "xc": 12.0 + 2.5 * m_sc["scale"], "yc": 12.0 + 2.5 * m_sc["scale"], "tc": math.pi, "hx": 0.02, "hy": 0.02, "ht": 0.02},
    ]
    crit_res = run_cli("test-voxels", {"shapes": shapes, "voxels": crit_voxels})["results"]
    assert crit_res[0]["analytical_killed"] and crit_res[0]["eliminated"]
    assert crit_res[1]["analytical_killed"] and crit_res[1]["eliminated"]


# ============================================================================
# TEST 7: Additional geometry cases Exact Counterexamples & Small-Box Self-Image Regression
# ============================================================================

def test_7_additional_geometry_cases():
    """Exact regressions for every engine item caught in Additional geometry cases:
      1. Outward-rounded circumradius fast-reject counterexample (rho=3.5, q=1.00005,
         theta=pi/2, dx=1.4484472626340539) -> MUST report overlap=True and pd > 0.
      2. Near-concentric small positive d > 0 counterexample (rho=1e16, q=4999999999999999,
         theta=+pi/2,-pi/2, dx=1.5450968080927582e-7) -> MUST report overlap=False and dist > 7.7e-8.
      3. Small-box self-image overlap (w=1, L=0.5 and rho=3.5, q=1, L=0.5) -> 0 accepted, 0 overlaps.
      4. zero_measure_critical_pruned_leaves exported, == 0 for supercritical runs.
    """
    shapes = [
        {"id": "arc35_5e5", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.00005},
        {"id": "arc_extreme", "kind": "continuous_c_arc", "rho": 1e16, "q": 4999999999999999.0},
        {"id": "sq_w1", "kind": "square_c_frame", "w": 1.0},
        {"id": "arc35_q1", "kind": "continuous_c_arc", "rho": 3.5, "q": 1.0},
        {"id": "sq_w1005", "kind": "square_c_frame", "w": 1.005},
    ]

    pairs = [
        # 1. circumradius fast-reject counterexample (true 80-digit penetration ~ 7.00e-17 > 0)
        {
            "shape_id": "arc35_5e5",
            "x1": 0.0, "y1": 0.0, "t1": 0.5 * math.pi,
            "x2": 1.4484472626340539, "y2": 0.0, "t2": 0.5 * math.pi,
        },
        # 1b. raw long-double displacement counterexample:
        #     x2 - x1 in double swallows 1e-16; exact Arb pd = +3.19558227e-17 > 0!
        {
            "shape_id": "arc35_5e5",
            "x1": 1e-16, "y1": 0.0, "t1": 0.5 * math.pi,
            "x2": 1.4484472626340539, "y2": 2e-8, "t2": 0.5 * math.pi,
        },
        # 2. near-concentric d > 0 counterexample (true dist > 7.7254e-8 >> 2r < 6.181e-9)
        {
            "shape_id": "arc_extreme",
            "x1": 0.0, "y1": 0.0, "t1": 0.5 * math.pi,
            "x2": 1.5450968080927582e-7, "y2": 0.0, "t2": -0.5 * math.pi,
        },
        # 2b. dx = 1e-162 underflow counterexample:
        #     dx^2 underflows to 0.0 in double, MUST NOT take concentric branch!
        #     Exact distance is 0.5 * 1e-162 = 5.0e-163 > 0 (and < 2r = 6.18e-9, so overlap == True).
        {
            "shape_id": "arc_extreme",
            "x1": 0.0, "y1": 0.0, "t1": 0.5 * math.pi,
            "x2": 1e-162, "y2": 0.0, "t2": -0.5 * math.pi,
        },
        # 2c. Literally concentric d == 0 MUST still report dist == 0 and overlap == True
        {
            "shape_id": "arc_extreme",
            "x1": 0.0, "y1": 0.0, "t1": 0.5 * math.pi,
            "x2": 0.0, "y2": 0.0, "t2": -0.5 * math.pi,
        },
    ]
    pres = run_cli("test-pairs", {"shapes": shapes, "pairs": pairs})["results"]
    assert pres[0]["overlap"] is True and pres[0]["pd"] > 5e-17, (
        f"Circumradius fast-reject regression failed: {pres[0]}"
    )
    assert pres[1]["overlap"] is True and abs(pres[1]["pd"] - 3.19558227017235e-17) < 2e-18, (
        f"Raw long-double displacement regression failed: {pres[1]}"
    )
    assert pres[2]["overlap"] is False and pres[2]["dist"] > 7.7e-8 and pres[2]["pd"] < 0.0, (
        f"Near-concentric d > 0 regression failed: {pres[2]}"
    )
    assert pres[3]["dist"] > 0.0 and abs(pres[3]["dist"] - 5.0e-163) < 1.0e-165 and pres[3]["overlap"] is True, (
        f"dx=1e-162 underflow regression failed (expected dist=5e-163 > 0): {pres[3]}"
    )
    assert pres[4]["overlap"] is True and pres[4]["dist"] == 0.0

    # 3. Small-box self-image check (w=1, L=0.5 and rho=3.5, q=1, L=0.5) + critical leaf counter check
    tasks = [
        {"label": "small_sq", "shape_id": "sq_w1", "L": 0.5, "seed": 9901,
         "tau_prefill": 16.0, "tau_milestones": [1.0, 10.0], "voxel_finish": True,
         "init_voxel_dx": 0.125, "init_voxel_nt": 16, "verify_overlap": True},
        {"label": "small_arc", "shape_id": "arc35_q1", "L": 0.5, "seed": 9902,
         "tau_prefill": 16.0, "tau_milestones": [1.0, 10.0], "voxel_finish": True,
         "init_voxel_dx": 0.125, "init_voxel_nt": 16, "verify_overlap": True},
        {"label": "sup_sq", "shape_id": "sq_w1005", "L": 24.0, "seed": 9903,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 1e6], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "verify_overlap": True},
        {"label": "crit_sq", "shape_id": "sq_w1", "L": 24.0, "seed": 9904,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 1e6], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "verify_overlap": True},
        # 4b. Aborted subdivision cap_hit MUST NOT inflate zero_measure_critical_pruned_leaves!
        {"label": "crit_sq_lvl0", "shape_id": "sq_w1", "L": 16.0, "seed": 16,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 64.0], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "max_voxel_levels": 0, "verify_overlap": True},
        {"label": "crit_sq_cap", "shape_id": "sq_w1", "L": 16.0, "seed": 16,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 64.0], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "max_voxel_levels": 10, "max_active_voxels": 500,
         "verify_overlap": True},
        {"label": "crit_arc_lvl0", "shape_id": "arc35_q1", "L": 16.0, "seed": 16,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 64.0], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "max_voxel_levels": 0, "verify_overlap": True},
        {"label": "crit_arc_cap", "shape_id": "arc35_q1", "L": 16.0, "seed": 16,
         "tau_prefill": 64.0, "tau_milestones": [1.0, 64.0], "voxel_finish": True,
         "init_voxel_dx": 0.20, "init_voxel_nt": 32, "max_voxel_levels": 10, "max_active_voxels": 500,
         "verify_overlap": True},
    ]
    bres = run_cli("run-batch", {"shapes": shapes, "tasks": tasks}, extra_args=["--workers", "6"])
    by_lbl = {r["label"]: r for r in bres["results"]}
    for lbl in ("small_sq", "small_arc"):
        r = by_lbl[lbl]
        assert r["final_accepted"] == 0, f"{lbl} accepted self-overlapping particle!"
        assert r["overlap_pairs"] == 0
        assert r["surviving_voxels"] == 0
        assert r["endpoint_status"] == "voxel_eliminated_fp64"
    # Supercritical run must NEVER increment critical zero-measure pruned leaves
    assert by_lbl["sup_sq"]["zero_measure_critical_pruned_leaves"] == 0
    assert by_lbl["sup_sq"]["endpoint_status"] == "voxel_eliminated_fp64"
    assert by_lbl["crit_sq"]["zero_measure_critical_pruned_leaves"] >= 0
    assert by_lbl["crit_sq"]["endpoint_status"] == "voxel_eliminated_fp64"
    # Aborted cap_hit subdivision MUST match immediate level-0 abort exactly (no speculative leaf inflation)
    for prefix in ("crit_sq", "crit_arc"):
        r0 = by_lbl[f"{prefix}_lvl0"]
        rc = by_lbl[f"{prefix}_cap"]
        assert r0["endpoint_status"] == "voxel_incomplete" and rc["endpoint_status"] == "voxel_incomplete"
        assert rc["final_voxel_level"] == 0 and r0["final_voxel_level"] == 0
        assert rc["surviving_voxels"] == r0["surviving_voxels"] > 500
        assert rc["zero_measure_critical_pruned_leaves"] == r0["zero_measure_critical_pruned_leaves"], (
            f"{prefix}: cap_hit inflated critical leaves: cap={rc['zero_measure_critical_pruned_leaves']} "
            f"vs lvl0={r0['zero_measure_critical_pruned_leaves']}"
        )
