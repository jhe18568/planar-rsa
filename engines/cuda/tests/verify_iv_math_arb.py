#!/usr/bin/env python3
"""
Exhaustive 60-digit (200-bit) python-flint (flint.arb) verification suite for
Layer 0 (iv_math.cuh).

Tests >= 1,400,000 adversarial + random point and wide-interval cases across
ALL interval arithmetic, certified elementary, disk lens area, exact rational
half-angle rotation, and IvGrad<3> centered-form AD operations.

Asserts 0 outward-enclosure violations and reports exact ULP tightness.
"""

import argparse
import math
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

import numpy as np
import flint
from flint import arb, ctx

PREC_BITS = 200        # ~60 decimal digits (> 50-digit requirement)
PREC_ESCALATE = 4096   # ~1233 decimal digits for subnormal/tiny-perturbation tie-breaks
DBL_MAX = sys.float_info.max
DBL_TRUE_MIN = math.nextafter(0.0, 1.0)


def f64_to_ordered_i64(x: float) -> int:
    u = struct.unpack("<Q", struct.pack("<d", x))[0]
    if u & (1 << 63):
        return -(u & 0x7FFFFFFFFFFFFFFF)
    return int(u)


def ulp_width(lo: float, hi: float) -> int:
    if math.isnan(lo) or math.isnan(hi):
        return -1
    if lo == hi:
        return 0
    if not (math.isfinite(lo) and math.isfinite(hi)):
        # Tightest possible IEEE-754 overflow enclosure is [DBL_MAX, +inf] or [-inf, -DBL_MAX]
        if (lo == DBL_MAX and hi == math.inf) or (lo == -math.inf and hi == -DBL_MAX):
            return 1
        return -2  # unbounded / infinite
    return f64_to_ordered_i64(hi) - f64_to_ordered_i64(lo)


def check_encloses_arb(out_lo: float, out_hi: float, y: arb, recompute_fn=None) -> bool:
    """Rigorous outward-enclosure check with automatic 4096-bit precision escalation
    whenever an endpoint overlaps the 200-bit arb ball (e.g., 1e-154 + 5e-324 or atan(5e-324)).
    Returns True ONLY when strictly proven out_lo <= y_exact <= out_hi."""
    if math.isnan(out_lo) or math.isnan(out_hi) or out_lo > out_hi:
        return False
    lo_ok = (out_lo == -math.inf) or bool(arb(out_lo) <= y)
    hi_ok = (out_hi == math.inf) or bool(y <= arb(out_hi))
    if lo_ok and hi_ok:
        return True
    # Fast reject if strictly outside the 200-bit arb ball (definite violation).
    if not lo_ok and not arb(out_lo).overlaps(y):
        return False
    if not hi_ok and not arb(out_hi).overlaps(y):
        return False
    # Endpoint overlapped the 200-bit ball: escalate to 4096-bit (~1233 digits) flint.arb!
    if recompute_fn is None:
        return False
    old_prec = ctx.prec
    try:
        ctx.prec = PREC_ESCALATE
        y_hi = recompute_fn()
        lo_ok2 = (out_lo == -math.inf) or bool(arb(out_lo) <= y_hi)
        hi_ok2 = (out_hi == math.inf) or bool(y_hi <= arb(out_hi))
        return lo_ok2 and hi_ok2
    finally:
        ctx.prec = old_prec


def unit_lens_arb(d: arb) -> arb:
    if d <= 0:
        return arb.pi()
    if d >= 2:
        return arb(0)
    half_d = d / 2
    return arb(2) * half_d.acos() - d * (arb(1) - half_d * half_d).sqrt()


def disk_lens_arb(d: arb, r1: arb, r2: arb) -> arb:
    if r1 <= 0 or r2 <= 0:
        return arb(0)
    if d >= r1 + r2:
        return arb(0)
    if r1 == r2:
        return r1 * r1 * unit_lens_arb(d / r1)
    if r1 > r2:
        r1, r2 = r2, r1
    if d <= r2 - r1:
        return arb.pi() * r1 * r1
    # Zero-cancellation Heron half-angle formula at high precision:
    #   alpha1 = 2*atan(sqrt((a*c)/(b*p))), alpha2 = 2*atan(sqrt((a*b)/(c*p)))
    a = r1 + r2 - d
    b = d + r1 - r2
    c = d + r2 - r1
    p = d + r1 + r2
    alpha1 = arb(2) * ((a * c) / (b * p)).sqrt().atan()
    alpha2 = arb(2) * ((a * b) / (c * p)).sqrt().atan()
    tri2 = (a * b * c * p).sqrt() / arb(2)
    return r1 * r1 * alpha1 + r2 * r2 * alpha2 - tri2


def composite_arb_val_grad(x0_f: float, x1_f: float, t_f: float):
    """Exact 200-bit flint.arb value and 3 partial derivatives of composite."""
    x0 = arb(x0_f)
    x1 = arb(x1_f)
    t = arb(t_f)

    # Half-angle rotation of (1.1, -0.3) with chart_sign = +1
    px = arb(1.1)
    py = arb(-0.3)
    denom = arb(1) + t * t
    c = (arb(1) - t * t) / denom
    s = (arb(2) * t) / denom
    dtheta_dt = arb(2) / denom

    rx = c * px - s * py
    ry = s * px + c * py
    drx_dt = -dtheta_dt * ry
    dry_dt = dtheta_dt * rx

    dx = rx - x0
    dy = ry - x1
    d = (dx * dx + dy * dy).sqrt()
    dd_dx0 = -dx / d
    dd_dx1 = -dy / d
    dd_dt = (dx * drx_dt + dy * dry_dt) / d

    r1 = arb(0.5) + arb(0.1) * x0
    r2 = arb(0.6) + arb(0.1) * x1
    dr1_dx0 = arb(0.1)
    dr2_dx1 = arb(0.1)

    area = disk_lens_arb(d, r1, r2)
    # Exact partial derivatives of disk_lens_area(d, r1, r2)
    if d >= r1 + r2:
        dA_dd = arb(0)
        dA_dr1 = arb(0)
        dA_dr2 = arb(0)
    elif d <= r2 - r1:
        dA_dd = arb(0)
        dA_dr1 = arb(2) * arb.pi() * r1
        dA_dr2 = arb(0)
    elif d <= r1 - r2:
        dA_dd = arb(0)
        dA_dr1 = arb(0)
        dA_dr2 = arb(2) * arb.pi() * r2
    else:
        a = r1 + r2 - d
        b = d + r1 - r2
        cc = d + r2 - r1
        p = d + r1 + r2
        dA_dd = -(a * b * cc * p).sqrt() / d
        c1 = (d * d + r1 * r1 - r2 * r2) / (arb(2) * d * r1)
        c2 = (d * d + r2 * r2 - r1 * r1) / (arb(2) * d * r2)
        dA_dr1 = arb(2) * r1 * c1.acos()
        dA_dr2 = arb(2) * r2 * c2.acos()

    dA_dx0 = dA_dd * dd_dx0 + dA_dr1 * dr1_dx0
    dA_dx1 = dA_dd * dd_dx1 + dA_dr2 * dr2_dx1
    dA_dt = dA_dd * dd_dt

    eA = (-area).exp()
    half_t = arb(0.5) * t
    ac = half_t.acos()
    at = (x0 + x1).atan()

    val = eA + arb(0.25) * ac + arb(0.1) * at
    u_sum = x0 + x1
    dat_du = arb(0.1) / (arb(1) + u_sum * u_sum)
    df_dx0 = -eA * dA_dx0 + dat_du
    df_dx1 = -eA * dA_dx1 + dat_du
    df_dt = -eA * dA_dt - arb(0.125) / (arb(1) - half_t * half_t).sqrt()
    return val, (df_dx0, df_dx1, df_dt)


def _sample_points_in_iv(lo: float, hi: float, k: int, rng: np.random.Generator) -> List[float]:
    if lo == hi:
        return [lo]
    pts = [lo, hi]
    if lo < 0.0 < hi:
        pts.append(0.0)
    mid = 0.5 * lo + 0.5 * hi
    if lo <= mid <= hi:
        pts.append(mid)
    if k > 0:
        span = hi - lo
        if math.isfinite(span) and span > 0.0:
            us = rng.random(k)
            for u in us:
                v = lo + float(u) * span
                if lo <= v <= hi:
                    pts.append(v)
    return pts


def _verify_worker(args):
    """Worker process verifying a slice of cases against 200-bit flint.arb."""
    op, in_slice, out_slice, n_point_in_slice, seed = args
    ctx.prec = PREC_BITS
    rng = np.random.default_rng(seed)

    violations = 0
    first_fail = None
    max_ulp = 0
    worst_input = None
    ulp_hist_small = []  # store point ULP widths for percentile stats
    cf_ratios = []

    n = len(out_slice)

    if op in ("add", "sub", "mul", "div", "hypot"):
        def eval_bin(pa_f: float, pb_f: float) -> arb:
            a = arb(pa_f)
            b = arb(pb_f)
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "div":
                return a / b
            return (a * a + b * b).sqrt()

        for i in range(n):
            alo, ahi, blo, bhi = in_slice[i]
            olo, ohi = out_slice[i]
            is_pt = (alo == ahi and blo == bhi)
            if is_pt:
                pa_f, pb_f = float(alo), float(blo)
                y = eval_bin(pa_f, pb_f)
                if not check_encloses_arb(float(olo), float(ohi), y, lambda: eval_bin(pa_f, pb_f)):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (alo, blo), (olo, ohi), str(y))
                else:
                    uw = ulp_width(float(olo), float(ohi))
                    if uw >= 0:
                        ulp_hist_small.append(uw)
                        if uw > max_ulp:
                            max_ulp = uw
                            worst_input = (pa_f, pb_f, float(olo), float(ohi))
            else:
                pts_a = _sample_points_in_iv(float(alo), float(ahi), 2, rng)
                pts_b = _sample_points_in_iv(float(blo), float(bhi), 2, rng)
                for pa in pts_a:
                    for pb in pts_b:
                        if op == "div" and pb == 0.0:
                            continue
                        y = eval_bin(pa, pb)
                        if not check_encloses_arb(float(olo), float(ohi), y, lambda: eval_bin(pa, pb)):
                            violations += 1
                            if first_fail is None:
                                first_fail = (i, (alo, ahi, blo, bhi, pa, pb), (olo, ohi), str(y))
                            break
                    if violations and first_fail is not None and first_fail[0] == i:
                        break

    elif op == "atan2":
        for i in range(n):
            ylo, yhi, xlo, xhi = in_slice[i]
            olo, ohi = out_slice[i]
            is_pt = (ylo == yhi and xlo == xhi)
            if is_pt:
                py_f, px_f = float(ylo), float(xlo)
                y_val = arb.atan2(arb(py_f), arb(px_f))
                if not check_encloses_arb(float(olo), float(ohi), y_val,
                                          lambda: arb.atan2(arb(py_f), arb(px_f))):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (ylo, xlo), (olo, ohi), str(y_val))
                else:
                    uw = ulp_width(float(olo), float(ohi))
                    if uw >= 0:
                        ulp_hist_small.append(uw)
                        if uw > max_ulp:
                            max_ulp = uw
                            worst_input = (py_f, px_f, float(olo), float(ohi))
            else:
                pts_y = _sample_points_in_iv(float(ylo), float(yhi), 2, rng)
                pts_x = _sample_points_in_iv(float(xlo), float(xhi), 2, rng)
                for py in pts_y:
                    for px in pts_x:
                        y_val = arb.atan2(arb(py), arb(px))
                        if not check_encloses_arb(float(olo), float(ohi), y_val,
                                                  lambda: arb.atan2(arb(py), arb(px))):
                            violations += 1
                            if first_fail is None:
                                first_fail = (i, (ylo, yhi, xlo, xhi, py, px), (olo, ohi), str(y_val))
                            break
                    if violations and first_fail is not None and first_fail[0] == i:
                        break

    elif op in ("sqr", "sqrt", "exp", "atan", "acos", "asin", "unit_lens", "half_lens", "jung_lens"):
        def eval_un(p_f: float) -> arb:
            x = arb(p_f)
            if op == "sqr":
                return x * x
            if op == "sqrt":
                return x.sqrt()
            if op == "exp":
                return x.exp()
            if op == "atan":
                return x.atan()
            if op == "acos":
                return x.acos()
            if op == "asin":
                return x.asin()
            if op == "unit_lens":
                return unit_lens_arb(x)
            if op == "half_lens":
                return unit_lens_arb(arb(2) * x) / arb(4)
            return unit_lens_arb(arb(3).sqrt() * x) / arb(3)

        for i in range(n):
            alo, ahi = in_slice[i]
            olo, ohi = out_slice[i]
            is_pt = (alo == ahi)
            pts = [float(alo)] if is_pt else _sample_points_in_iv(float(alo), float(ahi), 3, rng)
            for p in pts:
                y = eval_un(p)
                if not check_encloses_arb(float(olo), float(ohi), y, lambda: eval_un(p)):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (alo, ahi, p), (olo, ohi), str(y))
                    break
            if is_pt and (first_fail is None or first_fail[0] != i):
                uw = ulp_width(float(olo), float(ohi))
                if uw >= 0:
                    ulp_hist_small.append(uw)
                    if uw > max_ulp:
                        max_ulp = uw
                        worst_input = (float(alo), float(olo), float(ohi))

    elif op == "disk_lens":
        for i in range(n):
            dlo, dhi, r1lo, r1hi, r2lo, r2hi = in_slice[i]
            olo, ohi = out_slice[i]
            is_pt = (dlo == dhi and r1lo == r1hi and r2lo == r2hi)
            if is_pt:
                df, r1f, r2f = float(dlo), float(r1lo), float(r2lo)
                y = disk_lens_arb(arb(df), arb(r1f), arb(r2f))
                if not check_encloses_arb(float(olo), float(ohi), y,
                                          lambda: disk_lens_arb(arb(df), arb(r1f), arb(r2f))):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (df, r1f, r2f), (olo, ohi), str(y))
                else:
                    uw = ulp_width(float(olo), float(ohi))
                    if uw >= 0:
                        ulp_hist_small.append(uw)
                        if uw > max_ulp:
                            max_ulp = uw
                            worst_input = (df, r1f, r2f, float(olo), float(ohi))
            else:
                corners = [
                    (float(dhi), float(r1lo), float(r2lo)),
                    (float(dlo), float(r1hi), float(r2hi)),
                    (0.5 * float(dlo + dhi), 0.5 * float(r1lo + r1hi), 0.5 * float(r2lo + r2hi)),
                ]
                for pd, pr1, pr2 in corners:
                    y = disk_lens_arb(arb(pd), arb(pr1), arb(pr2))
                    if not check_encloses_arb(float(olo), float(ohi), y,
                                              lambda: disk_lens_arb(arb(pd), arb(pr1), arb(pr2))):
                        violations += 1
                        if first_fail is None:
                            first_fail = (i, (dlo, dhi, r1lo, r1hi, r2lo, r2hi, pd, pr1, pr2), (olo, ohi), str(y))
                        break

    elif op == "half_angle":
        def eval_ha_c(p_f: float, sgn_f: float) -> arb:
            t = arb(p_f)
            s = arb(1) if sgn_f >= 0.0 else arb(-1)
            return s * (arb(1) - t * t) / (arb(1) + t * t)

        def eval_ha_s(p_f: float, sgn_f: float) -> arb:
            t = arb(p_f)
            s = arb(1) if sgn_f >= 0.0 else arb(-1)
            return s * (arb(2) * t) / (arb(1) + t * t)

        for i in range(n):
            tlo, thi, sgn_f = in_slice[i]
            clo, chi, slo, shi = out_slice[i]
            sf = float(sgn_f)
            is_pt = (tlo == thi)
            pts = [float(tlo)] if is_pt else _sample_points_in_iv(float(tlo), float(thi), 3, rng)
            for p in pts:
                c_true = eval_ha_c(p, sf)
                s_true = eval_ha_s(p, sf)
                if not (check_encloses_arb(float(clo), float(chi), c_true, lambda: eval_ha_c(p, sf)) and
                        check_encloses_arb(float(slo), float(shi), s_true, lambda: eval_ha_s(p, sf))):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (tlo, thi, sgn_f, p), (clo, chi, slo, shi), (str(c_true), str(s_true)))
                    break
            if is_pt and (first_fail is None or first_fail[0] != i):
                uw_c = ulp_width(float(clo), float(chi))
                uw_s = ulp_width(float(slo), float(shi))
                uw = max(uw_c, uw_s)
                if uw >= 0:
                    ulp_hist_small.append(uw)
                    if uw > max_ulp:
                        max_ulp = uw
                        worst_input = (float(tlo), sf, uw_c, uw_s)

    elif op == "rotate_half_angle":
        def eval_rot(px_f: float, py_f: float, pt_f: float, sf: float):
            t = arb(pt_f)
            s = arb(1) if sf >= 0.0 else arb(-1)
            den = arb(1) + t * t
            c_t = s * (arb(1) - t * t) / den
            s_t = s * (arb(2) * t) / den
            return (c_t * arb(px_f) - s_t * arb(py_f),
                    s_t * arb(px_f) + c_t * arb(py_f))

        for i in range(n):
            xlo, xhi, ylo, yhi, tlo, thi, sgn_f = in_slice[i]
            rxlo, rxhi, rylo, ryhi = out_slice[i]
            sf = float(sgn_f)
            is_pt = (xlo == xhi and ylo == yhi and tlo == thi)
            if is_pt:
                px_f, py_f, pt_f = float(xlo), float(ylo), float(tlo)
                rx_t, ry_t = eval_rot(px_f, py_f, pt_f, sf)
                if not (check_encloses_arb(float(rxlo), float(rxhi), rx_t, lambda: eval_rot(px_f, py_f, pt_f, sf)[0]) and
                        check_encloses_arb(float(rylo), float(ryhi), ry_t, lambda: eval_rot(px_f, py_f, pt_f, sf)[1])):
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (px_f, py_f, pt_f, sf), (rxlo, rxhi, rylo, ryhi), (str(rx_t), str(ry_t)))
                else:
                    # Norm-relative ULP width (eliminates benign axis-cancellation when rx or ry ~ 0)
                    norm_ref = max(math.hypot(px_f, py_f), DBL_TRUE_MIN)
                    norm_ulp = math.ulp(norm_ref)
                    uw = int(math.ceil(max(float(rxhi - rxlo), float(ryhi - rylo)) / norm_ulp))
                    ulp_hist_small.append(uw)
                    if uw > max_ulp:
                        max_ulp = uw
                        worst_input = (px_f, py_f, pt_f, sf)
            else:
                pts_x = _sample_points_in_iv(float(xlo), float(xhi), 1, rng)
                pts_y = _sample_points_in_iv(float(ylo), float(yhi), 1, rng)
                pts_t = _sample_points_in_iv(float(tlo), float(thi), 2, rng)
                bad = False
                for px in pts_x:
                    for py in pts_y:
                        for pt in pts_t:
                            rx_t, ry_t = eval_rot(px, py, pt, sf)
                            if not (check_encloses_arb(float(rxlo), float(rxhi), rx_t, lambda: eval_rot(px, py, pt, sf)[0]) and
                                    check_encloses_arb(float(rylo), float(ryhi), ry_t, lambda: eval_rot(px, py, pt, sf)[1])):
                                violations += 1
                                if first_fail is None:
                                    first_fail = (i, (xlo, xhi, ylo, yhi, tlo, thi, px, py, pt),
                                                  (rxlo, rxhi, rylo, ryhi), (str(rx_t), str(ry_t)))
                                bad = True
                                break
                        if bad:
                            break
                    if bad:
                        break

    elif op == "grad3_composite":
        for i in range(n):
            x0lo, x0hi, x1lo, x1hi, tlo, thi = in_slice[i]
            cflo, cfhi, vlo, vhi, d0lo, d0hi, d1lo, d1hi, d2lo, d2hi = out_slice[i]
            is_pt = (x0lo == x0hi and x1lo == x1hi and tlo == thi)
            if is_pt:
                px0, px1, pt = float(x0lo), float(x1lo), float(tlo)
                val, (g0, g1, g2) = composite_arb_val_grad(px0, px1, pt)
                ok = (check_encloses_arb(float(cflo), float(cfhi), val, lambda: composite_arb_val_grad(px0, px1, pt)[0]) and
                      check_encloses_arb(float(vlo), float(vhi), val, lambda: composite_arb_val_grad(px0, px1, pt)[0]) and
                      check_encloses_arb(float(d0lo), float(d0hi), g0, lambda: composite_arb_val_grad(px0, px1, pt)[1][0]) and
                      check_encloses_arb(float(d1lo), float(d1hi), g1, lambda: composite_arb_val_grad(px0, px1, pt)[1][1]) and
                      check_encloses_arb(float(d2lo), float(d2hi), g2, lambda: composite_arb_val_grad(px0, px1, pt)[1][2]))
                if not ok:
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, (px0, px1, pt),
                                      (cflo, cfhi, d0lo, d0hi, d1lo, d1hi, d2lo, d2hi),
                                      (str(val), str(g0), str(g1), str(g2)))
                else:
                    uw = ulp_width(float(cflo), float(cfhi))
                    if uw >= 0:
                        ulp_hist_small.append(uw)
                        if uw > max_ulp:
                            max_ulp = uw
                            worst_input = (px0, px1, pt)
            else:
                if (cfhi - cflo) > (vhi - vlo) + 1e-15:
                    violations += 1
                    if first_fail is None:
                        first_fail = (i, "cf wider than val", (cflo, cfhi), (vlo, vhi))
                    continue
                if vhi > vlo:
                    cf_ratios.append((cfhi - cflo) / (vhi - vlo))
                pts = [
                    (float(x0lo), float(x1lo), float(tlo)),
                    (float(x0hi), float(x1hi), float(thi)),
                    (float(x0lo), float(x1hi), float(tlo)),
                    (float(x0hi), float(x1lo), float(thi)),
                    (0.5 * float(x0lo + x0hi), 0.5 * float(x1lo + x1hi), 0.5 * float(tlo + thi)),
                ]
                for _ in range(2):
                    u0, u1, u2 = rng.random(3)
                    pts.append((float(x0lo + u0 * (x0hi - x0lo)),
                                float(x1lo + u1 * (x1hi - x1lo)),
                                float(tlo + u2 * (thi - tlo))))
                for px0, px1, pt in pts:
                    val, (g0, g1, g2) = composite_arb_val_grad(px0, px1, pt)
                    ok = (check_encloses_arb(float(cflo), float(cfhi), val, lambda: composite_arb_val_grad(px0, px1, pt)[0]) and
                          check_encloses_arb(float(vlo), float(vhi), val, lambda: composite_arb_val_grad(px0, px1, pt)[0]) and
                          check_encloses_arb(float(d0lo), float(d0hi), g0, lambda: composite_arb_val_grad(px0, px1, pt)[1][0]) and
                          check_encloses_arb(float(d1lo), float(d1hi), g1, lambda: composite_arb_val_grad(px0, px1, pt)[1][1]) and
                          check_encloses_arb(float(d2lo), float(d2hi), g2, lambda: composite_arb_val_grad(px0, px1, pt)[1][2]))
                    if not ok:
                        violations += 1
                        if first_fail is None:
                            first_fail = (i, (x0lo, x0hi, x1lo, x1hi, tlo, thi, px0, px1, pt),
                                          (cflo, cfhi, d0lo, d0hi, d1lo, d1hi, d2lo, d2hi),
                                          (str(val), str(g0), str(g1), str(g2)))
                        break

    p50 = float(np.median(ulp_hist_small)) if ulp_hist_small else 0.0
    p99 = float(np.percentile(ulp_hist_small, 99)) if ulp_hist_small else 0.0
    mean_cf_ratio = float(np.mean(cf_ratios)) if cf_ratios else 1.0
    return violations, first_fail, max_ulp, worst_input, p50, p99, len(ulp_hist_small), mean_cf_ratio


def log_signed_samples(rng: np.random.Generator, n: int, exp_lo: float = -300.0, exp_hi: float = 300.0):
    exps = rng.uniform(exp_lo, exp_hi, size=n)
    signs = rng.choice([-1.0, 1.0], size=n)
    return signs * np.power(10.0, exps)


def make_inputs(op: str, n_total: int, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """Build adversarial + random point and wide-interval inputs."""
    n_pt = int(n_total * 0.65)
    n_wide = n_total - n_pt

    if op in ("add", "sub", "mul", "div", "hypot"):
        adv_vals = np.array([
            0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN, 1e-300, -1e-300, 1e-154, -1e-154,
            1e-15, -1e-15, 1e-12, -1e-12, 0.1, -0.1, 1.0 / 3.0, -1.0 / 3.0,
            0.5, -0.5, 1.0 - 1e-15, 1.0, 1.0 + 1e-15, -1.0 + 1e-15, -1.0,
            2.0 - 1e-15, 2.0, 3.0, 7.0, 100.0, -100.0, 1e15, -1e15,
            1e150, -1e150, 1e300, -1e300, DBL_MAX * 0.5, -DBL_MAX * 0.5
        ], dtype=np.float64)
        # All pairs of adversarial values
        aa, bb = np.meshgrid(adv_vals, adv_vals)
        aa = aa.ravel()
        bb = bb.ravel()
        if op == "div":
            mask = bb != 0.0
            aa, bb = aa[mask], bb[mask]
        k_adv = min(len(aa), n_pt // 2)
        aa_pt = np.concatenate([aa[:k_adv], log_signed_samples(rng, n_pt - k_adv, -290, 290)])
        bb_pt = np.concatenate([bb[:k_adv], log_signed_samples(rng, n_pt - k_adv, -290, 290)])
        if op == "div":
            bb_pt = np.where(bb_pt == 0.0, 1.0, bb_pt)
        pt_arr = np.stack([aa_pt, aa_pt, bb_pt, bb_pt], axis=1)

        # Wide intervals (including straddling 0, small widths, huge widths)
        a0 = log_signed_samples(rng, n_wide, -100, 100)
        b0 = log_signed_samples(rng, n_wide, -100, 100)
        da = np.abs(a0) * np.power(10.0, rng.uniform(-15, 0.5, size=n_wide))
        db = np.abs(b0) * np.power(10.0, rng.uniform(-15, 0.5, size=n_wide))
        alo, ahi = a0 - da, a0 + da
        blo, bhi = b0 - db, b0 + db
        if op == "div":
            # Keep denominator non-zero for finite-value comparison (0-in-denom tested in C++)
            bhi = np.where((blo <= 0.0) & (bhi >= 0.0), np.abs(blo) + np.abs(bhi) + 1e-3, bhi)
            blo = np.where((blo <= 0.0) & (bhi >= 0.0), 1e-6, blo)
        wide_arr = np.stack([alo, ahi, blo, bhi], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "atan2":
        adv_xy = np.array([
            0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN, 1e-300, -1e-300, 1e-15, -1e-15,
            1e-7, -1e-7, 0.21875, -0.21875, 0.4375, -0.4375, 0.6875, -0.6875,
            1.0 - 1e-15, 1.0, -1.0 + 1e-15, -1.0, 2.0, -2.0, 100.0, -100.0,
            1e15, -1e15, 1e300, -1e300
        ], dtype=np.float64)
        yy, xx = np.meshgrid(adv_xy, adv_xy)
        yy, xx = yy.ravel(), xx.ravel()
        k_adv = min(len(yy), n_pt // 2)
        y_pt = np.concatenate([yy[:k_adv], log_signed_samples(rng, n_pt - k_adv, -290, 290)])
        x_pt = np.concatenate([xx[:k_adv], log_signed_samples(rng, n_pt - k_adv, -290, 290)])
        pt_arr = np.stack([y_pt, y_pt, x_pt, x_pt], axis=1)

        # Wide boxes across all quadrants, axes, branch cut, origin
        yc = rng.uniform(-5.0, 5.0, size=n_wide)
        xc = rng.uniform(-5.0, 5.0, size=n_wide)
        dy = np.power(10.0, rng.uniform(-14, 0.6, size=n_wide))
        dx = np.power(10.0, rng.uniform(-14, 0.6, size=n_wide))
        ylo, yhi = yc - dy, yc + dy
        xlo, xhi = xc - dx, xc + dx
        # Explicitly inject branch-cut & axis-touching boxes
        special_boxes = np.array([
            [-1.0, 1.0, -2.0, -1.0],   # crosses -x branch cut
            [0.0, 1.0, -2.0, -1.0],    # touches -x from above
            [-1.0, 0.0, -2.0, -1.0],   # touches -x from below
            [0.0, 0.0, -2.0, -1.0],    # on -x axis
            [-1.0, 1.0, 0.0, 2.0],     # touches origin on right
            [0.0, 1.0, 0.0, 2.0],      # Q1 touching origin
            [-1.0, 1.0, -1.0, 1.0],    # encloses origin
            [1.0, 2.0, -1.0, 1.0],     # crosses +y axis
            [-2.0, -1.0, -1.0, 1.0],   # crosses -y axis
            [-1e-15, 1e-15, -1.0, -0.5],
            [0.0, 1e-15, -1.0, -0.5],
        ], dtype=np.float64)
        wide_arr = np.vstack([special_boxes, np.stack([ylo, yhi, xlo, xhi], axis=1)[:n_wide - len(special_boxes)]])
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "sqr":
        adv = np.array([
            0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN, 1e-300, -1e-300, 1e-154, -1e-154,
            1e-15, -1e-15, 1.0 - 1e-15, 1.0, -1.0, 2.0, -2.0, 100.0, -100.0,
            1e153, -1e153, 1e154, -1e154, 1e200, -1e200
        ], dtype=np.float64)
        x_pt = np.concatenate([adv, log_signed_samples(rng, n_pt - len(adv), -160, 160)])
        pt_arr = np.stack([x_pt, x_pt], axis=1)
        xc = log_signed_samples(rng, n_wide, -140, 140)
        dx = np.abs(xc) * np.power(10.0, rng.uniform(-14, 1.0, size=n_wide))
        wide_arr = np.stack([xc - dx, xc + dx], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "sqrt":
        adv = np.array([
            0.0, DBL_TRUE_MIN, 2.0 * DBL_TRUE_MIN, 3.0 * DBL_TRUE_MIN, 1e-300, 1e-15,
            1.0 - 1e-15, 1.0, 1.0 + 1e-15, 2.0, 3.0, 4.0, 9.0, 16.0, 100.0,
            1e15, 1e150, 1e300, DBL_MAX
        ], dtype=np.float64)
        x_pt = np.concatenate([adv, np.power(10.0, rng.uniform(-307, 307, size=n_pt - len(adv)))])
        pt_arr = np.stack([x_pt, x_pt], axis=1)
        lo = np.power(10.0, rng.uniform(-250, 250, size=n_wide))
        hi = lo * (1.0 + np.power(10.0, rng.uniform(-15, 2.0, size=n_wide)))
        lo[:100] = 0.0
        wide_arr = np.stack([lo, hi], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "exp":
        adv = np.array([
            0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN, 1e-300, -1e-300, 1e-15, -1e-15,
            1e-12, -1e-12, 0.34657359027997264, -0.34657359027997264,
            0.5, -0.5, math.log(2.0), -math.log(2.0), 1.0, -1.0,
            1.0 - 1e-15, -1.0 + 1e-15, 10.0, -10.0, 100.0, -100.0,
            500.0, -500.0, 709.0, 709.7, 709.78, 709.7827128933839,
            709.7827128933840, 710.0, 720.0,
            -708.0, -708.396, -740.0, -744.44, -744.4400719213812, -745.0, -800.0
        ], dtype=np.float64)
        rem = n_pt - len(adv)
        p1 = rng.uniform(-745.0, 709.78, size=rem // 2)
        p2 = rng.uniform(-10.0, 10.0, size=rem // 4)
        p3 = log_signed_samples(rng, rem - len(p1) - len(p2), -300, 2.8)
        p3 = np.clip(p3, -745.0, 709.78)
        x_pt = np.concatenate([adv, p1, p2, p3])
        pt_arr = np.stack([x_pt, x_pt], axis=1)

        lo = rng.uniform(-740.0, 708.0, size=n_wide)
        w = np.power(10.0, rng.uniform(-15, 1.0, size=n_wide))
        hi = np.minimum(709.78, lo + w)
        wide_arr = np.stack([lo, hi], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "atan":
        adv = np.array([
            0.0, DBL_TRUE_MIN, -DBL_TRUE_MIN, 1e-300, -1e-300, 2.0**-28, -(2.0**-28),
            math.nextafter(2.0**-28, 1.0), 1e-15, -1e-15, 1e-12, -1e-12,
            0.21875, math.nextafter(0.21875, 0.0), math.nextafter(0.21875, 1.0),
            -0.21875, 0.4375, -0.4375, 0.4375 + 1e-15, 0.4375 - 1e-15,
            0.6875, math.nextafter(0.6875, 0.0), math.nextafter(0.6875, 1.0),
            -0.6875, 1.0 - 1e-15, 1.0, 1.0 + 1e-15, -1.0 + 1e-15, -1.0, -1.0 - 1e-15,
            2.0, -2.0, 10.0, -10.0, 100.0, -100.0, 1e15, -1e15, 1e300, -1e300, DBL_MAX, -DBL_MAX
        ], dtype=np.float64)
        rem = n_pt - len(adv)
        p1 = rng.uniform(-2.0, 2.0, size=rem // 2)
        p2 = log_signed_samples(rng, rem - len(p1), -305, 305)
        x_pt = np.concatenate([adv, p1, p2])
        pt_arr = np.stack([x_pt, x_pt], axis=1)

        xc = log_signed_samples(rng, n_wide, -10, 10)
        dx = np.abs(xc) * np.power(10.0, rng.uniform(-15, 1.0, size=n_wide))
        wide_arr = np.stack([xc - dx, xc + dx], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op in ("acos", "asin"):
        adv = np.array([
            -1.0, math.nextafter(-1.0, 0.0), -1.0 + 1e-15, -1.0 + 1e-12, -1.0 + 1e-7,
            -0.999999, -0.75, -0.5, -1e-7, -1e-12, -1e-15, -1e-300, -DBL_TRUE_MIN,
            0.0, DBL_TRUE_MIN, 1e-300, 1e-15, 1e-12, 1e-7, 0.5, 0.75,
            0.999999, 1.0 - 1e-7, 1.0 - 1e-12, 1.0 - 1e-15, math.nextafter(1.0, 0.0), 1.0
        ], dtype=np.float64)
        rem = n_pt - len(adv)
        n1 = rem // 2
        n2 = rem // 4
        n3 = rem - n1 - n2
        p1 = rng.uniform(-1.0, 1.0, size=n1)
        # Heavy stress near +/-1 and 0
        eps = np.power(10.0, rng.uniform(-16.0, -1.0, size=n2))
        p2 = np.where(rng.random(n2) < 0.5, 1.0 - eps, -1.0 + eps)
        p3 = log_signed_samples(rng, n3, -300, -1)
        x_pt = np.clip(np.concatenate([adv, p1, p2, p3]), -1.0, 1.0)
        pt_arr = np.stack([x_pt, x_pt], axis=1)

        a = rng.uniform(-1.0, 1.0, size=n_wide)
        b = np.clip(a + np.power(10.0, rng.uniform(-15, 0.0, size=n_wide)), -1.0, 1.0)
        wide_arr = np.stack([a, b], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op in ("unit_lens", "half_lens", "jung_lens"):
        max_d = 2.0 if op == "unit_lens" else (1.0 if op == "half_lens" else 2.0 / math.sqrt(3.0))
        adv = np.array([
            0.0, DBL_TRUE_MIN, 1e-300, 1e-15, 1e-12, 1e-7,
            0.25 * max_d, 0.5 * max_d - 1e-15, 0.5 * max_d, 0.5 * max_d + 1e-15,
            0.7 * max_d - 1e-15, 0.7 * max_d, 0.7 * max_d + 1e-15,
            max_d - 1e-7, max_d - 1e-12, max_d - 1e-15, math.nextafter(max_d, 0.0),
            max_d, math.nextafter(max_d, 10.0), max_d + 1e-15, max_d * 1.5, 10.0
        ], dtype=np.float64)
        rem = n_pt - len(adv)
        n1 = rem // 2
        n2 = rem // 4
        n3 = rem - n1 - n2
        p1 = rng.uniform(0.0, max_d * 1.15, size=n1)
        p2 = np.maximum(0.0, max_d - np.power(10.0, rng.uniform(-16.0, -1.0, size=n2)))
        p3 = np.power(10.0, rng.uniform(-300.0, -1.0, size=n3)) * max_d
        x_pt = np.concatenate([adv, p1, p2, p3])
        pt_arr = np.stack([x_pt, x_pt], axis=1)

        lo = rng.uniform(0.0, max_d * 1.1, size=n_wide)
        hi = lo + np.power(10.0, rng.uniform(-15, 0.0, size=n_wide))
        wide_arr = np.stack([lo, hi], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "disk_lens":
        # Adversarial combinations: equal radii, unequal radii, grazing, containment, Jung, 1/2
        adv_rows = []
        radii_pairs = [
            (1.0, 1.0), (0.5, 0.5), (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)),
            (0.5, 1.0), (1.0, 0.5), (1.0 / math.sqrt(3.0), 1.0),
            (0.3, 1.7), (1e-6, 1.0), (1e-150, 1e-150), (1e150, 1e150), (1e150, 2e150)
        ]
        for r1, r2 in radii_pairs:
            s = r1 + r2
            df = abs(r2 - r1)
            for d in [0.0, df, math.nextafter(df, math.inf), df + 1e-15 * s,
                      df + 1e-12 * s, 0.5 * (df + s), s - 1e-12 * s, s - 1e-15 * s,
                      math.nextafter(s, 0.0), s, math.nextafter(s, math.inf), 1.2 * s]:
                adv_rows.append([d, d, r1, r1, r2, r2])
        adv_arr = np.array(adv_rows, dtype=np.float64)
        rem = n_pt - len(adv_arr)
        n1 = rem // 2
        n2 = rem // 4
        n3 = rem - n1 - n2
        r1 = rng.uniform(0.1, 3.0, size=n1)
        r2 = rng.uniform(0.1, 3.0, size=n1)
        d = rng.uniform(0.0, (r1 + r2) * 1.15)
        pt1 = np.stack([d, d, r1, r1, r2, r2], axis=1)
        # Grazing stress
        r1g = rng.uniform(0.2, 2.0, size=n2)
        r2g = rng.uniform(0.2, 2.0, size=n2)
        dg = (r1g + r2g) * (1.0 - np.power(10.0, rng.uniform(-15.5, -1.0, size=n2)))
        pt2 = np.stack([dg, dg, r1g, r1g, r2g, r2g], axis=1)
        # Near-containment stress
        r1c = rng.uniform(0.2, 1.0, size=n3)
        r2c = r1c + rng.uniform(0.1, 1.5, size=n3)
        dc = (r2c - r1c) + (2.0 * r1c) * np.power(10.0, rng.uniform(-15.5, -1.0, size=n3))
        pt3 = np.stack([dc, dc, r1c, r1c, r2c, r2c], axis=1)
        pt_arr = np.vstack([adv_arr, pt1, pt2, pt3])

        # Wide intervals in all 3 arguments
        r1lo = rng.uniform(0.2, 2.0, size=n_wide)
        r2lo = rng.uniform(0.2, 2.0, size=n_wide)
        r1hi = r1lo + np.power(10.0, rng.uniform(-14, -1.0, size=n_wide))
        r2hi = r2lo + np.power(10.0, rng.uniform(-14, -1.0, size=n_wide))
        dlo = rng.uniform(0.0, (r1hi + r2hi) * 1.1)
        dhi = dlo + np.power(10.0, rng.uniform(-14, -0.5, size=n_wide))
        wide_arr = np.stack([dlo, dhi, r1lo, r1hi, r2lo, r2hi], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "half_angle":
        adv_t = np.array([
            -1.0, math.nextafter(-1.0, 0.0), -1.0 + 1e-15, -1.0 + 1e-12, -0.5,
            -1e-15, -1e-300, -DBL_TRUE_MIN, 0.0, DBL_TRUE_MIN, 1e-300, 1e-15,
            0.5, 1.0 - 1e-12, 1.0 - 1e-15, math.nextafter(1.0, 0.0), 1.0,
            2.0, -2.0, 1e100, -1e100, 1e200, -1e200
        ], dtype=np.float64)
        adv_rows = [[t, t, s] for t in adv_t for s in (-1.0, 1.0)]
        adv_arr = np.array(adv_rows, dtype=np.float64)
        rem = n_pt - len(adv_arr)
        t_pt = rng.uniform(-1.0, 1.0, size=rem)
        s_pt = rng.choice([-1.0, 1.0], size=rem)
        pt_arr = np.vstack([adv_arr, np.stack([t_pt, t_pt, s_pt], axis=1)])

        tc = rng.uniform(-1.0, 1.0, size=n_wide)
        dt = np.power(10.0, rng.uniform(-14, -0.3, size=n_wide))
        tlo = np.clip(tc - dt, -1.0, 1.0)
        thi = np.clip(tc + dt, -1.0, 1.0)
        sw = rng.choice([-1.0, 1.0], size=n_wide)
        wide_arr = np.stack([tlo, thi, sw], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "rotate_half_angle":
        x_pt = rng.uniform(-5.0, 5.0, size=n_pt)
        y_pt = rng.uniform(-5.0, 5.0, size=n_pt)
        t_pt = rng.uniform(-1.0, 1.0, size=n_pt)
        s_pt = rng.choice([-1.0, 1.0], size=n_pt)
        pt_arr = np.stack([x_pt, x_pt, y_pt, y_pt, t_pt, t_pt, s_pt], axis=1)

        xc = rng.uniform(-3.0, 3.0, size=n_wide)
        yc = rng.uniform(-3.0, 3.0, size=n_wide)
        tc = rng.uniform(-1.0, 1.0, size=n_wide)
        dx = np.power(10.0, rng.uniform(-14, -1.0, size=n_wide))
        dy = np.power(10.0, rng.uniform(-14, -1.0, size=n_wide))
        dt = np.power(10.0, rng.uniform(-14, -0.8, size=n_wide))
        tlo = np.clip(tc - dt, -1.0, 1.0)
        thi = np.clip(tc + dt, -1.0, 1.0)
        sw = rng.choice([-1.0, 1.0], size=n_wide)
        wide_arr = np.stack([xc - dx, xc + dx, yc - dy, yc + dy, tlo, thi, sw], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    if op == "grad3_composite":
        # Keep x0, x1 in [-0.4, 0.8], t in [-0.95, 0.95] so r1, r2 > 0.4 and |0.5*t| < 0.5
        # and avoid d = 0 (since rotated (1.1,-0.3) has norm ~1.14 while |(x0,x1)| <= 0.7).
        n_pt = int(n_total * 0.4)
        n_wide = n_total - n_pt
        x0 = rng.uniform(-0.4, 0.45, size=n_pt)
        x1 = rng.uniform(-0.4, 0.45, size=n_pt)
        t = rng.uniform(-0.95, 0.95, size=n_pt)
        pt_arr = np.stack([x0, x0, x1, x1, t, t], axis=1)

        x0c = rng.uniform(-0.35, 0.4, size=n_wide)
        x1c = rng.uniform(-0.35, 0.4, size=n_wide)
        tc = rng.uniform(-0.9, 0.9, size=n_wide)
        w = np.power(10.0, rng.uniform(-12, -1.3, size=n_wide))
        wide_arr = np.stack([x0c - w, x0c + w, x1c - w, x1c + w,
                             np.clip(tc - w, -0.95, 0.95),
                             np.clip(tc + w, -0.95, 0.95)], axis=1)
        return np.vstack([pt_arr, wide_arr]).astype(np.float64), n_pt

    raise ValueError(f"Unknown op: {op}")


def run_suite(binary: str, workers: int, scale: float) -> int:
    # Base counts sum to 1,400,000 cases (> 1,000,000 requirement).
    ops_counts = [
        ("add",               80_000, 2),
        ("sub",               80_000, 2),
        ("mul",               80_000, 2),
        ("div",               80_000, 2),
        ("sqr",               60_000, 2),
        ("sqrt",              60_000, 2),
        ("hypot",             60_000, 2),
        ("exp",              100_000, 2),
        ("atan",             100_000, 2),
        ("atan2",            100_000, 2),
        ("acos",             100_000, 2),
        ("asin",              40_000, 2),
        ("unit_lens",         80_000, 2),
        ("half_lens",         40_000, 2),
        ("jung_lens",         40_000, 2),
        ("disk_lens",        100_000, 2),
        ("half_angle",        80_000, 4),
        ("rotate_half_angle", 60_000, 4),
        ("grad3_composite",   60_000, 10),
    ]

    rng = np.random.default_rng(20261130)
    grand_total = 0
    grand_violations = 0
    t_start = time.perf_counter()

    print(f"=== Layer 0 Exhaustive 60-Digit (200-bit) flint.arb Verification ===")
    print(f"Binary  : {binary}")
    print(f"Workers : {workers}   |   flint version: {flint.__version__}\n")
    print(f"{'Operation':<19} {'Total':>9} {'Point':>9} {'Wide':>8} {'Viol':>6} "
          f"{'P50 ULP':>8} {'P99 ULP':>8} {'Max ULP':>8} {'Time(s)':>8}")
    print("-" * 96)

    with tempfile.TemporaryDirectory() as tmpdir, mp.Pool(processes=workers) as pool:
        for op, base_n, out_cols in ops_counts:
            n_cases = max(2000, int(round(base_n * scale)))
            t0 = time.perf_counter()
            inp, n_pt = make_inputs(op, n_cases, rng)
            in_path = os.path.join(tmpdir, f"{op}_in.bin")
            out_path = os.path.join(tmpdir, f"{op}_out.bin")
            inp.tofile(in_path)

            res = subprocess.run([binary, "--eval", op, in_path, out_path],
                                 capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[ERROR] C++ binary failed for {op}: {res.stderr}")
                return 1

            out = np.fromfile(out_path, dtype=np.float64).reshape(len(inp), out_cols)

            # Shard across workers
            chunk = (len(inp) + workers - 1) // workers
            tasks = []
            for w_idx in range(workers):
                lo_i = w_idx * chunk
                hi_i = min(len(inp), lo_i + chunk)
                if lo_i >= hi_i:
                    continue
                tasks.append((op, inp[lo_i:hi_i], out[lo_i:hi_i],
                              max(0, min(n_pt, hi_i) - lo_i),
                              100000 + w_idx * 97 + grand_total))

            results = pool.map(_verify_worker, tasks)
            op_viol = sum(r[0] for r in results)
            op_max_ulp = max(r[2] for r in results)
            op_p50 = float(np.median([r[4] for r in results if r[6] > 0]))
            op_p99 = float(np.max([r[5] for r in results if r[6] > 0]))
            first_fail = next((r[1] for r in results if r[1] is not None), None)
            worst_in = max(results, key=lambda r: r[2])[3]
            elapsed = time.perf_counter() - t0

            grand_total += len(inp)
            grand_violations += op_viol

            print(f"{op:<19} {len(inp):>9,d} {n_pt:>9,d} {len(inp)-n_pt:>8,d} {op_viol:>6d} "
                  f"{op_p50:>8.1f} {op_p99:>8.1f} {op_max_ulp:>8d} {elapsed:>8.2f}")

            if op == "grad3_composite":
                mean_ratio = float(np.mean([r[7] for r in results]))
                print(f"    -> IvGrad<3> centered-form mean width ratio (CF / naive Iv): {mean_ratio:.4f}")
            if op_viol > 0:
                print(f"    [VIOLATION] first_fail={first_fail}")
            elif op_max_ulp > 32:
                print(f"    [NOTE] max ULP > 32 at input={worst_in}")

    total_time = time.perf_counter() - t_start
    print("-" * 96)
    print(f"TOTAL CASES VERIFIED : {grand_total:,d}")
    print(f"TOTAL VIOLATIONS     : {grand_violations}")
    print(f"TOTAL WALL TIME      : {total_time:.2f} s")

    if grand_violations != 0:
        print("\nFAILED: Outward-enclosure violations detected!")
        return 1
    print("\nPASSED: 0 outward-enclosure violations across all 60-digit flint.arb checks!")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Verify iv_math.cuh against 60-digit flint.arb")
    here = os.path.dirname(os.path.abspath(__file__))
    default_bin = os.path.join(here, "test_iv_math_host")
    parser.add_argument("--binary", default=None, help="Compiled C++ evaluator binary (auto-compiles if omitted and missing)")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel arb workers")
    parser.add_argument("--scale", type=float, default=1.0, help="Case count scale factor (1.0 = 1.4M cases)")
    args = parser.parse_args()

    if args.binary is not None:
        sys.exit(run_suite(args.binary, args.workers, args.scale))

    if os.path.isfile(default_bin) and os.access(default_bin, os.X_OK):
        sys.exit(run_suite(default_bin, args.workers, args.scale))

    # Auto-compile cleanly into a temporary directory when no binary is present.
    with tempfile.TemporaryDirectory() as td:
        tmp_bin = os.path.join(td, "test_iv_math_host")
        src = os.path.join(here, "test_iv_math_host.cpp")
        inc = os.path.join(here, "..", "include")
        cmd = [
            "g++", "-O3", "-march=native", "-frounding-math", "-fno-fast-math",
            "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{inc}", src, "-o", tmp_bin
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[ERROR] Auto-compilation failed:\n{res.stderr}", file=sys.stderr)
            sys.exit(1)
        sys.exit(run_suite(tmp_bin, args.workers, args.scale))


if __name__ == "__main__":
    main()
