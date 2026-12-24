#!/usr/bin/env python3
"""Independent fmpq replay of a RSACERT2 certificate for the frozen binary64 disk.

Usage: python verify_disk_cert_flint.py FILE --L 10.1 --seed 101
Each leaf is covered by the open exclusion disks of its listed owner images.
Clip the leaf to each owner's nearest-site Voronoi cell. Squared distance to
that owner is convex, so its maximum on the clipped cell occurs at a vertex.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import struct
import sys

from flint import fmpq


HEADER = struct.Struct("<8sIIIIdQIIQQQQQd")
LEAF = struct.Struct("<IIIBBBB")
SINGLE = struct.Struct("<IbbBBHH")
MULTI = struct.Struct("<4d4I4H4HBB4B4B4b4b6x")
RADIUS = float.fromhex("0x1.20dd750429b6dp-1")
GRID = 1 << 30


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rational(x):
    return fmpq(*x.as_integer_ratio())


def check_partition(events):
    """Sweep integer dyadic boundary events, checking each open x-strip."""
    spans = Counter()
    require(min(events) == 0 and max(events) == GRID, "incomplete x extent")
    for x in sorted(events):
        for y0, y1, delta in events[x]:
            spans[y0, y1] += delta
            if spans[y0, y1] == 0:
                del spans[y0, y1]
        if x == GRID:
            require(not spans, "unterminated rectangles")
            break
        y = 0
        for (y0, y1), count in sorted(spans.items()):
            require(y == y0 and count == 1, "partition gap or overlap")
            y = y1
        require(y == GRID, "incomplete y extent")


def clip(vertices, a, b, c):
    """Clip by a*x+b*y<=c, including edges and points on the boundary."""
    if not vertices:
        return []
    result = []
    prev = vertices[-1]
    old = a*prev[0] + b*prev[1] - c
    for curr in vertices:
        new = a*curr[0] + b*curr[1] - c
        if (old < 0 < new) or (new < 0 < old):
            t = old / (old-new)
            result.append((prev[0]+t*(curr[0]-prev[0]), prev[1]+t*(curr[1]-prev[1])))
        if new <= 0:
            result.append(curr)
        prev, old = curr, new
    return result


def check_coverage(rect, owners, diameter2, index):
    for x, y in owners:
        cell = rect
        for u, v in owners:
            if (x, y) != (u, v):
                cell = clip(cell, 2*(u-x), 2*(v-y), u*u+v*v-x*x-y*y)
        for a, b in cell:
            require((a-x)**2 + (b-y)**2 < diameter2, f"leaf {index} has insertable point")


def verify(path, expected_side, expected_seed):
    raw = path.read_bytes()
    body, footer = raw[:-32], raw[-32:]
    require(sha256(body).digest() == footer, "bad SHA-256 footer")
    (magic, version, charts, disk, shape_size, side, seed, n, _, num_leaves,
     *_) = HEADER.unpack_from(body)
    require((magic, version, charts, disk, shape_size) == (b"RSACERT2", 1, 1, 1, 26400),
            "unsupported disk certificate schema")
    require(side == expected_side and seed == expected_seed, "wrong task")
    L = rational(side)
    r = rational(RADIUS)
    diameter2 = (2*r)**2
    require(L > 0 and n > 0 and L >= 2*r, "invalid box or periodic self-overlap")

    # The frozen source is an origin-centered disk on every Gauss-map arc.
    # All actual predicates use the external radius, including the pair filter.
    pos = HEADER.size
    mode, _, _, _, _, _, _, _, arcs, prims, clusters, verts = struct.unpack_from("<8B4i", body, pos)
    require(mode == 0 and 0 < arcs <= 64 and (prims, clusters, verts) == (0,0,0), "wrong shape mode")
    rmax, _, rin = struct.unpack_from("<3d", body, pos+48)
    require(0 <= rin <= RADIUS <= rmax, "forged radius bound")
    for i in range(arcs):
        geometry = [struct.unpack_from("<d", body, pos+168+8*(i+64*j))[0] for j in range(3)]
        require(geometry == [0, 0, RADIUS], "wrong frozen disk center or radius")
    pos += shape_size
    particles = []
    for _ in range(n):
        px, py, t, chart, _ = struct.unpack_from("<dddiI", body, pos)
        pos += 32
        require(0 <= px < side and 0 <= py < side and -1 <= t <= 1 and chart in (-1,1),
                "invalid pose")
        particles.append((rational(px), rational(py)))
    for (x, y), (u, v) in combinations(particles, 2):
        dx, dy = abs(x-u), abs(y-v)
        require(min(dx,L-dx)**2 + min(dy,L-dy)**2 >= diameter2, "periodic pair overlap")

    events = defaultdict(list)
    for index in range(num_leaves):
        ix, iy, it, lx, ly, lt, kind = LEAF.unpack_from(body, pos)
        pos += LEAF.size
        require(lt == it == 0 and lx <= 30 and ly <= 30 and ix < 1 << lx and iy < 1 << ly,
                "invalid dyadic index")
        x0, x1 = ix << (30-lx), (ix+1) << (30-lx)
        y0, y1 = iy << (30-ly), (iy+1) << (30-ly)
        events[x0].append((y0,y1,1))
        events[x1].append((y0,y1,-1))
        if kind in (1, 0x83):
            payload = MULTI.unpack_from(body, pos)
            pos += MULTI.size
            k = payload[16]
            require(1 <= k <= 4, "invalid owner count")
            refs = [(payload[4+j],payload[26+j],payload[30+j]) for j in range(k)]
        else:
            require(kind in (0,2,3), "unknown witness")
            pid, sx, sy, *_ = SINGLE.unpack_from(body, pos)
            pos += SINGLE.size
            refs = [(pid,sx,sy)]
        owners = []
        for pid, sx, sy in refs:
            require(pid < n, "invalid owner")
            x, y = particles[pid]
            owners.append((x+sx*L, y+sy*L))
        rect = [(L*x/GRID,L*y/GRID) for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]]
        check_coverage(rect, owners, diameter2, index)
    require(pos == len(body), "trailing bytes")
    require(events, "empty leaf set")
    check_partition(events)
    print(f"FLINT PASS L={side} seed={seed} N={n} pairs={n*(n-1)//2} leaves={num_leaves} "
          f"sha256={sha256(raw).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--L", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    try:
        verify(args.certificate, args.L, args.seed)
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        sys.exit(f"FLINT REJECT: {exc}")
