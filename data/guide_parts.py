r"""
guide_parts.py - puts the shapes of the NRW 3D mesh (mesh_guide.py) INTO the buildings: called by
house.build_area for every building, after OSM and the heights of house.refine_parts and before the walls are built.

The whole building first (2026-12-22): when the mesh shows flat roofs - one level or steps - over its OSM outline and
they explain it well, the building is made from that: the outline cut into level regions along the building's own wall
directions, each standing on the ground (a set-back on all sides: on the roof below). One set of steps for the building, not
one per LoD2 piece, no seams between pieces. Else LoD2's parts, corrected one by one:
What changes a LoD2 part (per part, only where the mesh shows it clearly):
    levels    the mesh has two or more flat roof levels where LoD2 has one box: the part's roof goes down to the lower
              level and the higher level becomes a block on it. A jump up to 4.5 m = a set-back top storey (roof
              terrace with a railing in front of it, glass doors), more = a higher part of the building.
    height    the whole roof is > 2 m higher or lower than LoD2 says: moved to the mesh's height.
    flat      LoD2 has a pitched roof, the mesh a flat one: flat.
    dormers   on pitched roofs: every bump the 3D model shows on a roof face (>= 1.6 m wide, >= 0.9 m high) becomes a
              dormer there, as wide as the model shows it; a roof without bumps gets none (before: at random). Read
              from the model as it is, not from the smoothed guide (that drops everything under 2.5 m).
    What the model does NOT have: windows, doors, balconies, bays - its walls are flat (triangles of ~2 m), those are
    only painted on in its texture.
    roofs     the mesh's roof is sloped and LoD2's is not, or lies far from it: a gable / hip / half hip / mansard /
              flat-topped / single-pitch roof fitted to the mesh (_fit_roof).
Rules (2026-12-22, the user's order: NRW 3D mesh, then OSM, then LoD2)
    The mesh decides heights, steps and roof shapes; an OSM height, roof:shape or building:levels that says something else
    does not stop it. OSM decides the outline (the mesh blurs walls by 1-2 m) and what the mesh cannot show (storeys, use);
    a tower OSM draws as a building:part keeps OSM's outline and gets the mesh's height.
    The mesh must be usable: it covers the building (90 %), little under trees; churches / gate towers keep LoD2's roofs (spires).
    A change is only kept when it makes the roof fit the mesh clearly better (mean distance down by a third or more
    and by >= 0.25 m) - measured on the same cells before and after.
area.json: "no_mesh_guide": [osm ids] leaves buildings alone. place_area.py --no-mesh-guide: all of them.
numpy only. Data: Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0.
"""
import json
import math
from pathlib import Path

import numpy as np

import mesh_guide as mg
import outline_parts as op

GRID = 0.5                 # m, cells along the building's own axes
RIM = 1.0                  # m: the mesh rounds roof edges and a taller neighbour's wall drapes in: not trusted
FLAT_DEG = 14.0            # a cell flatter than this counts for a level
LEVEL_MIN = 2.0            # m between two levels (a storey)
LEVEL_SHARE = 0.10         # a level holds at least this share of the part ...
LEVEL_SHARE_ALL = 0.06     # (the whole building: at least this share of its outline)
LEVEL_M2 = 15.0            # ... and this area
STOREY_MAX = 4.5           # m: a jump up to this is a set-back top storey ...
TERRACE_DEEP = 3.0         # m: ... when the lower roof is a strip along the walls (else: a higher part)
SINK = 0.12                # m: a block starts on the roof surface, under the parapet's top (garages.PARAPET)
SHIFT_MIN = 2.0            # m: a whole roof this far off is moved
SHIFT_SHARE = 0.60         # ... when this share of it agrees (within 1 m)
FLAT_SHARE = 0.75          # a pitched LoD2 roof becomes flat when this share of the mesh is flat
TERRACED_SHARE, TERRACED_FIT = 0.55, 0.80   # ... or steps: two levels hold this much, and explain this much within 1 m
FIT_MAX = 1.0              # m: a moved / flattened roof must end up this close to the mesh
BLOCK_IOU = 0.62           # a block must explain the higher cells this well
SIDE_MIN = 2.5             # m: a block's shortest side
GAIN_REL, GAIN_ABS = 0.67, 0.25
# dormers
D_GRID = 0.25              # m, cells along a roof face
D_PITCH = (25.0, 68.0)     # a face this steep can have dormers
D_UP = 0.6                 # m over the roof plane: a cell of a bump
D_PEAK = (0.9, 3.8)      # ... its highest point (more: not a dormer but a taller part, a neighbour)
D_W = (1.6, 9.0)           # m wide (along the eaves; narrower: chimneys)
D_DEEP = 0.5               # m deep in plan (a small dormer low on a steep roof)
D_DRAPE = 0.4              # m: the model's surface runs down round a dormer: it looks this much wider
D_FIT = 0.55               # share of the face within 0.45 m of LoD2's plane: else LoD2's roof is not this roof


# ----------------------------------------------------------------------------- small geometry

def _open(R):
    R = np.asarray(R, float)[:, :2]
    return R[:-1] if len(R) > 1 and np.allclose(R[0], R[-1], rtol=0, atol=1e-6) else R


def _area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def _axis(R):
    """the direction most of the outline runs in (mod 90 deg, length weighted)"""
    e = np.roll(R, -1, 0) - R
    L = np.hypot(e[:, 0], e[:, 1])
    a = np.arctan2(e[:, 1], e[:, 0])
    return math.atan2(float(np.sum(L * np.sin(4 * a))), float(np.sum(L * np.cos(4 * a)))) / 4


def _clip(P, k, lim, sign):
    """polygon P cut by the line coordinate[k] = lim, keeping sign * (c - lim) <= 0 (Sutherland-Hodgman)"""
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        da, db = sign * (a[k] - lim), sign * (b[k] - lim)
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append(a + (b - a) * t)
    return np.asarray(out, float).reshape(-1, 2)


def _tidy(P, tol=0.05):
    """no double points, no points on a straight line"""
    P = [np.asarray(q, float) for q in P]
    k = 0
    while len(P) > 3 and k < len(P):
        a, b, c = P[k - 1], P[k], P[(k + 1) % len(P)]
        e = c - a
        L = float(np.hypot(*e))
        off = abs(e[0] * (b - a)[1] - e[1] * (b - a)[0]) / L if L > 1e-9 else 0.0
        if np.hypot(*(b - a)) < tol or off < 0.02:
            P.pop(k)
            k = 0
            continue
        k += 1
    return np.asarray(P, float)


def _simple(Q):
    n = len(Q)

    def d(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            p, q, r, s = Q[i], Q[(i + 1) % n], Q[j], Q[(j + 1) % n]
            if d(p, q, r) * d(p, q, s) < 0 and d(r, s, p) * d(r, s, q) < 0:
                return False
    return True


# ----------------------------------------------------------------------------- a part on its own grid

class _Part:
    """one LoD2 part: its outline turned to its axes (u, v), the mesh's heights on a 0.5 m grid in it"""
    def __init__(self, ring, win):
        R = _open(ring)
        if _area(R) < 0:
            R = R[::-1]
        self.R = R
        t = _axis(R)
        self.M = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])   # world -> (u, v)
        self.c = R.mean(0)
        self.Q = (R - self.c) @ self.M.T
        lo, hi = self.Q.min(0), self.Q.max(0)
        self.us = np.arange(lo[0] + GRID / 2, hi[0], GRID)
        self.vs = np.arange(lo[1] + GRID / 2, hi[1], GRID)
        U, V = np.meshgrid(self.us, self.vs)
        self.U, self.V = U, V
        self.ins = mg.inside(U, V, [self.Q])
        self.dist = mg.dist_rings(U, V, [self.Q])
        W = np.stack([U.ravel(), V.ravel()], 1) @ self.M + self.c
        self.E, self.N = W[:, 0].reshape(U.shape), W[:, 1].reshape(U.shape)
        X, Y, Z = win                                                  # bilinear from the guide's cleaned surface
        x = np.clip((self.E - X[0, 0]) / mg.CELL, 0, X.shape[1] - 1.001)
        y = np.clip((self.N - Y[0, 0]) / mg.CELL, 0, X.shape[0] - 1.001)
        i, j = x.astype(int), y.astype(int)
        fx, fy = x - i, y - j
        self.Z = (Z[j, i] * (1 - fx) + Z[j, i + 1] * fx) * (1 - fy) + (Z[j + 1, i] * (1 - fx) + Z[j + 1, i + 1] * fx) * fy
        self.core = self.ins & (self.dist >= RIM) & np.isfinite(self.Z)
        if min(self.Z.shape) < 3:                                       # (thinner than 1.5 m)
            self.core[:] = False
            self.slope, self.m2 = np.zeros(self.Z.shape), 0.0
            return
        gy, gx = np.gradient(self.Z, GRID)
        self.slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        self.m2 = float(self.ins.sum()) * GRID ** 2

    def to_world(self, P):
        return np.asarray(P, float) @ self.M + self.c

    def filled(self, mask):
        """the rim takes the value of the nearest trusted cell"""
        out = mask & self.core
        need = self.ins & ~self.core
        if not need.any() or not self.core.any():
            return out
        jc, ic = np.nonzero(self.core)
        jn, in_ = np.nonzero(need)
        val = mask[jc, ic]
        for s in range(0, len(jn), 500):
            a = slice(s, s + 500)
            d = (jn[a, None] - jc[None]) ** 2 + (in_[a, None] - ic[None]) ** 2
            out[jn[a], in_[a]] = val[d.argmin(1)]
        return out

    def levels(self, share=None):
        """the flat roof levels: [(z, m2)] low to high (peaks of the heights of the flat cells)"""
        z = self.Z[self.core & (self.slope < FLAT_DEG)]
        if len(z) < 20:
            return []
        k = GRID ** 2 * self.m2 / max(float(self.core.sum()) * GRID ** 2, 1e-6)      # (core cells stand for the rim)
        lo = math.floor(z.min()) - 1.0
        h = np.bincount(((z - lo) / 0.2).astype(int), minlength=int((z.max() - lo) / 0.2) + 8).astype(float)
        hs = np.convolve(h, np.ones(5), "same")
        got = []
        left = np.ones(len(z), bool)
        for _ in range(6):
            q = int(hs.argmax())
            if hs[q] <= 0:
                break
            zq = lo + (q + 0.5) * 0.2
            near = left & (np.abs(z - zq) <= 0.8)
            if near.sum() * k >= max(LEVEL_M2, (share or LEVEL_SHARE) * self.m2):
                zm = float(np.median(z[near]))
                if all(abs(zm - g[0]) >= LEVEL_MIN for g in got):
                    got.append((zm, float(near.sum() * k)))
            left &= np.abs(z - zq) > 0.8
            hs[max(0, q - 5):q + 6] = 0
        return sorted(got)


# ----------------------------------------------------------------------------- level regions of a whole outline

def _dirs(Q, most=10):
    """the outward wall directions of an outline (edges >= 3 m, alike within 8 deg joined) -> [(n, [offsets])]"""
    e = np.roll(Q, -1, 0) - Q
    L = np.hypot(e[:, 0], e[:, 1])
    out = []
    for k in np.argsort(-L):
        if L[k] < 3.0:
            break
        n = np.array([e[k, 1], -e[k, 0]]) / L[k]
        for d in out:
            if float(d[0] @ n) > math.cos(math.radians(8)):
                d[1].append(float(Q[k] @ d[0]))
                break
        else:
            if len(out) < most:
                out.append((n, [float(Q[k] @ n)]))
    base = [n for n, _ in out]
    for n in base[:2]:                                                  # and the directions across the longest walls
        for m in (np.array([-n[1], n[0]]), np.array([n[1], -n[0]]), -n):
            if len(out) < most + 4 and all(float(d[0] @ m) < math.cos(math.radians(8)) for d in out):
                out.append((m, []))
    return out


def _halfplanes(U, V, mask, free, dirs):
    """the best cut of the free cells by half-planes along the walls' directions for a mask -> (IoU, [limit per
    direction], cells)"""
    x, y = U[free], V[free]
    t = mask[free]
    tot = float(t.sum())
    pr = [x * n[0] + y * n[1] for n, _ in dirs]
    top = [float(p.max()) + 0.5 for p in pr]

    def score(m):
        a = float((m & t).sum())
        return a / max(float(m.sum()) + tot - a, 1.0)
    best = None
    for pc in (100, 97, 90):
        lim = [float(np.percentile(p[t], pc)) + 0.25 for p in pr]
        ins = [p <= l for p, l in zip(pr, lim)]
        cur = score(np.logical_and.reduce(ins))
        for _ in range(25):
            moved = False
            for k in range(len(dirs)):
                rest = np.logical_and.reduce([ins[j] for j in range(len(dirs)) if j != k]) if len(dirs) > 1 else \
                    np.ones(len(x), bool)
                for st in (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 99.0):
                    l = min(lim[k] + st, top[k])
                    m = pr[k] <= l
                    v = score(rest & m)
                    if v > cur + 1e-6:
                        cur, lim[k], ins[k], moved = v, l, m, True
            if not moved:
                break
        if best is None or cur > best[0] + 1e-6:
            best = (cur, list(lim), np.logical_and.reduce(ins), top)
    v, lim, m, top = best
    out = np.zeros(mask.shape, bool)
    out[free] = m
    return v, lim, out, top


def _region(part, high, within):
    """the higher cells inside the rings `within` as outlines (u, v), cut along the walls' directions; limits near a
    wall of the building go onto it -> ([rings], cells)"""
    dirs = _dirs(part.Q)
    left, rings = high.copy(), []
    done = np.zeros(high.shape, bool)
    total = float(high.sum())
    for _ in range(4):
        if left.sum() * GRID ** 2 < LEVEL_M2 or (rings and left.sum() < 0.08 * total):
            break
        lab, n = mg.labels(left)                                       # the largest connected piece
        sizes = np.bincount(lab[lab >= 0].ravel(), minlength=max(n, 1))
        one = lab == int(sizes.argmax())
        if one.sum() * GRID ** 2 < max(LEVEL_M2, 0.1 * total * GRID ** 2 if rings else 0.0):
            break
        v, lim, m, top = _halfplanes(part.U, part.V, one, part.ins & ~done, dirs)
        if v < 0.55:
            break
        lines = []
        for (n_, off), l, t in zip(dirs, lim, top):
            if l >= t - 1.0:                                           # flush with the building's own wall there
                continue
            near = [o for o in off if abs(o - l) < 1.0]
            if near:
                l = min(near, key=lambda o: abs(o - l))
            lines.append(((float(n_[0]), float(n_[1])), float(l)))
        polys = [part.Q] + list(within) + rings + list(getattr(part, "avoid", []))

        def keep(x, y, f, nw=len(within)):
            k = f[:, 0] & f[:, 1:1 + nw].any(1)
            if f.shape[1] > 1 + nw:
                k &= ~f[:, 1 + nw:].any(1)
            for (a, b), c in lines:
                k &= a * x + b * y <= c
            return k
        got = [P for P in op.regions(polys, keep, lines) if op.ring_area(P) >= LEVEL_M2 and op.width(P) >= 1.6]
        if not got:
            break
        new = np.zeros(high.shape, bool)
        for P in got:
            new |= mg.inside(part.U, part.V, [P]) & part.ins
        gain = float((new & left).sum()) - float((new & ~high).sum())
        if gain <= 0.3 * float(new.sum()):
            break
        rings += got
        done |= new
        left &= ~new
    return rings, done


def _best_rect(mask, ins):
    """the rectangle (grid lines i0, i1, j0, j1) whose part inside the outline fits the mask best -> (IoU, rect)"""
    m = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1))
    s = m.copy()
    m[1:, 1:] = np.cumsum(np.cumsum(mask, 0), 1)
    s[1:, 1:] = np.cumsum(np.cumsum(ins, 0), 1)
    tot = m[-1, -1]

    def iou(r):
        i0, i1, j0, j1 = r
        if i1 - i0 < 1 or j1 - j0 < 1:
            return 0.0
        a = m[j1, i1] - m[j0, i1] - m[j1, i0] + m[j0, i0]
        b = s[j1, i1] - s[j0, i1] - s[j1, i0] + s[j0, i0]
        return a / max(b + tot - a, 1e-9)
    jj, ii = np.nonzero(mask)
    best = (0.0, None)
    for lo, hi in ((0, 100), (5, 95), (15, 85)):
        r = [int(np.percentile(ii, lo)), int(np.percentile(ii, hi)) + 1, int(np.percentile(jj, lo)), int(np.percentile(jj, hi)) + 1]
        cur = iou(r)
        for _ in range(60):
            better = False
            for k in range(4):
                top = mask.shape[1] if k < 2 else mask.shape[0]
                for st in (-6, -3, -1, 1, 3, 6):
                    q = list(r)
                    q[k] = min(max(q[k] + st, 0), top)
                    v = iou(q)
                    if v > cur + 1e-9:
                        r, cur, better = q, v, True
            if not better:
                break
        if cur > best[0]:
            best = (cur, r)
    return best


def _blocks(part, high):
    """the higher cells as at most two blocks (four on a big roof): outlines (u, v) = the part's outline cut by a rectangle along its axes,
    so a block's walls either stand on the building's wall or are set back straight"""
    out, left = [], high.copy()
    total = float(high.sum())
    free = part.ins.copy()
    for _ in range(4 if part.m2 > 800 else 2):
        if left.sum() * GRID ** 2 < LEVEL_M2 or (out and left.sum() < 0.15 * total):
            break
        v, r = _best_rect(left, free)
        if r is None or v < 0.5:
            break
        i0, i1, j0, j1 = r
        P = part.Q
        for k, lim, sg, n_, end in ((0, i0, -1, len(part.us), 0), (0, i1, 1, len(part.us), 1),
                                    (1, j0, -1, len(part.vs), 0), (1, j1, 1, len(part.vs), 1)):
            if (end == 0 and lim <= 2) or (end == 1 and lim >= n_ - 2):   # (<= 1 m from the outline's end: flush)
                continue
            lo = (part.us if k == 0 else part.vs)[0] - GRID / 2
            P = _clip(P, k, lo + lim * GRID, sg)
            if len(P) < 3:
                break
        if len(P) < 3:
            break
        P = _tidy(P)
        if len(P) < 3 or not _simple(P) or abs(_area(P)) < LEVEL_M2:
            break
        ext = P.max(0) - P.min(0)
        if ext.min() < SIDE_MIN:
            break
        got = mg.inside(part.U, part.V, [P]) & part.ins
        if out and (got & ~free).sum() > 2:                            # it would run into the first block
            break
        out.append(P)
        left &= ~got
        free &= ~got
    if not out:
        return [], 0.0
    cov = np.zeros(high.shape, bool)
    for P in out:
        cov |= mg.inside(part.U, part.V, [P]) & part.ins
    return out, float((cov & high).sum() / max((cov | high).sum(), 1))


# ----------------------------------------------------------------------------- a sloped roof fitted to the mesh

def _fit_roof(P, zg):
    """the common roof whose surface lies closest to the mesh over a part: gable (ridge along either axis, its place
    free), hips at one or both ends, a flat top, a mansard, a single pitch -> (mean distance m, [roof faces], note) or None.
    Every one of them is the lowest of a few planes; heights by least squares, dormers and chimneys left out (cells
    more than 1 m off count little)"""
    u, v, z = P.U[P.core], P.V[P.core], P.Z[P.core]
    if len(z) < 80:
        return None
    if len(z) > 900:
        k = np.random.default_rng(1).choice(len(z), 900, replace=False)
        u, v, z = u[k], v[k], z[k]
    lo, hi = P.Q.min(0), P.Q.max(0)
    best = None

    def solve(cols):
        A = np.column_stack(cols)
        w = np.ones(len(z))
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)
            r = np.abs(A @ c - z)
            w = np.where(r > 0.6, 0.6 / np.maximum(r, 1e-6), 1.0) ** 0.5
        return c, r
    for ax in (0, 1):                                                   # the direction across the ridge
        a, b = (v, u) if ax == 0 else (u, v)                             # a: across, b: along
        a0, a1, b0, b1 = (lo[1], hi[1], lo[0], hi[0]) if ax == 0 else (lo[0], hi[0], lo[1], hi[1])
        W, L = a1 - a0, b1 - b0
        if W < 3.0 or L < 3.0:
            continue
        for sg in (1, -1):                                              # a single pitch
            d = (a - a0) / W if sg > 0 else (a1 - a) / W
            c, r = solve([1 - d, d])
            if c[1] > c[0]:
                cand = (float(r.mean()) + 0.03, ax, "pent", sg, 0.0, (0, 0), 1.0, c)
                best = cand if best is None or cand[0] < best[0] else best
        for rp in (0.5, 0.4, 0.6, 0.3, 0.7):                             # where the ridge is
            m = a0 + rp * W
            g_ = np.minimum((a - a0) / (m - a0), (a1 - a) / (a1 - m))
            for hips in ((0, 0), (1, 0), (0, 1), (1, 1)):
                run = W / 2
                if any(hips) and run * sum(hips) > L * 0.98:
                    continue
                d = g_
                if hips[0]:
                    d = np.minimum(d, (b - b0) / run)
                if hips[1]:
                    d = np.minimum(d, (b1 - b) / run)
                pen = 0.02 * sum(hips) + (0.02 if rp != 0.5 else 0.0)
                for cap in (1.0, 0.7, 0.45):                             # a flat top
                    dc = np.minimum(d, cap) / cap
                    c, r = solve([1 - dc, dc])
                    e = float(r.mean()) + pen + (0.03 if cap < 1 else 0.0)
                    if c[1] > c[0] + 1.0 and e < best[0] if best else c[1] > c[0] + 1.0:
                        best = (e, ax, "roof", 1, rp, hips, cap, c)
                for kn in (0.25, 0.4):                                   # a mansard: steep, then shallow
                    d1, d2 = np.minimum(d / kn, 1.0), np.maximum(d - kn, 0.0) / (1 - kn)
                    c, r = solve([1 - d1, d1 - d2, d2])
                    e = float(r.mean()) + pen + 0.06
                    if best and e < best[0] and (c[1] - c[0]) / kn > 1.5 * (c[2] - c[1]) / (1 - kn) > 0:
                        best = (e, ax, "mansard", 1, rp, hips, kn, c)
    if best is None:
        return None
    _, ax, kind, sg, rp, hips, k_, c = best
    a0, a1, b0, b1 = (lo[1], hi[1], lo[0], hi[0]) if ax == 0 else (lo[0], hi[0], lo[1], hi[1])
    W = a1 - a0
    eaves, ridge = float(c[0]), float(c[-1])
    if eaves < zg + 2.2 or ridge > eaves + 14.0:
        return None

    def plane(ca, cb, c0):
        """height = ca * across + cb * along + c0 -> (cu, cv, c0)"""
        return (cb, ca, c0) if ax == 0 else (ca, cb, c0)
    pl = []

    def slopes(z0, dz, unit):
        """the planes z0 + dz * d for the roof's distance function d (d in units of the half width)"""
        if kind == "pent":
            pl.append(plane(dz / W, 0, z0 - dz * a0 / W) if sg > 0 else plane(-dz / W, 0, z0 + dz * a1 / W))
            return
        m = a0 + rp * W
        pl.append(plane(dz / (m - a0), 0, z0 - dz * a0 / (m - a0)))
        pl.append(plane(-dz / (a1 - m), 0, z0 + dz * a1 / (a1 - m)))
        if hips[0]:
            pl.append(plane(0, dz / (W / 2), z0 - dz * b0 / (W / 2)))
        if hips[1]:
            pl.append(plane(0, -dz / (W / 2), z0 + dz * b1 / (W / 2)))
    if kind == "pent":
        slopes(eaves, ridge - eaves, W)
    elif kind == "roof":
        slopes(eaves, (ridge - eaves) / k_, W)
        if k_ < 1.0:
            pl.append((0.0, 0.0, ridge))
    else:
        mid = float(c[1])
        slopes(eaves, (mid - eaves) / k_, W)
        s2 = (ridge - mid) / (1 - k_)
        slopes(mid - s2 * k_, s2, W)
    steep = max(math.degrees(math.atan(math.hypot(q[0], q[1]))) for q in pl)
    if steep > 78.0 or (kind != "mansard" and steep > 66.0) or steep < 7.0:
        return None
    H = np.min([q[0] * P.U + q[1] * P.V + q[2] for q in pl], 0)
    err = float(np.abs(H - P.Z)[P.core].mean())
    faces = []
    for i, q in enumerate(pl):
        lines = []
        for j, o in enumerate(pl):
            if j != i:
                n_ = (q[0] - o[0], q[1] - o[1])                          # q <= o: n . x <= c
                l_ = math.hypot(*n_)
                if l_ > 1e-6:
                    lines.append(((n_[0] / l_, n_[1] / l_), (o[2] - q[2]) / l_))
                elif q[2] > o[2] + 1e-6:
                    lines = None
                    break
        if lines is None:
            continue

        def keep(x, y, f, lines=lines):
            m = f[:, 0].copy()
            for (nx, ny), c_ in lines:
                m &= nx * x + ny * y <= c_
            return m
        for F in op.regions([P.Q], keep, lines, min_m2=0.3):
            X = P.to_world(F)
            f3 = [(float(x), float(y), float(q[0] * a + q[1] * b + q[2])) for (x, y), (a, b) in zip(X, F)]
            faces.append(f3 + [f3[0]])
    if not faces:
        return None
    names = {(0, 0): "gable", (1, 0): "half hip", (0, 1): "half hip", (1, 1): "hip"}
    nm = "single pitch" if kind == "pent" else (names[hips] + (" with a flat top" if kind == "roof" and k_ < 1 else ""))
    if kind == "mansard":
        nm = "mansard"
    return err, faces, f"{nm} roof {eaves - zg:.1f} -> {ridge - zg:.1f} m"


# ----------------------------------------------------------------------------- dormers on one roof face

def _runs(on):
    """[(first, last + 1)] of the True runs"""
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def _split(runs, top):
    """two dormers side by side run together in the model: cut a run at a dip between two tops (each >= 1.25 m wide)"""
    out, todo = [], list(runs)
    while todo:
        a, b = todo.pop(0)
        t = np.convolve(np.r_[top[a], top[a:b], top[b - 1]], np.ones(3) / 3, "valid")
        k = min(range(5, len(t) - 5), key=lambda q: t[q] / min(t[:q].max(), t[q:].max()), default=None) if len(t) >= 12 else None
        if k is not None and t[k] < 0.82 * min(t[:k].max(), t[k:].max()):
            todo = [(a, a + k), (a + k, b)] + todo
        else:
            out.append((a, b))
    return out


def _face_bumps(P, n, d, x0, y0, X, Y, Z):
    """the bumps of the 3D model on a roof face (plane n . q = d, outline P, frame x0, y0): a list, or None when the
    face is too small / flat / steep or the model does not lie on it (then nothing is known about it)"""
    pitch = math.degrees(math.acos(min(1.0, float(n[2]))))
    if not D_PITCH[0] <= pitch <= D_PITCH[1]:
        return None
    h = np.array([n[0], n[1]]) / math.hypot(n[0], n[1])                  # downhill in plan
    s = np.array([-h[1], h[0]])                                          # along the eaves
    Q = np.stack([P[:, :2] @ s, -(P[:, :2] @ h)], 1)                     # (s, uphill)
    lo, hi = Q.min(0), Q.max(0)
    if hi[0] - lo[0] < 2.5 or hi[1] - lo[1] < 2.0:
        return None
    e_ = 8                                                               # cells looked at outside the face (2 m)
    ss = lo[0] + (np.arange(-e_, int((hi[0] - lo[0]) / D_GRID) + e_) + 0.5) * D_GRID
    uu = lo[1] + (np.arange(-e_, int((hi[1] - lo[1]) / D_GRID) + e_) + 0.5) * D_GRID
    S, U = np.meshgrid(ss, uu)
    ins = mg.inside(S, U, [Q])
    ins &= mg.shift(ins, 1, 0, False) | (U < lo[1] + 0.5)                # (its ends: 0.25 m in, the eaves: to the edge)
    if ins.sum() * D_GRID ** 2 < 6.0:
        return None
    x, y = S * s[0] - U * h[0], S * s[1] - U * h[1]
    plane = (d - n[0] * x - n[1] * y) / n[2]
    fi = np.clip((x + x0 - X[0, 0]) / mg.CELL, 0, X.shape[1] - 1.001)
    fj = np.clip((y + y0 - Y[0, 0]) / mg.CELL, 0, X.shape[0] - 1.001)
    i, j = fi.astype(int), fj.astype(int)
    a, b = fi - i, fj - j
    z = (Z[j, i] * (1 - a) + Z[j, i + 1] * a) * (1 - b) + (Z[j + 1, i] * (1 - a) + Z[j + 1, i + 1] * a) * b
    r = z - plane
    ok = ins & np.isfinite(r)
    if ok.sum() < 0.8 * ins.sum():
        return None
    # LoD2's face may lie a little off the real one: the level most of it is at
    v = r[ok]
    q = np.round(v / 0.2).astype(np.int64)
    mode = (int(np.argmax(np.convolve(np.bincount(q - q.min()), np.ones(3), "same"))) + int(q.min())) * 0.2
    if abs(mode) > 1.2 or float((np.abs(v - mode) <= 0.45).mean()) < D_FIT:
        return None
    r -= mode
    z -= mode
    rin = np.where(ok, r, 0.0)
    lab, k_ = mg.labels(rin > D_UP)
    long_ = hi[0] - lo[0]
    out = []
    for k in range(k_):
        m = lab == k
        if m.sum() * D_GRID ** 2 < 0.9 or not D_PEAK[0] <= rin[m].max():
            continue
        top = np.where(m, rin, 0.0).max(0)                               # its height along the eaves
        for i0, i1 in _split(_runs(top > max(D_UP, 0.55 * float(top.max()))), top):
            w = (i1 - i0) * D_GRID - D_DRAPE
            peak = float(top[i0:i1].max())
            if not D_W[0] <= w <= D_W[1] or not D_PEAK[0] <= peak <= D_PEAK[1] or w > 0.85 * long_:
                continue
            col = np.flatnonzero(m[:, i0:i1].sum(1) >= 0.4 * (i1 - i0))
            if len(col) * D_GRID < D_DEEP:
                continue
            j0, j1 = int(col[0]), int(col[-1]) + 1
            box = np.where(ins, r, 0.0)[j0:j1 + 2, max(i0 - 4, 0):i1 + 4]
            if np.isnan(box).mean() > 0.05:                              # a tree hangs in here
                continue
            # a dormer stands free: in front of its foot the surface is lower than its top (a roof crossing, a
            # taller neighbour go on), beside it the roof plane is back on at least one side and not higher on the other
            zt = float(np.percentile(z[j0:j1, i0:i1], 90))
            jf = max(j0 - 5, 0)
            if float(np.median(z[jf:jf + 2, i0:i1])) > zt - 0.6 * peak:
                continue
            rows = slice(j0, min(j0 + max(2, (j1 - j0) // 2), j1))
            sl = float(np.median(r[rows, max(i0 - 5, 0):max(i0 - 3, 1)]))
            sr = float(np.median(r[rows, min(i1 + 3, len(ss) - 1):i1 + 5]))
            if min(sl, sr) > 0.5 * peak or max(sl, sr) > 1.05 * peak:
                continue
            line = np.median(rin[:, i0:i1], 1)                            # up the slope: highest near its front, then
            if w < 2.2 and int(line.argmax()) - j0 > 0.6 * (j1 - j0):     # running into the roof (a chimney is not)
                continue
            um, sm = uu[j0], lo[0] + ((i0 + i1) / 2 - e_) * D_GRID
            t = top[i0:i1]
            e = max(1, len(t) // 5)
            mid = float(t[len(t) // 2 - e // 2:len(t) // 2 + e // 2 + 1].mean())
            side = float(np.r_[t[e:2 * e], t[-2 * e:-e]].mean()) if len(t) >= 5 else mid
            ux = um + 0.3
            cx, cy = sm * s[0] - ux * h[0], sm * s[1] - ux * h[1]
            out.append({"x": float(cx + x0), "y": float(cy + y0), "w": round(float(w), 2),
                        "z0": float((d - n[0] * cx - n[1] * cy) / n[2]), "peak": round(peak, 2),
                        "gable": bool(mid - side > 0.35)})
    return out


# ----------------------------------------------------------------------------- the guide of an area

def _in_point(U):
    """a point inside a ring"""
    c = U.mean(0)
    if mg.inside(np.array([[c[0]]]), np.array([[c[1]]]), [U])[0, 0]:
        return c
    lo, hi = U.min(0), U.max(0)
    x, y = np.meshgrid(np.linspace(lo[0], hi[0], 25)[1:-1], np.linspace(lo[1], hi[1], 25)[1:-1])
    m = mg.inside(x, y, [U])
    d = np.where(m, mg.dist_rings(x, y, [U]), -1)
    k = np.unravel_index(int(d.argmax()), d.shape)
    return np.array([x[k], y[k]])


class Guide:
    def __init__(self, adir, cen, terr):
        self.G = json.loads((adir / "mesh_guide.json").read_text(encoding="utf-8"))["buildings"]
        self.dsm = mg.Dsm(adir / "mesh_dsm.npz")
        self.terr = terr
        self.others = mg.others_of(cen)
        self.stat = {"looked": 0, "levels": 0, "height": 0, "flat": 0, "no_gain": 0, "roof": 0, "unsure": 0}
        self.changes = {}
        self.dstat = {"roofs": 0, "with": 0, "dormers": 0}
        self.dormer_at = {}
        self.levels_fit = None                                          # house.levels_fit

    def surface(self, f):
        """the guide's cleaned surface round a building: X, Y, absolute height (trees out, small things out)"""
        w = mg.guide_one(f, self.dsm, self.terr, [o for o in self.others if o["osm"] != f["osm"]]).get("_win")
        if not w:
            return None
        X, Y, Ho = w[0], w[1], w[6]
        G = self.terr.z(X, Y) if self.terr is not None else np.full(X.shape, float(f.get("z_ground") or 0.0))
        ins = w[5]
        self.raw = (X, Y, np.where(w[4], np.nan, w[2] + G))             # as the 3D model has it (no trees): dormers
        Z = np.where(ins, Ho + G, np.nan)                              # beside the outline: the nearest inside value
        for _ in range(6):
            miss = np.isnan(Z)
            if not miss.any():
                break
            st = np.stack([mg.shift(Z, dj, di, np.nan) for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0))])
            ok = np.isfinite(st)
            n = ok.sum(0)
            fill = miss & (n > 0)
            Z[fill] = np.where(ok, st, 0).sum(0)[fill] / n[fill]
        return X, Y, Z

    def apply(self, f, parts, roof_z_at, roof_of, cfg):
        """-> (parts, note or None); see the top of this file. roof_of(part) -> (garages.Roof, x0, y0)"""
        def pitched_of(p):
            return roof_of(p)[0].pitched()
        osm = f["osm"]
        g = self.G.get(osm)
        if not g or g.get("empty") or osm in set((cfg or {}).get("no_mesh_guide", [])):
            return parts, None
        t = f.get("tags") or {}
        lm = str((f.get("use") or {}).get("landmark") or "")
        if lm.startswith(("church", "tower")) or t.get("building") in ("church", "cathedral", "chapel", "tower"):
            return parts, None
        if g.get("cover", 0) < 0.9 or g.get("trees", 0) > (0.15 if g.get("confidence") in ("high", "medium") else 0.1):
            self.stat["unsure"] += 1
            return parts, None
        win = self.surface(f)
        if win is None:
            return parts, None
        self.stat["looked"] += 1
        whole = self._whole(f, g, parts, win, roof_z_at, pitched_of)
        if whole is None:
            parts = self._towers(parts, win)
        if whole is not None:
            out, note, err = whole
            self.changes[osm] = {"what": [note], "off_before_m": round(err[0], 2), "off_after_m": round(err[1], 2)}
            return out, "mesh guide: " + note
        out, notes, e0, e1 = [], [], [], []
        extra = [p for p in parts if p.get("on_roof")]                 # (blocks refine_parts put there)
        for p in parts:
            if p.get("on_roof") or extra:
                out.append(p)
                continue
            q, blocks, note, err = self._part(f, g, p, win, roof_z_at, pitched_of)
            out.append(q)
            out += blocks
            if note:
                notes.append(note)
                e0.append(err[0])
                e1.append(err[1])
        if notes:
            out = self._rest_flat(parts, out, win, pitched_of)
        out = self.dormers(f, out, roof_of)
        if not notes:
            return out, None
        self.changes[osm] = {"what": notes, "off_before_m": round(float(np.mean(e0)), 2), "off_after_m": round(float(np.mean(e1)), 2)}
        return out, "mesh guide: " + "; ".join(notes)

    def _whole(self, f, g, parts, win, roof_z_at, pitched_of):
        """the building from its OSM outline and the mesh's flat levels -> (parts, note, (error before, after)) or None"""
        if len(f["outer"]) > 1 or f.get("inner"):
            return None
        towers = [p for p in parts if p.get("on_roof") and str(p.get("id") or "").startswith("osm:")]   # OSM's own
        R = _open(f["outer"][0])
        if len(R) < 3 or abs(_area(R)) < 30.0:
            return None
        P = _Part(R, win)
        P.avoid = []
        for p in towers:                                                # an OSM building:part stays as OSM has it;
            T = (_open(p["ring"]) - P.c) @ P.M.T                         # the rest is read without it
            P.avoid.append(T)
            P.ins &= ~mg.inside(P.U, P.V, [T])
            P.core &= P.ins & (mg.dist_rings(P.U, P.V, [T]) >= 2 * RIM)
            P.m2 = float(P.ins.sum()) * GRID ** 2
        n = int(P.core.sum())
        if n < 60:
            return None
        zg = min(p["zg"] for p in parts)
        lv = [q for q in P.levels(LEVEL_SHARE_ALL) if q[0] > zg + 2.4]
        if not lv:
            return None
        flat_share = float((P.slope[P.core] < FLAT_DEG).mean())
        if flat_share < 0.45 or sum(q[1] for q in lv) < (0.4 if P.m2 > 800 else TERRACED_SHARE) * P.m2:
            return None                                                 # (a big store: roofs full of plant)
        Zm = P.Z[P.core]
        Zl = roof_z_at([q for p in parts for q in p["roofs"]], P.E[P.core], P.N[P.core])
        Zl = np.where(np.isfinite(Zl), Zl, zg)                          # nothing built there: the ground
        lod2_flat = not any(pitched_of(p) for p in parts if not p.get("on_roof"))
        before = float(np.abs(Zm - Zl).mean())
        best = None
        for use in ([lv] if len(lv) == 1 else [lv[:4], [max(lv, key=lambda q: q[1])]]):
            model = np.full(P.Z.shape, use[0][0])
            tiers = [[P.Q]]                                            # tiers[k]: the outlines that are at least level k
            for (za, _), (zb, _) in zip(use[:-1], use[1:]):
                high = P.filled(P.Z > (za + zb) / 2)
                high = (mg.filt(high.astype(float), 2, "sum", 0.0) > 0.5 * mg.filt(P.ins.astype(float), 2, "sum", 0.0)) & P.ins
                rings, m = _region(P, high, tiers[-1])
                if not rings:
                    break
                tiers.append(rings)
                model[m] = zb
            off = np.abs(Zm - model[P.core])
            err, fit = float(off.mean()), float((off <= 1.0).mean())
            if best is None or err < best[0] - 0.08:
                best = (err, fit, use[:len(tiers)], tiers)
        err, fit, use, tiers = best
        n_old = len(parts)
        pit = any(pitched_of(p) for p in parts)
        ok = fit >= (0.85 if pit else 0.75) and err <= 0.9 and (err <= before - 0.2 or
                                                                (n_old >= 3 and len(tiers) < n_old and err <= before + 0.05 and err < 0.45))
        ok = ok and not (pit and err > 0.7 * before)
        ok = ok or (before >= 1.0 and err <= 0.5 * before and fit >= 0.75)   # (LoD2's slopes are often its way to draw
        #                                                                steps); far off before: a rough shape is better
        ok = ok or (lod2_flat and P.m2 > 300 and before >= 1.5 and err <= 0.75 * before and fit >= 0.55)
        if not ok:
            return None
        out = self._build_tiers(f, P, [q[0] for q in use], tiers, zg)
        for p in self._towers(towers, win):
            c = np.asarray(p["ring"], float)[:-1, :2].mean(0)
            under = [q for q in out if not q.get("on_roof") and
                     mg.inside(np.array([[c[0]]]), np.array([[c[1]]]), [_open(q["ring"])])[0, 0]]
            z = under[0]["roofs"][0][0][2] if under else use[0][0]
            out.append(dict(p, zg=float(z) - SINK))
        self.stat["whole"] = self.stat.get("whole", 0) + 1
        hs = " / ".join(f"{q[0] - zg:.1f}" for q in use)
        note = f"from the OSM outline, {'flat roof' if len(use) == 1 else str(len(use)) + ' levels'} {hs} m ({len(out)} parts, LoD2 had {n_old})"
        return out, note, (before, err)

    def _build_tiers(self, f, P, zs, tiers, zg):
        """level regions -> parts: a region next to the wall stands on the ground, one set back all round on the roof
        below it"""
        out = []
        base = f"guide:{f['osm']}"
        kind = (f.get("use") or {}).get("kind")
        homes = kind in (None, "residential", "mixed")

        def ring3(Q):
            W = [tuple(map(float, q)) for q in P.to_world(Q)]
            return W + [W[0]]

        def build(comp, k, z_foot, on_roof):
            """comp: an outline at least at level k; what is higher in it is cut out or put on top"""
            ups = [U for U in (tiers[k + 1] if k + 1 < len(tiers) else [])
                   if mg.inside(*[np.array([[c]]) for c in _in_point(U)], [comp])[0, 0]]
            on, cut = [], []
            for U in ups:
                e = np.roll(U, -1, 0) - U                               # how long it runs along the building's wall
                L = np.hypot(e[:, 0], e[:, 1])
                pts = np.concatenate([a + b * np.linspace(0.05, 0.95, max(3, int(l / 0.5)))[:, None] for a, b, l in zip(U, e, L)])
                d = mg.dist_rings(pts[None, :, 0], pts[None, :, 1], [comp])[0]
                touch = float((d < 0.3).mean() * L.sum())
                (on if touch < 2.5 and op.ring_area(U) < 0.97 * op.ring_area(comp) else cut).append(U)
            low = [comp] if not cut else \
                [q for q in op.regions([comp] + cut, lambda x, y, fl: fl[:, 0] & ~fl[:, 1:].any(1))
                 if op.ring_area(q) >= 3.0 and op.width(q) >= 0.8]
            for q in low:
                r = ring3(q)
                part = {"id": f"{base}#{len(out)}", "ring": r, "roofs": [[(x, y, float(zs[k])) for x, y in r[:-1]]],
                        "zg": float(z_foot), "how": "mesh guide", "levels_top": float(zs[-1] - zg), "levels_base": float(zs[k] - zg)}
                if on_roof:
                    part["on_roof"] = True
                above = [U for U in on + cut if k + 1 < len(zs) and zs[k + 1] - zs[k] <= STOREY_MAX]
                m = mg.inside(P.U, P.V, [q])
                if above and homes and m.any() and float(np.percentile(mg.dist_rings(P.U, P.V, [q])[m], 90)) <= TERRACE_DEEP / (1 if on else 2):
                    part["terrace"] = [ring3(U) for U in above]
                out.append(part)
            for U in cut:
                build(U, k + 1, z_foot, on_roof)
            for U in on:
                i0 = len(out)
                build(U, k + 1, zs[k] - SINK, True)
                if k + 2 >= len(zs) and zs[k + 1] - zs[k] <= STOREY_MAX and any(p.get("terrace") for p in out[:i0]):
                    for p in out[i0:]:
                        p["top_storey"] = True
        build(P.Q, 0, zg, False)
        return out

    def _towers(self, parts, win):
        """OSM building:parts on a roof: OSM's outline, the mesh's height (when it shows a clear top there)"""
        out = []
        for p in parts:
            R = _open(p["ring"])
            if p.get("on_roof") and str(p.get("id") or "").startswith("osm:") and len(R) >= 3 and abs(_area(R)) >= 40.0:
                P = _Part(R, win)
                v = P.Z[P.core]
                if len(v) >= 40:
                    lv = P.levels(0.15)
                    z = max(lv, key=lambda q: q[1])[0] if lv else float(np.median(v))
                    if z > p["zg"] + 2.5:
                        p = dict(p, roofs=[[(x, y, z) for x, y, _ in q] for q in p["roofs"]])
            out.append(p)
        return out

    def _rest_flat(self, before, after, win, pitched_of):
        """LoD2 cuts a building into parts; when the big one turned out flat, a small sloped one beside it is the rest
        of the same wrong roof (a wedge standing on the terrace): flat too, at the mesh's height there"""
        was = {id(p): p for p in before}
        flat = [p for p in after if not p.get("on_roof") and id(p) not in was and not pitched_of(p)
                and any(q.get("id") == p.get("id") and pitched_of(q) for q in before)]
        if not flat:
            return after
        big = max(flat, key=lambda p: abs(_area(_open(p["ring"]))))
        level, limit = big["roofs"][0][0][2], 0.4 * abs(_area(_open(big["ring"])))
        out = []
        for p in after:
            R = _open(p["ring"])
            a = abs(_area(R)) if len(R) >= 3 else 0.0
            if p.get("on_roof") or id(p) not in was or a > min(limit, 60.0) or not pitched_of(p):
                out.append(p)
                continue
            P = _Part(R, win)
            v = P.Z[P.ins & np.isfinite(P.Z)]
            z = float(np.median(v)) if len(v) else level
            z = level if abs(z - level) < 1.2 else z
            if z < p["zg"] + 2.4:
                out.append(p)
                continue
            ring = [tuple(map(float, q)) for q in P.R]
            out.append(dict(p, ring=ring + [ring[0]], roofs=[[(x, y, z) for x, y in ring]]))
        return out

    def dormers(self, f, parts, roof_of):
        """the parts with p["dormers"] = [{"x", "y" (UTM, middle), "w", "z0" (front foot), "peak", "gable"}] on every
        pitched part whose roof the 3D model confirms ([] = it shows none); not set: not known"""
        X, Y, Z = self.raw
        out, n = [], 0
        for p in parts:
            if p.get("on_roof"):
                out.append(p)
                continue
            roof, x0, y0 = roof_of(p)
            if not roof or not roof.pitched():
                out.append(p)
                continue
            got, known = [], False
            for P, nn, d in roof.p:
                r = _face_bumps(P, nn, d, x0, y0, X, Y, Z)
                if r is not None:
                    known = True
                    got += r
            out.append(dict(p, dormers=got) if known else p)
            n += len(got)
            self.dstat["roofs"] += int(known)
            self.dstat["with"] += int(bool(got))
        self.dstat["dormers"] += n
        if n:
            self.dormer_at[f["osm"]] = n
        return out

    def _part(self, f, g, p, win, roof_z_at, pitched_of):
        same = (p, [], None, None)
        R = _open(p["ring"])
        if len(R) < 3 or abs(_area(R)) < 25.0:
            return same
        P = _Part(R, win)
        n = int(P.core.sum())
        if n * GRID ** 2 < 25.0:
            return same
        E, N, Zm = P.E[P.core], P.N[P.core], P.Z[P.core]
        Zl = roof_z_at(p["roofs"], E, N)
        ok = np.isfinite(Zl)
        if ok.sum() < 0.7 * n:
            return same
        before = float(np.abs(Zm - Zl)[ok].mean())
        zg = p["zg"]
        pitched = pitched_of(p)
        ring = [tuple(map(float, q)) for q in P.R]
        ring += [ring[0]]
        flat_share = float((P.slope[P.core] < FLAT_DEG).mean())
        lv = [q for q in P.levels() if q[0] > zg + 2.4]
        cand = []                                                       # (error after, part, blocks, note, what)
        flat_like = flat_share >= FLAT_SHARE
        terraced = len(lv) >= 2 and sum(q[1] for q in lv) >= TERRACED_SHARE * P.m2   # (LoD2 often draws a set-back
        if lv and (not pitched or flat_like or terraced):                            # storey as a sloped roof)
            base = lv[0][0]
            new = dict(p, roofs=[[(x, y, base) for x, y in ring[:-1]]], ring=ring)
            model = np.full(P.Z.shape, base)
            blocks, low, fine, words = [], base, True, []
            for z, _ in lv[1:3]:                                        # at most two levels on the lowest
                high = P.filled(P.Z > (low + z) / 2)
                high = (mg.filt(high.astype(float), 2, "sum", 0.0) > 0.5 * mg.filt(P.ins.astype(float), 2, "sum", 0.0)) & P.ins
                rings, iou = _blocks(P, high)
                if not rings or iou < BLOCK_IOU:
                    fine = False
                    break
                for B in rings:
                    model[mg.inside(P.U, P.V, [B]) & P.ins] = z
                    W = [tuple(map(float, q)) for q in P.to_world(B)]
                    strip = P.dist[P.ins & ~high]                       # how deep the lower roof runs: a terrace
                    one = z - low <= STOREY_MAX and z == lv[-1][0] and len(strip) > 0 and \
                        float(np.percentile(strip, 90)) <= TERRACE_DEEP   # round it, or a lower wing
                    blocks.append({"id": f"guide:{f['osm']}", "ring": W + [W[0]], "roofs": [[(x, y, float(z)) for x, y in W]],
                                   "zg": float(low) - SINK, "on_roof": True, "how": "mesh guide", "top_storey": bool(one)})
                    words.append(f"{'set-back top storey' if one else 'higher part'} {low - zg:.1f} -> {z - zg:.1f} m, "
                                 f"{abs(_area(B)):.0f} of {P.m2:.0f} m2")
                low = z
            off = np.abs(Zm - model[P.core])[ok]
            if fine and pitched and not flat_like and float((off <= 1.0).mean()) < TERRACED_FIT:
                fine = False
            if fine:
                err = float(off.mean())
                if blocks:
                    if any(b["top_storey"] for b in blocks) and len(lv) == 2:
                        new["terrace"] = [b["ring"] for b in blocks]
                    cand.append((err, new, blocks, "; ".join(words), "levels"))
                else:
                    med = float(np.median((Zm - Zl)[ok]))
                    if pitched:
                        cand.append((err, new, [], f"flat roof at {base - zg:.1f} m (LoD2: pitched)", "flat"))
                    elif abs(med) >= SHIFT_MIN:
                        cand.append((err, new, [], f"roof {med:+.1f} m -> {base - zg:.1f} m", "height"))
        d = (Zm - Zl)[ok]                                               # the whole roof as it is, moved
        b_ = np.round(d * 2).astype(np.int64)
        mode = (int(np.argmax(np.bincount(b_ - b_.min()))) + int(b_.min())) / 2
        near = np.abs(d - mode) <= 1.0
        if near.mean() >= SHIFT_SHARE:
            sh = float(np.median(d[near]))
            lowest = min(z for q in p["roofs"] for _, _, z in q)
            if abs(sh) >= SHIFT_MIN and lowest + sh >= zg + 2.4:
                cand.append((float(np.abs(d - sh).mean()), dict(p, roofs=[[(x, y, z + sh) for x, y, z in q] for q in p["roofs"]]),
                             [], f"roof {sh:+.1f} m", "height"))
        if flat_share < 0.72 and before >= 0.7:                        # sloped in the mesh, and not as LoD2 has it
            fit = _fit_roof(P, zg)
            if fit is not None and fit[0] <= FIT_MAX:
                cand.append((fit[0], dict(p, roofs=fit[1], ring=ring), [], fit[2], "roof"))
        if not cand:
            return same
        err, q, blocks, note, what = min(cand, key=lambda c: c[0] + 0.05 * len(c[2]))
        if err > GAIN_REL * before or before - err < GAIN_ABS or (what != "levels" and err > FIT_MAX):
            self.stat["no_gain"] += 1
            return same
        self.stat[what] += 1
        if blocks:
            q["levels_top"] = blocks[-1]["roofs"][0][0][2] - zg          # (OSM storeys: do they count the top one?)
            q["levels_base"] = q["roofs"][0][0][2] - zg
        return q, blocks, note, (before, err)


def height_fn(guide):
    """for outline_parts.plan: f -> function (x, y) -> the 3D model's height there"""
    def of(f):
        g = guide.G.get(f["osm"]) or {}
        if g.get("cover", 0) < 0.9 or g.get("trees", 1) > 0.25:
            return None
        w = guide.surface(f)
        if w is None:
            return None
        X, Y, Z = w

        def z(x, y):
            i = np.clip(np.floor((x - X[0, 0]) / mg.CELL + 0.5).astype(int), 0, X.shape[1] - 1)
            j = np.clip(np.floor((y - Y[0, 0]) / mg.CELL + 0.5).astype(int), 0, X.shape[0] - 1)
            return Z[j, i]
        return z
    return of


def load(adir, cen, log=print):
    """the area's guide, or None when mesh_guide.py has not been run for it"""
    adir = Path(adir)
    if not (adir / "mesh_guide.json").exists() or not (adir / "mesh_dsm.npz").exists():
        return None
    try:
        import terrain
        terr = terrain.load(adir)
    except Exception:                                                  # noqa: BLE001
        terr = None
    return Guide(adir, cen, terr)
