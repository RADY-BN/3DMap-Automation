r"""
guide_parts.py - puts the ray cast shapes of the NRW 3D mesh (mesh_guide.py) INTO the buildings: called by
house.build_area for every building, after OSM and the heights of house.refine_parts and before the walls are built.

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
Rules
    OSM first: a building with an OSM height, or an OSM building:part there, is left alone; OSM building:levels keeps
    its count (the set-back storey is one of them when that fits the height better).
    The mesh must be usable: it covers the building (90 %), little under trees; churches / towers are left alone.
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

GRID = 0.5                 # m, cells along the building's own axes
RIM = 1.0                  # m: the mesh rounds roof edges and a taller neighbour's wall drapes in: not trusted
FLAT_DEG = 14.0            # a cell flatter than this counts for a level
LEVEL_MIN = 2.0            # m between two levels (a storey)
LEVEL_SHARE = 0.10         # a level holds at least this share of the part ...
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
    return R[:-1] if len(R) > 1 and np.allclose(R[0], R[-1]) else R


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

    def levels(self):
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
            if near.sum() * k >= max(LEVEL_M2, LEVEL_SHARE * self.m2):
                zm = float(np.median(z[near]))
                if all(abs(zm - g[0]) >= LEVEL_MIN for g in got):
                    got.append((zm, float(near.sum() * k)))
            left &= np.abs(z - zq) > 0.8
            hs[max(0, q - 5):q + 6] = 0
        return sorted(got)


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

class Guide:
    def __init__(self, adir, cen, terr):
        self.G = json.loads((adir / "mesh_guide.json").read_text(encoding="utf-8"))["buildings"]
        self.dsm = mg.Dsm(adir / "mesh_dsm.npz")
        self.terr = terr
        self.others = mg.others_of(cen)
        self.stat = {"looked": 0, "levels": 0, "height": 0, "flat": 0, "no_gain": 0, "osm": 0, "unsure": 0}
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
        if (f.get("use") or {}).get("kind") == "landmark" or \
                t.get("building") in ("church", "cathedral", "chapel", "monastery", "tower"):
            return parts, None
        if g.get("cover", 0) < 0.9 or g.get("trees", 0) > (0.15 if g.get("confidence") in ("high", "medium") else 0.1):
            self.stat["unsure"] += 1
            return parts, None
        win = self.surface(f)
        if win is None:
            return parts, None
        if t.get("height") or any(str(p.get("id") or "").startswith("osm:") for p in parts):
            self.stat["osm"] += 1
            return self.dormers(f, parts, roof_of), None
        self.stat["looked"] += 1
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
        if near.mean() >= SHIFT_SHARE and g.get("confidence") == "high":
            sh = float(np.median(d[near]))
            lowest = min(z for q in p["roofs"] for _, _, z in q)
            if abs(sh) >= SHIFT_MIN and lowest + sh >= zg + 2.4:
                cand.append((float(np.abs(d - sh).mean()), dict(p, roofs=[[(x, y, z + sh) for x, y, z in q] for q in p["roofs"]]),
                             [], f"roof {sh:+.1f} m", "height"))
        if not cand:
            return same
        err, q, blocks, note, what = min(cand, key=lambda c: c[0] + 0.05 * len(c[2]))
        if err > GAIN_REL * before or before - err < GAIN_ABS or (what != "levels" and err > FIT_MAX):
            self.stat["no_gain"] += 1
            return same
        if what == "height" and self.levels_fit is not None:            # OSM first: its storeys fit LoD2's height and
            low0 = min(z for r in p["roofs"] for _, _, z in r) - zg     # not the mesh's -> LoD2's stays
            low1 = min(z for r in q["roofs"] for _, _, z in r) - zg
            a, b = self.levels_fit(f, low0), self.levels_fit(f, low1)
            if a and a[2] and not b[2]:
                self.stat["osm"] += 1
                return same
        self.stat[what] += 1
        if blocks:
            q["levels_top"] = blocks[-1]["roofs"][0][0][2] - zg          # (OSM storeys: do they count the top one?)
            q["levels_base"] = q["roofs"][0][0][2] - zg
        return q, blocks, note, (before, err)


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
