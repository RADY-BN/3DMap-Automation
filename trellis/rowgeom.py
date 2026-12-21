r"""
rowgeom.py - geometry for buildings that stand wall to wall (row houses, closed blocks). numpy only, no Blender.

Used by
    nrw_building.py   the NRW cut-out ends exactly at a wall shared with a neighbour (cut there, not 0.75 m into
                      the neighbour any more) and building.json lists the shared walls
    render_views.py   a plain wall closes the open side of the cut-out in the pictures for Qwen / TRELLIS
    row_join.py       the TRELLIS models are cut / stretched to the shared wall, closed there with a flat wall and
                      made to meet their neighbour

Frame everywhere: x east, y north, z up, metres. A wall is a dict with
    a, b       its two ends on this building's outline (x, y)
    n          unit normal pointing OUT of this building, into the neighbour
    length     |b - a|
    neighbour  OSM key of the building on the other side ("way/123"), if known
"""
import math

import numpy as np


# ----------------------------------------------------------------------------- lat/lon -> UTM 32 (as nrw_mesh.py)

def to_utm32(lat, lon):
    a, f = 6378137.0, 1 / 298.257222101
    k0, lon0, e0 = 0.9996, math.radians(9.0), 500000.0
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n * n / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16, 13 * n * n / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    phi, lam = math.radians(lat), math.radians(lon) - lon0
    e = math.sqrt(f * (2 - f))
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    E = e0 + k0 * A * (eta + sum(al[j] * math.cos(2 * (j + 1) * xi) * math.sinh(2 * (j + 1) * eta) for j in range(3)))
    N = k0 * A * (xi + sum(al[j] * math.sin(2 * (j + 1) * xi) * math.cosh(2 * (j + 1) * eta) for j in range(3)))
    return E, N


# ----------------------------------------------------------------------------- outlines

def _in_ring(px, py, ring):
    inside = np.zeros(len(px), bool)
    for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
        if y0 != y1:
            inside ^= ((y0 > py) != (y1 > py)) & (px < (x1 - x0) * (py - y0) / (y1 - y0) + x0)
    return inside


def _dist_ring(px, py, ring):
    d = np.full(len(px), np.inf)
    for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1) if l2 > 0 else 0.0
        d = np.minimum(d, np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return d


def _ccw(r):
    return float(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])) > 0


def shared_walls(outer, neighbours, tol=0.5, step=0.25, min_len=1.0):
    """walls of this building that stand against another building.
    outer: closed rings (K, 2) of this building; neighbours: list of (key, closed ring (K, 2)), same frame.
    A stretch of the outline counts when it lies within tol of a neighbour's outline (or just outside it, inside
    the neighbour). Straight stretches along the same line with the same neighbour are joined into one wall."""
    runs = []
    for r in outer:
        r = np.asarray(r, float)
        if len(r) < 4:
            continue
        sgn = 1.0 if _ccw(r) else -1.0
        for p, q in zip(r[:-1], r[1:]):
            ed = q - p
            L = float(np.hypot(*ed))
            if L < 0.3:
                continue
            e = ed / L
            n = np.array([e[1], -e[0]]) * sgn                       # outward
            m = max(2, int(math.ceil(L / step)))
            t = (np.arange(m) + 0.5) / m
            pts = p + ed * t[:, None]
            out = pts + n * 0.3
            best, best_hit = None, None
            for key, nb in neighbours:
                nb = np.asarray(nb, float)
                if len(nb) < 4:
                    continue
                hit = (_dist_ring(pts[:, 0], pts[:, 1], nb) < tol) | _in_ring(out[:, 0], out[:, 1], nb)
                if hit.any() and (best_hit is None or hit.sum() > best_hit.sum()):
                    best, best_hit = key, hit
            if best_hit is None:
                continue
            # runs of consecutive hits
            h = np.concatenate([[False], best_hit, [False]]).astype(int)
            starts, ends = np.flatnonzero(np.diff(h) == 1), np.flatnonzero(np.diff(h) == -1)
            for s0, s1 in zip(starts, ends):
                t0 = 0.0 if s0 == 0 else s0 / m
                t1 = 1.0 if s1 == m else s1 / m
                runs.append(dict(a=p + ed * t0, b=p + ed * t1, n=n, neighbour=best))
    # join runs on one line with the same neighbour
    walls = []
    for w in runs:
        for v in walls:
            if v["neighbour"] != w["neighbour"] or float(v["n"] @ w["n"]) < 0.998:
                continue
            if abs(float((w["a"] - v["a"]) @ v["n"])) > 0.1:
                continue
            e = v["b"] - v["a"]
            e = e / np.hypot(*e)
            s = sorted([(float((x - v["a"]) @ e), x) for x in (v["a"], v["b"], w["a"], w["b"])], key=lambda k: k[0])
            lo_v, hi_v = sorted([0.0, float((v["b"] - v["a"]) @ e)])
            lo_w, hi_w = sorted([float((w["a"] - v["a"]) @ e), float((w["b"] - v["a"]) @ e)])
            if lo_w > hi_v + 0.3 or hi_w < lo_v - 0.3:
                continue
            v["a"], v["b"] = s[0][1], s[-1][1]
            break
        else:
            walls.append(dict(w))
    res = []
    for w in walls:
        L = float(np.hypot(*(w["b"] - w["a"])))
        if L >= min_len:
            res.append({"a": [round(float(x), 3) for x in w["a"]], "b": [round(float(x), 3) for x in w["b"]],
                        "n": [round(float(x), 5) for x in w["n"]], "length": round(L, 2),
                        "neighbour": w["neighbour"]})
    return res


def frame(w):
    """-> a (2,), e (2,) unit along a->b, n (2,) outward unit normal, length"""
    a, b = np.asarray(w["a"], float), np.asarray(w["b"], float)
    L = float(np.hypot(*(b - a)))
    e = (b - a) / max(L, 1e-9)
    n = np.asarray(w["n"], float)
    n = n / np.hypot(*n)
    return a, e, n, L


def moved(w, dx, dy):
    """the same wall in a frame whose origin lies at (-dx, -dy) of this one (frame change by a shift)"""
    v = dict(w)
    v["a"] = [w["a"][0] + dx, w["a"][1] + dy]
    v["b"] = [w["b"][0] + dx, w["b"][1] + dy]
    return v


def flipped(w):
    """the same wall seen from the neighbour: normal the other way"""
    v = dict(w)
    v["a"], v["b"] = list(w["b"]), list(w["a"])
    v["n"] = [-w["n"][0], -w["n"][1]]
    return v


# ----------------------------------------------------------------------------- cutting at a wall

def clip_soup(P, attrs, w, ext, keep_beyond=False, offset=0.0, segments=None):
    """P (T, 3, 3) triangles; attrs: list of (T, 3, k) per-corner values (uv, normals ...), interpolated along cut
    edges. Cuts away what lies beyond the wall's plane (d > offset, d = distance along the outward normal) for
    triangles whose centre lies along the wall within [-ext, length + ext]; triangles across the plane are split
    exactly at it. keep_beyond=True keeps the other side instead (d >= offset). Returns (P, attrs)."""
    a, e, n, L = frame(w)
    sg = -1.0 if keep_beyond else 1.0
    d = sg * ((P[..., :2] - a) @ n - offset)
    s = (P.mean(1)[:, :2] - a) @ e
    near = (s >= -ext) & (s <= L + ext)
    beyond = (d > 1e-9) & near[:, None]
    nb = beyond.sum(1)
    outP, outA = [P[nb == 0]], [[x[nb == 0]] for x in attrs]
    for case in (1, 2):
        sel = np.flatnonzero(nb == case)
        if not len(sel):
            continue
        b = beyond[sel]
        k = np.argmax(b if case == 1 else ~b, axis=1)               # the odd corner first, winding kept
        order = (k[:, None] + np.arange(3)[None]) % 3
        Pi = np.take_along_axis(P[sel], order[..., None], 1)
        di = np.take_along_axis(d[sel], order, 1)
        Ai = [np.take_along_axis(x[sel], order[..., None], 1) for x in attrs]
        t1 = di[:, 0] / (di[:, 0] - di[:, 1])
        t2 = di[:, 0] / (di[:, 0] - di[:, 2])
        cut = lambda X, t, j: X[:, 0] + (X[:, j] - X[:, 0]) * t[:, None]
        q1, q2 = cut(Pi, t1, 1), cut(Pi, t2, 2)
        A1, A2 = [cut(X, t1, 1) for X in Ai], [cut(X, t2, 2) for X in Ai]
        if segments is not None:                                    # the new edges on the cut
            segments.append(np.stack([q1, q2], 1))
        if case == 1:                                               # corner 0 beyond: quad q1 v1 v2 q2 stays
            outP += [np.stack([q1, Pi[:, 1], Pi[:, 2]], 1), np.stack([q1, Pi[:, 2], q2], 1)]
            for i, X in enumerate(Ai):
                outA[i] += [np.stack([A1[i], X[:, 1], X[:, 2]], 1), np.stack([A1[i], X[:, 2], A2[i]], 1)]
        else:                                                       # corners 1 and 2 beyond: v0 q1 q2 stays
            outP.append(np.stack([Pi[:, 0], q1, q2], 1))
            for i, X in enumerate(Ai):
                outA[i].append(np.stack([X[:, 0], A1[i], A2[i]], 1))
    P2 = np.concatenate(outP)
    A2 = [np.concatenate(x) for x in outA]
    area = np.linalg.norm(np.cross(P2[:, 1] - P2[:, 0], P2[:, 2] - P2[:, 0]), axis=1)
    ok = area > 1e-12
    return P2[ok], [x[ok] for x in A2]


def clip_mesh(V, T, vattrs, w, ext, weld_attr=0, segments=None):
    """indexed mesh version of clip_soup (cut away beyond the wall). Only triangles touching the cut become soup;
    their new corners are welded on position + vattrs[weld_attr] (the uv) and appended. Unused vertices stay
    (compact() removes them). Returns V, T, vattrs, number of triangles cut away or split."""
    a, e, n, L = frame(w)
    d = (V[:, :2] - a) @ n
    s = (V[T].mean(1)[:, :2] - a) @ e
    near = (s >= -ext) & (s <= L + ext)
    hit = near & (d[T] > 1e-9).any(1)
    if not hit.any():
        return V, T, vattrs, 0
    P2, A2 = clip_soup(V[T[hit]], [x[T[hit]] for x in vattrs], w, ext, segments=segments)
    V, T, vattrs = add_soup(V, T[~hit], vattrs, P2, A2, weld_attr)
    return V, T, vattrs, int(hit.sum())


def add_soup(V, T, vattrs, P, A, weld_attr=0):
    """append triangle soup P (t, 3, 3) with per-corner attrs A to an indexed mesh (welded among themselves)"""
    if not len(P):
        return V, T, vattrs
    flat = P.reshape(-1, 3)
    fa = [x.reshape(-1, x.shape[-1]) for x in A]
    key = [np.round(flat * 1e5).astype(np.int64)]
    if fa:
        key.append(np.round(fa[weld_attr] * 1e6).astype(np.int64))
    _, first, inv = np.unique(np.concatenate(key, 1), axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    V2 = np.concatenate([V, flat[first]])
    T2 = np.concatenate([T, inv.reshape(-1, 3) + len(V)])
    return V2, T2, [np.concatenate([x, y[first]]) for x, y in zip(vattrs, fa)]


def compact(V, T, vattrs):
    used = np.zeros(len(V), bool)
    used[T.reshape(-1)] = True
    new = np.cumsum(used) - 1
    return V[used], new[T], [x[used] for x in vattrs]


# ----------------------------------------------------------------------------- measuring at a wall

def reach(V, w, z_lo, z_hi, pct=99.5):
    """how far the model's side reaches towards / past the wall (metres, + = past it), from its vertices along
    the wall (0.1-0.9 of its length) between heights z_lo and z_hi"""
    a, e, n, L = frame(w)
    d = (V[:, :2] - a) @ n
    s = (V[:, :2] - a) @ e
    m = (s > 0.1 * L) & (s < 0.9 * L) & (V[:, 2] > z_lo) & (V[:, 2] < z_hi)
    if m.sum() < 20:
        return None
    return float(np.percentile(d[m], pct))


def stretch(V, N, w, limit, z_lo, z_hi, past=0.05):
    """a model whose side does not reach past the wall by `past` metres is stretched along the wall's normal until
    it does (the cut then takes its own side wall away completely, so nothing lies in the plane of the closing
    wall); its far side stays where it is. -> V, N, (factor, reach before)"""
    r = reach(V, w, z_lo, z_hi)
    if r is None or r >= past:
        return V, N, (1.0, r)
    a, e, n, L = frame(w)
    d = (V[:, :2] - a) @ n
    far = float(np.percentile(d, 0.5))
    if far >= r - 0.5:
        return V, N, (1.0, r)
    k = min((past - far) / (r - far), 1.0 + limit)
    V = V.copy()
    V[:, :2] += np.outer((far + (d - far) * k) - d, n)
    if N is not None:                                               # normals: inverse-transpose of the stretch
        N = N.copy()
        n3 = np.array([n[0], n[1], 0.0])
        N -= np.outer((N @ n3) * (1.0 - 1.0 / k), n3)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return V, N, (k, r)


def seam_profile(V, w, ext, depth=0.4, cell=0.2):
    """the model's end at the wall: top height per bin along the wall, and where its front / back walls are.
    -> dict(s (bin centres), top (nan where nothing), front, back, height)"""
    a, e, n, L = frame(w)
    d = (V[:, :2] - a) @ n
    s = (V[:, :2] - a) @ e
    m = (d >= -depth) & (d <= 0.01) & (s >= -ext) & (s <= L + ext)
    edges = np.arange(-ext, L + ext + cell, cell)
    centres = (edges[:-1] + edges[1:]) / 2
    top = np.full(len(centres), np.nan)
    if m.sum() < 10:
        return None
    b = np.clip(np.digitize(s[m], edges) - 1, 0, len(centres) - 1)
    np.fmax.at(top, b, V[m, 2])
    h = float(np.nanmedian(top))
    wall = m & (V[:, 2] > 0.3) & (V[:, 2] < 0.5 * h)
    if wall.sum() < 10:
        wall = m
    return dict(s=centres, top=top, front=float(np.percentile(s[wall], 1)), back=float(np.percentile(s[wall], 99)),
                height=h)


def blend_weight(d, width, full=0.4):
    """1 within `full` metres of the wall (where seam_profile measures), fading to 0 at `width` inside"""
    t = np.clip((d + width) / max(width - full, 1e-6), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- the wall that closes the cut

def _subdivide(P, cell):
    """split triangles (t, 3, 2) until no edge is longer than cell"""
    out = []
    for _ in range(14):
        if not len(P):
            break
        el = np.max(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
        small = el <= cell
        out.append(P[small])
        P = P[~small]
        if not len(P):
            break
        m01, m12, m20 = (P[:, 0] + P[:, 1]) / 2, (P[:, 1] + P[:, 2]) / 2, (P[:, 2] + P[:, 0]) / 2
        P = np.concatenate([np.stack([P[:, 0], m01, m20], 1), np.stack([m01, P[:, 1], m12], 1),
                            np.stack([m20, m12, P[:, 2]], 1), np.stack([m01, m12, m20], 1)])
        if len(P) > 6_000_000:                                      # safety: stop splitting, sample what is there
            break
    out.append(P)
    return np.concatenate(out) if out else np.zeros((0, 3, 2))


def _dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            sh = np.zeros_like(m)
            ys, yd = (slice(dy, None), slice(None, -dy)) if dy > 0 else (slice(None, dy or None), slice(-dy, None))
            xs, xd = (slice(dx, None), slice(None, -dx)) if dx > 0 else (slice(None, dx or None), slice(-dx, None))
            sh[ys, xs] = m[yd, xd]
            out |= sh
    return out


def _fill_holes(m):
    """cells not reachable from the border through empty cells become filled"""
    outside = np.zeros_like(m)
    outside[0, :], outside[-1, :], outside[:, 0], outside[:, -1] = ~m[0, :], ~m[-1, :], ~m[:, 0], ~m[:, -1]
    free = ~m
    while True:
        grown = outside.copy()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= free
        if np.array_equal(grown, outside):
            break
        outside = grown
    return ~outside


def height_along(top, step=1.0):
    """heights per step along a wall (None = unknown) -> function along -> height (nearest known; None if none)"""
    known = [(i, float(v)) for i, v in enumerate(top or []) if v is not None]
    if not known:
        return None
    idx = np.array([i for i, _ in known], float)
    val = np.array([v for _, v in known])
    def f(t):
        i = np.clip(np.asarray(t, float) / step - 0.5, 0, None)
        return val[np.abs(idx[None, :] - np.atleast_1d(i)[:, None]).argmin(1)]
    return f


def cap(V, T, w, ext, depth=0.5, cell=0.04, close=2, floor=True, upto=None):
    """flat wall on the wall's plane covering the model's end there: the outline of everything within depth
    metres inside the plane, seen along the normal (gaps up to ~close cells closed, holes filled). floor: the
    bottom is closed between the feet of the walls (a model / cut-out open at the bottom still gets a whole wall;
    under eaves nothing is added). upto: function along -> height; the wall ends there (a neighbour lower than this
    building: above it this building's own side shows). -> (vertices (k, 3), triangles (m, 3)) facing out (+n), or
    None"""
    a, e, n, L = frame(w)
    P = V[T]
    s_c = (P.mean(1)[:, :2] - a) @ e
    d_all = (P[..., :2] - a) @ n
    sel = (s_c >= -ext) & (s_c <= L + ext) & (d_all.max(1) >= -depth) & (d_all.min(1) <= 0.02)
    if not sel.any():
        return None
    P = P[sel]
    P, _ = clip_soup(P, [], w, ext, keep_beyond=True, offset=-depth)          # only the slab -depth..0
    P, _ = clip_soup(P, [], w, ext, offset=0.0)
    if not len(P):
        return None
    sz = np.stack([(P[..., :2] - a) @ e, P[..., 2]], -1)                       # (t, 3, 2): along, height
    sz = _subdivide(sz, cell * 0.9)
    pts = np.concatenate([sz.reshape(-1, 2), sz.mean(1)])
    s0, s1 = max(float(pts[:, 0].min()), -ext), min(float(pts[:, 0].max()), L + ext)
    z0 = float(pts[:, 1].min())
    z1 = float(pts[:, 1].max())
    if s1 - s0 < 2 * cell or z1 - z0 < 2 * cell:
        return None
    pad = close + 1
    ns, nz = int(math.ceil((s1 - s0) / cell)) + 2 * pad, int(math.ceil((z1 - z0) / cell)) + 2 * pad
    grid = np.zeros((nz, ns), bool)
    ix = np.clip(((pts[:, 0] - s0) / cell).astype(int) + pad, 0, ns - 1)
    iz = np.clip(((pts[:, 1] - z0) / cell).astype(int) + pad, 0, nz - 1)
    grid[iz, ix] = True
    if floor:                                  # close the bottom: from the lowest point near each end straight down,
        lines = []                             # then along the ground (near = 1 m: not under an eave's overhang)
        lo_s, hi_s = float(pts[:, 0].min()), float(pts[:, 0].max())
        ends = []
        for near in (pts[:, 0] < lo_s + 1.0, pts[:, 0] > hi_s - 1.0):
            q = pts[near]
            ends.append(q[int(np.argmin(q[:, 1]))])
        (sl, zl), (sr, zr) = ends
        for (p0, p1) in (((sl, zl), (sl, z0)), ((sl, z0), (sr, z0)), ((sr, z0), (sr, zr))):
            k = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (cell / 2)) + 1)
            t = np.linspace(0, 1, k)[:, None]
            lines.append(np.array(p0) + (np.array(p1) - np.array(p0)) * t)
        lp = np.concatenate(lines)
        grid[np.clip(((lp[:, 1] - z0) / cell).astype(int) + pad, 0, nz - 1),
             np.clip(((lp[:, 0] - s0) / cell).astype(int) + pad, 0, ns - 1)] = True
    g = _dilate(grid, close)
    g = ~_dilate(~g, close)                                                    # closing
    g = _fill_holes(g | grid)
    if upto is not None:                                                       # not above the neighbour
        lim = upto(s0 + (np.arange(ns) - pad + 0.5) * cell)
        zc = z0 + (np.arange(nz) - pad + 0.5) * cell
        g &= zc[:, None] <= lim[None, :]
    # rectangles: runs per row, rows with the same run merged
    rects, open_ = [], {}
    for r in range(nz + 1):
        runs = set()
        if r < nz:
            row = np.concatenate([[False], g[r], [False]]).astype(int)
            st, en = np.flatnonzero(np.diff(row) == 1), np.flatnonzero(np.diff(row) == -1)
            runs = set(zip(st.tolist(), en.tolist()))
        for key in list(open_):
            if key not in runs:
                rects.append((key[0], key[1], open_.pop(key), r))
        for key in runs:
            open_.setdefault(key, r)
    if not rects:
        return None
    verts, tris = [], []
    up = np.cross(np.array([e[0], e[1], 0.0]), [0, 0, 1.0])
    flip = float(up[:2] @ n) < 0
    for c0, c1, r0, r1 in rects:
        sa, sb = s0 + (c0 - pad) * cell, s0 + (c1 - pad) * cell
        za, zb = z0 + (r0 - pad) * cell, z0 + (r1 - pad) * cell
        sa, sb = max(sa, -ext), min(sb, L + ext)
        za = max(za, z0)
        if sb - sa < 1e-3 or zb - za < 1e-3:
            continue
        k = len(verts)
        for s_, z_ in ((sa, za), (sb, za), (sb, zb), (sa, zb)):
            verts.append([a[0] + e[0] * s_, a[1] + e[1] * s_, z_])
        tris += ([[k, k + 2, k + 1], [k, k + 3, k + 2]] if flip else [[k, k + 1, k + 2], [k, k + 2, k + 3]])
    if not tris:
        return None
    return np.array(verts, float), np.array(tris, np.int64)


# ----------------------------------------------------------------------------- size from the outline

def outer_planes(V, axis, z_lo, z_hi, cell=0.1):
    """where the model's main outer walls stand along a horizontal unit axis: (lo, hi). Seen from each end of the
    axis, the first surface per cell (cell x cell metres, heights z_lo..z_hi, the middle 80 % across) is its
    nearest vertex; the median over all cells is the wall. Porches, bays, canopies or an annex cover few cells,
    the inside is never seen first, recessed windows are the minority."""
    other = np.array([-axis[1], axis[0]])
    a, b, z = V[:, :2] @ axis, V[:, :2] @ other, V[:, 2]
    m = (z > z_lo) & (z < z_hi)
    if m.sum() < 100:
        return None, None
    a, b, z = a[m], b[m], z[m]
    b0, b1 = np.percentile(b, [10, 90])
    k = (b >= b0) & (b <= b1)
    a, b, z = a[k], b[k], z[k]
    key = ((b - b0) / cell).astype(np.int64) * 1_000_000 + ((z - z_lo) / cell).astype(np.int64)
    order = np.argsort(key, kind="stable")
    key, a = key[order], a[order]
    starts = np.flatnonzero(np.r_[True, np.diff(key) != 0])
    first = np.minimum.reduceat(a, starts)
    last = np.maximum.reduceat(a, starts)
    return float(np.median(first)), float(np.median(last))


# ----------------------------------------------------------------------------- exact closing wall (low poly)

def _loops(segs, tol=1e-5):
    """cut edges (k, 2, 3) -> closed loops (lists of 3D points); open chains are dropped"""
    if not len(segs):
        return [], 0
    pts = segs.reshape(-1, 3)
    key = np.round(pts / tol).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1, 2)
    P = pts[idx]
    adj = {}
    for a, b in inv.tolist():
        if a == b:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    used, loops, open_ = set(), [], 0
    for start in list(adj):
        if start in used:
            continue
        loop, prev, cur = [start], None, start
        used.add(start)
        while True:
            nxt = [v for v in adj[cur] if v != prev and (v not in used or v == start)]
            if not nxt:
                open_ += 1
                break
            prev, cur = cur, nxt[0]
            if cur == start:
                loops.append(P[loop])
                break
            used.add(cur)
            loop.append(cur)
    return loops, open_


def _area2(Q):
    return float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1])) / 2


def _simplify2(Q, eps=1e-4):
    """drop repeated and collinear points of a closed 2D polygon"""
    keep = np.ones(len(Q), bool)
    changed = True
    while changed and keep.sum() > 3:
        changed = False
        idx = np.flatnonzero(keep)
        for j in range(len(idx)):
            a, b, c = Q[idx[j - 1]], Q[idx[j]], Q[idx[(j + 1) % len(idx)]]
            cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cr) < eps * max(np.hypot(*(c - a)), 1e-9) or np.hypot(*(b - a)) < 1e-6:
                keep[idx[j]] = False
                changed = True
                break
    return np.flatnonzero(keep)


def _earclip(Q):
    """simple polygon (n, 2) -> triangles (index triples), counter-clockwise"""
    idx = list(range(len(Q)))
    if _area2(Q) < 0:
        idx.reverse()
    tris, guard = [], 0
    while len(idx) > 3 and guard < 4 * len(Q) + 10:
        guard += 1
        n = len(idx)
        R = Q[idx]
        found = False
        for k in range(n):
            i0, i1, i2 = (k - 1) % n, k, (k + 1) % n
            a, b, c = R[i0], R[i1], R[i2]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-12:
                continue                                                # reflex or flat corner
            o = np.delete(R, [i0, i1, i2], axis=0)
            if len(o):
                d1 = (b[0] - a[0]) * (o[:, 1] - a[1]) - (b[1] - a[1]) * (o[:, 0] - a[0])
                d2 = (c[0] - b[0]) * (o[:, 1] - b[1]) - (c[1] - b[1]) * (o[:, 0] - b[0])
                d3 = (a[0] - c[0]) * (o[:, 1] - c[1]) - (a[1] - c[1]) * (o[:, 0] - c[0])
                if np.any((d1 >= -1e-12) & (d2 >= -1e-12) & (d3 >= -1e-12)):
                    continue                                            # another corner inside: not an ear
            tris.append((idx[i0], idx[i1], idx[i2]))
            idx.pop(i1)
            found = True
            break
        if not found:                                                   # self-touching: cut the sharpest corner
            tris.append((idx[-1], idx[0], idx[1]))
            idx.pop(0)
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def cap_exact(segs, w):
    """the closing wall made from the cut itself: the cut edges chained into loops, every outermost loop filled
    (holes inside it are covered too: a closed wall), its corners exactly the cut's. -> (vertices, triangles
    facing +n, open chains) or (None, None, open chains) when no loop closes"""
    segs = np.concatenate(segs) if isinstance(segs, list) and segs else np.asarray(segs)
    loops, open_ = _loops(segs)
    if not loops:
        return None, None, open_
    a, e, n, L = frame(w)
    to2 = lambda X: np.stack([(X[:, :2] - a) @ e, X[:, 2]], 1)
    flat = [to2(Lp) for Lp in loops]
    areas = [abs(_area2(F)) for F in flat]

    def inside(p, F):
        x, y = p
        c = False
        for (x0, y0), (x1, y1) in zip(F, np.roll(F, -1, axis=0)):
            if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
                c = not c
        return c
    verts, tris = [], []
    for i, F in enumerate(flat):
        if areas[i] < 1e-4:
            continue
        if any(j != i and areas[j] > areas[i] and inside(F[0], flat[j]) for j in range(len(flat))):
            continue                                                    # inside another loop: covered by it
        keep = _simplify2(F)
        Q, X = F[keep], loops[i][keep]
        if len(Q) < 3:
            continue
        base = len(verts)
        verts += X.tolist()
        tris += [(base + t0, base + t1, base + t2) for t0, t1, t2 in _earclip(Q)]
    if not tris:
        return None, None, open_
    V = np.array(verts, float)
    T = np.array(tris, np.int64)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = (fn[:, :2] @ n) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return V, T, open_


def _dp(P, tol):
    """Douglas-Peucker on an open polyline (n, 2): indices kept (first and last always)"""
    keep = np.zeros(len(P), bool)
    keep[[0, -1]] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        d = b - a
        L = np.hypot(*d)
        Q = P[i + 1:j] - a
        dist = np.abs(Q[:, 0] * d[1] - Q[:, 1] * d[0]) / L if L > 1e-12 else np.hypot(Q[:, 0], Q[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.flatnonzero(keep)


def cap_profile(segs, w, tol=0.01, step=0.02, ground=1.0):
    """the closing wall made from the cut: along the wall, from the highest point of the cut down to its lowest -
    and down to the floor wherever the cut reaches the ground (within `ground` m): the wall is closed, inner rooms,
    gaps and the ragged foot are covered, roof overhangs keep only their own thickness. Top and bottom line are
    the cut's own (corners exact, straight runs merged within tol), so it is a few dozen triangles.
    -> (vertices, triangles facing +n) or (None, None)"""
    if isinstance(segs, list):
        segs = [x for x in segs if len(x)]
        if not segs:
            return None, None
    S = np.concatenate(segs) if isinstance(segs, list) else np.asarray(segs)
    if not len(S):
        return None, None
    a, e, n, L = frame(w)
    x = (S[:, :, :2] - a) @ e                                         # (k, 2) along the wall
    z = S[:, :, 2]
    floor = float(z.min())
    lo_x = x[z < floor + ground]
    xa, xb = (float(lo_x.min()), float(lo_x.max())) if len(lo_x) else (np.inf, -np.inf)
    ends = np.unique(x.ravel())
    xs = np.unique(np.concatenate([ends, ends - 1e-4, ends + 1e-4,
                                   np.arange(x.min(), x.max() + step, step)]))
    xs = xs[(xs >= x.min()) & (xs <= x.max())]
    x0, x1 = x.min(1), x.max(1)
    zt = np.full(len(xs), -np.inf)
    zb = np.full(len(xs), np.inf)
    for c in range(0, len(S), 512):                                   # z of every segment over every xs
        X0, X1 = x[c:c + 512, 0][:, None], x[c:c + 512, 1][:, None]
        Z0, Z1 = z[c:c + 512, 0][:, None], z[c:c + 512, 1][:, None]
        on = (xs[None] >= x0[c:c + 512, None] - 1e-9) & (xs[None] <= x1[c:c + 512, None] + 1e-9)
        dx = X1 - X0
        vert = np.abs(dx) < 1e-9
        t = np.where(vert, 0.0, (xs[None] - X0) / np.where(vert, 1.0, dx))
        zz = Z0 + np.clip(t, 0, 1) * (Z1 - Z0)
        top = np.where(vert, np.maximum(Z0, Z1), zz)
        bot = np.where(vert, np.minimum(Z0, Z1), zz)
        zt = np.maximum(zt, np.where(on, top, -np.inf).max(0))
        zb = np.minimum(zb, np.where(on, bot, np.inf).min(0))
    ok = np.isfinite(zt)
    zb = np.where((xs >= xa) & (xs <= xb), floor, zb)
    verts, tris = [], []
    run = np.flatnonzero(ok)
    for piece in np.split(run, np.flatnonzero(np.diff(run) > 1) + 1):  # stretches of the wall the cut covers
        if len(piece) < 2:
            continue
        X, T_, B_ = xs[piece], zt[piece], np.minimum(zb[piece], zt[piece])
        top = np.stack([X, T_], 1)[_dp(np.stack([X, T_], 1), tol)]
        bot = np.stack([X, B_], 1)[_dp(np.stack([X, B_], 1), tol)]
        Q = np.concatenate([bot, top[::-1]])                          # counter-clockwise
        keep = _simplify2(Q, 1e-5)
        Q = Q[keep]
        if len(Q) < 3 or abs(_area2(Q)) < 1e-4:
            continue
        base = len(verts)
        for px, pz in Q:
            p = a + px * e
            verts.append([p[0], p[1], pz])
        tris += [(base + i, base + j, base + k) for i, j, k in _earclip(Q)]
    if not tris:
        return None, None
    V = np.array(verts, float)
    T = np.array(tris, np.int64)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = (fn[:, :2] @ n) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return V, T
