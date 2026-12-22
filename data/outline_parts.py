r"""
outline_parts.py - every building inside its own OSM outline (2026-12-22): called by house.build_area.

LoD2 draws some blocks over several OSM buildings (the Kolping-Forum's block is the forum + the hotel next door + the
low hall between them), leaves parts of others out, and one of the OSM buildings then got the whole block while the others
got nothing. OSM comes first: where the two do not match, the LoD2 blocks are cut along the OSM outlines, each building
gets the pieces inside its own, and what no LoD2 block covers is filled (flat, as high as the NRW 3D model shows it).
Buildings whose LoD2 fits their outline (most) are not touched.

Also the polygon tool for it and for guide_parts.py: regions() - pieces of overlapping outlines as simple rings
(constrained Delaunay triangulation, Blender's mathutils).
"""
import math

import numpy as np

OVER_M2, OVER_SHARE = 10.0, 0.08      # LoD2 over another OSM building by more than this: cut
MISS_M2, MISS_SHARE = 15.0, 0.12      # outline without LoD2 by more than this: filled
SNAP = 0.7                            # m: LoD2 corners this close to the OSM outline go onto it (no slivers)
PIECE_M2, PIECE_W = 5.0, 1.0          # smaller / thinner pieces are dropped
FILL_M2, FILL_W = 8.0, 1.6
LOW_TOP = 2.2                         # m: the 3D model shows less than this: nothing stands there


def ring_area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def open_ring(R):
    R = np.asarray(R, float)[:, :2]
    return R[:-1] if len(R) > 1 and np.allclose(R[0], R[-1], rtol=0, atol=1e-6) else R


def inside(px, py, R):
    """points inside the open ring R (even-odd)"""
    ax, ay = R[:, 0], R[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    res = np.zeros(np.shape(px), bool)
    for k in range(len(R)):
        c = (ay[k] > py) != (by[k] > py)
        if c.any():
            res ^= c & (px < (bx[k] - ax[k]) * (py - ay[k]) / ((by[k] - ay[k]) or 1e-12) + ax[k])
    return res


def width(P):
    """mean width of a polygon: 2 x area / perimeter"""
    P = np.asarray(P, float)
    return 2 * abs(ring_area(P)) / max(float(np.hypot(*(np.roll(P, -1, 0) - P).T).sum()), 1e-9)


def tidy(P, tol=0.04, short=0.12):
    P = [np.asarray(q, float) for q in P]
    k = 0
    while len(P) > 3 and k < len(P):
        a, b, c = P[k - 1], P[k], P[(k + 1) % len(P)]
        e = c - a
        L = float(np.hypot(*e))
        off = abs(e[0] * (b - a)[1] - e[1] * (b - a)[0]) / L if L > 1e-9 else 0.0
        if np.hypot(*(b - a)) < short or off < tol:
            P.pop(k)
            k = max(k - 1, 0)
            continue
        k += 1
    return np.asarray(P, float)


def regions(polys, keep, lines=(), min_m2=0.5, depth=0):
    """the arrangement of polygons (open rings) and lines ((nx, ny), c: nx x + ny y = c), cut into triangles;
    keep(cx, cy, flags) -> which triangles stay (flags[k]: inside polys[k]) -> [simple rings, counter-clockwise]; a ring
    with a hole is cut in two through the hole"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    o = np.vstack(polys).min(0)
    V, Ed = [], []
    for P in polys:
        i0 = len(V)
        V += [(float(x), float(y)) for x, y in np.asarray(P, float) - o]
        Ed += [(i0 + k, i0 + (k + 1) % len(P)) for k in range(len(P))]
    span = float(np.ptp(np.vstack(polys), axis=0).max()) + 10.0
    mid = (np.vstack(polys).min(0) + np.vstack(polys).max(0)) / 2
    for (nx, ny), c in lines:
        p = mid + np.array([nx, ny]) * (c - nx * mid[0] - ny * mid[1])
        d = np.array([-ny, nx]) * span
        i0 = len(V)
        V += [tuple(p - d - o), tuple(p + d - o)]
        Ed.append((i0, i0 + 1))
    vs, _, fs, _, _, _ = delaunay_2d_cdt([Vector(v) for v in V], Ed, [], 0, 1e-3)
    if not fs:
        return []
    W = np.array([[v.x, v.y] for v in vs]) + o
    T = np.array([f for f in fs if len(f) == 3], int)
    if not len(T):
        return []
    a_, b_ = W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]]
    s = a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]
    T[s < 0] = T[s < 0][:, ::-1]
    T = T[np.abs(s) > 1e-6]
    C = W[T].mean(1)
    fl = np.stack([inside(C[:, 0], C[:, 1], np.asarray(P, float)) for P in polys], 1)
    sel = T[np.asarray(keep(C[:, 0], C[:, 1], fl), bool)]
    if not len(sel):
        return []
    E = {(int(t[i]), int(t[(i + 1) % 3])) for t in sel for i in range(3)}
    nxt = {}
    for a, b in E:
        if (b, a) not in E:
            nxt.setdefault(a, []).append(b)
    rings, holes = [], []
    while nxt:
        a = next(iter(nxt))
        loop, cur = [a], nxt[a].pop()
        if not nxt[a]:
            del nxt[a]
        prev = a
        while cur != a:
            loop.append(cur)
            opts = nxt.get(cur)
            if not opts:
                break
            if len(opts) > 1:                                          # a corner two pieces share: stay on this one
                back = math.atan2(*(W[prev] - W[cur])[::-1])
                b = min(opts, key=lambda q: (back - math.atan2(*(W[q] - W[cur])[::-1])) % (2 * math.pi) or 9.0)
            else:
                b = opts[0]
            opts.remove(b)
            if not opts:
                del nxt[cur]
            prev, cur = cur, b
        P = W[loop]
        A = ring_area(P)
        if A >= min_m2:
            rings.append(P)
        elif A <= -min_m2:
            holes.append(P)
    if holes and depth < 6:                                            # cut through the first hole and do it again
        H = holes[0]
        e = np.roll(H, -1, 0) - H
        k = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
        u = e[k] / np.hypot(*e[k])
        n = (float(u[0]), float(u[1]))
        c = float(H.mean(0) @ u)
        out = []
        for sg in (1, -1):
            out += regions(polys, lambda x, y, f, sg=sg: np.asarray(keep(x, y, f), bool) & (sg * (n[0] * x + n[1] * y - c) > 0),
                           list(lines) + [(n, c)], min_m2, depth + 1)
        return out
    out = []
    for P in rings:
        P = tidy(P)
        if len(P) >= 3 and ring_area(P) >= min_m2:
            out.append(P)
    return out


# ----------------------------------------------------------------------------- LoD2 parts cut to an outline

def _snap(R, O, tol=SNAP):
    R = np.asarray(R, float).copy()
    A, B = O, np.roll(O, -1, 0)
    D = B - A
    L2 = np.maximum((D ** 2).sum(1), 1e-12)
    for k, p in enumerate(R):
        dv = np.hypot(*(O - p).T)
        j = int(dv.argmin())
        if dv[j] <= tol:
            R[k] = O[j]
            continue
        t = np.clip(((p - A) * D).sum(1) / L2, 0, 1)
        F = A + D * t[:, None]
        de = np.hypot(*(F - p).T)
        j = int(de.argmin())
        if de[j] <= tol:
            R[k] = F[j]
    return R


def cut_part(p, O, tag, more=()):
    """the pieces of LoD2 part p inside the outline O (open ring) -> [part]; roof faces cut with it; more: the roof
    faces of the LoD2 building's other parts (a face over two parts belongs to one of them only)"""
    R = _snap(open_ring(p["ring"]), O)
    if len(R) < 3 or abs(ring_area(R)) < 1.0:
        return []
    out = []
    for k, P in enumerate(regions([R, O], lambda x, y, f: f[:, 0] & f[:, 1])):
        if ring_area(P) < PIECE_M2 or width(P) < PIECE_W:
            continue
        roofs, have, done = [], 0.0, []
        for face in list(p["roofs"]) + list(more):
            if have > 0.985 * ring_area(P):
                break
            F3 = np.asarray(face, float)
            F3 = F3[:-1] if len(F3) > 1 and np.allclose(F3[0], F3[-1], rtol=0, atol=1e-6) else F3
            if len(F3) < 3:
                continue
            n = np.sum(np.cross(F3 - F3[0], np.roll(F3 - F3[0], -1, 0)), 0)
            if abs(n[2]) < 0.05 * np.linalg.norm(n):
                continue
            F2 = _snap(F3[:, :2], O)
            if abs(ring_area(F2)) < 0.2:
                continue
            zlo, zhi = F3[:, 2].min(), F3[:, 2].max()
            for q in regions([F2, P] + done, lambda x, y, f: f[:, 0] & f[:, 1] & ~f[:, 2:].any(1), min_m2=0.2):
                have += ring_area(q)
                z = np.clip(F3[0, 2] - (n[0] * (q[:, 0] - F3[0, 0]) + n[1] * (q[:, 1] - F3[0, 1])) / n[2], zlo, zhi)
                face3 = [(float(x), float(y), float(h)) for (x, y), h in zip(q, z)]
                roofs.append(face3 + [face3[0]])
            done.append(F2)
        if not roofs:
            continue
        ring = [tuple(map(float, q)) for q in P]
        out.append({"id": f"{p.get('id')}~{tag}{k or ''}", "ring": ring + [ring[0]], "roofs": roofs, "zg": p["zg"], "cut": True})
    return out


def flat(pid, P, zg, z, how):
    ring = [tuple(map(float, q)) for q in P]
    return {"id": pid, "ring": ring + [ring[0]], "roofs": [[(x, y, float(z)) for x, y in ring + [ring[0]]]], "zg": float(zg), "how": how}


def _grid(P, step=0.5):
    lo, hi = P.min(0), P.max(0)
    x, y = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    x, y = x.ravel(), y.ravel()
    m = inside(x, y, P)
    return x[m], y[m]


def plan(every, parts_of, rest, absorbed, height_at=None, synth=None, log=print):
    """-> (parts_of, absorbed, stats): the buildings whose LoD2 does not fit their OSM outline get the LoD2 pieces inside it
    + fills. height_at(f) -> function (x, y) -> height of the 3D model there (absolute, NaN) or None"""
    B = [f for f in every if f.get("type") != "G"]
    O = {f["osm"]: open_ring(f["outer"][0]) for f in B}
    O = {k: (v if ring_area(v) > 0 else v[::-1]) for k, v in O.items() if len(v) >= 3}
    box = {k: (v.min(0), v.max(0)) for k, v in O.items()}
    src = []                                                           # every LoD2 part there is
    for k, lst in parts_of.items():
        src += [(k, p) for p in lst if not p.get("on_roof")]
    src += [(None, p) for p in rest]
    kin = {}                                                           # LoD2 building -> [(part, faces)]
    for _, p in src:
        kin.setdefault(str(p.get("id") or "").split("#")[0], []).append(p)
    info = []
    for own, p in src:
        R = open_ring(p["ring"])
        info.append((own, p, R, R.min(0), R.max(0)) if len(R) >= 3 else None)
    info = [q for q in info if q is not None]
    stat = {"cut": 0, "filled": 0, "freed": 0, "pieces": 0, "fills": 0, "empty": 0}
    new = {}
    for f in B:
        osm = f["osm"]
        if osm not in O or len(f["outer"]) > 1:
            continue
        P = O[osm]
        lo, hi = box[osm]
        gx, gy = _grid(P)
        n = len(gx)
        if n < 30:
            continue
        inner = [open_ring(r) for r in (f.get("inner") or [])]
        for h in inner:
            m = ~inside(gx, gy, h)
            gx, gy = gx[m], gy[m]
        n = max(len(gx), 1)
        cov_own, cov_all = np.zeros(len(gx), bool), np.zeros(len(gx), bool)
        near = []
        over = 0.0
        for own, p, R, rlo, rhi in info:
            if (rhi < lo).any() or (rlo > hi).any():
                continue
            m = inside(gx, gy, R)
            if not m.any() and own != osm:
                continue
            cov_all |= m
            if own == osm:
                cov_own |= m
                rx, ry = _grid(R)                                      # does it reach over other buildings?
                out = ~inside(rx, ry, P)
                if out.sum() * 0.25 > OVER_M2:
                    ox, oy = rx[out], ry[out]
                    for k2, Q in O.items():
                        if k2 != osm and not ((box[k2][1] < rlo).any() or (box[k2][0] > rhi).any()):
                            over = max(over, float(inside(ox, oy, Q).sum()) * 0.25)
            if m.sum() * 0.25 >= PIECE_M2:
                near.append((own, p, float(m.sum()) * 0.25))
        a = n * 0.25
        miss = a - float(cov_own.sum()) * 0.25
        foreign = float((cov_all & ~cov_own).sum()) * 0.25
        if not (over > max(OVER_M2, OVER_SHARE * a) or miss > max(MISS_M2, MISS_SHARE * a) or
                (osm in absorbed) or foreign > max(MISS_M2, MISS_SHARE * a)):
            continue
        got = []
        for own, p, _ in sorted(near, key=lambda q: (q[0] != osm, -q[2])):
            more = [r for q in kin.get(str(p.get("id") or "").split("#")[0], []) if q is not p for r in q["roofs"]]
            for q in cut_part(p, P, osm.split("/")[-1], more):
                # two LoD2 blocks over each other: the first (its own, the larger) stays
                cur = [open_ring(g["ring"]) for g in got]
                if cur:
                    x, y = _grid(open_ring(q["ring"]))
                    m = np.zeros(len(x), bool)
                    for c in cur:
                        m |= inside(x, y, c)
                    if len(x) and m.mean() > 0.35:
                        continue
                got.append(q)
        zg = min([q["zg"] for q in got], default=f.get("z_ground"))
        if zg is None:
            continue
        rings = [open_ring(q["ring"]) for q in got]
        z_of = height_at(f) if height_at is not None else None
        holes = [h for h in inner if len(h) >= 3]
        left = regions([P] + rings + holes, lambda x, y, fl: fl[:, 0] & ~fl[:, 1:].any(1))
        fills = 0
        for k, U in enumerate(left):
            if ring_area(U) < FILL_M2 or width(U) < FILL_W:
                continue
            z = None
            if z_of is not None:
                x, y = _grid(U)
                v = z_of(x, y)
                v = v[np.isfinite(v)]
                if len(v) >= 8:
                    z = float(np.median(v))
                    if z < zg + LOW_TOP:                               # a yard, a ramp: OSM's outline is generous
                        stat["empty"] += 1
                        continue
            if z is None:
                z = min((h for q in got for r in q["roofs"] for _, _, h in r), default=None)
                if z is None:
                    continue
            got.append(flat(f"fill:{osm}#{k}", U, zg, z, "OSM outline"))
            fills += 1
        if not got:
            continue
        if a < 80.0 and z_of is not None:                              # a small building cut out of a big block: the
            v = z_of(gx, gy)                                           # block's roof may not be its own
            v = v[np.isfinite(v)]
            tops = [h for q in got for r in q["roofs"] for _, _, h in r]
            if len(v) >= 20 and not min(tops) - 2.0 <= float(np.median(v)) <= max(tops) + 1.0:
                if float(np.median(v)) < zg + LOW_TOP:
                    stat["empty"] += 1
                    continue
                got = [flat(f"fill:{osm}#0", P, zg, float(np.median(v)), "OSM outline")]
        new[osm] = got
        stat["cut"] += int(over > max(OVER_M2, OVER_SHARE * a))
        stat["filled"] += int(fills > 0)
        stat["freed"] += int(osm in absorbed)
        stat["pieces"] += len(got)
        stat["fills"] += fills
    parts_of = dict(parts_of)
    parts_of.update(new)
    absorbed = {k: v for k, v in absorbed.items() if k not in new}
    stat["buildings"] = len(new)
    return parts_of, absorbed, stat, set(new)


# ----------------------------------------------------------------------------- roofs LoD2 gave to the wrong part

def heal(parts_of, height_at=None, buildings=(), min_m2=2.5):
    """LoD2 buildings of several parts: a roof face lying over two parts went to one of them (house.split_parts), the
    other stood open (257 parts in the inner ring, the Dom's nave too). Every face is cut along the parts' outlines and
    each part gets what lies over it; what no face covers is closed flat. -> (parts_of, parts healed)"""
    groups = {}
    for k, lst in parts_of.items():
        for i, p in enumerate(lst):
            if not p.get("on_roof"):
                groups.setdefault(str(p.get("id") or "").split("#")[0].split("~")[0], []).append((k, i))
    out = {k: list(v) for k, v in parts_of.items()}
    by = {f["osm"]: f for f in buildings}
    healed = 0
    for base, mem in groups.items():
        lst = [out[k][i] for k, i in mem]
        rings = [open_ring(p["ring"]) for p in lst]
        gaps = []
        for p, R in zip(lst, rings):
            x, y = _grid(R, 0.4)
            m = np.zeros(len(x), bool)
            for q in p["roofs"]:
                m |= inside(x, y, open_ring(q))
            gaps.append(float((~m).sum()) * 0.16 if len(x) else 0.0)
        if max(gaps, default=0.0) <= min_m2:
            continue
        faces = [q for p in lst for q in p["roofs"]]
        for (k, i), p, R, gap in zip(mem, lst, rings, gaps):
            if len(R) < 3 or (gap <= min_m2 and all(inside(*open_ring(q).mean(0)[:, None], R).all() for q in p["roofs"])):
                continue                                               # (whole, and its faces are its own)
            R = R if ring_area(R) > 0 else R[::-1]
            roofs, done = [], []
            for face in list(p["roofs"]) + [q for q in faces if not any(q is r for r in p["roofs"])]:
                F3 = np.asarray(face, float)
                F3 = F3[:-1] if len(F3) > 1 and np.allclose(F3[0], F3[-1], rtol=0, atol=1e-6) else F3
                if len(F3) < 3 or (F3[:, 0].max() < R[:, 0].min()) or (F3[:, 0].min() > R[:, 0].max()) or \
                        (F3[:, 1].max() < R[:, 1].min()) or (F3[:, 1].min() > R[:, 1].max()):
                    continue
                n = np.sum(np.cross(F3 - F3[0], np.roll(F3 - F3[0], -1, 0)), 0)
                if abs(n[2]) < 0.05 * np.linalg.norm(n) or abs(ring_area(F3[:, :2])) < 0.2:
                    continue
                got = regions([F3[:, :2], R] + done, lambda x, y, f: f[:, 0] & f[:, 1] & ~f[:, 2:].any(1), min_m2=0.3)
                for q in got:
                    z = np.clip(F3[0, 2] - (n[0] * (q[:, 0] - F3[0, 0]) + n[1] * (q[:, 1] - F3[0, 1])) / n[2],
                                F3[:, 2].min(), F3[:, 2].max())
                    f3 = [(float(x), float(y), float(h)) for (x, y), h in zip(q, z)]
                    roofs.append(f3 + [f3[0]])
                if got:
                    done.append(F3[:, :2])
            z_of = height_at(by[k]) if height_at is not None and k in by else None
            for U in regions([R] + done, lambda x, y, f: f[:, 0] & ~f[:, 1:].any(1), min_m2=0.6):
                if width(U) < 0.35:
                    continue
                z = None
                if z_of is not None and ring_area(U) > 6.0:
                    v = z_of(*_grid(U))
                    v = v[np.isfinite(v)]
                    z = float(np.median(v)) if len(v) >= 8 and np.median(v) > p["zg"] + LOW_TOP else None
                if z is None:                                           # as high as the roof beside it is low
                    c = U.mean(0)
                    near = sorted((float(np.hypot(q[0] - c[0], q[1] - c[1])), q[2]) for r in roofs for q in r)[:3]
                    z = min((h for _, h in near), default=max(h for q in faces for _, _, h in q))
                f3 = [(float(x), float(y), z) for x, y in U]
                roofs.append(f3 + [f3[0]])
            if roofs:
                out[k][i] = dict(p, roofs=roofs)
                healed += 1
    return out, healed


# ----------------------------------------------------------------------------- the OSM outline as the base (2026-12-22)

BASE_IOU = 0.72             # LoD2 and OSM show the same building (else plan() has cut and filled it already)
SMALL_DH = 2.5              # m
SMALL_M2, SMALL_SHARE = 9.0, 0.10     # LoD2 pieces this small are no parts of their own: porches, recesses, slivers
BASE_FIT = 0.35             # m: a roof made of the main planes alone must be this close to LoD2's


def _plane(F):
    """(a, b, c) of z = a x + b y + c, area in plan of a roof face, or None (upright)"""
    F = np.asarray(F, float)
    F = F[:-1] if len(F) > 1 and np.allclose(F[0], F[-1], rtol=0, atol=1e-6) else F
    if len(F) < 3:
        return None
    n = np.sum(np.cross(F - F[0], np.roll(F - F[0], -1, 0)), 0)
    if abs(n[2]) < 0.05 * np.linalg.norm(n):
        return None
    a, b = -n[0] / n[2], -n[1] / n[2]
    m = F.mean(0)
    return a, b, m[2] - a * m[0] - b * m[1], abs(ring_area(F[:, :2]))


def _planes(faces, x0):
    """the main planes of some roof faces (coordinates from x0), the large ones first: [(a, b, c, area)]"""
    out = []
    for F in faces:
        q = _plane(np.asarray(F, float) - (x0[0], x0[1], 0.0))
        if q is None or q[3] < 0.3:
            continue
        m = np.asarray(F, float)[:, :2].mean(0) - x0
        for k, p in enumerate(out):
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.10 and abs((p[0] - q[0]) * m[0] + (p[1] - q[1]) * m[1] + p[2] - q[2]) < 0.35:
                w = p[3] + q[3]
                out[k] = tuple((p[i] * p[3] + q[i] * q[3]) / w for i in range(3)) + (w,)
                break
        else:
            out.append(q)
    return sorted(out, key=lambda p: -p[3])


def _seg_d(x, y, R):
    """distance of points to a ring"""
    d = np.full(np.shape(x), 1e9)
    for (ax, ay), (bx, by) in zip(R, np.roll(R, -1, 0)):
        L2 = max((bx - ax) ** 2 + (by - ay) ** 2, 1e-12)
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2, 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)))
    return d


def _roof_on(P, faces, x0):
    """the roof of the region P (open ring) from LoD2's faces -> (faces, how far from LoD2's in the mean) - from its main
    planes where they explain it (a gable: two), else LoD2's own faces, carried on to the outline"""
    gx, gy = _grid(P, 0.4)
    Fs = []
    for F in faces:
        F = np.asarray(F, float)
        F = F[:-1] if len(F) > 1 and np.allclose(F[0], F[-1], rtol=0, atol=1e-6) else F
        q = _plane(F - (x0[0], x0[1], 0.0)) if len(F) >= 3 else None
        if q is not None and q[3] >= 0.3:
            Fs.append((F, q))
    if not Fs or len(gx) < 6:
        return None, None
    zl = np.full(len(gx), np.nan)
    for F, q in Fs:
        m = inside(gx, gy, F[:, :2]) & np.isnan(zl)
        zl[m] = q[0] * (gx[m] - x0[0]) + q[1] * (gy[m] - x0[1]) + q[2]
    ok = np.isfinite(zl)
    if ok.sum() < 6:
        return None, None

    def face(R, q):
        z = q[0] * (R[:, 0] - x0[0]) + q[1] * (R[:, 1] - x0[1]) + q[2]
        f = [(float(x), float(y), float(h)) for (x, y), h in zip(R, z)]
        return f + [f[0]]
    pl = _planes([F for F, _ in Fs], x0)
    big = [p for p in pl if p[3] >= max(2.0, 0.05 * pl[0][3])][:6]
    best = None
    for n in range(1, len(big) + 1):                                   # as few planes as it takes
        use = np.array([p[:3] for p in big[:n]])
        Z = use[:, 0, None] * (gx - x0[0]) + use[:, 1, None] * (gy - x0[1]) + use[:, 2, None]
        err = float(np.abs(Z.min(0) - zl)[ok].mean())
        if err < BASE_FIT and (best is None or err < best[1] - 0.08):
            best = (n, err, np.unique(Z.argmin(0)))
    if best is not None:
        out = []
        for k in best[2]:
            a = big[k]
            lines = []
            for j in best[2]:
                if j != k:
                    b = big[j]
                    n_ = np.array([a[0] - b[0], a[1] - b[1]])
                    L = float(np.hypot(*n_))
                    if L > 1e-3:                                       # a <= b: this side of the ridge / hip
                        lines.append((tuple(n_ / L), float((b[2] - a[2]) / L + n_ @ x0 / L)))

            def keep(x, y, f, lines=lines):
                m = f[:, 0].copy()
                for (nx, ny), c in lines:
                    m &= nx * x + ny * y <= c + 1e-6
                return m
            for R in regions([P], keep, lines, min_m2=0.4):
                out.append(face(R, a))
        cov = sum(abs(ring_area(np.asarray(q)[:-1, :2])) for q in out)
        if abs(cov - ring_area(P)) < 0.03 * ring_area(P) + 0.5:
            return out, best[1]
    out, polys = [], [_snap(F[:, :2], P, 0.8) for F, _ in Fs]          # LoD2's faces, what none covers to the nearest
    for k, (F, q) in enumerate(Fs):
        if abs(ring_area(polys[k])) < 0.3:
            continue

        def keep(x, y, f, k=k):
            ins = f[:, 1:]
            first = ins.argmax(1)
            none = ~ins.any(1)
            res = f[:, 0] & ~none & (first == k)
            if none.any():
                D = np.stack([_seg_d(x[none], y[none], R) for R in polys], 1)
                w = np.zeros(len(x), bool)
                w[none] = D.argmin(1) == k
                res |= f[:, 0] & w
            return res
        for R in regions([P] + polys, keep, min_m2=0.3):
            out.append(face(R, q))
    cov = sum(abs(ring_area(np.asarray(q)[:-1, :2])) for q in out)
    if abs(cov - ring_area(P)) > 0.06 * ring_area(P) + 1.0:
        return None, None
    return out, 0.0


def on_outline(f, parts):
    """(2026-12-22, the user: OSM is the base) a building's walls stand on its OSM outline: LoD2 draws the same house with
    corners cut off, 1 m recesses and little flat pieces over the doors, which became strips of wall and boxes on the roof.
    LoD2 (and the 3D mesh, already in it) keeps the say about the heights and the roof. Its small pieces join the main
    part; real parts (an annex, a wing of another height) stay parts, inside the outline.
    -> (parts, note) - the parts as they were (note None) where LoD2 and OSM do not show the same building"""
    if len(f["outer"]) > 1 or f.get("inner"):
        return parts, None
    if any(p.get(k) for p in parts for k in ("top_storey", "terrace", "levels_top", "bridge")) or \
            any(str(p.get("id") or "").startswith(("osm:", "mesh:")) for p in parts):
        return parts, None
    O = open_ring(f["outer"][0])
    if len(O) < 3:
        return parts, None
    O = O if ring_area(O) > 0 else O[::-1]
    O = tidy(O, 0.06, 0.15)
    A = ring_area(O)
    gp = [p for p in parts if not p.get("on_roof")]
    up = [p for p in parts if p.get("on_roof")]
    if not gp or A < 12.0 or any(abs(ring_area(open_ring(p["ring"]))) > SMALL_M2 for p in up):
        return parts, None
    R = [open_ring(p["ring"]) for p in gp]
    R = [q if ring_area(q) > 0 else q[::-1] for q in R]
    ar = np.array([ring_area(q) for q in R])
    gx, gy = _grid(O, 0.4)
    m = np.zeros(len(gx), bool)
    for q in R:
        m |= inside(gx, gy, q)
    inter = m.mean() * A
    if inter / max(A + ar.sum() - inter, 1e-6) < BASE_IOU:
        return parts, None
    order = np.argsort(-ar)
    tops = [max(h for q in p["roofs"] for _, _, h in q) for p in gp]

    def joins(k):
        """a small piece that is no part of its own: tiny, or small and as high as the main part (a stair tower stays)"""
        return ar[k] <= SMALL_M2 or (ar[k] <= min(SMALL_SHARE * A, 30.0) and abs(tops[k] - tops[order[0]]) < SMALL_DH)
    main = [k for k in order if k == order[0] or not joins(k)]
    x0 = O.mean(0)
    if len(main) == 1:
        areas = [(main[0], O)]
    else:                                                              # real parts: each what it has of the outline, and
        S = [_snap(R[k], O, 1.0) for k in main]                        # of the rest what is nearest to it
        areas = []
        for i, k in enumerate(main):
            def keep(x, y, fl, i=i):
                ins = fl[:, 1:]
                none = ~ins.any(1)
                res = fl[:, 0] & ~none & (ins.argmax(1) == i)
                if none.any():
                    D = np.stack([_seg_d(x[none], y[none], q) for q in S], 1)
                    w = np.zeros(len(x), bool)
                    w[none] = D.argmin(1) == i
                    res |= fl[:, 0] & w
                return res
            got = [q for q in regions([O] + S, keep, min_m2=1.0)]
            for q in got:
                q = tidy(q, 0.12, 0.25)
                if len(q) >= 3 and ring_area(q) >= PIECE_M2 and width(q) >= PIECE_W:
                    areas.append((k, q))
        if abs(sum(ring_area(q) for _, q in areas) - A) > 0.05 * A + 2.0:
            return parts, None
    out, errs = [], []
    small = [k for k in range(len(gp)) if k not in main]
    for i, (k, P) in enumerate(areas):
        faces = list(gp[k]["roofs"])
        if len(main) > 1:
            faces += [q for j in small for q in gp[j]["roofs"]]
        zr, e = _roof_on(P, faces, x0)
        if zr is None:
            return parts, None
        zg = min([gp[k]["zg"]] + [gp[j]["zg"] for j in small if len(main) == 1 and gp[j]["zg"] > gp[k]["zg"] - 1.5])
        if min(h for q in zr for _, _, h in q) < zg + 1.6:             # (a plane carried on into the ground)
            return parts, None
        ring = [tuple(map(float, q)) for q in P]
        q = {kk: v for kk, v in gp[k].items() if kk not in ("ring", "roofs", "zg", "ground", "cut")}
        q.update(ring=ring + [ring[0]], roofs=zr, zg=float(zg), ground=[ring + [ring[0]]])
        if i and any(q["id"] == p["id"] for p in out):
            q["id"] = f"{q['id']}+{i}"
        out.append(q)
        errs.append(e)
    n0 = sum(len(r) for r in R)
    n1 = sum(len(p["ring"]) - 1 for p in out)
    return out, f"OSM outline ({len(parts)} LoD2 parts, {n0} corners -> {len(out)}, {n1})"
